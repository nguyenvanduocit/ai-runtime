"""Fast path for the pinned VieNeu v3 Turbo INT8 and MOSS Nano graphs."""
import ctypes as C
import sys
import platform
from pathlib import Path

import numpy as np
from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine


class PresetEngine(OnnxV3LiteEngine):
    def _load_denoiser(self):
        # The built-in presets already have a speaker embedding and codes.
        return None


def bind_output(io, name, array):
    # ORT borrows the CPU pointer. The containing plan owns its backing arrays.
    assert array.flags.c_contiguous and array.flags.writeable
    io.bind_output(name, 'cpu', 0, array.dtype.type, array.shape, array.ctypes.data)


class CodecState:
    """Two alternating MOSS states per stream. No input aliases an output."""
    def __init__(self, engine, initial):
        spec = engine._codec_stream_spec
        names = {t['input_name']: t['output_name'] for t in spec['transformer_offsets']}
        for cache in spec['attention_caches']:
            for field in ('offset', 'cached_keys', 'cached_values', 'cached_positions'):
                names[cache[field + '_input_name']] = cache[field + '_output_name']
        self.banks = (initial, {k: np.empty_like(v) for k, v in initial.items()})
        self.session = engine.sess_codec_step
        self.plans = []
        self.side = 0
        self.length = np.empty(1, np.int32)
        self.valid = np.empty(1, np.int32)
        self.audio = np.empty((1, 2, 25 * 3840), np.float32)
        for side in (0, 1):
            io = self.session.io_binding()
            for key, name in names.items():
                io.bind_cpu_input(key, self.banks[side][key])
                bind_output(io, name, self.banks[1 - side][key])
            io.bind_cpu_input('audio_code_lengths', self.length)
            bind_output(io, 'audio_lengths', self.valid)
            self.plans.append(io)

    def decode(self, frames):
        n = len(frames)
        if not 1 <= n <= 25:
            raise ValueError('MOSS plan expects 1..25 frames')
        io = self.plans[self.side]
        self.length[0] = n
        io.bind_cpu_input('audio_codes', np.ascontiguousarray(frames[None], dtype=np.int32))
        audio = self.audio.reshape(-1)[:2 * n * 3840].reshape(1, 2, -1)
        bind_output(io, 'audio', audio)
        self.session.run_with_iobinding(io)
        self.side ^= 1
        return audio[0, :, :self.valid[0]].mean(axis=0)


class AcousticPlan:
    """The 16 codebooks always visit the same KV shapes, once per frame."""
    def __init__(self, engine):
        self.session = engine.sess_ac
        self.tokens = np.empty((1, 2, engine.hidden), np.float32)
        self.tokens[0, 1] = engine.text_emb[engine.sgs]
        self.hidden = np.empty_like(self.tokens)
        self.bindings = []
        # Alternate packed K/V storage as the sequence length grows from 0 to 17.
        self.cache = np.empty((2, 2, 17 * engine.hidden), np.float32)
        shape = (1, engine.nH_loc, -1, engine.hd_loc)
        for ch in range(engine.n_vq):
            io = self.session.io_binding()
            start = 0 if ch == 0 else ch + 1
            size = ch + 2
            step = size - start
            io.bind_cpu_input('token_emb', self.tokens[:, :step])
            io.bind_cpu_input('position_ids', np.arange(start, size, dtype=np.int64)[None])
            bind_output(io, 'hidden', self.hidden[:, :step])
            for j, key in enumerate(('k', 'v')):
                past = self.cache[ch % 2, j, :start * engine.hidden].reshape(shape)
                present = self.cache[1 - ch % 2, j, :size * engine.hidden].reshape(shape)
                io.bind_cpu_input(f'past_{key}_0', past)
                bind_output(io, f'present_{key}_0', present)
            self.bindings.append(io)

APPLE = sys.platform == "darwin" and platform.machine() == "arm64"


def default_threads():
    if APPLE:
        # Use the performance-core count as a pool size, without pinning threads.
        cores = C.c_uint32()
        size = C.c_size_t(C.sizeof(cores))
        if C.CDLL(None).sysctlbyname(b"hw.perflevel0.physicalcpu", C.byref(cores), C.byref(size), None, 0) == 0:
            return max(1, min(cores.value, 8))
    return 4


def pack_exact(weights):
    # Only compress values whose low 16 bits are all zero. Check one table
    # at a time so startup doesn't allocate another full-size FP32 tensor.
    bits = weights.view(np.uint32)
    if any(np.bitwise_or.reduce(t, axis=None) & 0xffff for t in bits):
        return None
    return np.ascontiguousarray(weights.view(np.uint16)[..., 1::2])


def load_sampler():
    name = {'darwin': 'libvieneu_sampler.dylib', 'win32': 'vieneu_sampler.dll'}.get(
        sys.platform, 'libvieneu_sampler.so')
    lib = C.CDLL(str(Path(__file__).resolve().parent / 'target/release' / name))
    fn = lib.sample_code
    fn.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_float, C.c_float, C.c_size_t, C.c_float, C.c_double]
    fn.restype = C.c_int32
    if APPLE:
        lib.apple_step.argtypes = [C.c_void_p, C.c_void_p] + fn.argtypes
        lib.apple_step.restype = C.c_int32
        lib.apple_embed.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p]
        lib.apple_embed.restype = C.c_int32
    return lib


class Turbo(PresetEngine):
    def __init__(self, *, native=True, **kwargs):
        super().__init__(**kwargs)
        if (self.hidden, self.n_vq, self.nH_loc, self.hd_loc) != (768, 16, 8, 96):
            raise ValueError("Unexpected acoustic dimensions")
        if (self.L_loc, self.audio_emb.shape) != (1, (16, 1024, 768)) or self.sess_codec_step is None:
            raise ValueError('Unexpected graph version. Run fetch.py.')
        self.acoustic = AcousticPlan(self)
        self.logits = np.empty(1024, np.float32)
        self.lib = load_sampler()
        self.packed = None
        if APPLE and native and self.audio_pad == 1024:
            self.packed = pack_exact(self.audio_emb)
        if self.packed is not None:
            # Keep only the compressed copy. The two overrides below handle
            # every use of audio_emb in the pinned SDK.
            self.audio_emb = None
            self.tables = [w.ctypes.data for w in self.packed]
            self.hidden_ptrs = [row.ctypes.data for row in self.acoustic.hidden[0]]
            self.token_ptr = self.acoustic.tokens.ctypes.data

    def _stream_new_state(self):
        return CodecState(self, super()._stream_new_state())

    def _stream_decode(self, frames, state):
        # Support non-default large chunks without expanding the working set.
        if len(frames) > 25:
            return np.concatenate([state.decode(frames[i:i+25]) for i in range(0, len(frames), 25)])
        return state.decode(frames)

    def _embed_rows(self, rows, anchor=None):
        if self.packed is not None:
            if rows.ndim != 2 or rows.shape[1] != 17:
                raise ValueError("Expected a text token and 16 audio tokens")
            out = np.ascontiguousarray(self.text_emb[rows[:, 0]], dtype=np.float32)
            codes = np.ascontiguousarray(rows[:, 1:], dtype=np.int64)
            if self.lib.apple_embed(self.packed.ctypes.data, codes.ctypes.data, len(rows), out.ctypes.data):
                raise ValueError("Invalid audio code")
            if anchor is not None:
                out += anchor
            return out[None]
        if len(rows) != 1 or rows[0, 0] != self.sgs:
            return super()._embed_rows(rows, anchor)
        # A generated frame has no padding. Keep the same FP32 addition order.
        out = self.text_emb[self.sgs].copy()
        for table, code in zip(self.audio_emb, rows[0, 1:]):
            out += table[code]
        if anchor is not None:
            out += anchor
        return out[None, None, :]

    def _acoustic_frame(self, h, temperature, top_k, top_p, rep_pen, hist):
        # Called under the inherited per-engine lock. Consume the EOS state
        # before the next step reuses the same output buffer.
        codes = []
        plan = self.acoustic
        plan.tokens[0, 0] = h[0]
        for ch, binding in enumerate(plan.bindings):
            plan.session.run_with_iobinding(binding)
            if ch == 0:
                eos = int((self.acoustic.hidden[0, 0] @ self.text_emb.T).argmax()) == self.eos_speech
            seen = np.fromiter(hist[ch], np.int32, count=len(hist[ch])) if hist is not None else None
            params = (seen.ctypes.data if seen is not None else None, len(seen) if seen is not None else 0,
                      rep_pen, temperature, top_k, top_p, np.random.random() if temperature > 0 else 0.)
            index = int(ch == 0)
            if self.packed is not None:
                code = self.lib.apple_step(self.tables[ch], self.hidden_ptrs[index], self.token_ptr, *params)
            else:
                np.matmul(plan.hidden[0, index], self.audio_emb[ch].T, out=self.logits)
                code = self.lib.sample_code(self.logits.ctypes.data, *params)
            if code < 0:
                raise ValueError('Invalid logits or sampling parameters')
            if hist is not None:
                hist[ch].add(code)
            codes.append(code)
            if self.packed is None:
                plan.tokens[0, 0] = self.audio_emb[ch, code]
        return codes, eos
