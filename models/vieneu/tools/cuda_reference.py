"""Record one utterance of the SDK loop in full precision, as fixtures for the CUDA engine."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

import pack  # also enters the models folder

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
from speak import PRESETS
from turbo import PresetEngine, default_threads
from vieneu_utils.core_utils import strip_encoder_pad_frame
from vieneu_utils.phonemize_text import phonemize_text_with_emotions

VOICE = "Hải Đăng"
TEXT = "Xin chào, mình là Hải Đăng. Bạn đang nghe bản thử nghiệm mới, được tạo trực tiếp trên máy tính."


class Acoustic:
    """The acoustic layer without the INT8 rounding of its inputs."""

    def __init__(self, reference):
        self.reference = reference
        a = pack.read("fp32/vieneu_acoustic_cached.onnx", "fp32/vieneu_backbone_shared.data")
        names = [n[:-10] for n in a if n.endswith("_quantized")]
        self.w = [a[n + "_quantized"].astype("f4") * a[n + "_scale"] for n in names]
        keys = ("norm1", "attn.q_norm", "attn.k_norm", "norm2")
        self.norms = [a[f"c.layers.0.{n}.weight"] for n in keys] + [a["c.final_norm.weight"]]
        self.slot = a["slot"].reshape(-1, 768)
        self.worst = 1.0

    def run(self, _, feed):
        rms = lambda x, w: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w
        x = feed["token_emb"][0] + self.slot[feed["position_ids"][0]]
        q, k, v = np.split(rms(x, self.norms[0]) @ self.w[0], 3, axis=-1)
        q, k, v = (t.reshape(-1, 8, 96).transpose(1, 0, 2) for t in (q, k, v))
        k = np.concatenate([feed["past_k_0"][0], rms(k, self.norms[2])], 1)
        v = np.concatenate([feed["past_v_0"][0], v], 1)
        s = rms(q, self.norms[1]) @ k.transpose(0, 2, 1) / np.sqrt(96).astype("f4")
        m, n = s.shape[1:]
        s = np.where(np.arange(n) <= np.arange(m)[:, None] + n - m, s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        x = x + (s @ v).transpose(1, 0, 2).reshape(m, 768) @ self.w[1]
        y = rms(x, self.norms[3])
        gate, up = y @ self.w[2], y @ self.w[3]
        x = x + (gate / (1 + np.exp(-gate)) * up) @ self.w[4]
        y = rms(x, self.norms[4])
        if n == 2:
            published = self.reference.run(None, feed)[0][0]
            self.worst = min(self.worst, cosine(y, published))
        return [y[None], k[None], v[None]]


class Record:
    def __init__(self, session, keep):
        self.session, self.keep = session, keep

    def run(self, outputs, feed):
        result = self.session.run(outputs, feed)
        self.keep(feed, result[0])
        return result


def cosine(a, b):
    a, b = a.ravel().astype("f8"), b.ravel().astype("f8")
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def main():
    engine = PresetEngine(onnx_dir=ROOT / "models/int8", codec_dir=ROOT / "models/codec", threads=default_threads())
    cpu = lambda name: ort.InferenceSession(f"fp32/{name}.onnx", engine._so, providers=["CPUExecutionProvider"])
    hidden, local, codes, ends, prompts = [], [], [], [], []
    engine.sess_pre = Record(cpu("vieneu_prefill"), lambda _, h: hidden.append(h[0, -1]))
    engine.sess_dec = Record(cpu("vieneu_decode_step"), lambda _, h: hidden.append(h[0, 0]))
    acoustic = Acoustic(engine.sess_ac)
    engine.sess_ac = Record(acoustic, lambda _, h: local.extend(h[0]))
    build, frame, draw = engine._build_rows, engine._acoustic_frame, np.random

    def rows(*args):
        prompts.append(build(*args))
        return prompts[-1]

    def capture(*args):
        result = frame(*args)
        codes.append(result[0])
        ends.append(result[1])
        return result

    engine._build_rows, engine._acoustic_frame = rows, capture
    preset = PRESETS[VOICE]
    speaker = np.asarray(preset["speaker_emb"], "f4")
    reference = strip_encoder_pad_frame(np.asarray(preset["codes"], "i8"))
    phonemes = phonemize_text_with_emotions(TEXT)
    draw.seed(42)
    list(engine.infer_stream(phonemes=phonemes, speaker_emb=speaker, ref_codes=reference))
    state = engine._stream_new_state()
    frames = np.asarray(codes, "i4")
    mono = [engine._stream_decode(frames[i : i + 4], state) for i in range(0, len(frames), 4)]
    folder = Path("check-cuda")
    folder.mkdir(exist_ok=True)
    prompt = prompts[0].astype("i4")
    prompt[prompt == engine.audio_pad] = -1
    for name, data in {
        "prompt": prompt,
        "anchor": engine._speaker_anchor(speaker).astype("f4"),
        "hidden": np.stack(hidden[: len(frames)]),
        "local": np.stack(local).reshape(len(frames), 17, 768),
        "codes": frames,
        "mono": np.concatenate(mono).astype("f4"),
    }.items():
        np.ascontiguousarray(data).tofile(folder / name)
    info = {"text": TEXT, "voice": VOICE, "phonemes": phonemes, "frames": len(frames), "ended": bool(ends[-1])}
    (folder / "info.json").write_text(json.dumps(info, ensure_ascii=False), "utf-8")
    print(info, "prompt", prompt.shape, "worst cosine to the published INT8 layer", acoustic.worst)


if __name__ == "__main__":
    main()
