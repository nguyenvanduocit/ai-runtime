"""Pack the FP32 VieNeu backbone, the acoustic layer and the MOSS decoder for the CUDA engine.

Matrices are written as panels of 32 output rows, w[panel][column / 2][row % 32][column % 2].
The backbone and the embeddings become FP16, at most 3e-8 away from the published values. The
acoustic layer keeps its INT8 values and one scale per output, and MOSS stays FP32.
"""

import json
import os
from importlib.resources import files

import numpy as np

import pack  # also enters the models folder

LAYERS = [4, 2, 2, 4]


def panels(w, dtype):
    """w holds one output per row."""
    n, k = w.shape
    assert k % 16 == 0
    w = np.concatenate([w, np.zeros((-n % 32, k), w.dtype)]).astype(dtype)
    assert np.isfinite(w).all()
    return w.reshape(-1, 32, k // 2, 2).transpose(0, 2, 1, 3)


def write(name, data):
    data = np.ascontiguousarray(data)
    f.write(bytes(-f.tell() % 256))
    assert name not in index
    index[name] = [f.tell(), data.nbytes]
    data.tofile(f)


def gated(gate, up):
    """Pair each gate with the value it scales, so one warp sees both."""
    return np.stack([gate.reshape(-1, 16, gate.shape[1]), up.reshape(-1, 16, up.shape[1])], 1).reshape(
        -1, gate.shape[1]
    )


def layer(prefix, dtype, q, out, gate, up, down, norms, units=None):
    write(prefix + "qkv", panels(q, dtype))
    write(prefix + "out", panels(out, dtype))
    write(prefix + "ff", panels(gated(gate, up), dtype))
    write(prefix + "down", panels(down, dtype))
    for key, value in zip(("norm1", "qn", "kn", "norm2"), norms):
        write(prefix + key, value.astype("f4"))
    if units:
        q, out, gate, up, down = (u[:, None] for u in units)
        for key, value in (("qkv", q), ("out", out), ("ff", gated(gate, up)), ("down", down)):
            write(prefix + key + "_unit", value.astype("f4"))


def backbone():
    v = pack.read("fp32/vieneu_decode_step.onnx", "fp32/vieneu_backbone_shared.data")
    names = [n for n in v if n.startswith("onnx::MatMul_")]
    assert len(names) == 84
    for i in range(12):
        q, k, value, out, gate, up, down = (v[n].T for n in names[7 * i : 7 * i + 7])
        norms = ("input_layernorm", "self_attn.q_norm", "self_attn.k_norm", "post_attention_layernorm")
        norms = [v[f"c.layers.{i}.{n}.weight"] for n in norms]
        layer(f"b{i}.", "f2", np.concatenate([q, k, value]), out, gate, up, down, norms)
    write("b.final", v["c.norm.weight"])


def acoustic():
    # Upstream publishes this layer only as INT8, also next to the FP32 backbone. Its graph rounds
    # the inputs as well, which the engine does not.
    a = pack.read("fp32/vieneu_acoustic_cached.onnx", "fp32/vieneu_backbone_shared.data")
    names = [n[:-10] for n in a if n.endswith("_quantized")]
    assert len(names) == 5
    assert not any(np.any(a[n + "_zero_point"]) for n in names)
    mats = [a[n + "_quantized"].T for n in names]
    units = [a[n + "_scale"] for n in names]
    norms = [a[f"c.layers.0.{n}.weight"] for n in ("norm1", "attn.q_norm", "attn.k_norm", "norm2")]
    layer("a.", "i1", *mats, norms, units)
    write("a.final", a["c.final_norm.weight"])
    write("a.slot", a["slot"].astype("f4"))


def heads():
    with np.load("fp32/vieneu_v3_heads.npz") as z:
        write("text", panels(z["text_emb"], "f2"))
        audio = z["audio_emb"]
        assert audio.shape == (16, 1024, 768)
        write("audio", np.stack([panels(w, "f2") for w in audio]))
        for key in ("xvec_w", "xvec_b", "xvec_ln_w", "xvec_ln_b"):
            write(key, z[key].astype("f4"))


def codec():
    c = pack.read(
        "codec/moss_audio_tokenizer_decode_step.onnx",
        "codec/moss_audio_tokenizer_decode_shared.data",
    )
    conv = [w[:, :, 0] for k, w in c.items() if k.startswith("onnx::Conv_")]
    mats = iter([w.T for k, w in c.items() if k.startswith("onnx::MatMul_")])
    quantizer = "model.quantizer.quantizers.{}."
    write("c.codes", np.stack([c[quantizer.format(i) + "codebook.weight"] for i in range(16)]))
    # The sixteen 1x1 projections are one matrix over the joined code vectors.
    write("c.proj", panels(np.concatenate(conv[:16], axis=1), "f4"))
    write("c.proj_bias", sum(c[quantizer.format(i) + "out_proj.bias"] for i in range(16)))
    write("c.expand", panels(conv[16], "f4"))
    write("c.expand_bias", c["model.quantizer.output_proj.bias"])
    for stage, count in enumerate(LAYERS):
        write(f"c{stage}.in", panels(next(mats), "f4"))
        for i in range(count):
            for key in ("qkv", "out", "ff", "down"):
                write(f"c{stage}.{i}.{key}", panels(next(mats), "f4"))
            source = f"model.decoder.{2 * stage + 1}.transformer.layers.{i}."
            for key, name in (
                ("norm1", "norm1.weight"),
                ("shift1", "norm1.bias"),
                ("norm2", "norm2.weight"),
                ("shift2", "norm2.bias"),
                ("gain1", "layer_scale_1.scale"),
                ("gain2", "layer_scale_2.scale"),
            ):
                write(f"c{stage}.{i}.{key}", c[source + name])
        write(f"c{stage}.last", panels(next(mats), "f4"))
    assert next(mats, None) is None


def voices():
    text = files("vieneu").joinpath("assets/voices_v3_turbo.json").read_text("utf-8")
    text = json.dumps(json.loads(text)["presets"], ensure_ascii=False)
    write("voices", np.frombuffer(text.encode(), "u1"))


if __name__ == "__main__":
    index = {}
    with open("cuda.tmp", "wb") as f:
        f.write(bytes(65536))
        for part in (backbone, acoustic, heads, codec, voices):
            part()
        meta = json.dumps(index).encode()
        assert len(meta) < 65532
        f.seek(0)
        f.write(len(meta).to_bytes(4, "little") + meta)
    os.replace("cuda.tmp", "cuda.bin")
    print("models/cuda.bin", os.path.getsize("cuda.bin") >> 20, "MB")
