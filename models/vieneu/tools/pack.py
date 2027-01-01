"""One-time conversion of the pinned INT8 VieNeu and FP32 MOSS graphs.
Only weights are exported. No graph execution, ONNX SDK or torch required.
"""

import json
import os
from pathlib import Path
from importlib.resources import files
import numpy as np
from google.protobuf import descriptor_pb2 as pb, descriptor_pool, message_factory

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT / "models")
# Minimal read-only subset of ONNX protobuf, unknown fields are skipped.
schema = pb.FileDescriptorProto(name="weights.proto", syntax="proto3")


def message(name, fields):
    spec = schema.message_type.add(name=name)
    for i, field, kind in fields:
        repeated = kind.startswith("*")
        kind = kind.lstrip("*")
        f = spec.field.add(number=i, name=field, label=3 if repeated else 1)
        if kind.isupper():
            f.type = getattr(pb.FieldDescriptorProto, "TYPE_" + kind)
        else:
            f.type, f.type_name = 11, kind


message("Pair", [(1, "key", "STRING"), (2, "value", "STRING")])
message(
    "Tensor",
    [
        (1, "dims", "*INT64"),
        (2, "dtype", "INT32"),
        (4, "floats", "*FLOAT"),
        (5, "ints", "*INT32"),
        (8, "name", "STRING"),
        (9, "raw", "BYTES"),
        (13, "external", "*Pair"),
    ],
)
message("Attribute", [(5, "tensor", "Tensor")])
message("Node", [(2, "outputs", "*STRING"), (5, "attrs", "*Attribute")])
message("Graph", [(1, "nodes", "*Node"), (5, "weights", "*Tensor")])
message("Model", [(7, "graph", "Graph")])
pool = descriptor_pool.DescriptorPool()
pool.Add(schema)
model = message_factory.GetMessageClass(pool.FindMessageTypeByName("Model"))


def read(path, external):
    graph = model.FromString(Path(path).read_bytes()).graph
    blob = np.memmap(external, mode="r", dtype="u1")

    def decode(t):
        dtype = {1: "<f4", 3: "i1"}[t.dtype]
        ext = {e.key: e.value for e in t.external}
        if ext:
            data = np.frombuffer(
                blob, dtype=dtype, offset=int(ext["offset"]), count=int(np.prod(t.dims))
            )
        elif t.raw:
            data = np.frombuffer(t.raw, dtype=dtype)
        else:
            data = np.asarray(t.floats if t.dtype == 1 else t.ints, dtype=dtype)
        return data.reshape(tuple(t.dims))

    weights = {t.name: decode(t) for t in graph.weights}
    if "acoustic" in path:
        slot = next(n for n in graph.nodes if "/c/Constant_4_output_0" in n.outputs)
        weights["slot"] = decode(slot.attrs[0].tensor)
    return weights


def write(name, data):
    data = np.ascontiguousarray(data)
    f.write(bytes(-f.tell() % 16384))
    assert name not in index
    index[name] = [f.tell(), data.nbytes]
    data.tofile(f)


def layer(prefix, tensors, bases):
    # Group projections sharing the same inputs, including the quantization.
    for kind, group in zip(("qkv", "out", "gate_up", "down"), bases):
        w = np.concatenate([tensors[b + "_quantized"] for b in group], axis=1).T
        for b in group:
            assert not np.any(tensors[b + "_zero_point"])
        write(prefix + kind + ".w", w)
        write(
            prefix + kind + ".scale",
            np.concatenate([tensors[b + "_scale"] for b in group]),
        )
        write(prefix + kind + ".sum", w.sum(axis=1, dtype=np.int32))
    for key in ("pre", "qn", "kn", "post"):
        write(prefix + key, tensors[key])


def export():
    v = read("int8/vieneu_decode_step.onnx", "int8/vieneu_backbone_shared.data")
    names = [n[:-10] for n in v if n.endswith("_quantized")]
    assert len(names) == 84
    for i in range(12):
        prefix = f"c.layers.{i}."
        for k, n in zip(
            ("pre", "qn", "kn", "post"),
            (
                "input_layernorm",
                "self_attn.q_norm",
                "self_attn.k_norm",
                "post_attention_layernorm",
            ),
        ):
            v[k] = v[prefix + n + ".weight"]
        a = names[i * 7 : i * 7 + 7]
        layer(f"b{i}.", v, (a[:3], a[3:4], a[4:6], a[6:]))
    write("final", v["c.norm.weight"])
    a = read("int8/vieneu_acoustic_cached.onnx", "int8/vieneu_backbone_shared.data")
    for k, n in zip(
        ("pre", "qn", "kn", "post"), ("norm1", "attn.q_norm", "attn.k_norm", "norm2")
    ):
        a[k] = a["c.layers.0." + n + ".weight"]
    names = [n[:-10] for n in a if n.endswith("_quantized")]
    layer("a.", a, (names[:1], names[1:2], names[2:4], names[4:]))
    write("a.final", a["c.final_norm.weight"])
    write("slot", a["slot"])
    with np.load("int8/vieneu_v3_heads.npz") as z:
        for key in z.files:
            data = z[key]
            if key == "audio_emb":
                assert not np.bitwise_or.reduce(data.view("u4"), axis=None) & 65535
                data = data.view("u2")[..., 1::2]
            write(key, data)
    c = read(
        "codec/moss_audio_tokenizer_decode_step.onnx",
        "codec/moss_audio_tokenizer_decode_shared.data",
    )
    conv = [w for k, w in c.items() if k.startswith("onnx::Conv_")]
    mats = [w for k, w in c.items() if k.startswith("onnx::MatMul_")]
    assert len(mats) == 56 and len(conv) == 17
    write(
        "codes",
        np.stack(
            [c[f"model.quantizer.quantizers.{i}.codebook.weight"] for i in range(16)]
        ),
    )
    # Collapse the sixteen 1x1 projections to one 128 x 512 matrix.
    write("proj", np.concatenate([w[:, :, 0].T for w in conv[:16]], axis=0))
    write(
        "bias",
        sum(c[f"model.quantizer.quantizers.{i}.out_proj.bias"] for i in range(16)),
    )
    write("expand", conv[-1][:, :, 0].T)
    write("expand_b", c["model.quantizer.output_proj.bias"])
    for i, m in enumerate(mats):
        write(f"m{i}", m)
    for k, w in c.items():
        if k.startswith("model.decoder."):
            write(k, w)
    voices = json.loads(
        files("vieneu").joinpath("assets/voices_v3_turbo.json").read_text("utf-8")
    )["presets"]
    write(
        "voices", np.frombuffer(json.dumps(voices, ensure_ascii=False).encode(), "u1")
    )


if __name__ == "__main__":
    index = {}
    # A name of its own, so that two setups do not write into one file.
    part = f"native.{os.getpid()}.tmp"
    try:
        with open(part, "wb") as f:
            f.write(bytes(65536))
            export()
            f.write(bytes(-f.tell() % 16384))
            meta = json.dumps(index).encode()
            assert len(meta) < 65532
            f.seek(0)
            f.write(len(meta).to_bytes(4, "little") + meta)
        os.replace(part, "native.bin")
    finally:
        Path(part).unlink(missing_ok=True)
