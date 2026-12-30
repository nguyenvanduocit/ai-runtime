# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["coremltools==9.0", "numpy<2.4"]
# ///
"""Build the fixed-window Zapformer embedding for Core ML on the target Mac."""
from pathlib import Path
import hashlib
import io
import os
import shutil
import subprocess
import tempfile

import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

os.chdir(Path(__file__).resolve().parents[2] / "tinyasr")
TILE = 64
# Three valid 3x3 convolutions need 2*N+7 mel frames. The 7x7 depthwise
# convolution also needs three embedding rows of context on either side.
ROWS = TILE + 6
MEL = 2 * ROWS + 7
DIM = 256


def read_weights():
    f = io.BytesIO(subprocess.check_output(
        ["cargo", "run", "--release", "--locked", "--example", "frontend"]
    ))

    def tensor(shape):
        count = int.from_bytes(f.read(4), "little")
        if count != np.prod(shape):
            raise ValueError(f"Expected {shape}, got {count} weights")
        return np.frombuffer(f.read(count * 4), "<f4").reshape(shape)

    shapes = [(16, 1, 3, 3), (64, 16, 3, 3), (128, 64, 3, 3),
              (128, 1, 7, 7), (384, 128, 1, 1), (128, 384, 1, 1),
              (DIM, 128 * 19, 1, 1)]
    return [(tensor(s), tensor((s[0],))) for s in shapes]


weights = read_weights()


def conv(x, index, stride=(1, 1), freq_pad=0, groups=1):
    w, b = weights[index]
    return mb.conv(x=x, weight=w, bias=b, strides=stride, groups=groups,
                   pad_type="custom", pad=[0, 0, freq_pad, freq_pad])


def swash(x):
    u = mb.add(x=mb.mul(x=x, y=4.), y=-1.)
    # Direct softplus on large positive FP16 values lost the opening
    # words of both VieNeu clips on ANE. Keep its argument nonpositive.
    s = mb.add(x=mb.relu(x=u), y=mb.softplus(x=mb.mul(x=mb.abs(x=u), y=-1.)))
    return mb.sub(x=mb.mul(x=s, y=0.25),
                  y=mb.add(x=mb.mul(x=x, y=0.08), y=0.07831542))


@mb.program(input_specs=[mb.TensorSpec(shape=(1, 1, MEL, 80)),
                         mb.TensorSpec(shape=(1, 1, ROWS, 1))],
            opset_version=ct.target.iOS17)
def embedding(mel, mask):
    x = swash(conv(mel, 0, freq_pad=1))
    x = swash(conv(x, 1, stride=(2, 2)))
    x = swash(conv(x, 2, stride=(1, 2)))
    # Padding mel alone produces nonzero values due to convolution biases.
    x = mb.mul(x=x, y=mask)
    residual = mb.slice_by_index(x=x, begin=[0, 0, 3, 0], end=[1, 128, ROWS - 3, 19])
    h = conv(x, 3, freq_pad=3, groups=128)
    h = conv(swash(conv(h, 4)), 5)
    # Flatten in checkpoint order (channel, frequency). A pointwise
    # projection keeps the wide 1x19 output kernel off the CPU on M4.
    z = mb.transpose(x=mb.add(x=h, y=residual), perm=[0, 1, 3, 2])
    y = conv(mb.reshape(x=z, shape=[1, 128 * 19, 1, TILE]), 6)
    return mb.mul(x=y, y=0.15, name="embedding")


model = ct.convert(embedding, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                   minimum_deployment_target=ct.target.macOS14, skip_model_load=True)
model.user_defined_metadata["vi_sha256"] = hashlib.sha256(Path("models/vi.tzf").read_bytes()).hexdigest()
dest = Path("models/zap-v1.mlmodelc")
with tempfile.TemporaryDirectory(dir="models") as tmp:
    package = Path(tmp) / "zap.mlpackage"
    model.save(str(package))
    compiled = Path(ct.models.utils.compile_model(str(package)))
    staged = Path(tmp) / "compiled.mlmodelc"
    shutil.move(compiled, staged)
    previous = Path(tmp) / "previous.mlmodelc"
    if dest.exists():
        dest.rename(previous)
    try:
        staged.rename(dest)
    except OSError:
        if previous.exists():
            previous.rename(dest)
        raise
print("Installed", dest)
