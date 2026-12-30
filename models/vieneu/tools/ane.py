"""Export the MOSS feed-forward projections as small Core ML networks."""

from pathlib import Path
import json
import sys
import numpy as np

root = Path(__file__).resolve().parents[1] / "models"
sys.path.insert(0, str(root / "ane-tools/coremltools"))
from proto import (
    Model_pb2 as model,
    NeuralNetwork_pb2 as nn,
    FeatureTypes_pb2 as feature,
)

with open(root / "native.bin", "rb") as source:
    index = json.loads(source.read(int.from_bytes(source.read(4), "little")))


def weight(number, inputs, outputs):
    offset, size = index["m" + str(number)]
    assert size == inputs * outputs * 4
    matrix = np.memmap(root / "native.bin", "<f4", "r", offset, (inputs, outputs))
    return matrix.T.astype("<f2").tobytes()


def export(number, steps):
    m = model.Model(specificationVersion=5)
    net = m.neuralNetwork
    net.arrayInputShapeMapping = nn.EXACT_ARRAY_MAPPING
    for field, name in [(m.description.input, "x"), (m.description.output, "y")]:
        a = field.add(name=name).type.multiArrayType
        a.shape.extend([1, 256, 1, steps])
        a.dataType = feature.ArrayFeatureType.FLOAT32

    def conv(key, src, dst, inputs, outputs):
        c = net.layers.add(name="proj_" + dst, input=[src], output=[dst]).convolution
        c.outputChannels = outputs
        c.kernelChannels = inputs
        c.nGroups = 1
        c.kernelSize.extend([1, 1])
        c.stride.extend([1, 1])
        c.dilationFactor.extend([1, 1])
        c.valid.SetInParent()
        c.weights.float16Value = weight(key, inputs, outputs)

    conv(number, "x", "h", 256, 1024)
    net.layers.add(
        name="gelu", input=["h"], output=["g"]
    ).gelu.mode = nn.GeluLayerParams.EXACT
    conv(number + 1, "g", "y", 1024, 256)
    (root / "ane" / f"{number}.mlmodel").write_bytes(m.SerializeToString())


(root / "ane").mkdir(exist_ok=True)
for key in [41, 45, 49, 53]:
    export(key, 192)
