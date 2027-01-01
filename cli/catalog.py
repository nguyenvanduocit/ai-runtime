"""Model locations and build prerequisites. No inference dependencies."""

import json
import os
import platform
import shutil
from pathlib import Path
from subprocess import run

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
APPLE = platform.system() == "Darwin" and platform.machine() == "arm64"
BINARIES = {
    "clef": "target/release/clef",
    "tinyasr": "target/release/clef-asr",
    "vieneu": "native/target/release/vieneu-native",
}
DEVICES = {
    "clef": ["metal"] if APPLE else (["cpu", "cuda"] if os.name == "nt" else ["cpu"]),
    "tinyasr": ["cpu", "metal", "ane", "gpu", "hybrid"] if APPLE else ["cpu"],
    "vieneu": ["metal"] if APPLE else ["cpu"],
}
WEIGHTS = {
    "clef": [
        "model/tokenizer.json",
        "model/joint_head.safetensors",
        "model/config.json",
        "model/joint_head_config.json",
        "model/model.safetensors.index.json",
    ],
    "tinyasr": ["models/vi.tzf", "models/silero_vad.onnx"],
    "vieneu": ["models/native.bin", "models/sea_g2p.bin", "models/int8/tokenizer.json"],
}


def select(name):
    return list(BINARIES) if name == "all" else [name]


def binary(name):
    return MODELS / name / (BINARIES[name] + (".exe" if os.name == "nt" else ""))


def installed(name):
    root = MODELS / name
    if not all((root / f).is_file() for f in WEIGHTS[name]):
        return False
    if name == "clef":
        try:
            index = json.loads((root / WEIGHTS[name][-1]).read_text())
            chunks = set(index["weight_map"].values())
            return bool(chunks) and all((root / "model" / f).is_file() for f in chunks)
        except (ValueError, KeyError, OSError):
            return False
    return True


def executable(name):
    if not binary(name).is_file() or not installed(name):
        raise RuntimeError(f"{name} is not ready. Run ./air pull {name} and just build {name}")
    return str(binary(name))


def inventory(name):
    return dict(
        id=name, devices=DEVICES[name], built=binary(name).is_file(), weights=installed(name)
    )


def doctor():
    print(platform.platform(), platform.machine())
    if APPLE:
        # SME2 arrived with the M4. The engines refuse to start without it.
        sme = run(
            ["sysctl", "-n", "hw.optional.arm.FEAT_SME2"], capture_output=True, text=True
        ).stdout.strip()
        print("M4 or later" if sme == "1" else "Unsupported Mac. The engines need an M4 or later")
    for tool in ("cargo", "rustc", "just", "uv", "curl", "hf", "xcrun" if APPLE else "nvcc"):
        print(f"{tool:10} {shutil.which(tool) or 'not found'}")
    print(
        "hf is optional when uv is installed. Device choices describe the build, not live GPU availability."
    )
    for name in BINARIES:
        print(json.dumps(inventory(name)))
