"""Fetch only the preset-voice synthesis graphs. No speaker enrollment assets."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent / "models"
HF = "https://huggingface.co"


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(manifest="models.json"):
    for entry in json.loads(Path(__file__).with_name(manifest).read_text()):
        path = ROOT / entry["path"]
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists() and digest(path) == entry["sha256"]:
            continue
        print("Downloading", path.name, flush=True)
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", tmp, HF + entry["url"]], check=True)
        if digest(tmp) != entry["sha256"]:
            tmp.unlink()
            raise RuntimeError(f"Checksum mismatch for {path.name}")
        tmp.replace(path)


if __name__ == "__main__":
    # The CUDA engine also needs the FP32 weights in models-cuda.json.
    for name in sys.argv[1:] or ["models.json"]:
        fetch(name)
