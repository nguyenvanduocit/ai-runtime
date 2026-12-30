"""Pipe VieNeu's float32 output directly into TinyASR. No WAV or network."""
import argparse
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument("home", type=Path)
p.add_argument("text")
p.add_argument("-v", "--voice", default="Mai Anh")
p.add_argument("--device", choices=("cpu", "metal", "ane"), default="cpu")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()
sys.path.insert(0, str(args.home.resolve()))

import numpy as np
from speak import PRESETS, RATE, load, stream

if args.voice not in PRESETS:
    p.error(f"Available voices: {', '.join(PRESETS)}")
if RATE != 48000 or not args.text.strip():
    p.error("Expected nonempty text and a 48 kHz VieNeu model")

np.random.seed(args.seed)
binary = Path(__file__).resolve().parent / "target/release/clef-asr"
with subprocess.Popen([binary, "--device", args.device, "--stream", "48000"], stdin=subprocess.PIPE) as recognizer:
    # Load the two models concurrently. The buffered writer accepts NumPy's
    # contiguous memory directly, including a short final block.
    engine = load()
    for block in stream(engine, args.text, args.voice):
        pcm = np.ascontiguousarray(block, dtype="<f4")
        recognizer.stdin.write(memoryview(pcm).cast("B"))
        recognizer.stdin.flush()
    recognizer.stdin.close()
    sys.exit(recognizer.wait())
