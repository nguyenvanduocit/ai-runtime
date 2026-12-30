"""Pipe VieNeu's float32 output directly into TinyASR. No WAV or network."""

import argparse
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("home", type=Path)
p.add_argument("text")
p.add_argument("-v", "--voice", default="Mai Anh")
p.add_argument("--device", choices=("cpu", "metal", "ane", "gpu", "hybrid"), default="cpu")
p.add_argument("--offload", choices=("none", "vad", "decoder", "both"), default="none")
p.add_argument("--fast", action="store_true")
p.add_argument("--final-only", action="store_true")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--onnx", action="store_true", help="Use the Python synthesis path")
args = p.parse_args()
if not args.text.strip():
    p.error("Expected nonempty text")

binary = Path(__file__).resolve().parent / "target/release/clef-asr"
command = [binary, "--device", args.device, "--offload", args.offload]
if args.fast:
    command.append("--fast")
if args.final_only:
    command.append("--final-only")
command += ["--stream", "48000"]
native = args.home / "native/target/release/vieneu-native"
if not args.onnx and native.is_file() and (args.home / "models/native.bin").is_file():
    # Connect the children directly. The pipe carries only audio bytes.
    source = [native, "--stdout-f32", "-v", args.voice, "--seed", str(args.seed), "--", args.text]
    with subprocess.Popen(source, stdout=subprocess.PIPE) as synth:
        try:
            with subprocess.Popen(command, stdin=synth.stdout) as recognizer:
                synth.stdout.close()
                status = recognizer.wait()
        finally:
            synth.stdout.close()
        sys.exit(synth.wait() or status)

sys.path.insert(0, str(args.home.resolve()))
import numpy as np
from speak import PRESETS, RATE, load, stream

if args.voice not in PRESETS:
    p.error(f"Available voices: {', '.join(PRESETS)}")
if RATE != 48000:
    p.error("Expected a 48 kHz VieNeu model")

np.random.seed(args.seed)
with subprocess.Popen(command, stdin=subprocess.PIPE) as recognizer:
    # Load the two models concurrently. The buffered writer accepts NumPy's
    # contiguous memory directly, including a short final block.
    engine = load()
    for block in stream(engine, args.text, args.voice):
        pcm = np.ascontiguousarray(block, dtype="<f4")
        recognizer.stdin.write(memoryview(pcm).cast("B"))
        recognizer.stdin.flush()
    recognizer.stdin.close()
    sys.exit(recognizer.wait())
