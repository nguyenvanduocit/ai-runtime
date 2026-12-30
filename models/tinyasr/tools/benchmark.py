"""Benchmark the installed release CLI on the two local VieNeu fixtures."""

import argparse
import array
import errno
import json
import os
import resource
import subprocess
import tempfile
import wave
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "target/release/clef-asr"
FILES = [ROOT / "examples" / name for name in ("mai-anh.wav", "hai-dang.wav")]
EXPECTED = [
    "Xin chào các bạn. Hôm nay chúng ta cùng học tiếng Việt.",
    "Hôm nay trời rất đẹp. Bạn có muốn đi dạo cùng mình không?",
]
DEVICES = ["cpu", "metal", "ane", "gpu", "hybrid"]
OFFLOAD = {"gpu", "hybrid"}
ROUNDS = 6
PAIRS = 5


def words(text):
    return "".join(c for c in text.casefold() if c.isalnum() or c == " ").split()


def check(text, index):
    if words(text) != words(EXPECTED[index]):
        raise ValueError(f"{FILES[index]}: {text!r}")


def check_log(log, device, cmd):
    if "--offload" in cmd:
        mode = cmd[cmd.index("--offload") + 1]
        for flag, name in (("vad", "VAD"), ("decoder", "decoder")):
            if mode in (flag, "both") and f"Metal {name} active" not in log:
                raise RuntimeError(log)
    if "switching to CPU" in log or "using CPU for this window" in log:
        raise RuntimeError(log)
    if device in OFFLOAD and "Metal encoder completed 23/23" not in log:
        raise RuntimeError(log)
    target = "ANE" if device in ("ane", "hybrid") else "Metal GPU"
    if device != "cpu" and target + " preferred" not in log:
        raise RuntimeError(log)
    return log.strip()


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def wav_batch(cmd, device, fifo, pairs=PAIRS):
    # The CLI opens its first file only after loading both models, checking
    # device placement and creating the worker pool. A FIFO gives that signal.
    args = cmd + ["--text", fifo, FILES[1]] + FILES * pairs
    cpu = cpu_seconds()
    start = perf_counter()
    with subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8"
    ) as proc:
        # Bound the wait if the model is missing or the child exits early.
        while True:
            try:
                fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                break
            except OSError as e:
                if e.errno != errno.ENXIO:
                    raise
                if proc.poll() is not None:
                    raise RuntimeError(proc.stderr.read())
                if perf_counter() - start > 60:
                    proc.kill()
                    raise TimeoutError(device)
                sleep(0.0005)
        loaded = perf_counter()
        os.set_blocking(fd, True)
        with os.fdopen(fd, "wb") as writer:
            writer.write(FILES[0].read_bytes())
        lines = [proc.stdout.readline()]
        first = perf_counter()
        lines.append(proc.stdout.readline())
        stamps = [perf_counter()]
        for _ in range(pairs):
            lines.extend([proc.stdout.readline(), proc.stdout.readline()])
            stamps.append(perf_counter())
        log = proc.stderr.read()
        if proc.wait():
            raise RuntimeError(log)
    used = cpu_seconds() - cpu
    for i, line in enumerate(lines):
        check(line, i % 2)
    return {
        "load": loaded - start,
        "first": first - start,
        "plan": check_log(log, device, cmd),
        "warm": [stamps[i + 1] - stamps[i] for i in range(pairs)],
        # Concurrent files may finish together. Measure the whole batch as
        # well as the intervals between consecutive pairs of result lines.
        "batch_wall": stamps[-1] - start,
        "loaded_pair": (stamps[-1] - loaded) / (pairs + 1),
        "batch_cpu": used,
        "transcripts": [s.strip() for s in lines[:2]],
    }


def stream(cmd, device, pcm, index):
    start = perf_counter()
    result = subprocess.run(
        cmd + ["--stream", "48000"], input=pcm, capture_output=True, check=True, timeout=60
    )
    elapsed = perf_counter() - start
    check_log(result.stderr.decode(), device, cmd)
    parts = []
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if event["type"] == "commit":
            parts.append(event["text"])
        elif event["type"] == "replace":
            parts = [event["text"]]
    check(" ".join(parts), index)
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="previous release binary for interleaved A/B")
    parser.add_argument(
        "--devices",
        nargs="+",
        choices=DEVICES,
        help="default to the original three modes when comparing old binaries",
    )
    parser.add_argument("--threads", type=int, choices=range(1, 33), help="override per-device defaults")
    parser.add_argument(
        "--offload",
        choices=("none", "vad", "decoder", "both"),
        default="none",
        help="enable extra Metal stages on the current binary only",
    )
    parser.add_argument("--wav-only", action="store_true", help="skip streaming tests")
    parser.add_argument("--pairs", type=int, default=PAIRS, help="WAV pairs after the first pair")
    args = parser.parse_args()
    if not 1 <= args.pairs <= 100:
        parser.error("--pairs must be between 1 and 100")
    devices = args.devices or (DEVICES[:3] if args.baseline else DEVICES)
    variants = [("", CLI)]
    if args.baseline:
        variants.append(("before-", args.baseline.resolve(strict=True)))
    seconds, audio = [], []
    for path in FILES:
        with wave.open(str(path)) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48000, 1, 2)
            seconds.append(wav.getnframes() / 48000)
            raw = array.array("h", wav.readframes(wav.getnframes()))
            audio.append(array.array("f", (s / 32768 for s in raw)).tobytes())
    runs = {prefix + d: [] for prefix, _ in variants for d in devices}
    print("Clip lengths (s)", seconds, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        fifo = Path(tmp) / "ready.wav"
        os.mkfifo(fifo)
        for r in range(ROUNDS):
            i = r % len(devices)
            order = devices[i:] + devices[:i]
            for device in order:
                for prefix, binary in variants if r % 2 == 0 else reversed(variants):
                    cmd = [binary, "--device", device]
                    if not prefix and args.offload != "none":
                        cmd += ["--offload", args.offload]
                    if args.threads is not None:
                        cmd += ["--threads", str(args.threads)]
                    result = wav_batch(cmd, device, fifo, args.pairs)
                    modes = [("stream", []), ("fast", ["--fast"])]
                    if not prefix:
                        modes.append(("final", ["--final-only"]))
                    for mode, flags in [] if args.wav_only else modes:
                        result[mode] = [stream(cmd + flags, device, buf, j) for j, buf in enumerate(audio)]
                    runs[prefix + device].append(result)
                    print(
                        r + 1,
                        prefix + device,
                        "warm pair ms",
                        round(median(result["warm"]) * 1000, 2),
                        flush=True,
                    )
    out = Path(os.getenv("AIR_BENCH_DIR", ROOT / "target")) / "benchmark.json"
    out.write_text(
        json.dumps(
            {"seconds": seconds, "offload": args.offload, "threads": args.threads or "default", "runs": runs},
            indent=2,
            ensure_ascii=False,
        )
    )
    for device, rows in runs.items():
        warm = [t for row in rows for t in row["warm"]]
        print(
            device,
            "median ms",
            {k: round(1000 * median(row[k] for row in rows), 2) for k in ("load", "first", "batch_cpu", "batch_wall", "loaded_pair")},
            "warm pair",
            round(median(warm) * 1000, 2),
            "x realtime",
            round(sum(seconds) / median(warm), 2),
            "stream ms/clip incl startup",
            {
                mode: [round(median(row[mode][j] for row in rows) * 1000, 2) for j in range(2)]
                for mode in ("stream", "fast", "final")
                if mode in rows[0]
            },
        )
    print(out)


if __name__ == "__main__":
    main()
