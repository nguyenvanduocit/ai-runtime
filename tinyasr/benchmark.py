"""Benchmark the installed release CLI on the two local VieNeu fixtures."""
import array
import errno
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import tempfile
from time import perf_counter, sleep
import wave

ROOT = Path(__file__).resolve().parent
CLI = ROOT / "target/release/clef-asr"
FILES = [ROOT / "examples" / name for name in ("mai-anh.wav", "hai-dang.wav")]
EXPECTED = ["Xin chào các bạn. Hôm nay chúng ta cùng học tiếng Việt.",
            "Hôm nay trời rất đẹp. Bạn có muốn đi dạo cùng mình không?"]
DEVICES = ["cpu", "metal", "ane"]
ROUNDS = 6
PAIRS = 5


def words(text):
    return "".join(c for c in text.casefold() if c.isalnum() or c == " ").split()


def check(text, index):
    if words(text) != words(EXPECTED[index]):
        raise ValueError(f"{FILES[index]}: {text!r}")


def check_log(log, device):
    if "switching to CPU" in log or (device != "cpu" and "preferred" not in log):
        raise RuntimeError(log)
    return log.strip()


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def wav_batch(cmd, device, fifo):
    # The CLI opens its first file only after loading both models, checking
    # device placement and creating the worker pool. A FIFO gives that signal.
    args = cmd + ["--text", fifo, FILES[1]] + FILES * PAIRS
    cpu = cpu_seconds()
    start = perf_counter()
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8") as proc:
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
        for _ in range(PAIRS):
            lines.extend([proc.stdout.readline(), proc.stdout.readline()])
            stamps.append(perf_counter())
        log = proc.stderr.read()
        if proc.wait():
            raise RuntimeError(log)
    used = cpu_seconds() - cpu
    for i, line in enumerate(lines):
        check(line, i % 2)
    return dict(load=loaded-start, first=first-start, plan=check_log(log, device),
                warm=[b-a for a, b in zip(stamps, stamps[1:])],
                batch_cpu=used, transcripts=[s.strip() for s in lines[:2]])


def stream(cmd, device, pcm, index):
    start = perf_counter()
    result = subprocess.run(cmd + ["--stream", "48000"], input=pcm,
                            capture_output=True, check=True, timeout=60)
    elapsed = perf_counter() - start
    check_log(result.stderr.decode(), device)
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
    seconds, audio = [], []
    for path in FILES:
        with wave.open(str(path)) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48000, 1, 2)
            seconds.append(wav.getnframes() / 48000)
            raw = array.array("h", wav.readframes(wav.getnframes()))
            audio.append(array.array("f", (s / 32768 for s in raw)).tobytes())
    runs = {d: [] for d in DEVICES}
    print("Clip lengths (s)", seconds, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        fifo = Path(tmp) / "ready.wav"
        os.mkfifo(fifo)
        for r in range(ROUNDS):
            i = r % len(DEVICES)
            order = DEVICES[i:] + DEVICES[:i]
            for device in order:
                cmd = [CLI, "--device", device, "--threads", "4"]
                result = wav_batch(cmd, device, fifo)
                result["stream"] = [stream(cmd, device, buf, j) for j, buf in enumerate(audio)]
                runs[device].append(result)
                print(r+1, device, "warm pair ms", round(median(result["warm"])*1000, 2), flush=True)
    out = ROOT / "target/benchmark.json"
    out.write_text(json.dumps(dict(seconds=seconds, runs=runs), indent=2, ensure_ascii=False))
    for device, rows in runs.items():
        warm = [t for row in rows for t in row["warm"]]
        print(device, "median ms", {k: round(1000*median(row[k] for row in rows), 2)
                                    for k in ("load", "first", "batch_cpu")},
              "warm pair", round(median(warm)*1000, 2), "x realtime", round(sum(seconds)/median(warm), 2),
              "stream ms/clip incl startup", [round(median(row["stream"][j] for row in rows)*1000, 2)
                                               for j in range(2)])
    print(out)


if __name__ == "__main__":
    main()
