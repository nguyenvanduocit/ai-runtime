"""Rebuild the README's static vector figures with Python 3.10+."""

import csv
import json
import math
import struct
import wave
from html import escape
from pathlib import Path
from statistics import median

DOC = Path(__file__).resolve().parent
ROOT = DOC.parent
TTS = ROOT / "models/vieneu/benchmarks/m4-sme"
ASR = ROOT / "models/tinyasr/benchmarks/m4-sme"
CLEF = ROOT / "models/clef/benchmarks/m4"
INK, FAINT, GRID = "#102336", "#496076", "#d3dfe6"
TEAL, RUST = "#007969", "#b64119"
SLATE, MIST = "#546e84", "#9db0bf"  # an earlier build, the original library
NIGHT, WHITE, MINT, GOLD = "#0c1b29", "#f6f9fb", "#53efd0", "#ffb478"


def fmt(x, digits=0):
    return f"{x:.{digits}f}"


class Chart:
    mono = "Consolas, Menlo, monospace"

    def __init__(self, h, title, bg=WHITE, w=1000, radius=16):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
            f"<title>{escape(title)}</title>",
        ]
        self.box(0, 0, w, h, bg, radius)

    def box(self, x, y, w, h, color, radius=0):
        self.svg.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{radius}" fill="{color}"/>'
        )

    def text(self, x, y, label, size=20, color=INK, weight=400, anchor="start", mono=False):
        font = self.mono if mono else "Arial, Helvetica, sans-serif"
        self.svg.append(
            f'<text x="{x:.1f}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(label))}</text>'
        )

    def heading(self, tag, label):
        self.text(36, 39, tag, 17, TEAL, 700, mono=True)
        self.text(36, 81, label, 31, INK, 700)

    def save(self, name):
        (DOC / "figures").mkdir(exist_ok=True)
        (DOC / "figures" / f"{name}.svg").write_text("\n".join(self.svg + ["</svg>", ""]), encoding="utf8")


def sample():
    """The TinyASR Hải Đăng recording as 16-bit mono samples, and its sample rate."""
    with wave.open(str(ROOT / "models/tinyasr/examples/hai-dang.wav")) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        n = w.getnframes()
        return struct.unpack(f"<{n}h", w.readframes(n)), w.getframerate()


def waveform(c, values, x, y, count, pitch, width, amplitude):
    n, peak = len(values), max(map(abs, values))
    for i in range(count):
        frame = values[n * i // count : n * (i + 1) // count]
        high, low = max(0, max(frame)) * amplitude / peak, min(0, min(frame)) * amplitude / peak
        c.box(x + i * pitch, y - high, width, max(2, high - low), MINT, 1)


def header():
    c = Chart(238, "AI Runtime · waveform from the TinyASR Hải Đăng sample", NIGHT)
    c.text(40, 50, "RUST   /   METAL   /   NEON   /   CUDA", 16, MINT, 700, mono=True)
    c.text(36, 139, "AI Runtime", 76, WHITE, 700)
    c.text(40, 193, "VieNeu TTS    +    TinyASR    +    Clef", 22, "#c6d9e6")
    values, rate = sample()
    for i in range(9):
        c.box(496 + 58 * i, 30, 1, 146, "#20394a")
    c.box(496, 103, 464, 1, "#3f5768")
    waveform(c, values, 496, 103, 116, 4, 2.6, 70)
    c.text(496, 204, "HẢI ĐĂNG  /  PCM 48 kHz", 16, "#b4c9d9", mono=True)
    c.text(960, 204, fmt(len(values) / rate, 2) + " s", 16, MINT, 700, "end", True)
    c.save("runtime")


def social():
    """GitHub social preview, 2:1. Square corners keep the PNG opaque."""
    c = Chart(640, "AI Runtime · local speech and question answering in Rust", NIGHT, 1280, 0)
    # CoreSVG, which renders the PNG, reads Menlo only when it is listed first.
    c.mono = "Menlo, Consolas, monospace"
    c.text(84, 112, "RUST   /   METAL   /   NEON   /   CUDA", 26, MINT, 700, mono=True)
    c.text(82, 264, "AI Runtime", 148, WHITE, 700)
    c.text(82, 342, "Local speech and question answering in Rust", 46, "#c6d9e6")
    c.box(80, 449, 1120, 2, "#3f5768")
    waveform(c, sample()[0], 80, 450, 140, 8, 5, 68)
    c.text(82, 556, "VieNeu TTS    +    TinyASR    +    Clef", 34, WHITE, 700)
    c.save("social-preview")


def thumbnail():
    """Square mark: one syllable of the same recording as seven bars that survive 64 px."""
    c = Chart(1024, "AI Runtime", NIGHT, 1024, 0)
    values = sample()[0]
    n = len(values)
    burst = values[n * 93 // 140 : n * 100 // 140]
    levels = [
        max(map(abs, burst[len(burst) * i // 7 : len(burst) * (i + 1) // 7])) for i in range(7)
    ]
    for i, level in enumerate(levels):
        h = max(144, 704 * level / max(levels))
        c.box(128 + i * 116, 512 - h / 2, 72, h, MINT, 36)
    c.save("thumbnail")


def speech_medians():
    rows = csv.DictReader((TTS / "medians.csv").open())
    return {(r["engine"], r["mode"], r["text"]): r for r in rows}


def recognition_medians(column):
    groups = {}
    for r in csv.DictReader((ASR / "timings.csv").open()):
        groups.setdefault((r["build"], r["device"], r["run"]), []).append(float(r[column]))
    return {k: median(v) for k, v in groups.items()}


def decision_medians(state):
    raw = json.loads((CLEF / "benchmark.json").read_text())
    runs = [r for r in raw["runs"] if r["state"] == state]
    return runs[0]["reused"], [median(r[k]["latency_ms"] for r in runs) / 1000 for k in ("cleared", "reused")]


def overview():
    """One task per engine, with every bar relative to the slowest one of its task."""
    speech = speech_medians()
    total = recognition_medians("batch_wall_ms")
    _, (cleared, reused) = decision_medians("long")
    tasks = [
        (
            "Speak a 5 s sentence",
            "VieNeu",
            [
                ("Original ONNX engine", float(speech["onnx", "fresh", "medium"]["total_ms"]), MIST),
                ("AI Runtime", float(speech["current", "fresh", "medium"]["total_ms"]), TEAL),
            ],
        ),
        (
            "Transcribe 36 recordings",
            "TinyASR  ·  111 s of audio",
            [
                ("Original library, 4 threads", total["upstream", "cpu", "upstream"], MIST),
                ("AI Runtime, CPU", total["now", "cpu", "devices"], TEAL),
                ("AI Runtime, Hybrid", total["now", "hybrid", "devices"], TEAL),
            ],
        ),
        (
            "Ask about the same long text",
            "Clef  ·  951 tokens",
            [("First time", cleared * 1000, MIST), ("AI Runtime, text cached", reused * 1000, TEAL)],
        ),
    ]
    c = Chart(412, "AI Runtime · time per task on a Mac mini M4, shorter is better")
    c.text(36, 48, "Same task, less waiting", 31, INK, 700)
    c.text(964, 48, "Mac mini M4  ·  shorter is better", 18, FAINT, anchor="end")
    y = 98
    for title, note, bars in tasks:
        c.text(36, y + 7, title, 21, INK, 700)
        c.text(36, y + 33, note, 17, FAINT)
        slowest = max(t for _, t, _ in bars)
        for label, t, color in bars:
            c.text(600, y + 7, label, 18, INK, 700 if color == TEAL else 400, "end")
            c.box(614, y - 9, 236 * t / slowest, 20, color, 3)
            value = f"{t / 1000:.2f} s"
            if color == TEAL:
                value += f"  ·  {slowest / t:.1f}×"
            c.text(624 + 236 * t / slowest, y + 7, value, 18, INK, 700)
            y += 32
        y += 40
    c.save("overview")


def synthesis():
    data = speech_medians()
    c = Chart(462, "VieNeu · time to generate a whole clip with three builds")
    c.heading("VIENEU V3 TURBO     •     M4", "How long until the whole clip is ready?")
    engines = [
        ("onnx", "Original ONNX", MIST),
        ("previous", "Rust, NEON", SLATE),
        ("current", "Rust, matrix unit", TEAL),
    ]
    longest = max(float(data[e, "fresh", "long"]["total_ms"]) for e, _, _ in engines)
    step = 250
    scale = 470 / longest
    for t in range(0, int(longest) + 1, step):
        c.box(400 + t * scale, 112, 1, 306, GRID)
        c.text(400 + t * scale, 444, f"{t} ms", 16, FAINT, anchor="middle")
    y = 130
    for key, title in [("short", "Short"), ("medium", "Medium"), ("long", "Long")]:
        seconds = float(data["current", "fresh", key]["audio_s"])
        c.text(36, y + 7, title, 21, INK, 700)
        c.text(36, y + 33, f"{seconds:.1f} s of audio", 17, FAINT)
        for engine, label, color in engines:
            row = data[engine, "fresh", key]
            t = float(row["total_ms"])
            bold = 700 if engine == "current" else 400
            c.text(388, y + 7, label, 18, INK, bold, "end")
            c.box(400, y - 9, t * scale, 20, color, 3)
            c.text(410 + t * scale, y + 7, fmt(t), 18, INK, bold)
            y += 28
        y += 22
    c.save("tts")


def pipeline():
    c = Chart(225, "VieNeu · two threads connected by a two-block queue", NIGHT)
    c.text(32, 40, "VIENEU   /   FROM CODES TO AUDIO", 17, MINT, 700, mono=True)
    for x, w, head, title, note in [
        (30, 292, "THREAD 1", "Generate codes", "16 channels per frame"),
        (366, 252, "QUEUE", "Up to 2 blocks", "2 frames, then up to 6"),
        (662, 308, "THREAD 2", "MOSS decoder", "48 kHz mono PCM"),
    ]:
        c.box(x, 64, w, 130, "#193449", 10)
        c.text(x + 20, 97, head, 16, GOLD if x == 366 else MINT, 700, mono=True)
        c.text(x + 20, 134, title, 24, WHITE, 700)
        c.text(x + 20, 168, note, 19, "#c4d9e8")
    for x in [328, 624]:
        c.svg.append(f'<path d="M{x} 129h30m-9 -9l9 9 -9 9" stroke="{MINT}" stroke-width="3" fill="none"/>')
    c.save("pipeline")


def recognition():
    first, total = recognition_medians("first_ms"), recognition_medians("batch_wall_ms")
    rows = [
        ("Original, 4 threads", ("upstream", "cpu", "upstream")),
        ("CPU", ("now", "cpu", "devices")),
        ("Metal", ("now", "metal", "devices")),
        ("ANE", ("now", "ane", "devices")),
        ("GPU", ("now", "gpu", "devices")),
        ("Hybrid", ("now", "hybrid", "devices")),
    ]
    c = Chart(462, "TinyASR · time to the first line and time for 36 recordings")
    c.heading("TINYASR VI     •     M4", "One file, or many?")
    for x, title, sub, values, unit, div, ticks in [
        (240, "One file: launch to first line", "3.28 s of audio  ·  n = 6", first, "ms", 1, (0, 50, 100)),
        (640, "36 files: launch to last line", "111 s of audio  ·  n = 6", total, "s", 1000, (0, 500, 1000, 1500)),
    ]:
        scale = 250 / max(values[key] for _, key in rows)
        c.text(x, 122, title, 21, INK, 700)
        c.text(x, 147, sub, 17, FAINT)
        for t in ticks:
            c.box(x + t * scale, 164, 1, 254, GRID)
            c.text(x + t * scale, 444, f"{t / div:g} {unit}", 16, FAINT, anchor="middle")
        best = min(values[key] for _, key in rows)
        for i, (label, key) in enumerate(rows):
            y = 186 + 42 * i
            t = values[key]
            if x == 240:
                c.text(36, y + 7, label, 19, INK, 400 if i == 0 else 700)
            c.box(x, y - 10, t * scale, 20, MIST if i == 0 else TEAL, 3)
            text = fmt(t / div, 0 if unit == "ms" else 2) + (" ms" if unit == "ms" else " s")
            c.text(x + 9 + t * scale, y + 7, text, 18, INK, 700 if t == best else 400)
    c.save("asr")


def decisions():
    c = Chart(372, "Clef · server latency with and without prefix reuse")
    c.heading("CLEF-FLASH     •     M4", "Three new questions about the same text")
    c.text(36, 122, "Input length", 18, FAINT)
    for x, label, col in [(290, "First time", MIST), (450, "Text already cached", TEAL)]:
        c.box(x, 108, 22, 14, col, 2)
        c.text(x + 32, 122, label, 18, INK)
    c.text(965, 122, "Time saved", 18, FAINT, 700, "end")
    for tick in range(5):
        x = 290 + 118 * tick
        c.box(x, 140, 1, 184, GRID)
        c.text(x, 352, f"{tick} s", 17, FAINT, anchor="middle")
    for i, key in enumerate(["short", "long"]):
        tokens, times = decision_medians(key)
        y = 170 + i * 99
        c.text(36, y + 6, f"{tokens['input_tokens']} tokens", 23, INK, 700)
        c.text(36, y + 34, f"{tokens['cached_tokens']} reused", 18, FAINT)
        for j, (value, col) in enumerate(zip(times, [MIST, TEAL])):
            width = value * 118
            c.box(290, y - 9 + 29 * j, width, 20, col, 3)
            c.text(300 + width, y + 7 + 29 * j, fmt(value, 2) + " s", 18, INK, 700)
        c.text(965, y + 22, fmt(100 * (1 - times[1] / times[0])) + "%", 22, INK, 700, "end")
    c.save("clef")


def latency():
    rows = [
        r
        for r in csv.DictReader((TTS / "raw.csv").open())
        if r["engine"] == "current" and r["mode"] == "fresh"
    ]
    c = Chart(335, "First-block latency across 15 requests")
    c.heading(
        "VIENEU   /   15 REQUESTS     •     M4",
        "How long until the first sound?",
    )
    maximum = 50 * max(3, math.ceil(max(float(r["first_ms"]) for r in rows) / 50))
    scale = 725 / maximum
    for t in range(0, maximum + 1, 50):
        x = 202 + scale * t
        c.box(x, 117, 2 if t == 100 else 1, 167, RUST if t == 100 else GRID)
        c.text(x, 310, f"{t} ms", 17, RUST if t == 100 else FAINT, anchor="middle")
    for i, key in enumerate(["short", "medium", "long"]):
        group = [r for r in rows if r["text"] == key]
        y = 147 + 54 * i
        c.text(36, y + 6, fmt(float(group[0]["audio_s"]), 2) + " s of audio", 19, INK, 700)
        for j, r in enumerate(group):
            t = float(r["first_ms"])
            c.box(202 + t * scale - 4, y - 20 + j * 8, 8, 8, TEAL if t < 100 else RUST, 4)
    c.save("latency")


if __name__ == "__main__":
    header()
    social()
    thumbnail()
    overview()
    synthesis()
    pipeline()
    recognition()
    decisions()
    latency()
