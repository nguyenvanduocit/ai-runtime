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
TTS = ROOT / "models/vieneu/benchmarks/m4-metal"
INK, FAINT, GRID = "#102336", "#496076", "#d3dfe6"
TEAL, RUST = "#007969", "#b64119"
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


def synthesis():
    rows = list(csv.DictReader((TTS / "medians.csv").open()))
    c = Chart(388, "VieNeu · first PCM block, total time and peak RSS")
    c.heading("01   /   VIENEU V3 TURBO     •     M4", "Same prompt. When is the audio ready?")
    c.text(36, 122, "Hải Đăng  ·  seed 42", 18, FAINT)
    c.text(265, 122, "●  First block", 18, RUST, 700)
    c.text(455, 122, "▬  Full clip", 18, TEAL, 700)
    c.text(948, 122, "Peak RSS", 18, FAINT, 700, "end")
    variants = [
        ("previous", "fresh", "Old · fresh"),
        ("current", "fresh", "Graph · fresh"),
        ("previous", "repeat", "Old · repeat"),
        ("current", "repeat", "Graph · repeat"),
    ]
    data = {(r["engine"], r["mode"]): r for r in rows if r["text"] == "medium"}
    step = max(50, 50 * math.ceil(max(float(r["total_ms"]) for r in data.values()) / 200))
    scale = 516 / (4 * step)
    for t in range(0, 4 * step + 1, step):
        x = 265 + t * scale
        c.box(x, 141, 1, 189, GRID)
        c.text(x, 358, f"{t} ms", 16, FAINT, anchor="middle")
    for i, (engine, mode, label) in enumerate(variants):
        row = data[engine, mode]
        y = 161 + i * 50
        total, first, rss = [float(row[k]) for k in ("total_ms", "first_ms", "peak_rss_mib")]
        color = TEAL if engine == "current" else "#546e84"
        c.text(36, y + 7, label, 21, INK, 700 if engine == "current" else 400)
        c.box(265, y - 7, scale * total, 14, color, 3)
        x = 265 + scale * first
        c.svg.append(f'<circle cx="{x:.1f}" cy="{y}" r="8" fill="#ff814a" stroke="white" stroke-width="2"/>')
        c.text(253, y + 6, fmt(first), 17, RUST, 700, "end")
        c.text(275 + scale * total, y + 7, fmt(total), 20, color, 700)
        c.text(948, y + 7, fmt(rss) + " MiB", 20, color, 700, "end")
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
    raw = json.loads((DOC / "data/tinyasr-hybrid.json").read_text())
    stats = {}
    for device, rows in raw["runs"].items():
        first = median(row["first"] for row in rows) * 1000
        warm = median(t for row in rows for t in row["warm"]) * 1000
        stats[device] = first, warm
    tick_ms = 25 * max(1, math.ceil(max(max(pair) for pair in stats.values()) / 75))
    px = 100 / tick_ms
    c = Chart(442, "TinyASR · time to first text and time per WAV pair after loading")
    c.heading("02   /   TINYASR VI     •     M4", "One file or a batch?")
    for x, title, sub in [
        (165, "CLI launch to first line", "Mai Anh  ·  3.28 s  ·  n = 6"),
        (590, "Two WAVs with model loaded", "Pair  ·  6.16 s  ·  n = 30"),
    ]:
        c.text(x, 125, title, 22, INK, 700)
        c.text(x, 153, sub, 18, FAINT)
        for tick in range(0, 4 * tick_ms, tick_ms):
            c.box(x + tick * px, 170, 1, 221, GRID)
            c.text(x + tick * px, 418, f"{tick} ms", 16, FAINT, anchor="middle")
    best = [min(values) for values in zip(*stats.values())]
    for i, (device, times) in enumerate(stats.items()):
        y = 190 + 45 * i
        c.text(
            36,
            y + 7,
            {"cpu": "CPU", "metal": "Metal", "ane": "ANE", "gpu": "GPU", "hybrid": "Hybrid"}[device],
            21,
            INK,
            700,
        )
        for x, t, fastest in zip((165, 590), times, best):
            color = TEAL if t == fastest else "#546e84"
            c.box(x, y - 9, t * px, 18, color, 3)
            c.text(x + t * px + 9, y + 7, fmt(t, 1), 19, color, 700)
    c.save("asr")


def decisions():
    raw = json.loads((DOC / "data/clef.json").read_text())
    c = Chart(372, "Clef · server latency with and without prefix reuse")
    c.heading(
        "03   /   CLEF-FLASH     •     METAL",
        "Same three questions, two context lengths",
    )
    c.text(36, 122, "Input length", 18, FAINT)
    for x, label, col in [(290, "Cache cleared", FAINT), (515, "Prefix reused", TEAL)]:
        c.box(x, 108, 22, 12, col, 2)
        c.text(x + 32, 122, label, 18, col, 700)
    c.text(965, 122, "Time saved", 18, FAINT, 700, "end")
    for tick in range(5):
        x = 290 + 118 * tick
        c.box(x, 140, 1, 184, GRID)
        c.text(x, 352, f"{tick} s", 17, FAINT, anchor="middle")
    for i, key in enumerate(["short", "long"]):
        runs = [r for r in raw["runs"] if r["state"] == key]
        tokens = runs[0]["reused"]
        y = 170 + i * 99
        c.text(36, y + 6, f"{tokens['input_tokens']} tokens", 23, INK, 700)
        c.text(36, y + 34, f"{tokens['cached_tokens']} reused", 18, FAINT)
        times = [median(r[k]["latency_ms"] for r in runs) / 1000 for k in ("cleared", "reused")]
        for j, (value, col) in enumerate(zip(times, [FAINT, TEAL])):
            width = value * 118
            c.box(290, y - 9 + 29 * j, width, 17, col, 3)
            c.text(300 + width, y + 6 + 29 * j, fmt(value, 3) + " s", 18, col, 700)
        c.text(
            965,
            y + 22,
            fmt(100 * (1 - times[1] / times[0]), 1) + "%",
            22,
            TEAL,
            700,
            "end",
        )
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
        "How often did the first block arrive in under 100 ms?",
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
    synthesis()
    pipeline()
    recognition()
    decisions()
    latency()
