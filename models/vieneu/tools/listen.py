"""Transcribe synthesized speech with TinyASR and compare it with a reference engine.

Speed work can change sampled codes, so matching PCM is not always expected.
This check asks whether a listener still gets the same words. It catches missing,
wrong and repeated words, clipping, long pauses and a changed voice spectrum, which
TinyASR cannot hear above 8 kHz. It does not rate naturalness.

Run with .venv/bin/python on the Mac mini, with both engines installed.
"""

import argparse
import json
import re
import subprocess
import sys
import unicodedata
import wave
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import ROOT, speak, worker

ASR = ROOT.parent / "tinyasr/target/release/clef-asr"
RATE = 48000
VOICES = ["Mai Anh", "Hải Đăng", "Ngọc Huyền"]
SENTENCES = [
    "Chào bạn, hôm nay bạn thế nào?",
    "Vâng, tôi hiểu rồi.",
    "Em bé ngủ ngoan suốt đêm qua.",
    "Mình vừa gửi email cho bạn rồi nhé.",
    "Tôi quên chìa khóa ở nhà, nên phải quay về lấy.",
    "Sáng nay, khi thành phố còn chưa thức giấc, tôi đi bộ dọc theo bờ sông.",
    "Gió thổi nhẹ qua những hàng cây, mang theo mùi cà phê mới pha.",
    "Nghiêng nghiêng bóng nước, thuyền ai khẽ khua mái chèo.",
    "Hãy mở cửa sổ, tắt quạt và bật đèn phòng khách giúp tôi.",
    "Bác sĩ khuyên ông nên uống nhiều nước và nghỉ ngơi đầy đủ.",
    "Anh ấy hỏi: chúng ta sẽ đi đâu vào cuối tuần này?",
    "Trường học nằm ngay cạnh khu chợ cũ, đối diện bưu điện.",
    "Cuộc họp bắt đầu lúc 8 giờ 30 phút sáng thứ hai.",
    "Đơn hàng của bạn trị giá 250.000 đồng.",
]
# TinyASR writes the same spoken number in several ways.
NUMBERS = {
    "tám giờ ba mươi": "8 giờ 30",
    "250.000": "250 nghìn",
    "hai trăm năm mươi nghìn": "250 nghìn",
}
# The current build may exceed the reference error rate by this much in total.
MARGIN = 0.04
# A single clip fails when it loses this share of its words and the reference does not.
CLIP = 0.4
PAUSE = 1.0
# Healthy builds stayed within 3 dB per band over three seeds. A codec with one
# wrong gain kept every word intact and moved the top band by 28 dB.
BAND_DB = 6.0


def words(text):
    """Lowercase syllables without punctuation. Tone marks stay significant."""
    text = unicodedata.normalize("NFC", text).lower()
    for spoken, digits in NUMBERS.items():
        text = text.replace(spoken, digits)
    # Older and newer spelling place the tone on different vowels: hoà and hòa.
    for old, new in zip(
        "oà oá oả oã oạ oè oé oẻ oẽ oẹ uỳ uý uỷ uỹ uỵ".split(),
        "òa óa ỏa õa ọa òe óe ỏe õe ọe ùy úy ủy ũy ụy".split(),
    ):
        text = re.sub(rf"(?<!q){old}\b", new, text)
    return re.findall(r"\w+", text)


def distance(expected, heard):
    """Substituted, missing and extra words."""
    row = list(range(len(heard) + 1))
    for i, a in enumerate(expected, 1):
        diagonal, row[0] = row[0], i
        for j, b in enumerate(heard, 1):
            diagonal, row[j] = row[j], min(diagonal + (a != b), row[j] + 1, row[j - 1] + 1)
    return row[-1]


def longest_pause(pcm):
    """Longest quiet stretch in seconds between the first and last sound."""
    step = RATE // 100
    loud = [max(map(abs, pcm[i : i + step])) > 330 for i in range(0, len(pcm), step)]
    if True not in loud:
        return len(pcm) / RATE
    last = len(loud) - loud[::-1].index(True)
    best = run = 0
    for value in loud[loud.index(True) : last]:
        run = 0 if value else run + 1
        best = max(best, run)
    return best / 100


def spectrum(clips):
    """Share of the energy in 24 bands from 100 Hz to 20 kHz, in dB."""
    size = 2048
    power = np.zeros(size // 2 + 1)
    for pcm in clips:
        x = np.frombuffer(pcm, dtype=np.int16) / 32768
        frames = np.lib.stride_tricks.sliding_window_view(x, size)[:: size // 2]
        power += (np.abs(np.fft.rfft(frames * np.hanning(size))) ** 2).sum(0)
    edges = np.searchsorted(np.fft.rfftfreq(size, 1 / RATE), np.geomspace(100, 20000, 25))
    bands = np.add.reduceat(power[: edges[-1]], edges[:-1]) + 1e-12
    return 10 * np.log10(bands / bands.sum())


def controls(pcm):
    """Damaged copies that a useful check must reject."""
    third = len(pcm) // 3
    rng = Random(0)
    noise = array("h", (max(-32768, min(32767, int(rng.gauss(0, 3000)))) for _ in pcm))
    return {"cut": pcm[:third] + pcm[2 * third :], "noise": noise}


def save(path, pcm):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(pcm.tobytes())


def render(name, baseline, voices, seed):
    """Synthesize every sentence in every voice with one engine."""
    clips = {}
    with worker(name, {}, baseline) as (path, _):
        for voice in voices:
            for i, text in enumerate(SENTENCES):
                blocks, _, _ = speak(path, text, voice=voice, seed=seed)
                clips[voice, i] = array("h", b"".join(b for _, b in blocks))
    return clips


def transcribe(paths):
    done = subprocess.run([ASR, *map(str, paths)], capture_output=True, text=True)
    rows = [json.loads(line) for line in done.stdout.splitlines()]
    heard = {row["file"]: row["text"] for row in rows if "text" in row}
    if done.returncode or set(heard) != set(map(str, paths)):
        raise RuntimeError(f"TinyASR did not transcribe every clip: {done.stderr[-500:]}")
    return heard


def judge(rows, engines):
    """Compare per-clip results. Returns error rates and the reasons to fail."""
    total = {}
    for engine in engines:
        group = [r for r in rows if r["engine"] == engine]
        total[engine] = sum(r["errors"] for r in group) / sum(r["words"] for r in group)
    current, reference = engines[:2]
    failures = []
    if total[current] > total[reference] + MARGIN:
        failures.append(
            f"error rate {total[current]:.1%} against {total[reference]:.1%} for the reference"
        )
    other = {(r["voice"], r["text"]): r for r in rows if r["engine"] == reference}
    for r in rows:
        if r["engine"] != current:
            continue
        twin = other[r["voice"], r["text"]]
        where = f"{r['voice']}: {r['text']!r} heard as {r['heard']!r}"
        if r["errors"] >= CLIP * r["words"] > twin["errors"]:
            failures.append(f"words lost, {where}")
        if r["pause_s"] > max(PAUSE, 1.5 * twin["pause_s"]):
            failures.append(f"{r['pause_s']:.2f} s pause, {where}")
        if r["clipped"] > 10 * max(1, twin["clipped"]):
            failures.append(f"{r['clipped']} clipped samples, {where}")
    for control in engines[2:]:
        if total[control] < total[reference] + 2 * MARGIN:
            failures.append(f"the damaged {control!r} clips passed, so this run proves nothing")
    return total, failures


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--baseline",
        type=Path,
        help="Compare with an earlier executable instead of the original ONNX engine",
    )
    p.add_argument("--voices", nargs="+", default=VOICES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=ROOT / "target/listen")
    args = p.parse_args()
    if not ASR.is_file():
        p.error("Build TinyASR first. This check uses it to transcribe the speech")
    baseline = args.baseline and args.baseline.resolve()
    reference = "previous" if baseline else "onnx"
    args.out.mkdir(parents=True, exist_ok=True)
    # Nothing here is timed, so both engines can render at once.
    with ThreadPoolExecutor() as pool:
        jobs = {
            name: pool.submit(render, name, baseline, args.voices, args.seed)
            for name in ("current", reference)
        }
        clips = {name: job.result() for name, job in jobs.items()}
    # Damage the reference, so a broken current build cannot affect the controls.
    for key in [(args.voices[0], i) for i in range(len(SENTENCES))]:
        for name, pcm in controls(clips[reference][key]).items():
            clips.setdefault(name, {})[key] = pcm
    paths = {}
    for engine, group in clips.items():
        for (voice, i), pcm in group.items():
            path = args.out.resolve() / f"{voice.replace(' ', '-')}-{i:02}-{engine}.wav"
            save(path, pcm)
            paths[engine, voice, i] = path
    heard = transcribe(list(paths.values()))
    rows = []
    for (engine, voice, i), path in paths.items():
        text = SENTENCES[i]
        expected = words(text)
        pcm = clips[engine][voice, i]
        rows.append(
            {
                "engine": engine,
                "voice": voice,
                "text": text,
                "heard": heard[str(path)],
                "words": len(expected),
                "errors": distance(expected, words(heard[str(path)])),
                "audio_s": round(len(pcm) / RATE, 2),
                "pause_s": longest_pause(pcm),
                "clipped": sum(abs(v) >= 32767 for v in pcm),
                "file": path.name,
            }
        )
    total, failures = judge(rows, ["current", reference, "cut", "noise"])
    shift = {}
    for voice in args.voices:
        a, b = (
            spectrum([pcm for (v, _), pcm in clips[name].items() if v == voice])
            for name in ("current", reference)
        )
        shift[voice] = round(float(np.abs(a - b).max()), 2)
        if shift[voice] > BAND_DB:
            failures.append(f"{voice} sounds different: {shift[voice]} dB in one band")
    report = {
        "seed": args.seed,
        "error_rate": total,
        "band_shift_db": shift,
        "failures": failures,
        "clips": rows,
    }
    (args.out / "listen.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for r in rows:
        if r["engine"] == "current" and r["errors"]:
            print(f"{r['errors']}/{r['words']} {r['voice']}: {r['text']} -> {r['heard']}")
    print("word error rate", {k: f"{v:.1%}" for k, v in total.items()})
    print("largest band shift (dB)", shift)
    print(args.out / "listen.json")
    for failure in failures:
        print("FAIL", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
