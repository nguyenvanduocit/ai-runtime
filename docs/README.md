# Documentation

| To do this | Read |
|---|---|
| Install and try the engines | [Quick start](../README.md#quick-start) |
| Use the command line or the local HTTP API | [Local runtime](runtime.md) |
| Generate speech | [VieNeu](../models/vieneu/README.md) |
| Transcribe speech | [TinyASR](../models/tinyasr/README.md) |
| Ask questions about a text or an image | [Clef](../models/clef/README.md) |
| Run a benchmark | [Running benchmarks](../benchmarks/README.md) |

# How the numbers were measured

Every figure in the READMEs comes from one Mac mini M4 with 16 GiB of memory and macOS 26.5.2, measured on December 30, 2026. Tables show medians of release builds. Each report lists its commit, input, commands and conditions, and includes the raw data.

| Engine | Report | Data |
|---|---|---|
| VieNeu | [Matrix unit, NEON and ONNX](../models/vieneu/benchmarks/m4-sme/) | [Requests](../models/vieneu/benchmarks/m4-sme/raw.csv) |
| TinyASR | [Five device modes and the original library](../models/tinyasr/benchmarks/m4-sme/) | [Timings](../models/tinyasr/benchmarks/m4-sme/timings.csv) |
| Clef | [Cached and uncached text](../models/clef/benchmarks/m4/) | [Timings](../models/clef/benchmarks/m4/benchmark.json) |

The CPU and GPU were idle just before the speech runs. Load was not monitored while they ran. For a baseline on your own Mac, run each benchmark separately and close other GPU work.

## VieNeu

The model is already in memory and the prompt changes between requests. Timing starts when the client connects to the local socket. It stops once at the first complete block of sound and once at the end of the clip. File writes, network transfer and playback are not included.

A repeated sentence is measured separately, because VieNeu then skips reading the prompt.

## TinyASR

Each round starts a new process for each configuration and rotates their order. Two times count: launch to the first line, for one file, and launch to the last line, for all 36 files. The script rejects runs with CPU fallback warnings and checks the transcripts against the original text.

The input is two synthetic voices. These runs measure speed, not accuracy on real speech.

## Clef

Each pair sends the same three questions twice, once with an empty cache and once after another question about the same text. Only the server's own processing time counts. The answers must match.

## Repeat a measurement

After setup, run one of these from the repository root. Each run saves a new report under [`benchmarks/runs/`](../benchmarks/).

```sh
./air bench vieneu --engines current onnx --paired --profile
./air bench tinyasr --wav-only --pairs 17
./air bench clef
```

## Earlier recordings

These describe older builds. They stay here because reports, tests or the video script still use them.

| Recording | What it shows |
|---|---|
| [VieNeu, one Metal submission](../models/vieneu/benchmarks/m4-metal/) | The step from 48 GPU waits to one |
| [VieNeu, first ONNX comparison](../models/vieneu/benchmarks/m4-interleaved/) | The first Rust build against ONNX |
| [TinyASR against the original library](../models/tinyasr/benchmarks/m4-upstream/) | One and four threads |
| [TinyASR, overlapping files](../models/tinyasr/benchmarks/m4-wav-pipeline/) | A batch before and after files overlap |
| [TinyASR, Metal decoder and VAD](../models/tinyasr/benchmarks/m4-offload/) | More GPU work saves CPU time but takes longer |
| [tinyasr-hybrid.json](data/tinyasr-hybrid.json) | Five device modes, some rounds with a busy GPU |
| [tinyasr-contention.json](data/tinyasr-contention.json) | The same with more competing GPU work |
| [tinyasr-offload.json](data/tinyasr-offload.json) | Metal decoder and VAD with background GPU work |
| [clef.json](data/clef.json) | Clef before 0.2.0 |

## Redraw the figures

Run `python3 docs/figures.py` with Python 3.10 or later. It uses only the standard library, reads the reports above and writes SVGs to `docs/figures/`.

The banner plots the minimum and maximum amplitudes of 116 consecutive intervals in `models/tinyasr/examples/hai-dang.wav`. The VieNeu pipeline diagram shows processing order. Its box widths carry no timing information.
