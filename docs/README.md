# Reproduce the Mac mini M4 benchmarks

The test machine had 16 GiB of memory and ran macOS 26.5.2. Tables report medians unless otherwise noted. The speech benchmarks compare local release builds. Clef was measured at commit `8f44335`. Background GPU activity varied, so the TinyASR results include a separate run showing the effect of contention. For a baseline on your own hardware, run each benchmark separately.

## VieNeu

[Raw CSV](../models/vieneu/benchmarks/m4-metal/raw.csv) · [Medians](../models/vieneu/benchmarks/m4-metal/medians.csv) · [Prompts and configuration](../models/vieneu/benchmarks/m4-metal/run.json)

The chart compares `fresh,medium` and `repeat,medium` across the two Rust builds. Here `fresh` means the prompt changed since the previous request. The model was already in memory. Each condition ran five times per prompt and build. Both builds return 160 ms of audio in the first block. Timing starts at the Unix socket connection and records two milestones, receipt of the first complete PCM block and receipt of the end packet. Peak RSS covers the process’s entire run. File writes, network transfer and playback are excluded.

The speculation comparison uses `repeat` and `repeat_off` with the same text, voice and seed. Both repeated conditions use the new prompt cache in the current build. Several changes landed together, so the measurements cannot isolate the contribution of a single kernel. The earlier [ONNX comparison](../models/vieneu/benchmarks/m4-interleaved/) used different builds.

[Reproduction steps and baseline limitations](../models/vieneu/benchmarks/m4-metal/README.md)

## TinyASR

[Raw JSON](data/tinyasr-hybrid.json) · [Benchmark script](../models/tinyasr/tools/benchmark.py) · [Input WAVs](../models/tinyasr/examples/)

Each configuration ran six rounds with beam width four. The script rotates the order of the five devices and starts a new process per device and round. CPU, Metal and ANE use four worker threads. GPU and Hybrid use two. The chart compares those defaults. Raw times are in seconds.

| Metric | Timed work | Samples per device |
|---|---|---:|
| `first` | Process launch to the first result line for Mai Anh via FIFO | 6 |
| `warm` | One Mai Anh + Hải Đăng pair, repeated five times per round after the first two files | 30 |

`batch_cpu` sums the child process’s user and system CPU time for the entire 12-file invocation, including startup. It excludes work in other services. It is neither wall time nor energy consumption.

A local Clef workload was active during parts of the [five-device run](data/tinyasr-hybrid.json) and [WAV-only rerun](data/tinyasr-contention.json). The chart uses the first dataset with all rounds included. In the second run, the median Hybrid pair took 222.2 ms and the ANE configuration took 67.2 ms. Background activity was uncontrolled, so these figures describe observed contention on this machine. The [offload experiment](data/tinyasr-offload.json) alternated the same Hybrid binary with the optional Metal VAD and decoder enabled (`hybrid`) and disabled (`before-hybrid`).

Core ML reports its preferred device for the seven convolutions in the Zapformer front end. The script rejects runs with CPU fallback warnings and checks transcripts against the original text. These checks cover only two synthetic voices. The `stream` runs in the JSON feed PCM as fast as possible, so their timing differs from live speech.

```sh
just setup tinyasr
./air bench tinyasr
```

Use `./air bench tinyasr --wav-only` for the WAV-only comparison. To compare the optional stages, run `./air bench tinyasr --wav-only --devices hybrid --offload both --baseline tinyasr/target/release/clef-asr`. The baseline receives no offload flag.

Each invocation saves `benchmark.json` in a new [run directory](../benchmarks/). To plot a new run, review that file and copy it to `docs/data/tinyasr-hybrid.json`.

## Clef

[Inputs and timings](data/clef.json) · [Benchmark script](../models/clef/tools/benchmark.py) · [Prefix cache](../models/clef/src/clef.rs)

The script starts a release build on a temporary loopback port with Metal and the 4-bit MLX checkpoint. Each context length gets one warm-up and six paired measurements. Both sides of each pair receive the same three-question target request. The script alternates their order between pairs.

1. **Cache cleared.** Call `POST /v1/cache/clear` and immediately send the target request.
2. **Prefix reused.** Clear the cache, ask whether the light is on, then send the target request with the same `state`.

Only `usage.latency_ms` from the target request counts. This includes JSON parsing, tokenization and inference. It excludes server startup, queueing, HTTP transfer and the priming request. The script checks the number of reused tokens, verifies zero output tokens and compares the entire `answers` field. The long context is synthetic text with no images.

After [downloading the checkpoint](../README.md#start-the-clef-server), run these commands from the repository root. The second command saves a new report under `benchmarks/runs/clef/`.

```sh
just build clef
./air bench clef
```

## Regenerate the figures

Run `python3 docs/figures.py` with Python 3.10 or later. The script uses only the standard library, reads the recorded results and writes SVGs to `docs/figures/`.

The banner plots the minimum and maximum amplitudes of 116 consecutive intervals in `models/tinyasr/examples/hai-dang.wav`. The VieNeu pipeline diagram shows processing order. Box widths carry no timing information.
