# Reproduce the Mac mini M4 benchmarks

The test machine had 16 GiB of memory and ran macOS 26.5.2. Tables report medians unless otherwise noted. The VieNeu measurements predate the move to this repository. TinyASR and Clef were benchmarked at commit `8f44335`. Run each benchmark separately to limit CPU and GPU contention.

## VieNeu

[Raw CSV](../vieneu-tts/benchmarks/m4-interleaved/raw.csv) · [Medians](../vieneu-tts/benchmarks/m4-interleaved/medians.csv) · [Prompts and configuration](../vieneu-tts/benchmarks/m4-interleaved/run.json)

The chart compares the `fresh,medium` rows. Here `fresh` means the prompt changed since the previous request. The model was already in memory. Each configuration ran five times. Timing starts at the Unix socket connection and records two milestones, receipt of the first complete PCM block and receipt of the end packet. Peak RSS covers the process’s entire run. File writes, network transfer and playback are excluded.

The speculation comparison uses `repeat` and `repeat_off` with the same text, voice and seed. Several optimizations landed between the two Rust builds, so the measurements cannot isolate the contribution of a single kernel.

[Reproduction steps and baseline limitations](../vieneu-tts/benchmarks/m4-interleaved/README.md)

## TinyASR

[Raw JSON](data/tinyasr.json) · [Benchmark script](../tinyasr/benchmark.py) · [Input WAVs](../tinyasr/examples/)

Each device configuration ran six rounds with four threads and a beam width of four. The script rotates the CPU, Metal and ANE order between rounds and starts a new process for each configuration in each round. Raw times are in seconds.

| Metric | Timed work | Samples per device |
|---|---|---:|
| `first` | Process launch to the first result line for Mai Anh via FIFO | 6 |
| `warm` | One Mai Anh + Hải Đăng pair, repeated five times per round after the first two files | 30 |

Core ML reports its preferred device for the seven convolutions in the Zapformer front end. The script rejects runs with CPU fallback warnings and checks transcripts against the original text. These checks cover only two synthetic voices. The `stream` runs in the JSON feed PCM as fast as possible, so their timing differs from live speech.

```sh
./tinyasr/build-apple.sh
python3 tinyasr/benchmark.py
```

The script writes `tinyasr/target/benchmark.json`. To plot a new run, review that file and copy it to `docs/data/tinyasr.json`.

## Clef

[Inputs and timings](data/clef.json) · [Benchmark script](bench_clef.py) · [Prefix cache](../clef/src/clef.rs)

The script starts a release build on a temporary loopback port with Metal and the 4-bit MLX checkpoint. Each context length gets one warm-up and six paired measurements. Both sides of each pair receive the same three-question target request. The script alternates their order between pairs.

1. **Cache cleared.** Call `POST /v1/cache/clear` and immediately send the target request.
2. **Prefix reused.** Clear the cache, ask whether the light is on, then send the target request with the same `state`.

Only `usage.latency_ms` from the target request counts. This includes JSON parsing, tokenization and inference. It excludes server startup, queueing, HTTP transfer and the priming request. The script checks the number of reused tokens, verifies zero output tokens and compares the entire `answers` field. The long context is synthetic text with no images.

After [downloading the checkpoint](../README.md#start-the-clef-server), run these commands from the repository root. The second command overwrites `docs/data/clef.json`.

```sh
cargo build --release --locked --manifest-path clef/Cargo.toml
python3 docs/bench_clef.py
```

## Regenerate the figures

Run `python3 docs/figures.py` with Python 3.10 or later. The script uses only the standard library, reads the recorded results and writes SVGs to `docs/figures/`.

The banner plots the minimum and maximum amplitudes of 116 consecutive intervals in `tinyasr/examples/hai-dang.wav`. The VieNeu pipeline diagram shows processing order. Box widths carry no timing information.
