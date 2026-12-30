# TinyASR vs. upstream on Apple M4 · 30 December 2026

Hybrid processed the two WAVs in **44.86 ms** once loaded. That is **3.70×** the throughput of upstream with its single-thread default and **1.79×** the throughput of upstream with four threads. These ratios compare separate runs. The four-thread CPU control took 73.50–73.97 ms across those runs.

With four threads on both CPUs, the local build gained **8.7%** in throughput. For a single file from process launch, the CPU returned the first transcript sooner than Hybrid (67.51 vs. 107.24 ms in the same run).

| Run | Build | CPU threads | Warm pair (ms) | Speed vs. real time | First line from launch (ms) |
|---|---|---:|---:|---:|---:|
| default | upstream | 1 | 165.91 | 37.13× | 186.95 |
| default | cpu | 4 | 73.50 | 83.81× | 67.35 |
| equal4 | upstream | 4 | 80.39 | 76.62× | 129.89 |
| equal4 | cpu | 4 | 73.97 | 83.28× | 67.87 |
| hybrid | cpu | 4 | 73.69 | 83.60× | 67.51 |
| hybrid | hybrid | 2 | 44.86 | 137.32× | 107.24 |
| equal1 | upstream | 1 | 166.52 | 36.99× | 185.88 |
| equal1 | cpu | 1 | 162.09 | 38.00× | 124.75 |

## Measurement conditions

- Apple M4, macOS 26.5.2 arm64, Rust 1.100.1, release builds with native CPU instructions and thin LTO. The [run metadata](runs.csv) records revision `7bda519`. Untracked directories outside TinyASR set the Git dirty flag. Tracked TinyASR files were clean during measurement.
- The [baseline builder](build-baseline.py) links the unmodified [upstream library at c2e03f2](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) after SHA-256 verification. Both builds use the same WAV reader and vDSP resampler. The upstream wrapper uses the standard VAD API and defaults to one thread.
- Vietnamese INT4 model, Silero VAD and beam width four. Hybrid used Core ML FP16 with ANE preferred for all seven convolutions. Metal completed all 23 encoder layers with FP16 inputs and FP32 accumulation. VAD and decoding stayed on CPU. No fallback was reported.
- Each pair contains the synthetic [Mai Anh and Hải Đăng WAVs](../../examples/) (3.28 s and 2.88 s, mono PCM16 at 48 kHz). All 576 file checks matched the expected words ignoring punctuation and case. This test covers offline processing on those two clips only.
- Each run alternated two configurations across six rounds. Each process handled six pairs. The [timings](timings.csv) exclude the first pair from the warm samples. Pool all five warm columns across six processes per configuration and run, then take the median of 30 samples. First line is the median of six launches through the first Mai Anh result. Batch CPU time includes startup and all 12 files.
- OS file caches stayed intact. Before each run, 11 samples showed 0% GPU utilization and at least 82% CPU idle. No competing Clef, VieNeu, FFmpeg or Blender process appeared in those samples. GPU utilization read 52% just after the Hybrid run. Load was not monitored continuously. No thermal warnings were recorded.

## Reproduce

Use a fresh worktree at the measured revision on an equipped Apple Silicon Mac. Start at the repository root. The builder reads the measured wrapper sources from Git and needs the full revision available locally. Wait for the GPU to idle before each benchmark. The air runner serializes benchmark jobs across checkouts.

```sh
builder="$PWD/models/tinyasr/benchmarks/m4-upstream/build-baseline.py"
git worktree add --detach ../tinyasr-m4-repro 7bda5199267a0dc8a24a472c7f319a242bfaa788
cd ../tinyasr-m4-repro
just setup tinyasr
python3 "$builder"
baseline=target/upstream-c2e03f2/target/release/clef-asr
./air bench tinyasr --wav-only --devices cpu --baseline "$baseline"
./air bench tinyasr --wav-only --devices cpu --threads 4 --baseline "$baseline"
./air bench tinyasr --wav-only --devices cpu hybrid
./air bench tinyasr --wav-only --devices cpu --threads 1 --baseline "$baseline"
```

The runner resolves the baseline path from `models/tinyasr`. Its JSON label `before-cpu` corresponds to `upstream` in the table.
