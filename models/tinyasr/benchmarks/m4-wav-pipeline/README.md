# Concurrent WAV transcription on Apple M4 · 30 December 2026

For 36 WAVs, Hybrid reduced time from launch to the last result from **896.34 to 519.26 ms**. With both builds set to three threads, the same batch took 899.61 and 525.39 ms. The first result still took about 107 ms.

After model loading, Hybrid processed a pair in **25.08 ms** on average across the batch. That corresponds to 1.83× the previous Hybrid throughput, 6.75× upstream with one thread and 3.22× upstream with four threads in the repeat run. These upstream comparisons use separate runs. The earlier [sequential comparison](../m4-upstream/) used a different metric that excluded the first pair.

| Run | Configuration | Threads | Files | Launch to last result (ms) | After load per pair (ms) | First result (ms) |
|---|---|---:|---:|---:|---:|---:|
| short | `hybrid` | 3 | 12 | 239.55 | 28.50 | 106.83 |
| short | `before-hybrid` | 2 | 12 | 353.22 | 47.52 | 106.41 |
| long | `hybrid` | 3 | 36 | 519.26 | 25.08 | 107.76 |
| long | `before-hybrid` | 2 | 36 | 896.34 | 45.78 | 107.26 |
| upstream | `cpu` | 4 | 36 | 1363.62 | 74.71 | 69.50 |
| upstream | `before-cpu` | 1 | 36 | 3126.41 | 169.37 | 188.63 |
| same | `hybrid` | 3 | 36 | 525.39 | 25.33 | 109.15 |
| same | `before-hybrid` | 3 | 36 | 899.61 | 46.18 | 106.15 |
| upstream4 | `cpu` | 4 | 36 | 1381.89 | 75.67 | 69.21 |
| upstream4 | `before-cpu` | 4 | 36 | 1581.69 | 83.52 | 130.64 |
| upstream4repeat | `cpu` | 4 | 36 | 1366.71 | 74.89 | 68.11 |
| upstream4repeat | `before-cpu` | 4 | 36 | 1530.59 | 80.70 | 129.20 |

## Interpretation

Each run alternated two configurations over six rounds. The table shows the median of six [process measurements](timings.csv) per configuration. For each process, subtract load time from total wall time and divide by the number of pairs, including the first. This captures the time to finish every file even when several output lines arrive together.

- The [run metadata and commands](runs.csv) record the working tree at measurement time. The sequential Hybrid control (`before-hybrid`) matches the TinyASR sources in `d175c12`. Those changes were still local on `effe8c9` when testing began. The new Hybrid build adds the concurrent WAV queue. Both use the CPU decoder and VAD.
- `before-cpu` uses [upstream c2e03f2](../m4-upstream/) with the same WAV reader and vDSP resampling. `cpu` is the local CPU implementation. The two final rounds of `upstream4` slowed down and a Rust compiler process was observed just afterwards. Both runs are included. The repeat also checked for compiler activity before starting.
- Apple M4, macOS 26.5.2, native release builds, Vietnamese INT4, beam width four. Hybrid used Core ML FP16 with ANE preferred and Metal FP16 with FP32 accumulation for all 23 encoder layers. The OS file cache stayed intact. Eleven samples before each run showed 0% GPU utilization and at least 83% CPU idle. Load was not monitored continuously.
- Each process repeated the synthetic [Mai Anh and Hải Đăng fixtures](../../examples/) (3.28 s and 2.88 s, 48 kHz mono PCM16). The first WAV arrived through a FIFO to mark model readiness and ran sequentially. All 2,304 transcript checks passed ignoring punctuation and case. These results cover offline file batches only.

## Reproduction

Start at the repository root on an equipped Mac. Build the sequential control in a separate worktree, then use the current runner for both binaries. Allow the GPU to idle before each command. The runner resolves baseline paths relative to `models/tinyasr`.

```sh
git worktree add --detach ../tinyasr-sequential d175c12
(cd ../tinyasr-sequential && just setup tinyasr)
just setup tinyasr
cp ../tinyasr-sequential/models/tinyasr/target/release/clef-asr models/tinyasr/target/before-wav-pipeline
python3 models/tinyasr/benchmarks/m4-upstream/build-baseline.py
./air bench tinyasr --wav-only --devices hybrid --pairs 17 --baseline target/before-wav-pipeline
./air bench tinyasr --wav-only --devices cpu --pairs 17 --baseline target/upstream-c2e03f2/target/release/clef-asr
```

The copied control needs the model files in the sequential worktree. Keep that worktree available until all comparisons finish.
