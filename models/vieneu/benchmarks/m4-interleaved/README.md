# VieNeu v3 Turbo on a Mac mini M4 with 16 GiB

Measured on December 30, 2026, with macOS 26.5.2, the Hải Đăng voice and seed 42. The main dataset contains 105 requests with models already loaded, five per condition and prompt length. A separate test measured five fresh process launches. Each implementation ran in its own process. Requests ran one at a time, with the order rotated between rounds. Speaker playback was disabled.

## Current Rust build

The tables round values from [medians.csv](medians.csv). Each median covers five runs where the previous prompt differed from the timed prompt. The slowest first block is the maximum of those five first-block times.

| Prompt | Audio | First block | Slowest first block | Full clip | Throughput | CPU core equivalents |
|---|---:|---:|---:|---:|---:|---:|
| Short | 1.68 s | 61 ms | 91 ms | 143 ms | 11.79× | 1.78 |
| Medium | 5.12 s | 80 ms | 210 ms | 359 ms | 14.25× | 2.19 |
| Long | 9.28 s | 105 ms | 217 ms | 630 ms | 14.72× | 2.31 |

The first block arrived in under 100 ms in 9 of 15 runs. Starting a new process for the medium prompt took a median of 426 ms from launch to first block, with a range of 409–969 ms. The OS may cache files between launches.

## Same medium prompt across five configurations

| Implementation | Audio | First block | Full clip | Throughput | Peak process RSS |
|---|---:|---:|---:|---:|---:|
| Current Rust | 5.12 s | 80 ms | 359 ms | 14.25× | 306 MiB |
| Previous Rust | 5.12 s | 82 ms | 480 ms | 10.67× | 325 MiB |
| Current Rust with Core ML disabled for MOSS | 5.12 s | 81 ms | 371 ms | 13.79× | 299 MiB |
| Python + baseline ONNX | 4.96 s | 76 ms | 591 ms | 8.40× | 896 MiB |
| Python + tuned ONNX with Rust sampling | 4.96 s | 80 ms | 560 ms | 8.86× | 913 MiB |

Throughput measures seconds of audio generated per second of processing. On this prompt, the current Rust build delivered **1.34× the throughput of the previous Rust build** and **1.70× the throughput of baseline ONNX**. Processing the same text took about 25% and 39% less time, respectively.

The ONNX implementations produced shorter clips than Rust. Their first blocks contained 320 ms of audio, compared with 160 ms for Rust. These differences matter when comparing throughput, first-block latency and total time. The small change with Core ML disabled is insufficient to establish a consistent Neural Engine benefit.

Repeating the medium prompt with the same seed took **326 ms with speculation enabled** and **357 ms with it disabled**, an 8.5% reduction. The repeated long prompt reached 16.17× real time. For each of the three test prompts, PCM checksums matched across the previous Rust build, the current build and the current build with speculation disabled.

## Measurement method

Timing starts at the local Unix socket connection. The two endpoints are receipt of the first complete PCM block and receipt of the completion packet. The measurements include text processing and transfer of mono 48 kHz, 16-bit PCM. They exclude client startup, WAV writes, Cove transport, playback buffering and speakers.

CPU core equivalents equal process CPU time divided by wall time. Peak resident set size (RSS) comes from macOS `wait4` for each process over its entire run and excludes system services.

[Raw requests](raw.csv) · [Medians](medians.csv) · [Run configuration](run.json) · [Startup measurements](startups.json)

The [initial measurements](../m4/) ran one implementation at a time. Clef ASR began consuming substantial CPU midway through that test, so the comparisons above use the interleaved run. Background activity can still affect the interleaved results.

## Reproduce the run

Run these commands from `models/vieneu/`. Use a new output directory to preserve the original results.

```sh
.venv/bin/python tools/benchmark.py --out benchmarks/recheck
.venv/bin/python tools/benchmark.py --startups 5 --out benchmarks/recheck
```

The archived results include the previous Rust build. To include it in a new run, place its binary at `native/target/release/before-stream` and add `--engines current previous no_ane onnx onnx_turbo` to the first command.
