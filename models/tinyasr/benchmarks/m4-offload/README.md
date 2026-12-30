# TinyASR · Apple M4 · 30 December 2026

For WAV batches, Hybrid with the default CPU decoder and VAD was fastest. Sending both stages to Metal lowered cumulative CPU time by 36% and took 2.10 times as long per pair.

The [per-process timings](timings.csv) include all 330 measured pairs. The [run metadata](runs.csv) records the revision and load samples for each comparison.

The three paired runs alternate the same executable with and without the extra Metal stages. In each pair, `before-hybrid` is the control with both stages on CPU. The final five rows compare devices without additional offload.

| Run | Configuration | Warm pair (ms) | Speed vs. real time | CPU per 12 WAVs (ms) | First line from launch (ms) |
|---|---|---:|---:|---:|---:|
| `vad` | hybrid | 46.41 | 132.7× | 251.4 | 108.40 |
| `vad` | before-hybrid | 44.84 | 137.4× | 266.6 | 105.01 |
| `decoder` | hybrid | 93.32 | 66.0× | 185.9 | 136.85 |
| `decoder` | before-hybrid | 44.92 | 137.1× | 267.0 | 105.06 |
| `both` | hybrid | 94.32 | 65.3× | 170.3 | 140.14 |
| `both` | before-hybrid | 44.83 | 137.4× | 266.0 | 104.46 |
| `none` | cpu | 74.07 | 83.2× | 1709.9 | 68.60 |
| `none` | metal | 68.72 | 89.6× | 1434.8 | 125.52 |
| `none` | ane | 63.91 | 96.4× | 1437.2 | 122.13 |
| `none` | gpu | 48.72 | 126.4× | 305.0 | 119.10 |
| `none` | hybrid | 45.06 | 136.7× | 270.8 | 105.86 |

## Measurement conditions

- Apple M4, macOS 26.5.2 arm64. The first job recorded the staged integration on 9ca3cffe. The next three recorded 8018242. The release binary stayed identical across all jobs. SHA-256 was `001e0758ffbe8afe8dd4f16985028d728dcc7c84572cf23772f5142af9177d07`.
- Vietnamese INT4, Core ML FP16 where enabled. The Metal encoder unpacks to FP16 with FP32 accumulation. Metal VAD and TDT use FP32. Beam 4, two workers for GPU and Hybrid, four otherwise.
- VieNeu Mai Anh (3.28 s) and Hải Đăng (2.88 s), 48 kHz mono PCM16. Six processes per setting, each processing six pairs. Warm time is the median of 30 pairs after excluding the first pair of each process. CPU is median cumulative user and system time including load and all 12 WAVs. OS file caches were left intact.
- All transcript checks passed with punctuation and case ignored. No CPU fallback was reported. Results describe offline throughput on two synthetic clips.
- The shared air lock serialized jobs. Each invocation followed 11 samples one second apart with GPU at 0% and CPU at least 83% idle. No thermal warnings or monitored Clef or VieNeu processes were seen during the runs. Two seconds after the three paired jobs, GPU readings were 54–60%. Brief or unrelated activity cannot be excluded. All rounds are included.

## Reproduce the measurements

Run from the repository root on a provisioned Mac. The baseline path resolves from the TinyASR directory. Before each invocation, wait for the GPU to be idle for ten seconds. The benchmark lock serializes jobs started through `air`. Check for other GPU work separately.

```sh
./air bench tinyasr --wav-only --devices hybrid --offload vad --baseline target/release/clef-asr
./air bench tinyasr --wav-only --devices hybrid --offload decoder --baseline target/release/clef-asr
./air bench tinyasr --wav-only --devices hybrid --offload both --baseline target/release/clef-asr
./air bench tinyasr --wav-only
```

In `timings.csv`, each row represents one process. Both `load_ms` and `first_ms` start at process launch. The first ends when the program opens the first WAV, the second when it returns the first line. Each `warm_*_ms` column covers one subsequent pair. Group by run and configuration and take the median across all five warm columns and six rounds to reproduce the warm pair result.
