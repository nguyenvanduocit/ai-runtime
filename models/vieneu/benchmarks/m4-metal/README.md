# One Metal submission for a Vietnamese speech prompt

Mac mini M4 · 16 GiB · macOS 26.5.2 · December 30, 2026 · Hải Đăng · seed 42

The baseline is the Rust binary saved before the Metal graph changes at `9ca3cff`. Both builds ran as resident processes on the same Mac. Each received five rounds of the same three prompts in three modes, for **90 requests**. A separate experiment alternated five fresh process launches per build.

![First audio and total time with and without the Metal graph and prompt cache](../../../../docs/figures/tts.svg)

## Time to first audio

Each cell reports the median time to receive the first 160 ms of PCM on a local Unix socket. A new prompt differs from the preceding request. A repeat immediately follows the same prompt in the same voice.

| Prompt | New, before | New, now | Repeat, before | Repeat, now |
|---|---:|---:|---:|---:|
| Short | 58.6 ms | 34.4 ms | 63.6 ms | 10.1 ms |
| Medium | 93.3 ms | 39.8 ms | 90.1 ms | 10.8 ms |
| Long | 97.4 ms | 54.9 ms | 159.5 ms | 11.6 ms |

The new build delivered 14 of 15 changed prompts in under 100 ms. The slowest took 120.8 ms. Launch to first PCM for a medium prompt fell from 584.3 ms to 450.1 ms across the separate startup trials. The OS could retain file pages between launches.

## Full clip with a changed prompt

| Prompt | Audio before → now | Completion before → now | Throughput before → now |
|---|---:|---:|---:|
| Short | 1.68 → 1.60 s | 161 → 151 ms | 10.44 → 10.60× |
| Medium | 5.12 → 4.96 s | 443 → 345 ms | 11.57 → 14.39× |
| Long | 9.28 → 9.12 s | 799 → 671 ms | 11.62 → 13.59× |

On the repeated medium prompt, the new build finished in 288.4 ms with speculation and 310.9 ms without it. Both modes reuse the prompt cache. Peak process RSS for the entire run was 303.3 MiB before and 291.1 MiB after.

**Output changed across builds.** Metal reductions can change rounding, subsequent INT8 ranges, sampled codes and clip lengths. The PCM hash changed for all three prompts across builds. Within each build, each prompt had a single hash across all 15 requests, including speculation on and off. This checks repeatability. It does not measure pronunciation or naturalness.

The runner alternates build order and rotates prompt order. The timings include text processing, model execution and local PCM transfer. They exclude client startup, WAV writes, network transport and playback. Background load varied. All trials are included. The comparison combines the Metal graph, RoPE table, prompt reuse and initialization changes.

[Raw requests](raw.csv) · [Medians](medians.csv) · [Inputs and binary hashes](run.json) · [Baseline launches](previous-startups.json) · [New launches](startups.json) · [Earlier ONNX comparison](../m4-interleaved/)

## Reproduce

From `models/vieneu/`, place the baseline executable at `native/target/release/before-stream` and the new build at `native/target/release/vieneu-native`. Keep the weights identical. The runner starts isolated workers and leaves any existing listening socket alone.

```sh
.venv/bin/python tools/benchmark.py --rounds 5 --paired --engines current previous --out benchmarks/recheck
.venv/bin/python tools/benchmark.py --startups 5 --paired --out benchmarks/recheck
```

To isolate the graph on the current build without an older binary, run `.venv/bin/python tools/benchmark.py --paired --engines current legacy --out benchmarks/graph-only`. Both paths still use prompt reuse and the shared RoPE table.
