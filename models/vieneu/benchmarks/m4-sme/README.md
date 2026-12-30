# VieNeu on the M4 matrix unit

Mac mini M4 · 16 GiB · macOS 26.5.2 · December 30, 2026 · Hải Đăng · seed 42 · commit `9ae8759`

Three builds took the same requests in turn, each with its model loaded:

| Build | What it is |
|---|---|
| `current` | Commit `9ae8759`. CPU projections run on the matrix unit (SME2) |
| `previous` | Commit `145399e`. Same engine with NEON projections |
| `onnx` | VieNeu's own Python and ONNX engine |

Between `previous` and `current`, two things changed: the matrix unit and a shorter end-of-speech check. This run does not separate them. In a separate paired run on this Mac, the end-of-speech check saved 6 ms on the medium prompt and 16 ms on the long one.

## A new sentence

Medians of five rounds. The prompt differs from the preceding request.

| Prompt | ONNX, whole clip | NEON | Now | Now against real time | First 160 ms, NEON | First 160 ms, now |
|---|---:|---:|---:|---:|---:|---:|
| Short | 212.7 ms | 110.3 ms | 89.5 ms | 17.9× | 31.4 ms | 29.2 ms |
| Medium | 610.7 ms | 305.8 ms | 238.5 ms | 20.8× | 38.6 ms | 35.8 ms |
| Long | 1,053.1 ms | 566.1 ms | 433.0 ms | 21.1× | 48.1 ms | 46.8 ms |

All 15 current requests returned the first block in under 100 ms. The slowest took 88.1 ms.

ONNX draws different codes, so its clips last 1.68, 4.96 and 8.80 s against 1.60, 4.96 and 9.12 s. Its first block holds 320 ms of audio, twice as much, and took 61.5, 84.6 and 90.7 ms.

## The same sentence again

| Prompt | First 160 ms | Whole clip | Whole clip, `--no-speculate` |
|---|---:|---:|---:|
| Short | 8.9 ms | 65.4 ms | 68.0 ms |
| Medium | 9.3 ms | 204.8 ms | 210.3 ms |
| Long | 9.7 ms | 385.7 ms | 393.6 ms |

## Memory, CPU and startup

| | ONNX | NEON | Now |
|---|---:|---:|---:|
| Peak RSS for the whole run | 897 MiB | 292 MiB | 299 MiB |
| CPU cores used, medium prompt | 2.18 | 2.34 | 1.41 |
| Launch to first sound, same executable again | | 91 ms | 93 ms |

Startup medians cover eight launches per build, without the first. The first launch of a fresh copy took 385 ms for NEON and 404 ms now, one trial each.

## Is the sound the same?

NEON and the current build produced identical PCM hashes for all three prompts in every mode. Separately, 400 clips across all 25 voices (1,090 s of audio) were byte-identical before and after the matrix unit, and 150 clips before and after the end-of-speech change.

## Conditions

- Release builds. The working tree held documentation changes only.
- GPU utilization read 0% and the CPU was at least 93% idle just before each run. Load was not monitored during the runs, and other apps and coding sessions were open.
- Timing starts at the Unix socket connection and ends at the complete first block or the end packet. It excludes file writes and playback.

## Reproduce

Build `145399e` first and copy its executable to `models/vieneu/native/target/release/before-sme`. Then build the current commit and run from the repository root:

```sh
./air bench vieneu --engines current previous onnx --paired --rounds 5 --profile \
  --baseline native/target/release/before-sme
./air bench vieneu --startups 9 --paired --reuse-executable \
  --baseline native/target/release/before-sme
```

## Files

[All requests](raw.csv) · [Medians](medians.csv) · [Time per stage](stages.csv) · [Prompts and configuration](run.json) · [Startups, now](startups.json) · [Startups, NEON](previous-startups.json)
