# TinyASR on the M4 matrix unit

Mac mini M4 · 16 GiB · macOS 26.5.2 · December 30, 2026 · beam width four · commit `9ae8759`

Each process transcribed 36 WAVs with 110.9 s of audio: the [two example files](../../examples/) 18 times. Medians of six rounds in new processes.

## With and without the matrix unit

| Device | Threads | 36 files, NEON → now | First line, NEON → now | Loaded pair, NEON → now | CPU time, NEON → now |
|---|---:|---:|---:|---:|---:|
| `cpu` | 4 | 1,370 → 1,054 ms | 68.9 → 58.1 ms | 75.1 → 57.5 ms | 5,006 → 3,687 ms |
| `metal` | 4 | 1,318 → 1,150 ms | 123.1 → 120.0 ms | 69.7 → 60.1 ms | 4,092 → 3,372 ms |
| `ane` | 4 | 1,292 → 1,091 ms | 126.2 → 118.0 ms | 67.2 → 56.1 ms | 4,344 → 3,480 ms |
| `gpu` | 3 | 571 → 554 ms | 124.4 → 121.9 ms | 27.9 → 27.0 ms | 540 → 445 ms |
| `hybrid` | 3 | 529 → 518 ms | 112.0 → 108.2 ms | 25.4 → 24.8 ms | 502 → 407 ms |

NEON is the TinyASR source of `145399e`, the same engine before the matrix unit.

## Against the original library

A separate run on the CPU with four threads on both sides.

| Build | 36 files | First line | Loaded pair | CPU time |
|---|---:|---:|---:|---:|
| Original, `c2e03f2` | 1,535 ms | 129.6 ms | 81.0 ms | 5,404 ms |
| Now | 1,052 ms | 56.5 ms | 57.4 ms | 3,686 ms |

The original library uses one thread by default. The [earlier comparison](../m4-upstream/) covers that case.

## What each column means

- **36 files.** Process launch to the last result line.
- **First line.** Process launch to the first result line, for the 3.28 s Mai Anh file.
- **Loaded pair.** Average time per pair of files after the model has loaded.
- **CPU time.** User and system time of the process for the whole batch, including startup.

The benchmark also prints `warm_pair`. Files overlap in `gpu` and `hybrid` modes and result lines arrive together, so that number overstates the gain there. This report leaves it out.

## Conditions

- Release builds. The working tree held documentation changes only.
- GPU utilization read 0% and the CPU was at least 88% idle just before each run. Load was not monitored during the runs, and other apps and coding sessions were open.
- The script checks each transcript against the original text, ignoring punctuation and case. The two voices are synthetic, so this says nothing about accuracy on real speech.
- Separately, JSON output was identical before and after the matrix unit on 112 clips in every device mode and on 28 streamed clips.

## Reproduce

Build `145399e` first and put its executable at `models/tinyasr/target/before-sme/clef-asr`, next to a link to `models`. The [baseline builder](../m4-upstream/build-baseline.py) makes the original library. Then run from the repository root:

```sh
./air bench tinyasr --wav-only --devices cpu metal ane gpu hybrid --pairs 17 \
  --baseline target/before-sme/clef-asr
./air bench tinyasr --wav-only --devices cpu --threads 4 --pairs 17 \
  --baseline target/upstream-c2e03f2/target/release/clef-asr
```

[All timings](timings.csv)
