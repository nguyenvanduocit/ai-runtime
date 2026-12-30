# Running benchmarks

Use `./air bench clef`, `./air bench tinyasr --wav-only --devices hybrid --offload vad`, or `./air bench vieneu --engines current`. Use `./air bench all` to run sequentially on a provisioned Mac. These commands and `just bench` use a per-user OS lock across checkouts. A second attempt fails immediately. The lock cannot detect unrelated GPU activity or scripts launched outside the runner.

Each invocation creates `benchmarks/runs/<model>/<UTC timestamp>/`. The directory contains the engine's original output plus `report.json` with the model, arguments, timestamp, platform, Git state when available, and selected medians in milliseconds. Use `./air bench compare DIR1 DIR2` with two matching report directories. The delta is the second median minus the first. Check the raw reports for input, device and thermal differences before interpreting it.

Clef reports cache-cleared and prefix-reused requests separately. TinyASR reports a warm pair of recordings per configuration. VieNeu separates first audio from total synthesis time. Do not compare unlike tasks. [Published data](../docs/) is maintained separately.
