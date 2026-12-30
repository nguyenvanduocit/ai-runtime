# Working in AI Runtime

Use this checkout as the source of truth. Start in the repository root, even if the session originally opened a separate Clef, ASR or VieNeu checkout. Read the owning model's README and check both staged and unstaged changes before editing. Preserve other sessions' work.

- Work on one model at a time under `models/clef`, `models/tinyasr` or `models/vieneu`. Coordinate with the current owner before changing a shared file or editing another session's model.
- Keep inference, native kernels, quantization, buffers, data layout, device scheduling, model setup and dependency locks with their model. Each model must still build independently. Avoid cross-model source imports. An optional process bridge may connect two installed engines.
- On a Mac, support only M4 and later. Do not add fallbacks for older Apple chips. Clef also supports Windows with NVIDIA CUDA.
- The common surface is `air`, `cli/`, `gateway/`, `tools/`, `justfile`, and the benchmark report format. Share implementation only when real consumers require the same behavior and tests cover them. Do not force the same backend flags or metrics on all engines.
- Use `just build MODEL`, `just test MODEL`, `just lint MODEL` and, when assets are present, `just verify MODEL`. Run `just verify all` for gateway or integration changes on an equipped Mac. Keep correct fallback behavior and exercise changed paths with regression tests.
- Run performance experiments only when requested. Use `./air bench MODEL` so all checkouts of this account take the same lock. Do not run GPU tests, other GPU workloads or raw timing scripts alongside a benchmark. Include the command, revision, device, precision, input, cache state and any competing load when reporting numbers.
- Generated results belong in `benchmarks/runs/`. Publish only reviewed data. Keep weights, compiled assets, user audio, personal host configuration, credentials and environments out of Git. No commit, push or service deployment without user authorization.
