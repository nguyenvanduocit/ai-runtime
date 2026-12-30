# VieNeu v3 Turbo on Apple Silicon

## First-block latency

![Of 15 M4 requests, 14 returned the first PCM block in under 100 ms. The slowest took 121 ms.](../../docs/figures/latency.svg)

Each dot measures time from the local socket connection to receipt of the first complete PCM block. Each prompt ran five times with the Hải Đăng voice, seed 42 and the model already loaded. The prompt changed between consecutive requests. The orange line marks 100 ms.

**All five short and all five medium requests beat 100 ms.** Four of the five long requests did too. The median first block for the medium prompt took **39.8 ms** with the model loaded, **10.8 ms** on an immediate repeat and **450.1 ms** from a new process. Timing excludes the Cove connection and speaker playback.

[Paired benchmark](benchmarks/m4-metal/) · [90 requests](benchmarks/m4-metal/raw.csv) · [Startup trials](benchmarks/m4-metal/startups.json) · [Earlier ONNX comparison](benchmarks/m4-interleaved/)

The Rust runtime synthesizes Vietnamese speech on the Mac mini with 25 built-in voices. Mai Anh is the default. With `--air`, a MacBook Air receives the audio for playback. Run the commands below on the Mac mini from `ai-runtime/models/vieneu`.

## Quick start

```sh
./speak --start
./speak --status
./speak --air -v "Hải Đăng" "Chào bạn, mình là Hải Đăng."
./speak -v "Hải Đăng" "Chào bạn, hôm nay bạn muốn nghe gì?" -o chao.wav
./speak --voices
./speak --help
./speak --stop
```

Run `./speak --air -v "Hải Đăng"` and type one line at a time for continuous playback. Press Ctrl+D to finish. Use `--seed 123` to vary the delivery. With no streaming flag, the program writes a mono 48 kHz, 16-bit PCM WAV to the path given by `-o`, defaulting to `sample.wav`. It replaces the destination only after successful synthesis.

`--start` loads the model into a shared process that handles requests sequentially over a Unix socket in the private `.runtime` directory. It does not start automatically at boot. Use `--serve` to run in the foreground and see errors. Without a resident process, each command loads the model and exits when done. After updating code or weights, reload with `./speak --stop && ./speak --start`.

### Pipe speech into TinyASR

Run `./speak --stdout-f32 "Chào bạn, hôm nay bạn thế nào?" | ../tinyasr/target/release/clef-asr --final-only --stream 48000` to connect the native engines. Stdout carries headerless mono float32 samples at 48 kHz, converted from the same 16-bit PCM used for WAV files. The command also works with a resident engine. Use this flag separately from `--air` and `-o`.

## Playback over Cove

Connect both Macs to Cove. The Air needs `/usr/bin/nc` and SoX at `/opt/homebrew/bin/play`. Before using `--air`, set `VIENEU_SOURCE_HOST` to the synthesis machine’s Cove name and `VIENEU_AIR_HOST` to the playback machine’s Cove name. With `./speak`, you can also save these names in the local `.cove-hosts` file on one line, separated by a space, source first.

The Rust runtime opens a temporary port on 127.0.0.1 through Cove. In interactive mode, it reuses the connection and player from the first nonempty line until Ctrl+D. After each line, 120 ms of silence flushes the playback buffer. Separate invocations open separate connections.

Only PCM blocks travel over this connection. The player leaves no files on the Air, preserves the volume setting and never replays audio automatically after a disconnect. Use `--air` and `-o` separately.

## Installation

Use an Apple Silicon Mac with macOS 14.4 or later, Xcode Command Line Tools, a Rust toolchain supporting edition 2024 and `File::try_lock`, uv and curl. Run `./setup.sh`. If you already have the Python environment and original weights, you can run `./setup-native.sh` separately.

Initial setup requires internet access. `models.json` pins SHA-256 checksums for [VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) and [MOSS Nano](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX). The installer builds the Rust version of [SEA-G2P](https://github.com/pnnbao97/sea-g2p) from a pinned commit. Python prepares data, packs weights and exports Core ML models.

After setup, Rust runs offline using `models/native.bin`, `models/sea_g2p.bin`, `models/int8/tokenizer.json` and `models/ane/*.mlmodelc`. Keep the directory structure and the executable path `native/target/release/vieneu-native` intact.

## How inference runs on M4

- **Text and sampling.** Rust normalizes Vietnamese text, converts it to phonemes, tokenizes it, runs the transformer and samples codes. Channels within an audio frame depend on one another, so the runtime commits verified codes in order.
- **Prompt processing.** For 16–1,024 initial rows, the [Metal graph](native/metal/prefill.m) reuses a file-backed weight buffer, scratch space and a precomputed RoPE table. One command buffer runs the 12 layers. The [kernels](native/metal/prefill.metal) compute quantization ranges during RMS normalization, unpack Q/K/V during rotation and combine dequantization with residual addition or SwiGLU. The CPU receives the hidden states and all 12 KV caches after completion.
- **Small batches and fallback.** NEON handles fewer than 16 rows, including sequential generation and speculation. Graph setup or execution failure falls back to the earlier per-projection path, which can also use NEON. Set `VIENEU_LEGACY_PREFILL=1` before starting the process for the earlier reduction order. Floating-point differences can change sampled codes and audio length even with the same seed.
- **Startup.** The inference thread initializes the Vietnamese normalization rules while independent workers load Core ML, Metal, the tokenizer and voice presets. The resident process opens its socket after all workers finish. MOSS shares the RoPE lookup table with the backbone.
- **Projection precision.** The [Metal kernel](native/metal/project.metal) stages 64 INT8 values per row in FP16 for each pair of barriers. Every INT8 value fits exactly. Accumulation uses FP32 for at most 1,024 products, whose magnitudes sum to at most 2²⁴. INT32 combines the partial sums. The graph grows its temporary buffers in powers of two from 128 to 1,024 rows and checks for nonfinite values before updating CPU state.
- **MOSS decoding.** MOSS combines 16 input projections, uses Accelerate and retains only the history it needs. The first block holds up to two frames, subsequent blocks up to six. For each full six-frame block, Core ML runs four late-stage feed-forward networks with CPU and Neural Engine enabled. Core ML chooses the actual device. Missing models or failed predictions trigger an Accelerate fallback. Set `VIENEU_NO_ANE=1` at process startup to disable Core ML.
- **Reference paths.** The previous implementation remains available as `./speak-onnx`. Use `./speak --reference` for the original SDK or `./speak --portable` for FP32 tables through Python. Both bypass the Rust process. Numerical differences can change the selected codes and clip length. Only built-in voices are supported.

## Repeated requests and speculative decoding

The resident process remembers the last segment’s voice, complete text token sequence and final hidden row. A full match lets it truncate generated KV rows and skip prompt processing. Generation still uses the requested seed. A partial prefix cannot be reused safely because some INT8 ranges depend on the whole prompt, including the voice reference. Changing the voice or text tokens forces a fresh pass.

The resident process also keeps audio codes for the current and previous segments in memory, up to 300 frames per segment. Switching voices stops reuse of the previous voice’s history. Speculation history stays in memory only. Run `./speak --stop` to end the process.

- **Verify likely continuations.** After generating the first two codes of a frame, the runtime looks for matching prefixes in earlier frames and the voice reference. On a match, NEON processes up to four rows together using the same weights. The main model verifies each code and consumes random draws only for committed codes. On a mismatch, it keeps the corrected code, discards subsequent cached rows and resumes sequential generation. New prompts may yield few matches. Use `--no-speculate` to force sequential code generation.
- **Overlap generation and decoding.** One thread generates codes while another runs MOSS. The queue holds at most two pending blocks to bound memory use when playback slows. Live playback from the resident process also uses a client process to forward PCM.
- **Reuse working memory.** The runtime reuses transformer buffers, quantized matrices, attention history and MOSS scratch space. It reserves capacity before each segment. Allocation tests cover the Rust heap during frame generation and block decoding only. Text normalization, thread setup, queues, Apple libraries and connections can still allocate.

## Compare local builds

From the repository root, save the release executable **before** changing the source. Keep the same weights installed for both builds. Pick a new baseline filename for each comparison.

```sh
(cd models/vieneu/native/target/release && cp -n vieneu-native before-local)
just build vieneu
baseline=native/target/release/before-local
./air bench vieneu --rounds 9 --engines current previous --paired --baseline "$baseline"
./air bench vieneu --startups 9 --reuse-executable --paired --baseline "$baseline"
./air bench vieneu --startups 5 --paired --baseline "$baseline"
```

The benchmark interprets relative baseline paths from `models/vieneu/`. All three commands write separate reports under `benchmarks/runs/vieneu/`.

- **Resident.** Compare changed prompts, immediate repeats and repeats with speculation disabled. Check PCM hashes before comparing latencies.
- **Relaunch.** With `--reuse-executable`, the first launch of each build uses a fresh copy. Filter the startup JSON on `reused_executable: true` to measure subsequent launches from the same file. Each trial starts a new process with empty prompt and draft caches. The printed median includes the first launch.
- **Fresh copy.** Without that flag each trial starts a new executable copy. macOS launch checks can affect these times. The OS may retain file pages in both experiments.

## Tests

Run the Rust checks from the repository root. Wait for any active benchmark to finish before running GPU tests.

```sh
just build vieneu
just lint vieneu
just test vieneu
```

With model assets installed, run the Python tests and generate ONNX reference data before the full verification step. Start at the repository root.

```sh
(cd models/vieneu && HF_HUB_OFFLINE=1 .venv/bin/python -m unittest -v)
(cd models/vieneu && HF_HUB_OFFLINE=1 .venv/bin/python tools/reference.py)
just verify vieneu
```

The tests compare Metal with NEON, transformer output with ONNX and MOSS waveforms for identical code sequences. Speculation tests compare codes and audio samples across sequential generation, repeated prompts and deliberately incorrect guesses. Other tests cover slow playback, interruptions and Rust allocations in the inner loops. The results apply only to the tested inputs. See the [M4 benchmark report](benchmarks/m4-metal/README.md).

To test process startup and shutdown, run `./models/vieneu/tools/check-resident.sh` from the repository root with no active session. It also checks that a request with an invalid voice name leaves the destination file intact.
