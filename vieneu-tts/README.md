# VieNeu v3 Turbo on Apple Silicon

## First-block latency

![Of 15 M4 requests, nine returned the first PCM block in under 100 ms. The slowest took 217 ms.](../docs/figures/latency.svg)

Each dot measures time from the local socket connection to receipt of the first complete PCM block. Each prompt ran five times with the Hải Đăng voice, seed 42 and the model already loaded. The prompt changed between consecutive requests. The orange line marks 100 ms.

**All five short requests beat 100 ms, compared with three medium requests and one long request.** Starting a new process for the medium prompt raised the median time to first audio to 426 ms. Timing excludes the Cove connection and speaker playback.

[Per-request CSV](benchmarks/m4-interleaved/raw.csv) · [Five process launches](benchmarks/m4-interleaved/startups.json) · [ONNX vs. Rust](../README.md#vieneu)

The Rust runtime synthesizes Vietnamese speech on the Mac mini with 25 built-in voices. Mai Anh is the default. With `--air`, a MacBook Air receives the audio for playback. Run the commands below on the Mac mini from `ai-runtime/vieneu-tts`.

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

Run `./speak --air -v "Hải Đăng"` and type one line at a time for continuous playback. Press Ctrl+D to finish. Use `--seed 123` to vary the delivery. Without `--air`, the program writes a mono 48 kHz, 16-bit PCM WAV to the path given by `-o`, defaulting to `sample.wav`. It replaces the destination only after successful synthesis.

`--start` loads the model into a shared process that handles requests sequentially over a Unix socket in the private `.runtime` directory. It does not start automatically at boot. Use `--serve` to run in the foreground and see errors. Without a resident process, each command loads the model and exits when done. After updating code or weights, reload with `./speak --stop && ./speak --start`.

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
- **Metal and NEON.** Metal handles multi-row INT8 projections during input processing. Page-aligned weights can share file-mapped memory. NEON handles small matrices and provides a fallback when Metal is unavailable. The runtime fuses Q/K/V and gate/up projections that share inputs. It stores audio codebooks in BF16 after verifying that conversion is lossless.
- **MOSS decoding.** MOSS combines 16 input projections, uses Accelerate and retains only the history it needs. The first block holds up to two frames, subsequent blocks up to six. For each full six-frame block, Core ML runs four late-stage feed-forward networks with CPU and Neural Engine enabled. Core ML chooses the actual device. Missing models or failed predictions trigger an Accelerate fallback. Set `VIENEU_NO_ANE=1` at process startup to disable Core ML.
- **Reference paths.** The previous implementation remains available as `./speak-onnx`. Use `./speak --reference` for the original SDK or `./speak --portable` for FP32 tables through Python. Both bypass the Rust process. Numerical differences can change the selected codes and clip length. Only built-in voices are supported.

## Repeated requests and speculative decoding

The resident process keeps audio codes for the current and previous segments in memory, up to 300 frames per segment. Switching voices stops reuse of the previous voice’s history. Speculation history stays in memory only. Run `./speak --stop` to end the process.

- **Verify likely continuations.** After generating the first two codes of a frame, the runtime looks for matching prefixes in earlier frames and the voice reference. On a match, NEON processes up to four rows together using the same weights. The main model verifies each code and consumes random draws only for committed codes. On a mismatch, it keeps the corrected code, discards subsequent cached rows and resumes sequential generation. New prompts may yield few matches. Use `--no-speculate` to force sequential code generation.
- **Overlap generation and decoding.** One thread generates codes while another runs MOSS. The queue holds at most two pending blocks to bound memory use when playback slows. Live playback from the resident process also uses a client process to forward PCM.
- **Reuse working memory.** The runtime reuses transformer buffers, quantized matrices, attention history and MOSS scratch space. It reserves capacity before each segment. Allocation tests cover the Rust heap during frame generation and block decoding only. Text normalization, thread setup, queues, Apple libraries and connections can still allocate.

## Tests

```sh
cargo test --release --locked
HF_HUB_OFFLINE=1 .venv/bin/python -m unittest -v
HF_HUB_OFFLINE=1 .venv/bin/python tools/reference.py
cargo test --manifest-path native/Cargo.toml --release --locked -- --include-ignored --nocapture
```

The tests compare Metal with NEON, transformer output with ONNX and MOSS waveforms for identical code sequences. Speculation tests compare codes and audio samples across sequential generation, repeated prompts and deliberately incorrect guesses. Other tests cover slow playback, interruptions and Rust allocations in the inner loops. The results apply only to the tested inputs. See the [M4 benchmark report](benchmarks/m4-interleaved/README.md).

To test process startup and shutdown, run `./tools/check-resident.sh` with no active session. It also checks that a request with an invalid voice name leaves the destination file intact.
