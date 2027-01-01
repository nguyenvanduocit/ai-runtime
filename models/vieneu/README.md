# VieNeu: Vietnamese text to speech

VieNeu v3 Turbo turns Vietnamese text into 48 kHz speech with 25 built-in voices. It runs offline on a Mac with an **M4 chip or later**, and [on the processor alone](#linux-windows-android-and-ios-cpu-only) on Linux, Windows, Android and iOS.

![Time to generate a whole clip. Short: 213 ms with the original ONNX engine, 110 ms with the earlier Rust build, 89 ms now. Medium: 611, 306 and 238 ms. Long: 1053, 566 and 433 ms.](../../docs/figures/tts.svg)

| Prompt changed, model loaded | Short, 1.6 s | Medium, 5.0 s | Long, 9.1 s |
|---|---:|---:|---:|
| First 160 ms of sound | 29 ms | 36 ms | 47 ms |
| Whole clip | 89 ms | 238 ms | 433 ms |
| Speed against real time | 17.9× | 20.8× | 21.1× |
| Whole clip, original ONNX engine | 213 ms | 611 ms | 1,053 ms |

Medians on a Mac mini M4 at commit `9ae8759`. Peak memory was 299 MiB against 897 MiB for ONNX. [Full report](benchmarks/m4-sme/)

[Quick start](#quick-start) · [In a Rust app](#in-a-rust-app) · [Installation](#installation) · [Other systems](#linux-windows-android-and-ios-cpu-only) · [First-block latency](#first-block-latency) · [How it works](#how-inference-runs-on-m4) · [Where the time goes](#where-the-time-goes) · [Tests](#tests)

## Quick start

After [installation](#installation), run these commands from `models/vieneu/`. Mai Anh is the default voice.

```sh
./speak -v "Hải Đăng" "Chào bạn, hôm nay bạn muốn nghe gì?" -o chao.wav
./speak --voices
```

That writes a mono 48 kHz, 16-bit PCM WAV to the path given by `-o`, defaulting to `sample.wav`. It replaces the destination only after successful synthesis. Use `--seed 123` to vary the delivery.

### In a Rust app

The `vieneu` crate in `native/` speaks inside your own program and needs no resident process. It returns blocks of samples as they are ready and stops when you drop the iterator. [How to embed it](../../docs/embedding.md)

### Keep the model loaded

Without a resident process, each command loads the model and exits when done. For many requests, load it once:

```sh
./speak --start
./speak --status
./speak --stop
```

`--start` loads the model into a shared process that handles requests sequentially over a Unix socket in the private `.runtime` directory. It does not start automatically at boot. A command with `--models` or `--threads` loads its own engine instead of using the process, and `--start` with either is an error while one runs. Use `--serve` to run in the foreground and see errors. After updating code or weights, reload with `./speak --stop && ./speak --start`.

### Pipe speech into TinyASR

Run `./speak --stdout-f32 "Chào bạn, hôm nay bạn thế nào?" | ../tinyasr/target/release/clef-asr --final-only --stream 48000` to connect the native engines. Stdout carries headerless mono float32 samples at 48 kHz, converted from the same 16-bit PCM used for WAV files. The command also works with a resident engine. Use this flag separately from `--air` and `-o`.

## Installation

For the Mac engine, use a Mac with an M4 chip or later, Xcode Command Line Tools, a Rust toolchain supporting edition 2024 and `File::try_lock`, uv and curl. Run `./setup.sh`. If you already have the Python environment and original weights, you can run `./setup-native.sh` separately.

Initial setup requires internet access. `models.json` pins SHA-256 checksums for [VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) and [MOSS Nano](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX). Cargo builds the Rust version of [SEA-G2P](https://github.com/pnnbao97/sea-g2p) from a pinned commit. Python prepares data, packs weights and exports Core ML models.

After setup, Rust runs offline using `models/native.bin`, `models/sea_g2p.bin`, `models/int8/tokenizer.json` and `models/ane/*.mlmodelc`. Keep the directory structure. The `speak` command also expects the executable at `native/target/release/vieneu-native`.

### Windows with an NVIDIA GPU

`cuda/` is a separate engine for Windows x64 and a GPU of the RTX 40 series or later. It runs the FP32 backbone in FP16, the acoustic layer with its published INT8 weights and MOSS in FP32. It needs about 0.5 GB of video memory. Setup needs Visual Studio Build Tools, Rust, uv, and a CUDA 13 toolkit and libclang given by `CUDA_TOOLKIT_PATH` and `LIBCLANG_PATH`. Run these commands in a Developer PowerShell for x64:

```powershell
./setup-cuda.ps1
cuda/target/release/vieneu-cuda.exe -v "Hải Đăng" -o chao.wav "Chào bạn, hôm nay bạn muốn nghe gì?"
```

The GPU produces two frames of 80 ms, then blocks of six, without waiting for the CPU inside a block. Sampling runs on the GPU as well. One recorded CUDA graph per frame replaces about two hundred launches, which keeps a game on the same GPU from interrupting every one of them. The engine speaks one request at a time.

`--serve` loads the model once and reads lines aloud on the default sound device. Lines wait in a queue, and urgent ones go before the others. A line that comes again plays from memory.

```powershell
cuda/target/release/vieneu-cuda.exe --serve
cuda/target/release/vieneu-cuda.exe --say "Có đồ quý vừa rơi."
cuda/target/release/vieneu-cuda.exe --say --urgent "Máu thấp, lùi lại!"
cuda/target/release/vieneu-cuda.exe --stop
```

Programs send the same requests as lines of JSON to port 47812, which only accepts connections from this computer. `cuda/src/server.rs` lists them.

To check it, record the reference first. The tests compare all three networks with the published graphs in FP32, and the sampled codes must be equal.

```powershell
$env:PYTHONUTF8 = 1
.venv/Scripts/python.exe tools/cuda_reference.py
cd cuda
cargo test --release --locked -- --include-ignored --test-threads=1
```

## Linux, Windows, Android and iOS (CPU only)

The `vieneu` crate also runs on the processor alone: x86-64 Linux and Windows, arm64 Linux and Android, and iOS. It builds like any Rust crate, without build flags or a GPU, and picks its kernels when it starts:

| Processor | INT8 backbone and acoustic layer | Float decoder |
|---|---|---|
| x86-64 | SSE2, AVX2, AVX-VNNI, AVX-512 VNNI | SSE2, AVX2 with FMA, AVX-512 |
| arm64 | NEON, dotprod, SME2 | NEON, SME2 |

INT8 sums are exact on every level. Float results differ slightly between instruction sets, so the same seed can give different codes and a different clip length on another device. `VIENEU_CPU=neon` (or `sse2`, `avx2` and so on) holds the engine to a lower level for a comparison.

The engine reads three files, about 250 MB together, which are the same on every system: `native.bin`, `sea_g2p.bin` and `int8/tokenizer.json`. On Linux, with uv, curl and Rust installed, `./setup.sh` makes them and builds the program. On Windows, in PowerShell, with uv and Rust installed:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --no-deps -r requirements.txt
.venv/Scripts/python.exe tools/model_files.py
cargo build --release --locked --manifest-path native/Cargo.toml --target-dir native/target
native/target/release/vieneu-native.exe --models models -v "Hải Đăng" -o chao.wav "Chào bạn, hôm nay bạn thế nào?"
```

For a phone, make the files on a computer and put them in the app. The resident mode (`--start`, `--serve`) needs Unix sockets, so it is not on Windows.

By default the engine takes the fast cores of the device, at most four on ARM and eight on x86-64, and four cores on an iPhone. Set another count with `--threads N` or `Config { threads }`. Generation and decoding are always two threads, so 1 behaves like 2. The weights are mapped read-only.

### Speed

Medians with the model loaded, for sentences of about 1.5, 5 and 8 seconds of speech (short / medium / long). ONNX is the original SDK on the CPU. Time it yourself with `cargo run --release --manifest-path native/Cargo.toml --example bench -- "$PWD/models"`.

| Host and engine | Threads | First sound, ms | Whole clip, ms | Speed against real time | Peak memory |
|---|---:|---:|---:|---:|---:|
| M4, SME2 | 4 | 48 / 79 / 106 | 108 / 316 / 532 | 14× / 16× / 16× | 290 MiB |
| M4, dotprod | 4 | 52 / 81 / 107 | 118 / 360 / 619 | 13× / 14× / 13× | 290 MiB |
| M4, dotprod | 2 | 94 / 155 / 216 | 206 / 577 / 989 | 7.4× / 8.6× / 8.3× | 290 MiB |
| M4, ONNX | 4 | 83 / 109 / 132 | 273 / 760 / 1,367 | 6.2× / 6.5× / 6.4× | 900 MiB |
| iPhone 16e (A18), SME2 | 4 | 124 / 184 / 269 | 295 / 866 / 1,513 | 5.2× / 5.7× / 5.4× | 287 MiB |
| iPhone 16e (A18), SME2 | 2 | 178 / 258 / 358 | 348 / 956 / 1,640 | 4.4× / 5.2× / 5.0× | 287 MiB |
| M1, Linux | 4 | 67 / 103 / 140 | 157 / 471 / 817 | 9.2× / 11× / 11× | 290 MiB |
| M1, Linux | 2 | 113 / 187 / 257 | 244 / 697 / 1,197 | 5.9× / 7.2× / 7.2× | 290 MiB |
| M1, Linux, ONNX | 4 | 410 / 438 / 547 | 1,643 / 4,876 / 8,982 | 1.0× / 1.1× / 1.0× | 700 MiB |
| M1, Android emulator | 4 | 74 / 113 / 151 | 169 / 497 / 854 | 8.5× / 10× / 10× | 290 MiB |
| M1, Android emulator | 2 | 113 / 188 / 262 | 247 / 709 / 1,218 | 5.8× / 7.0× / 7.0× | 290 MiB |
| Xeon E5-2699 v4, Windows, AVX2 | 8 | 188 / 295 / 391 | 370 / 1,062 / 1,796 | 4.1× / 4.7× / 4.6× | 280 MiB |
| Xeon E5-2699 v4, Windows, AVX2 | 4 | 291 / 467 / 632 | 533 / 1,446 / 2,406 | 2.9× / 3.5× / 3.5× | 280 MiB |
| Xeon, Windows, ONNX | 8 | 321 / 370 / 424 | 1,277 / 3,756 / 6,683 | 1.3× / 1.4× / 1.4× | 700–820 MiB |

The M4 and the Xeon were in use for other work during these runs. The Xeon is an old two-socket server processor. The iPhone was warm from earlier runs, which slows it down; the numbers are medians of four launches with two rounds each. No Android phone, no x86-64 Linux machine and no AVX-512 processor has been timed.

### Speech

`tools/listen.py` judged 42 clips of each system against ONNX, whose word error rate was 1.4%:

| Clips from | Word error rate | Largest change of one frequency band |
|---|---:|---:|
| M4, at the NEON, dotprod and SME2 levels | 0.7% | 1.9 dB |
| M1, Linux and Android emulator, identical files | 0.2% | 2.0 dB |
| Windows, AVX2 | 1.1% | 2.0 dB |

The SSE2, AVX-VNNI and AVX-512 levels passed the kernel and model tests under emulators, but their speech was not judged.

## Playback over Cove

With `--air`, a MacBook Air plays the audio that the Mac mini generates.

```sh
./speak --air -v "Hải Đăng" "Chào bạn, mình là Hải Đăng."
```

Run `./speak --air -v "Hải Đăng"` and type one line at a time for continuous playback. Press Ctrl+D to finish.

Connect both Macs to Cove. The Air needs `/usr/bin/nc` and SoX at `/opt/homebrew/bin/play`. Before using `--air`, set `VIENEU_SOURCE_HOST` to the synthesis machine’s Cove name and `VIENEU_AIR_HOST` to the playback machine’s Cove name. With `./speak`, you can also save these names in the local `.cove-hosts` file on one line, separated by a space, source first.

The Rust runtime opens a temporary port on 127.0.0.1 through Cove. In interactive mode, it reuses the connection and player from the first nonempty line until Ctrl+D. After each line, 120 ms of silence flushes the playback buffer. Separate invocations open separate connections.

Only PCM blocks travel over this connection. The player leaves no files on the Air, preserves the volume setting and never replays audio automatically after a disconnect. Use `--air` and `-o` separately.

## First-block latency

![All 15 M4 requests returned the first PCM block in under 100 ms. The slowest took 88 ms.](../../docs/figures/latency.svg)

Each dot measures time from the local socket connection to receipt of the first complete PCM block. Each prompt ran five times with the Hải Đăng voice, seed 42 and the model already loaded. The prompt changed between consecutive requests. The orange line marks 100 ms.

**All 15 requests beat 100 ms.** The slowest took 88 ms.

| How the medium prompt starts | First sound |
|---|---:|
| Same sentence again, model loaded | 9 ms |
| New sentence, model loaded | 36 ms |
| New process, executable already checked by macOS | 93 ms |
| New process, first launch of a fresh executable | about 0.4 s |

Timing excludes the Cove connection and speaker playback. [All requests](benchmarks/m4-sme/raw.csv) · [Startup trials](benchmarks/m4-sme/startups.json)

## How inference runs on M4

![One thread generates audio codes while a second decodes them to 48 kHz PCM with MOSS. The queue holds up to two blocks.](../../docs/figures/pipeline.svg)

The GPU reads the whole prompt once. The CPU's matrix unit then generates the audio codes frame by frame, while a second thread turns finished frames into sound.

- **Text and sampling.** Rust normalizes Vietnamese text, converts it to phonemes, tokenizes it, runs the transformer and samples codes. Channels within an audio frame depend on one another, so the runtime commits verified codes in order.
- **Prompt processing.** For 16–1,024 initial rows, the [Metal graph](native/metal/prefill.m) reuses a file-backed weight buffer, scratch space and a precomputed RoPE table. One command buffer runs the 12 layers. The [kernels](native/metal/prefill.metal) compute quantization ranges during RMS normalization, unpack Q/K/V during rotation and combine dequantization with residual addition or SwiGLU. The CPU receives the hidden states and all 12 KV caches after completion.
- **Small batches and fallback.** The [matrix unit kernels](native/sme.c) (SME2) handle fewer than 16 rows, including sequential generation and speculation. One thread runs them. The backbone weights stream from memory at the bandwidth limit, so it reads the mapped file directly. The acoustic layer fits in the cache and uses a regrouped copy of its 7 MB of weights. Every sum is an exact INT32, so the audio is identical to the earlier NEON build. Graph setup or execution failure falls back to the earlier per-projection path. Set `VIENEU_LEGACY_PREFILL=1` before starting the process for the earlier reduction order. Floating-point differences can change sampled codes and audio length even with the same seed.
- **Startup.** The inference thread initializes the Vietnamese normalization rules while independent workers load Core ML, Metal, the tokenizer and voice presets. The resident process opens its socket after all workers finish. MOSS shares the RoPE lookup table with the backbone.
- **Projection precision.** The [Metal kernel](native/metal/project.metal) stages 64 INT8 values per row in FP16 for each pair of barriers. Every INT8 value fits exactly. Accumulation uses FP32 for at most 1,024 products, whose magnitudes sum to at most 2²⁴. INT32 combines the partial sums. The graph grows its temporary buffers in powers of two from 128 to 1,024 rows and checks for nonfinite values before updating CPU state.
- **MOSS decoding.** MOSS combines 16 input projections, uses Accelerate and retains only the history it needs. The first block holds up to two frames, subsequent blocks up to six. For each full six-frame block, Core ML runs four late-stage feed-forward networks with CPU and Neural Engine enabled. Core ML chooses the actual device. Missing models or failed predictions trigger an Accelerate fallback. Set `VIENEU_NO_ANE=1` at process startup to disable Core ML.
- **Reference paths.** The previous implementation remains available as `./speak-onnx`. Use `./speak --reference` for the original SDK or `./speak --portable` for FP32 tables through Python. Both bypass the Rust process. Numerical differences can change the selected codes and clip length. Only built-in voices are supported.

## Repeated requests and speculative decoding

The resident process remembers the last segment’s voice, complete text token sequence and final hidden row. A full match lets it truncate generated KV rows and skip prompt processing. Generation still uses the requested seed. A partial prefix cannot be reused safely because some INT8 ranges depend on the whole prompt, including the voice reference. Changing the voice or text tokens forces a fresh pass.

The resident process also keeps audio codes for the current and previous segments in memory, up to 300 frames per segment. Switching voices stops reuse of the previous voice’s history. Speculation history stays in memory only. Run `./speak --stop` to end the process.

- **Verify likely continuations.** After generating the first two codes of a frame, the runtime looks for matching prefixes in earlier frames and the voice reference. On a match, the matrix unit processes up to four rows together using the same weights. The main model verifies each code and consumes random draws only for committed codes. On a mismatch, it keeps the corrected code, discards subsequent cached rows and resumes sequential generation. New prompts may yield few matches. Use `--no-speculate` to force sequential code generation.
- **Overlap generation and decoding.** One thread generates codes while another runs MOSS. The queue holds at most two pending blocks to bound memory use when playback slows. Live playback from the resident process also uses a client process to forward PCM.
- **Reuse working memory.** The runtime reuses transformer buffers, quantized matrices, attention history and MOSS scratch space. It reserves capacity before each segment. Allocation tests cover the Rust heap during frame generation and block decoding only. Text normalization, thread setup, queues, Apple libraries and connections can still allocate.

## Where the time goes

Add `--profile` to print the time spent in each stage as one JSON line on stderr. It works with a resident process and with a single command. `./air bench vieneu --engines current --profile` records the same numbers for every request in `stages.csv` and prints medians. Without the flag, requests skip the stage clock, apart from timing the few Core ML calls.

```sh
./speak --profile -v "Hải Đăng" "Chào bạn, hôm nay bạn thế nào?" -o chao.wav
```

Median milliseconds for a changed prompt, from the [same run](benchmarks/m4-sme/) as the table at the top:

| Stage | Thread | Short | Medium | Long |
|---|---|---:|---:|---:|
| `text`, normalization and phonemes | Generator | 0.5 | 0.9 | 1.4 |
| `prompt`, Metal | Generator | 19.8 | 26.2 | 36.6 |
| `backbone`, 12 layers per frame | Generator | 39.2 | 125.2 | 242.9 |
| `acoustic`, 16 codes per frame | Generator | 12.9 | 39.0 | 72.0 |
| `sample` | Generator | 11.4 | 32.9 | 61.7 |
| `blocked`, waiting for the decoder | Generator | 0.0 | 0.0 | 0.1 |
| `decode`, MOSS | Decoder | 33.1 | 142.5 | 317.7 |
| `coreml`, part of `decode` | Decoder | 3.5 | 13.0 | 23.6 |
| `idle`, waiting for codes | Decoder | 57.3 | 94.6 | 113.0 |
| `total` | Both | 89.4 | 238.4 | 432.9 |

The two threads overlap, so their stages do not add up to the total. The generator sets the pace: it almost never waits for the decoder, which spends a quarter or more of each request waiting for codes. A faster decoder or a faster Core ML call would barely shorten a clip.

The matrix unit helped the `acoustic` stage most. On the medium prompt it fell from 84.1 to 39.0 ms, because its weights fit in the CPU cache. `backbone` fell from 136.4 to 125.2 ms. Its weights do not fit, so it mostly waits for memory.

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

## Check the speech after a speed change

Speed work can change sampled codes, so matching PCM is not always possible. `tools/listen.py` checks that the speech still says the same thing and keeps the same sound. It renders 14 sentences in three voices with the current build and with the original ONNX engine, then transcribes both with TinyASR. It took 23 seconds on the M4. `just verify vieneu` runs it when TinyASR is installed.

```sh
.venv/bin/python tools/listen.py
.venv/bin/python tools/listen.py --baseline native/target/release/before-local --seed 7
```

The check fails when any of these is true:

- The word error rate exceeds the reference by more than 4 percentage points, or one sentence loses 40% of its words while the reference keeps them.
- A pause inside a sentence exceeds one second and 1.5 times the reference.
- One frequency band of a voice moves by more than 6 dB. TinyASR hears nothing above 8 kHz, so words alone cannot reveal hiss.
- A clip has far more clipped samples than the reference.
- Deliberately damaged clips score well, which would mean that TinyASR cannot judge this run.

Two deliberately broken builds tested the check. A wrong rotary position in the backbone raised the error rate from 2.5% to 40.8%. A wrong gain in the MOSS decoder left the words intact and moved the top band by 28 dB. The WAVs and `listen.json` stay in `target/listen` for listening. The check does not rate naturalness, so listen to a few clips yourself before publishing a build.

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

The tests compare Metal, the matrix unit and every CPU kernel level with scalar arithmetic, transformer output with ONNX and MOSS waveforms for identical code sequences. Speculation tests compare codes and audio samples across sequential generation, repeated prompts and deliberately incorrect guesses. Other tests cover slow playback, interruptions and Rust allocations in the inner loops. The results apply only to the tested inputs. See the [M4 benchmark report](benchmarks/m4-sme/README.md).

To test process startup and shutdown, run `./models/vieneu/tools/check-resident.sh` from the repository root with no active session. It also checks that a request with an invalid voice name leaves the destination file intact.
