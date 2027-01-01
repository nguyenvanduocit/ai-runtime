# TinyASR: Vietnamese speech to text

TinyASR transcribes Vietnamese offline and gives each word a start and end time. It reads WAV files or a live audio stream, on a Mac with an **M4 chip or later** or on [Windows with an NVIDIA GPU](#windows-with-nvidia-cuda). The library and the command also run on the [CPU of iPhone, Android, Linux and Windows](#iphone-android-linux-and-windows-on-the-cpu). It opens no network ports and leaves the microphone off.

![Launch to the first line for one file: 58 ms on the CPU, 108 to 122 ms in the other modes, 130 ms with the original library. Launch to the last line for 36 files: 0.52 s in hybrid mode, 1.05 s on the CPU, 1.54 s with the original library.](../../docs/figures/asr.svg)

## Which device to use

| Your task | Use | Why |
|---|---|---|
| One short file | `--device cpu`, the default | First line after 58 ms. The other modes spend 108 ms or more, mostly on loading |
| Many files in one command | `--device hybrid` | 36 files in 0.52 s, half the time of the CPU |
| The GPU is busy with other work | `--device cpu` or `ane` | Hybrid can become the slowest choice |
| Leave the CPU free for other apps | `--device hybrid` | A ninth of the CPU time for the same batch |

Medians on a Mac mini M4 with two synthetic voices. [Full report](benchmarks/m4-sme/)

[Transcribe files](#transcribe-wav-files) · [In a Rust app](#in-a-rust-app) · [Other systems](#iphone-android-linux-and-windows-on-the-cpu) · [Live audio](#stream-directly-from-vieneu) · [Build from source](#build-from-source) · [How it runs on the CPU](#cpu-optimizations) · [Tests](#tests)

## Transcribe WAV files

From `models/tinyasr/`, pass one or more files to load the model once for the entire batch.

```sh
./target/release/clef-asr --text examples/mai-anh.wav examples/hai-dang.wav
./target/release/clef-asr examples/mai-anh.wav
```

The second command prints JSON with the transcript and each word’s start and end times in seconds. The default beam width is four. Use `--fast` for a beam width of one and fewer decoding passes during streaming. This can reduce accuracy. Use `--threads 2` to leave CPU capacity for other applications. Put flags before filenames.

WAV input supports integer PCM or float32, 1–8 channels and sample rates from 8 to 192 kHz. TinyASR reads blocks and mixes channels down to mono. Memory for transcripts and word timestamps grows with recording length.

### When the first try is empty

When the voice detector hears speech but the model writes nothing, which happens mostly on short sentences, TinyASR tries again: the audio 1.1 times faster, then 0.9 times, then with a penalty of 0.5 on the decoder's blank. A transcript from a second try has `"uncertain": true` in its JSON (`--text` prints a note on stderr). Show it as unconfirmed. Retries apply to WAV files of up to 30 s with the default beam, not to `--fast` or `--stream`. Use `--no-retry` to turn them off.

| Test clips | Result |
|---|---|
| 21 short sentences that came back empty (Common Voice 17 and LSVSC) | 16 gained text, 8 of those within 30% word error |
| 1,213 clips without speech (ESC-50 folds 3–5 and synthetic noise) | 3 gained a word |

## In a Rust app

The `tinyasr-vi` crate in this folder transcribes recordings and live audio inside your own program, and has a separate voice detector for interruptions. [How to embed it](../../docs/embedding.md)

## Keep the model loaded

```sh
printf '%s\n' examples/mai-anh.wav examples/hai-dang.wav | ./target/release/clef-asr --device hybrid --batch
```

Send one WAV path per line on stdin. Each stdout line is a JSON result or an error for that file. The worker accepts another request after a missing file. Close stdin to exit. For a live stream, use `--final-only` before `--stream` to skip provisional text and emit committed words with the WAV endpointing logic.

## Stream directly from VieNeu

```sh
./vieneu "Xin chào các bạn. Hôm nay chúng ta cùng học tiếng Việt." -v "Mai Anh"
./vieneu "Hôm nay trời rất đẹp. Bạn có muốn đi dạo cùng mình không?" -v "Hải Đăng"
```

Install VieNeu in `../vieneu` or point `VIENEU_HOME` to the installation. The bridge starts both native processes together and pipes mono 48 kHz float32 samples directly between them. It can also use an existing resident VieNeu process. Only the synthesizer reads the text. Add `--device hybrid --final-only` for committed text from the accelerated encoder.

Use `--onnx` for Python synthesis. The bridge also takes this path if the native binary or packed weights are absent.

For another audio source, run `./target/release/clef-asr --stream 48000` or `--stream 16000`. Write headerless mono little-endian float32 samples in the range [-1, 1] to stdin. Each stdout line contains one JSON event.

| Event | How to update the transcript |
|---|---|
| `partial` | Replace the provisional text |
| `commit` | Append confirmed words |
| `replace` | Replace all confirmed text |

Close stdin to finalize the last sentence. Ignore `partial` if you only need the final transcript.

## Build from source

Install Rust 1.89 or later, Python 3.9+, curl and Xcode Command Line Tools. Run `./build-native.sh` on the target machine. The first build needs internet access to download the Vietnamese model, Silero VAD and Rust crates. The script verifies the SHA-256 checksums of the models. The library is in `vendor/tinyasr`, changed from the [original](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84). `python3 setup.py --upstream` puts the original in `vendor/cache/upstream` for comparisons.

To move a build to a compatible CPU architecture, place `models` next to the executable or pass `--models DIR`. Rebuild with `target-cpu=native` when changing chip generations. The Mac build runs on M4 and later only.

## Metal and ANE

Run `./build-apple.sh` once to build the binary and generate `models/zap-v1.mlmodelc`. The converter uses `uv`, Python 3.12 and coremltools 9.0. Only conversion needs these dependencies. Run the script again after changing machines or models.

```sh
./target/release/clef-asr --device ane --text examples/mai-anh.wav
./target/release/clef-asr --device metal --text examples/hai-dang.wav
./vieneu "Xin chào các bạn. Hôm nay chúng ta cùng học tiếng Việt." --device ane
```

| Device | Core ML front end | 23 encoder layers | Default worker threads on the test M4 |
|---|---|---|---:|
| `cpu` | CPU implementation | CPU | 4 |
| `metal` | Metal preferred | CPU | 4 |
| `ane` | ANE preferred | CPU | 4 |
| `gpu` | Metal preferred | Metal | 2 |
| `hybrid` | ANE preferred | Metal | 2 |

For multiple WAV paths with the default CPU decoder and VAD, `gpu` and `hybrid` use up to three workers on the M4. Each worker processes one regular file at a time. They share the model, and results appear in argument order. Each active file has its own audio buffers and transcript. Pipes and devices run sequentially. Use `--threads 1` to disable read-ahead. Single files, `--stream` and `--batch` keep the worker defaults in the table.

The runtime loads the front end and packs the Vietnamese model in parallel. The thread count controls TinyASR workers. Core ML and macOS manage their own threads.

- Core ML runs three convolutions, a ConvNeXt block and the output projection in FP16. In `gpu` and `hybrid` modes, the [Metal encoder](native/metal/encoder.metal) runs attention, feed-forward layers, causal convolutions and normalization. It unpacks INT4 tiles into FP16 and accumulates in FP32. Rounding may affect words, punctuation or timestamps.
- The GPU encoder requires the pinned Vietnamese model and the default weight layout. Remove overrides for `TINYASR_KERNEL` or `INT8_DOT` if the layout is unsupported. Look for `Metal encoder completed 23/23 Zapformer layers` on stderr. Windows above 1,536 padded rows run on CPU. A failed GPU pass or nonfinite result triggers a CPU retry with the original inputs and disables the GPU encoder for subsequent windows.
- Each block produces 64 rows with three extra context rows on either side. TinyASR zeros rows outside the signal before ConvNeXt. It caches up to two full blocks for reuse when the mel features match, including context.
- At load time, TinyASR checks the SHA-256 digest of `vi.tzf` and prints the Core ML execution plan to stderr. On the tested M4, Core ML preferred the selected device for all seven convolutions. The plan alone tells you neither utilization nor speed. The command fails if the matching model is missing or no convolutions prefer the selected device. If a prediction fails at runtime, TinyASR warns and retries on CPU.

## iPhone, Android, Linux and Windows on the CPU

`cargo build --release` needs no flags. The program asks the CPU at run time which instructions it has:

- **x86-64:** SSE2 alone is enough. AVX, AVX2 with FMA, AVX-VNNI and AVX-512 (with VNNI) are used where present.
- **arm64:** NEON, with dot product and int8 matrix instructions where present. On Apple chips with the matrix unit (SME2; M4 and A18) the `accelerate` feature uses it, and NEON on older iPhones. Building for iOS needs Xcode.
- **`accelerate`** is on by default. Outside Apple chips it only keeps features and token scores between decoding passes.

By default one thread runs per performance core: the fastest kind of core on an iPhone (one thread if it has the matrix unit, which its cores share), the cores that are not little ones on Android and Linux arm64, and at most four elsewhere. `Options::threads` or `--threads` changes it. Fewer threads use less CPU time: on Linux arm64, live audio with previews cost 0.40 CPU seconds per second with one thread and 0.59 with four.

Against the [original library](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84), both built without flags, on recordings from FLEURS with beam width four. Compute time is seconds of work for one second of audio, loaded model, whole files:

| Computer | Threads | Original | Now |
|---|---:|---:|---:|
| Mac mini M4 | 1 | 0.036 | 0.017 |
| | 2 | 0.021 | 0.013 |
| | 4 | 0.016 | 0.012 |
| iPhone 16e (A18), warm from use | 1 | 0.071 | 0.035 |
| | 2 | 0.065 | 0.040 |
| Linux arm64 in Docker on the M4 (no matrix unit used) | 1 | 0.043 | 0.044 |
| | 2 | 0.027 | 0.028 |
| | 4 | 0.020 | 0.020 |
| Android emulator on an M1 (not a phone) | 1 | 0.061 | 0.061 |
| | 2 | 0.039 | 0.038 |
| | 4 | 0.029 | 0.029 |
| Windows, Xeon E5-2699 v4 (AVX2) | 1 | 0.220 | 0.188 |
| | 2 | 0.141 | 0.119 |
| | 4 | 0.096 | 0.082 |

On arm64 without the matrix unit, compute time is the same as the original's. Loading and memory, with four threads:

| Computer | Load, original | Load, now | Peak memory, original | Peak memory, now |
|---|---:|---:|---:|---:|
| Mac mini M4 | 73 ms | 14 ms | 332 MB | 297 MB |
| iPhone 16e, 2 threads | 175 ms | 32 ms | 209 MB | 208 MB |
| Linux arm64 | 92 ms | 24 ms | 190 MB | 146 MB |
| Android emulator | 131 ms | 33 ms | 189 MB | 141 MB |
| Windows | 382 ms | 104 ms | 164 MB | 117 MB |

Live audio arrives in blocks of 20 ms. Most blocks cost next to nothing and some cost a decoding pass. What is left when a recording ends is decoded then, and is timed on its own. The work per second of audio counts both.

The two builds do not do equal work here. Before speech, this one keeps up to a second of the audio that came, where the original drops silence. With previews, each also decodes more or less often depending on how fast it runs. With four threads, medians of five runs, written as original / now:

| Without previews | One block, average | End of a recording, average | Work per second of audio |
|---|---:|---:|---:|
| Mac mini M4 | 0.061 / 0.046 ms | 136 / 107 ms | 0.015 / 0.011 s |
| Linux arm64 | 0.127 / 0.122 ms | 146 / 150 ms | 0.020 / 0.020 s |
| Android emulator | 0.188 / 0.180 ms | 216 / 215 ms | 0.029 / 0.029 s |
| Windows | 0.59 / 0.49 ms | 624 / 594 ms | 0.086 / 0.078 s |

| With previews | One block, average | End of a recording, average | Work per second of audio |
|---|---:|---:|---:|
| Mac mini M4 | 3.9 / 2.6 ms | 185 / 86 ms | 0.21 / 0.14 s |
| Linux arm64 | 4.4 / 4.2 ms | 208 / 134 ms | 0.24 / 0.22 s |
| Android emulator | 5.9 / 5.6 ms | 292 / 192 ms | 0.32 / 0.30 s |
| Windows | 13.9 / 13.1 ms | 963 / 527 ms | 0.78 / 0.70 s |

On the first 400 FLEURS recordings, one scorer counts 7.06% wrong words on the Mac, 7.08% on the Android emulator (arm64 without the matrix unit) and 7.01% on Windows (x86-64). The three differ in the text of 29 to 40 recordings.

The iPhone slows down as it warms up: its first runs, while cool, took 0.025 s per second of audio with one or two threads. Warm, live audio cost 0.28 s per second with previews and 0.024 s without, with one thread. iOS ends a program that computes for about 20 seconds without showing anything, so measure a phone in short runs. No Android phone was measured. To measure a computer or phone, give the benchmark the models folder and 16 kHz mono WAVs or a folder of them:

```sh
cargo run --release --example bench -- models --threads 2 recordings/
```

## Windows with NVIDIA CUDA

`cuda/` builds the same command for Windows x64 and a GPU of the RTX 40 series or later. The front end, all 23 encoder layers and both token searches run on the GPU. The voice detector and the mel features stay on the CPU. Setup needs Git, Visual Studio Build Tools, Rust, uv, and a CUDA 13 toolkit and libclang given by `CUDA_TOOLKIT_PATH` and `LIBCLANG_PATH`. Run these commands in a Developer PowerShell for x64:

```powershell
./setup-cuda.ps1
cuda/target/release/clef-asr.exe --device cuda --text examples/mai-anh.wav
```

- **One wait per window.** A game on the same GPU delays every request by milliseconds, so the encoder and the searches go to the GPU as recorded graphs in one submission. The beam search needs about a hundred rounds for three seconds of speech; asking the GPU for each round took longer than the CPU search.
- **Weights as published.** INT4 and INT8 codes are widened inside the kernels. Inputs stay in FP32, while the CPU engine rounds them to 8 bits, so a few unclear words can differ between the two.
- **CPU for the rest.** Streaming previews continue from earlier tokens and are searched on the CPU. Context phrases and the blank penalty of the last retry use the CPU search as well. After a GPU error the CPU takes over.

The tests compare every encoder operation of the first layer, the later stacks and the token scores with plain loops, and the tokens with the CPU search:

```powershell
cd cuda
cargo test --release --locked -- --include-ignored --test-threads=1
```

## Optional Metal decoder and VAD

By default, voice activity detection (VAD) and the token-and-duration decoder run on the CPU. Add `--offload vad`, `--offload decoder` or `--offload both` to move neural computation for those stages to Metal. The CPU still tracks beam hypotheses, timing and endpoints. The [speech kernels](native/metal/speech.metal) batch prerecorded VAD windows and score multiple frames for a six-token context. Failed passes retry on CPU.

Use `--offload none` for latency-sensitive work. In the [M4 comparison with an idle GPU before each run](benchmarks/m4-offload/), Hybrid took 44.83 ms per warm pair with the default settings and 94.32 ms with `--offload both`. Moving both stages to Metal cut cumulative CPU time for 12 files by 36%.

In the [paired run with background GPU activity](../../docs/data/tinyasr-offload.json), `both` reduced CPU time across 12 files from 323 to 230 ms, but raised median wall time per warm pair from 241 to 572 ms.

## Measured results

36 WAVs with 110.9 s of audio, beam width four, six rounds in new processes. "Before" is the same source without the matrix unit.

| Device | 36 files, before | 36 files, now | First line, before | First line, now | CPU time, before | CPU time, now |
|---|---:|---:|---:|---:|---:|---:|
| `cpu` | 1,370 ms | 1,054 ms | 69 ms | 58 ms | 5,006 ms | 3,687 ms |
| `metal` | 1,318 ms | 1,150 ms | 123 ms | 120 ms | 4,092 ms | 3,372 ms |
| `ane` | 1,292 ms | 1,091 ms | 126 ms | 118 ms | 4,344 ms | 3,480 ms |
| `gpu` | 571 ms | 554 ms | 124 ms | 122 ms | 540 ms | 445 ms |
| `hybrid` | 529 ms | 518 ms | 112 ms | 108 ms | 502 ms | 407 ms |
| Original library, 4 threads | 1,535 ms | | 130 ms | | 5,404 ms | |

The matrix unit helps most where the CPU runs the encoder. In `gpu` and `hybrid` modes the encoder is already on the GPU, so the batch finishes only 2 to 3% sooner and the gain is mostly CPU time. JSON output matched on 112 VieNeu clips in every device mode and on 28 streamed clips.

To repeat it, run `./air bench tinyasr --wav-only --devices cpu hybrid --pairs 17` from the repository root. With overlapping files, successive output lines may arrive together, so ignore `warm_pair` for `gpu` and `hybrid`. Use `batch_wall` for elapsed time from launch to the last result, or `loaded_pair` for average time per pair after model loading. The benchmark stores seconds in JSON and prints milliseconds.

[Conditions and raw timings](benchmarks/m4-sme/) · [Against the original library with 1 and 4 threads](benchmarks/m4-upstream/) · [How overlapping files helped](benchmarks/m4-wav-pipeline/)

## CPU optimizations

- [Upstream TinyASR](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) supplies the INT4 model and the NEON operations. TinyASR sets the thread count to the number of performance cores reported by macOS, capped by available parallelism. The tested M4 defaults to four CPU workers or two for a single file when the encoder runs on Metal. macOS schedules them on physical cores.
- Matrix products run on the M4 matrix unit ([kernels](native/cpu/sme.c), [scheduling](native/cpu/sme.rs)). They perform the same fused multiply-adds in the same order as upstream's NEON kernels, so transcripts, timestamps and streaming events stay identical. The performance cores share one unit, which does the integer work of about four NEON threads. One thread drives it and the others take blocks of the same weights with NEON.
- Apple Accelerate handles the 512-point FFT and logarithms for audio features. Threads reuse FFT setups. Decoding passes share the mel filter bank.
- The VAD checks Silero filter coefficients before replacing the spectral matrix multiplication with a 256-point FFT. A mismatch keeps the upstream implementation.
- VieNeu outputs 48 kHz audio. A 127-tap FIR filter uses vDSP to downsample to 16 kHz, preserving state between blocks and compensating for filter delay. Run `cargo test --release --locked --no-default-features` to test with Accelerate disabled.

### Streaming optimizations

- The filter returns 640-sample frames at 16 kHz (40 ms) and flushes the last partial frame when the stream closes.
- Each session retains log-mel features for unchanged audio. After trimming silence or changing context, TinyASR recomputes from the first affected window. It reuses decoded results only when audio frames and beam width match and no preferred word list is active.
- Silero reads 512-sample blocks from the existing audio buffer. The convolution and LSTM layers share scratch space. At the end of a stream, TinyASR skips the provisional recognizer’s silence-padding pass and still runs full finalization.

Punctuation and word timestamps can vary across builds. For subtitles, check sentence boundaries before publishing.

## Tests

```sh
export RUSTFLAGS="-C target-cpu=native"
export CARGO_BUILD_BUILD_DIR="$PWD/target/intermediate"
cargo test --release --locked
# Test with the models, and Metal and ANE, after running ./build-apple.sh
cargo test --release --locked -- --ignored
cargo test --release --manifest-path vendor/tinyasr/Cargo.toml --features accelerate --lib
```

The two WAVs in `examples/` were generated locally with VieNeu v3 Turbo, seed 42 and the two Vietnamese sentences above. Tests compare words case-insensitively, stripping punctuation and preserving Vietnamese diacritics. These synthetic clips exercise the pipeline.

On the first 400 recordings of the Vietnamese [FLEURS](https://huggingface.co/datasets/google/fleurs) test set, read by people, 7.10% of the words are wrong with the CPU and the default beam, ignoring case and punctuation. The text does not depend on the size of the audio blocks. Before the engine kept one second of audio ahead of speech, blocks of 40 ms gave 7.63%, with a wrong first word in 92 recordings instead of 43. Noisy recordings and dialects remain unmeasured.
