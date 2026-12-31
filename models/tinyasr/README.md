# TinyASR: Vietnamese speech to text

TinyASR transcribes Vietnamese offline and gives each word a start and end time. It reads WAV files or a live audio stream, on a Mac with an **M4 chip or later** or on [Windows with an NVIDIA GPU](#windows-with-nvidia-cuda). It opens no network ports and leaves the microphone off.

![Launch to the first line for one file: 58 ms on the CPU, 108 to 122 ms in the other modes, 130 ms with the original library. Launch to the last line for 36 files: 0.52 s in hybrid mode, 1.05 s on the CPU, 1.54 s with the original library.](../../docs/figures/asr.svg)

## Which device to use

| Your task | Use | Why |
|---|---|---|
| One short file | `--device cpu`, the default | First line after 58 ms. The other modes spend 108 ms or more, mostly on loading |
| Many files in one command | `--device hybrid` | 36 files in 0.52 s, half the time of the CPU |
| The GPU is busy with other work | `--device cpu` or `ane` | Hybrid can become the slowest choice |
| Leave the CPU free for other apps | `--device hybrid` | A ninth of the CPU time for the same batch |

Medians on a Mac mini M4 with two synthetic voices. [Full report](benchmarks/m4-sme/)

[Transcribe files](#transcribe-wav-files) · [Live audio](#stream-directly-from-vieneu) · [Build from source](#build-from-source) · [How it runs on the CPU](#cpu-optimizations) · [Tests](#tests)

## Transcribe WAV files

From `models/tinyasr/`, pass one or more files to load the model once for the entire batch.

```sh
./target/release/clef-asr --text examples/mai-anh.wav examples/hai-dang.wav
./target/release/clef-asr examples/mai-anh.wav
```

The second command prints JSON with the transcript and each word’s start and end times in seconds. The default beam width is four. Use `--fast` for a beam width of one and fewer decoding passes during streaming. This can reduce accuracy. Use `--threads 2` to leave CPU capacity for other applications. Put flags before filenames.

WAV input supports integer PCM or float32, 1–8 channels and sample rates from 8 to 192 kHz. TinyASR reads blocks and mixes channels down to mono. Memory for transcripts and word timestamps grows with recording length.

### Tell it which names to expect

Names and foreign words are where TinyASR errs most. Put the ones you expect in a UTF-8 text file, one per line and spelled the way you want them written:

```sh
printf '%s\n' Byzantine Holocaust 'Hải Đăng' > names.txt
./target/release/clef-asr --hints names.txt --text recording.wav
```

This works with files, `--batch` and `--stream`. Live `partial` text may show a name only after the sentence is read again.

| 120 recordings from FLEURS, 3,485 words | Names heard | Wrong words |
|---|---:|---:|
| No list | 40 of 126 | 272 |
| 30 names, with the ones that are said | 83 of 126 | 215 |
| 30 names, none of them said | 41 of 126 | 272 |

- **Up to 64 lines.** List what is likely to be said. A name that sounds close to another word can take its place.
- **Some names have no effect.** TinyASR skips a line that has a letter it cannot write, that it already knows as a single piece, or that is longer than 12 pieces.
- **Not with `--fast`,** which would ignore the list.
- **On a GPU,** the token search moves to the CPU while a list is in use.

The recordings are male readers. The strength of the hints was set on 100 other FLEURS recordings.

### When the first try is empty

When the voice detector hears speech but the model writes nothing, which happens mostly on short sentences, TinyASR tries again: the audio 1.1 times faster, then 0.9 times, then with a penalty of 0.5 on the decoder's blank. A transcript from a second try has `"uncertain": true` in its JSON (`--text` prints a note on stderr). Show it as unconfirmed. Retries apply to WAV files of up to 30 s with the default beam, not to `--fast` or `--stream`. Use `--no-retry` to turn them off.

| Test clips | Result |
|---|---|
| 21 short sentences that came back empty (Common Voice 17 and LSVSC) | 16 gained text, 8 of those within 30% word error |
| 1,213 clips without speech (ESC-50 folds 3–5 and synthetic noise) | 3 gained a word |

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

Install Rust 1.88 or later for edition 2024 and `as_chunks`, Python 3.9+, curl and Xcode Command Line Tools. Run `./build-native.sh` on the target machine. The first build needs internet access to download the source, Vietnamese model, Silero VAD and Rust crates. The script verifies SHA-256 checksums before applying `accelerate.patch`. It caches the original source in `vendor/cache/upstream` and regenerates `vendor/tinyasr` on each build.

To move a build to a compatible CPU architecture, place `models` next to the executable or pass `--models DIR`. Rebuild with `target-cpu=native` when changing chip generations. The Apple build runs on M4 and later only.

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
# Test Metal and ANE after running ./build-apple.sh
cargo test --release --locked -- --ignored
cargo test --release --manifest-path vendor/tinyasr/Cargo.toml --features accelerate --lib
```

The two WAVs in `examples/` were generated locally with VieNeu v3 Turbo, seed 42 and the two Vietnamese sentences above. Tests compare words case-insensitively, stripping punctuation and preserving Vietnamese diacritics. These synthetic clips exercise the pipeline. Accuracy on human voices, noisy recordings and other dialects remains unmeasured.
