![AI Runtime — Rust, Metal, NEON and CUDA. Waveform of the 2.88-second Hải Đăng sample.](docs/figures/runtime.svg)

**Reusing 674 tokens cut 2.90 seconds off a Clef request.** On a Mac mini M4, the same three questions took **4.238 s** with an empty cache and **1.340 s** with a cached prefix. On a shorter prompt, the same optimization saved just 0.28 s.

AI Runtime brings together three local Rust applications for Vietnamese speech synthesis, transcription and structured question answering. Which optimization pays off depends on what you run and how often you run it.

| Workload | What to optimize | Measured result |
|---|---|---|
| [Generate Vietnamese speech](vieneu-tts/) | Keep VieNeu loaded and overlap generation with decoding | [5.12 s of speech in 359 ms](#vieneu) |
| [Transcribe one short file](tinyasr/) | Run on CPU when launching a fresh process | [72 ms to the first line](#tinyasr) |
| [Ask follow-up questions](clef/) | Keep the shared prefix on the GPU and rescore the choices | [68.4% less time on a 951-token prompt](#clef) |

**Test system** · Mac mini M4 · 16 GiB · macOS 26.5.2 · Release builds · Median times

[Run on Apple Silicon](#run-on-apple-silicon) · [Data and methodology](docs/) · [Windows CUDA dispatch](#cuda)

<a id="vieneu"></a>

## 01 · VieNeu TTS — 80 ms to first audio, 359 ms to finish

> Xin chào, mình là Hải Đăng. Bạn đang nghe bản thử nghiệm mới, được tạo trực tiếp trên máy Mac mini.

![For the medium prompt, Rust finished in 359 ms with 306 MiB peak RSS. Baseline ONNX took 591 ms with 896 MiB peak RSS.](docs/figures/tts.svg)

**Most of the gain came after the first audio block.** Baseline ONNX delivered its first block in 76 ms, 4 ms ahead of Rust. Rust finished the sentence **231 ms sooner** (359.4 vs. 590.7 ms) with **66% lower peak resident memory**.

The first blocks also differed in size. ONNX returned 320 ms of audio and generated 4.96 s in total. Rust returned 160 ms and generated 5.12 s at **14.2× real time**.

![One thread generates audio codes while a second decodes them to 48 kHz PCM with MOSS. The queue holds up to two blocks.](docs/figures/pipeline.svg)

- **Deliver the first block early.** The [pipeline](vieneu-tts/native/src/pipeline.rs) sends the first block as soon as two frames are ready. MOSS then takes up to six frames per block while the other thread generates the next set of codes.
- **Exploit repetition.** Once the first two codes match an earlier frame or a voice reference, the [draft generator](vieneu-tts/native/src/draft.rs) proposes the next codes. The main model checks up to four rows at once. On a mismatch, it keeps the corrected code and discards the remaining guesses. Repeating the sentence above with the same seed took **326 ms** with speculation enabled and **357 ms** with it disabled.
- **Check the latency budget.** When the prompt changed between requests, only **9 of 15** runs delivered the first block in under 100 ms. The slowest took 217 ms. Timing ended at the local socket, before network transfer or playback.

[All 15 first-block times](vieneu-tts/README.md#first-block-latency) · [105 runs and 5 startups](vieneu-tts/benchmarks/m4-interleaved/) · [INT8 kernel](kernels/quantization/vieneu.rs)

<a id="tinyasr"></a>

## 02 · TinyASR — CPU for one file, Neural Engine for a batch

![On M4, CPU took 72.1 ms from launch to first text. With the model loaded, the ANE configuration transcribed both WAVs in 68.8 ms.](docs/figures/asr.svg)

**One CLI invocation, one file.** For the 3.28 s Mai Anh clip, CPU returned the first line in **72.1 ms**. Loading the model alone took 91.6 ms with the Apple Neural Engine (ANE) configuration.

**Many files, one process.** With the model loaded, the ANE configuration transcribed 6.16 s of audio across the Mai Anh and Hải Đăng clips in **68.8 ms**, 14.3% less time than CPU. Core ML handles only the [Zapformer front end](kernels/convolution/tinyasr.py). The remaining encoder layers, voice activity detection and decoding run on CPU.

Compare devices **within each column**. The two columns measure different tasks. Both clips use synthetic speech. Each configuration uses four CPU threads and a beam width of four. The benchmark checks each transcript against the source text, ignoring punctuation and case.

[Input WAVs](tinyasr/examples/) · [INT4 packing for SDOT](kernels/quantization/tinyasr.rs) · [Per-run results](docs/data/tinyasr.json)

<a id="clef"></a>

## 03 · Clef — same room, new questions

The first request asks whether the light is on. The timed follow-up asks three questions at once about the room’s state, brightness and occupancy. Clef scores the choices directly and generates **zero output tokens**.

![Reusing the prefix cut server latency by 17.5% on the 327-token prompt and 68.4% on the 951-token prompt.](docs/figures/clef.svg)

Why are the teal bars almost identical? Restoring the [cached state](clef/src/clef.rs#L765-L838) leaves exactly **277 tokens** to process in both cases. Clef recomputes the last four tokens of the description because appending text can change tokenization at the boundary.

The long prompt repeats a sentence about furniture 78 times to isolate the effect of context length. Each case includes six paired runs on Metal. The answers matched across both cache conditions. The timings cover only the follow-up request and exclude the request that primed the cache.

[Inputs and timings](docs/data/clef.json) · [Benchmark script](docs/bench_clef.py) · [HTTP API](server/clef.rs)

<a id="cuda"></a>

### Where Clef switches kernels on NVIDIA GPUs

For a valid 4-bit projection, increasing the input from **128 to 129 rows** can change which kernel runs. The diagram follows the [CUDA dispatch code](clef/src/qwen35/cuda.rs). The M4 benchmarks contain no NVIDIA timings.

```mermaid
flowchart LR
    A["Input matrix<br/>m rows, k columns"] --> B{"m ≤ 128 and n divisible by 64?"}
    B -->|Yes| C["u4_gemm<br/>Unpack 64 weights at a time"]
    C --> D["Tensor Cores<br/>FP32 accumulation"]
    B -->|No| E["Unpack the full matrix<br/>once per chunk"]
    E --> F["cuBLAS<br/>FP32 accumulation"]
```

Here `k` must be divisible by 64 and `n` is the output width. A projection with 32 outputs always uses cuBLAS, even for a single row.

[CUDA kernel](kernels/quantization/clef.cuh) · [Windows build instructions](clef/README.md#windows-with-nvidia)

## Run on Apple Silicon

Install Rust, Xcode Command Line Tools, Python 3, uv and curl. Clone the full repository and run these commands from its root. You can install each application independently. Initial setup requires internet access. Model weights, build artifacts and Python environments stay local.

### Generate speech and transcribe it

```sh
./vieneu-tts/setup.sh
./vieneu-tts/speak -v "Hải Đăng" "Chào bạn, hôm nay bạn thế nào?" -o chao.wav
./tinyasr/build-native.sh
./tinyasr/target/release/clef-asr --text chao.wav
```

Run `./vieneu-tts/speak --start` to keep the model in memory between requests and `./vieneu-tts/speak --stop` to unload it. Run `./tinyasr/build-apple.sh` to enable the Metal and Neural Engine options for the ASR front end.

### Start the Clef server

On macOS 26 or later, use the Hugging Face CLI to download the [4-bit MLX checkpoint](https://huggingface.co/mlx-community/clef-flash) (about 6.2 GB). Skip the download if you already have the checkpoint in `clef/model/`.

```sh
hf download mlx-community/clef-flash-4bit --revision b5adbe2c3a95200d4bf04a0727c8ec457157d5e1 --local-dir clef/model
cargo build --manifest-path clef/Cargo.toml --release --locked
./clef/target/release/clef clef/model
```

See the [JSON example and Windows CUDA setup](clef/README.md). The [HTTP server](server/clef.rs) serves Clef only. TinyASR and VieNeu run independently.

<details>
<summary>Repository layout</summary>

```text
ai-runtime/
├── gpu-core/
│   ├── cuda/
│   ├── metal/
│   └── cpu/
├── kernels/
│   ├── attention/
│   ├── quantization/
│   ├── matmul/
│   └── convolution/
├── clef/
├── tinyasr/
├── vieneu-tts/
└── server/
```

Each application has its own Cargo manifest, lockfile and build directory. Keep the directory layout intact so relative paths to `gpu-core/`, `kernels/` and `server/` resolve correctly.

</details>

## Sources and licenses

- Clef derives from [inferrax](https://github.com/erfanzar/inferrax). Its [MIT license](clef/LICENSE) also covers Clef code moved into the shared directories.
- TinyASR downloads a pinned upstream commit and verifies SHA-256 checksums before applying the [patch](tinyasr/accelerate.patch). See the [upstream license](tinyasr/LICENSE.upstream).
- [VieNeu and its dependencies](vieneu-tts/models.json) use separately versioned weights. Check each project’s terms before redistributing models.
