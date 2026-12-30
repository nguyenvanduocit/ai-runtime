[![AI Runtime on Mac mini M4. VieNeu-TTS by Phạm Nguyễn Ngọc Bảo, TinyASR by Dmytro Karaush and Clef Flash by Cloudflare. QR code links to the repository.](docs/figures/ai-runtime-m4-qr.png)](https://github.com/nguyenvanduocit/ai-runtime)

# AI Runtime

[Quick start](#run-on-apple-silicon) · [CLI and local API](docs/runtime.md) · [Benchmarks](benchmarks/)

The figures below describe the recorded M4 builds. Clef 0.2.0 adds intermediate cache checkpoints and exact request reuse after those measurements.

**Reusing 674 tokens cut 2.90 seconds off a Clef request.** On a Mac mini M4, the same three questions took **4.238 s** with an empty cache and **1.340 s** with a cached prefix. On a shorter prompt, the same optimization saved just 0.28 s.

AI Runtime brings together three local Rust applications for Vietnamese speech synthesis, transcription and structured question answering. Which optimization pays off depends on what you run and how often you run it.

| Workload | What to optimize | Measured result |
|---|---|---|
| [Generate Vietnamese speech](models/vieneu/) | Run all 12 prompt layers in one Metal command buffer | [39.8 ms to first audio](#vieneu) |
| [Transcribe one short file](models/tinyasr/) | Run on CPU when launching a fresh process | [72 ms to the first line](#tinyasr) |
| [Transcribe a batch](models/tinyasr/) | Use the Neural Engine front end and Metal encoder | [6.16 s of speech in 49.4 ms](#tinyasr) |
| [Ask follow-up questions](models/clef/) | Keep the shared prefix on the GPU and rescore the choices | [68.4% less time on a 951-token prompt](#clef) |

**Test system** · Mac mini M4 · 16 GiB · macOS 26.5.2 · Release builds · Median times

[Run on Apple Silicon](#run-on-apple-silicon) · [Data and methodology](docs/) · [Windows CUDA dispatch](#cuda)

<a id="vieneu"></a>

## 01 · VieNeu TTS — 48 GPU waits down to one

> Xin chào, mình là Hải Đăng. Bạn đang nghe bản thử nghiệm mới, được tạo trực tiếp trên máy Mac mini.

![The first block of a new medium prompt arrived in 39.8 ms, down from 93.3 ms. Immediate repeats went from 90.1 to 10.8 ms.](docs/figures/tts.svg)

**A new sentence.** The old path waited for each of four projections in every layer. The [Metal graph](models/vieneu/native/metal/prefill.m) submits all 12 layers together, keeping activations on the GPU through attention and SwiGLU. For the sentence above, the first 160 ms of PCM arrived **57% sooner**. The new build generated 4.96 s of speech in 345 ms, or **14.39× real time**.

**The same sentence again.** When every token and the voice match, VieNeu restores the last prompt’s KV state and skips those 12 layers entirely. First audio took **10.8 ms**. The runtime still samples new codes, so changing the seed works.

![One thread generates audio codes while a second decodes them to 48 kHz PCM with MOSS. The queue holds up to two blocks.](docs/figures/pipeline.svg)

- **Deliver the first block early.** The [pipeline](models/vieneu/native/src/pipeline.rs) sends the first block as soon as two frames are ready. MOSS then takes up to six frames per block while the other thread generates the next set of codes.
- **Exploit repetition.** Once the first two codes match an earlier frame or a voice reference, the [draft generator](models/vieneu/native/src/draft.rs) proposes the next codes. The main model checks up to four rows at once. On a mismatch, it keeps the corrected code and discards the remaining guesses. Repeating the sentence above with the same seed took **288 ms** with speculation enabled and **311 ms** with it disabled.
- **Check the latency budget.** When the prompt changed between requests, **14 of 15** runs delivered the first block in under 100 ms. The slowest took 121 ms. Timing ended at the local socket, before network transfer or playback.

Floating-point rounding changed the sampled audio. The same text produced 5.12 s in the earlier build and 4.96 s in the new one. PCM hashes were stable within each build for the tested prompts.

[All 15 first-block times](models/vieneu/README.md#first-block-latency) · [90 runs and 10 startups](models/vieneu/benchmarks/m4-metal/) · [Earlier ONNX comparison](models/vieneu/benchmarks/m4-interleaved/) · [INT8 kernel](models/vieneu/native/src/quantization.rs)

<a id="tinyasr"></a>

## 02 · TinyASR — CPU for a short file, Hybrid for a batch

![CPU took 71.9 ms from launch to first text. Hybrid took 49.4 ms per pair of WAVs after loading.](docs/figures/asr.svg)

**One file, fresh process.** For the 3.28 s Mai Anh clip, CPU returned the first line in **71.9 ms**. Hybrid needed **119.2 ms** including initialization.

**Two files, model loaded.** Hybrid transcribed the 6.16 s Mai Anh and Hải Đăng pair in **49.4 ms**, down from **69.4 ms** with the ANE front end alone. Core ML runs the [front end](models/tinyasr/native/ane/export.py) with ANE enabled. One [Metal command buffer](models/tinyasr/native/metal/encoder.m) runs all 23 Zapformer layers. The GPU unpacks INT4 tiles as it needs them.

**When the GPU is busy.** Another local inference job overlapped part of the benchmark. One Hybrid round took 453 ms per pair at the median. A [second run with overlapping GPU work](docs/data/tinyasr-contention.json) favored `--device ane` at **67.2 ms** over Hybrid at **222.2 ms**. Use ANE or CPU if another workload needs the GPU.

**Short sentences that came back empty.** The model sometimes writes nothing for a short sentence the voice detector hears. TinyASR now tries again and marks the result `"uncertain": true`. The unpatched upstream library returned nothing for all of 21 such test clips from real speakers (Common Voice 17 and LSVSC). With retries, 16 gain text and 8 of those are within 30% word error. Of 1,213 clips without speech, 3 gain a word. Retries run only when the first pass is empty. [How the retries work](models/tinyasr/README.md#transcribe-wav-files)

Compare devices within each column. The benchmark uses two synthetic voices and beam width four. CPU, Metal and ANE use four worker threads. GPU and Hybrid use two. Each transcript is checked against the original text, ignoring punctuation and case.

[Input WAVs](models/tinyasr/examples/) · [INT4 packing](models/tinyasr/native/cpu/pack.rs) · [All five configurations](docs/data/tinyasr-hybrid.json) · [Decoder and VAD options](models/tinyasr/README.md#optional-metal-decoder-and-vad)

<a id="clef"></a>

## 03 · Clef — same room, new questions

The first request asks whether the light is on. The timed follow-up asks three questions at once about the room’s state, brightness and occupancy. Clef scores the choices directly and generates **zero output tokens**.

![Reusing the prefix cut server latency by 17.5% on the 327-token prompt and 68.4% on the 951-token prompt.](docs/figures/clef.svg)

Why are the teal bars almost identical? Restoring the [cached state](models/clef/src/clef.rs) leaves exactly **277 tokens** to process in both cases. Clef recomputes the last four tokens of the description because appending text can change tokenization at the boundary.

The long prompt repeats a sentence about furniture 78 times to isolate the effect of context length. Each case includes six paired runs on Metal. The answers matched across both cache conditions. The timings cover only the follow-up request and exclude the request that primed the cache.

[Inputs and timings](docs/data/clef.json) · [Benchmark script](models/clef/tools/benchmark.py) · [HTTP API](models/clef/src/server.rs)

<a id="cuda"></a>

### Where Clef switches kernels on NVIDIA GPUs

For a valid 4-bit projection, increasing the input from **128 to 129 rows** can change which kernel runs. The diagram follows the [CUDA dispatch code](models/clef/src/qwen35/cuda.rs). The M4 benchmarks contain no NVIDIA timings.

```mermaid
flowchart LR
    A["Input matrix<br/>m rows, k columns"] --> B{"m ≤ 128 and n divisible by 64?"}
    B -->|Yes| C["u4_gemm<br/>Unpack 64 weights at a time"]
    C --> D["Tensor Cores<br/>FP32 accumulation"]
    B -->|No| E["Unpack the full matrix<br/>once per chunk"]
    E --> F["cuBLAS<br/>FP32 accumulation"]
```

Here `k` must be divisible by 64 and `n` is the output width. A projection with 32 outputs always uses cuBLAS, even for a single row.

[CUDA kernel](models/clef/native/cuda/quantized.cuh) · [Windows build instructions](models/clef/README.md#windows-with-nvidia)

## Run on Apple Silicon

Use an Apple Silicon Mac with macOS 26 or later for all three engines. Install Rust via rustup, Xcode Command Line Tools, Python 3.10+, uv, curl and just. Individual engines have their own platform requirements. Setup downloads pinned model assets. The other everyday commands use local files.

```sh
./air doctor
just setup all
./air list
./air run vieneu -v "Hải Đăng" "Chào bạn, hôm nay bạn thế nào?" -o chao.wav
./air run tinyasr --device hybrid --text chao.wav
```

Use a single name with `just setup` for a smaller installation. `./air pull MODEL` prepares assets with the engine's own installer. VieNeu also builds its native assets during installation. For a direct audio pipe, use `./models/tinyasr/vieneu "Hôm nay trời rất đẹp." --device hybrid --final-only`.

### Start the Clef server

```sh
just setup clef
./air serve clef
```

The gateway loads Clef on the first request. To enable the two audio routes as well, use `./air serve all`. The [runtime guide](docs/runtime.md) covers local HTTP requests, idle unloading, device selection and shutdown. See [Clef](models/clef/README.md) for the standalone binary, native HTTP endpoint and Windows CUDA build.

### Development

| Command | Scope |
|---|---|
| `just build all` | Release binaries using the individual lockfiles after setup |
| `just test all` | Portable gateway tests and default engine tests |
| `just verify all` | Include hardware and model tests plus a live gateway round trip |
| `just lint` | Python checks, rustfmt and Clippy |
| `just bench tinyasr` | [Isolated reports and benchmark comparison](benchmarks/) |
| `just clean clef` | Clear that engine's Cargo target directory |

Each engine in `models/` owns its kernels, state, packaging and standalone entry points. `cli/` and `gateway/` call those programs. `tools/` manages builds, tests and performance reports. Separate manifests allow one engine to build without fetching another engine's path dependencies. See [AGENTS.md](AGENTS.md) for collaboration conventions.

## Sources and licenses

- Clef derives from [inferrax](https://github.com/erfanzar/inferrax). Its [MIT license](models/clef/LICENSE) covers its native kernels.
- TinyASR downloads a pinned upstream commit and verifies SHA-256 checksums before applying the [patch](models/tinyasr/accelerate.patch). See the [upstream license](models/tinyasr/LICENSE.upstream).
- [VieNeu and its dependencies](models/vieneu/models.json) use separately versioned weights. Check each project’s terms before redistributing models.
