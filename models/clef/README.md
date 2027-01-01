# Clef: questions about a text or an image

Give Clef a description, optional images and a list of questions. It scores the answers you allow and returns probabilities as JSON. It writes no free text. It runs on a Mac with an **M4 chip or later**, on Windows with an NVIDIA GPU, and on the CPU alone of Linux, Windows, Android and iOS.

![With the text cached, three questions take 1.19 s instead of 1.37 s on a 327-token input and 1.22 s instead of 4.00 s on a 951-token input.](../../docs/figures/clef.svg)

| Three new questions | Text not cached | Text cached | Time saved |
|---|---:|---:|---:|
| Short text, 327 tokens | 1.37 s | 1.19 s | 13% |
| Long text, 951 tokens | 4.00 s | 1.22 s | 70% |

Medians on a Mac mini M4. The answers matched in both cases. [Full report](benchmarks/m4/)

**To get this speed, put the text that stays the same at the start of `state` and change only the questions.** [How the cache works](#how-the-cache-works)

[macOS](#macos) · [CPU](#cpu) · [Windows with NVIDIA](#windows-with-nvidia) · [API](#api) · [Source layout](#source-layout)

## macOS

Use a Mac with an M4 chip or later and macOS 26 or later. Metal runs the compute-intensive operations on the GPU. [Download the checkpoint](../../README.md#start-the-clef-server) first, then run these commands from `models/clef/`.

```sh
cargo build --release --locked
target/release/clef model
```

## CPU

Linux, Windows, Android and iOS builds use only the CPU. They need Rust 1.89 or later and no `RUSTFLAGS`, setup script or CUDA Toolkit. [Download the checkpoint](../../README.md#start-the-clef-server), then run these commands from `models/clef/`.

```sh
cargo build --release --locked
target/release/clef model
```

The server uses one thread per physical core. Set `CLEF_THREADS` to change that, or `Options::default().threads(n)` in a Rust app. The program picks its kernels when it starts: SSE2, AVX2, AVX-VNNI, AVX-512 or AVX-512 VNNI on x86-64, and NEON, dotprod or i8mm on arm64. AVX-VNNI and AVX-512 passed their tests in Intel's emulator and have not been timed.

The 4-bit weights are read from the memory-mapped checkpoint without a second copy. Peak memory with the full model was 7.1 GB resident on a Mac and a 4.7 GB working set on Windows. Android and iOS builds pass the small tests in an emulator and a simulator. The full model has not been run on a phone.

On a Mac, `--features cpu` builds the CPU engine instead of Metal, for development and comparison.

### Speed on the CPU

Seconds until the answer to two questions about a log. **First** reads the whole text. **New questions** asks two other questions about the same text. **Edit** changes one line near the end. An identical request is answered from memory in under 0.03 s.

| Machine | Tokens | First | New questions | Edit |
|---|---:|---:|---:|---:|
| Mac mini M4, 10 threads | 358 | 4.7 | 2.6 | 4.1 |
| | 962 | 12.7 | 2.7 | 5.9 |
| | 2,763 | 37.7 | 2.9 | 10.1 |
| Mac mini M4, 4 threads | 358 | 7.1 | 3.9 | 6.3 |
| | 962 | 19.4 | 4.0 | 9.0 |
| | 2,763 | 56.9 | 4.4 | 15.3 |
| Xeon E5-2699 v4, 8 threads | 358 | 13.7 | 7.6 | 12.3 |
| | 962 | 36.8 | 7.8 | 17.1 |
| | 2,763 | 107.5 | 8.2 | 28.6 |
| Mac mini M4, Metal GPU, for comparison | 358 | 1.6 | 0.9 | 1.4 |
| | 962 | 4.1 | 0.9 | 1.9 |
| | 2,763 | 11.8 | 1.0 | 3.2 |

Medians of three runs on each machine, five for Metal. The Xeon sits in a two-socket Windows desktop where a game was using about half of the processor. The weights were in the file cache. Loading took 0.4 to 0.8 s on the Mac and 2.4 to 2.7 s on Windows. The short log gains little from an edit because it is too short for a checkpoint.

### CPU answers compared with the GPU

In the backbone, the CPU turns the inputs of the matrix products into integers and adds the products exactly. The first half of the layers takes two bytes for each input and the later half takes one. Against the Metal engine on 32 requests in Vietnamese and English, probabilities differed by at most 0.0028 for text, and by at most 0.0015 for pictures that are sRGB and need no resizing. JPEG photos with a Display P3 profile and photos that need resizing differed by up to 0.026, because the two engines decode, convert and resize them with different libraries. No choice changed.

## In a Rust app

The `clef` crate in this folder answers questions inside your own program, without the server. [How to embed it](../../docs/embedding.md)

## API

The server listens on loopback only. The default port is 8914. Send requests to `POST http://127.0.0.1:8914/v1/systemone`.

```json
{
  "model": "clef-flash",
  "state": "The room is dark and empty. The speakers are silent.",
  "questions": {
    "turn_on_display": { "type": "noul", "instructions": "Should the display turn on?" },
    "room_state": {
      "type": "choice",
      "instructions": "What is happening in the room?",
      "criteria": { "empty": "Nobody is present", "asleep": "Someone is asleep", "awake": "Someone is awake" }
    }
  }
}
```

| `type` | Result | `criteria` |
|---|---|---|
| `noul` | Probability of a yes answer, from 0 to 1 | Optional |
| `choice` | Selected choice, confidence and per-choice probabilities | Object mapping names to descriptions |
| `score` | Score on a scale and confidence | Array of descriptions ordered from low to high |

Pass base64-encoded images in `images`. In the reply, `usage.latency_ms` is the server processing time and `usage.cached_tokens` is the number of reused tokens.

## How the cache works

Clef 0.2.0 reuses four things: a byte-identical request with its answer, the system prefix, matching images and up to four intermediate checkpoints for long states. Image content and placement must also match for reuse.

Each additional checkpoint costs about 50 MB of state. They are copied inside the pass that reads the prompt, so a checkpoint does not need a pass of its own. On NVIDIA the matrix products still stop at each checkpoint, because a product of another length can round differently.

Call `POST /v1/cache/clear` to reset the cache between measurements.

## Windows with NVIDIA

The Windows x64 build with the `cuda` feature uses GPU 0. The tested configuration was an RTX 4060 with 8 GB of VRAM, driver 616.64 and CUDA Toolkit 13.2.1. After building, run `run.cmd` from `models/clef/`. To change the port, use `run.cmd 8915`.

To build from source, open the **x64 Native Tools Command Prompt for VS 2022**. Install Rust MSVC 1.89 or later, CUDA Toolkit 13.2 with nvcc, cuRAND and cuBLAS, and LLVM. Adjust the LLVM path as needed. Without `--features cuda`, the build uses the [CPU](#cpu).

```bat
set "CUDA_TOOLKIT_PATH=%CUDA_PATH%"
set "LIBCLANG_PATH=C:\Program Files\LLVM\bin"
set "PATH=%CUDA_TOOLKIT_PATH%\bin\x64;%CUDA_TOOLKIT_PATH%\bin;%LIBCLANG_PATH%;%PATH%"
cargo build --release --locked --features cuda
run.cmd
```

Clef uses NVIDIA’s [cuda-core](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-core) to manage memory and launch kernels. `nvcc` compiles CUDA C++ to PTX targeting compute capability 8.9. Backbone weights stay in 4-bit MLX format on the GPU.

- **Short chunks.** For up to 128 tokens and an output width divisible by 64, `u4_gemm` unpacks groups of 64 weights into shared memory and multiplies them on Tensor Cores. Projections with 32 outputs use cuBLAS.
- **Longer chunks.** Clef unpacks each matrix once per pass, which reads up to two chunks of 512 tokens, and calls cuBLAS for each chunk. Both paths use FP16 inputs and FP32 accumulation.
- **Vision.** The image encoder uses FP32 cuBLAS and reuses buffers across layers. It reads PNG, JPEG and WebP and converts colour profiles to sRGB. Larger images and longer contexts require more VRAM.
- **Decision head.** Clef batches choices across questions. For 64-dimensional attention heads, one CUDA kernel computes scores, softmax and weighted sums for all heads in a single pass. BF16 projections with one to four rows and at least 64 inputs share weights across rows within a warp.

### Which CUDA kernel runs

For a valid 4-bit projection, increasing the input from **128 to 129 rows** can change which kernel runs. The diagram follows the [CUDA dispatch code](src/qwen35/cuda.rs). No NVIDIA timings have been published.

```mermaid
flowchart LR
    A["Input matrix<br/>m rows, k columns"] --> B{"m ≤ 128 and n divisible by 64?"}
    B -->|Yes| C["u4_gemm<br/>Unpack 64 weights at a time"]
    C --> D["Tensor Cores<br/>FP32 accumulation"]
    B -->|No| E["Unpack the full matrix<br/>once per pass"]
    E --> F["cuBLAS<br/>FP32 accumulation"]
```

Here `k` must be divisible by 64 and `n` is the output width. A projection with 32 outputs always uses cuBLAS, even for a single row.

[CUDA kernel source](native/cuda/quantized.cuh)

## Tests

Run `cargo test --release --locked` for the small tests. With `model/` installed, run `cargo test --release --locked -- --include-ignored` to cover the API, inputs longer than 512 tokens, images and caching with the full model. Add `--features cpu` on a Mac or `--features cuda` on Windows to test that engine.

The small tests compare every kernel level the processor has with plain Rust. `CLEF_CPU_OFF=avx2` or `CLEF_CPU_OFF=i8mm,dotprod` makes the server use a lower level.

## Model

[Download the checkpoint](../../README.md#start-the-clef-server) into `model/` (6.2 GB). Clef uses the 4-bit MLX version of Cloudflare’s [clef-flash](https://huggingface.co/Cloudflare/clef-flash), licensed under Apache 2.0. The benchmarks used revision `b5adbe2c3a95200d4bf04a0727c8ec457157d5e1`.

## Source layout

| Path | Responsibility |
|---|---|
| `src/engine.rs`, `src/request.rs` | The library: engine thread, requests and replies |
| `src/server.rs` | HTTP requests on 127.0.0.1, on top of the library |
| `src/clef.rs`, `src/clef_gpu.rs`, `native/metal/clef.*` | Question parsing and decision head |
| `src/qwen35.rs`, `native/metal/backbone.*` | 32-layer backbone |
| `src/vision.rs`, `native/metal/vision.*` | Image encoding |
| `src/cpu/`, `src/*/cpu.rs` | CPU engine: thread pool and kernels, then the backbone, decision head and image encoder |
| `src/cuda.rs`, `src/*/cuda.rs`, `native/cuda/` | GPU memory, inference and CUDA kernels |
| `src/checkpoint.rs` | Weight loading |

## Credits

Adapted from [inferrax](https://github.com/erfanzar/inferrax) by Erfan Zare Chavoshi under the [MIT license](LICENSE).
