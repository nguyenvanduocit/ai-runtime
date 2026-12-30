# Clef

![Clef on M4. Reusing 674 of 951 tokens reduced server latency from 4.238 to 1.340 seconds.](../../docs/figures/clef.svg)

**When the questions change, keep the shared description at the start of `state`.** Clef 0.2.0 reuses a byte-identical request and its answer, the system prefix, matching images and up to four intermediate checkpoints for long states. Each additional checkpoint costs about 50 MB of state. On a Mac they are copied inside the pass that reads the prompt, so a checkpoint does not split the prompt into padded pieces. Image content and placement must also match for reuse. Check `usage.cached_tokens` for the number of reused tokens and `usage.latency_ms` for server processing time. Call `POST /v1/cache/clear` to reset the cache between measurements.

[Metal benchmark method](../../docs/README.md#clef) · [12 paired requests](../../docs/data/clef.json) · [CUDA kernel selection](../../README.md#cuda)

Clef runs the 4-bit MLX version of **clef-flash**. It takes a state description, optional images and questions, then scores the possible answers and reports confidence. Both platforms use the same weights directory.

For Vietnamese speech recognition, see [TinyASR and its VieNeu integration](../tinyasr/README.md). It runs independently of Clef.

## macOS

Use Apple Silicon with macOS 26 or later. Metal runs the compute-intensive operations on the GPU. [Download the checkpoint](../../README.md#start-the-clef-server) first, then run these commands from `models/clef/`.

```sh
cargo build --release --locked
target/release/clef model
```

## Windows with NVIDIA

The Windows x64 build uses GPU 0. The tested configuration was an RTX 4060 with 8 GB of VRAM, driver 616.64 and CUDA Toolkit 13.2.1. After building, run `run.cmd` from `models/clef/`. To change the port, use `run.cmd 8915`.

To build from source, open the **x64 Native Tools Command Prompt for VS 2022**. Install Rust MSVC 1.89 or later, CUDA Toolkit 13.2 with nvcc, cuRAND and cuBLAS, and LLVM. Adjust the LLVM path as needed.

```bat
set "CUDA_TOOLKIT_PATH=%CUDA_PATH%"
set "LIBCLANG_PATH=C:\Program Files\LLVM\bin"
set "PATH=%CUDA_TOOLKIT_PATH%\bin\x64;%CUDA_TOOLKIT_PATH%\bin;%LIBCLANG_PATH%;%PATH%"
cargo build --release --locked
run.cmd
```

Clef uses NVIDIA’s [cuda-core](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-core) to manage memory and launch kernels. `nvcc` compiles CUDA C++ to PTX targeting compute capability 8.9. Backbone weights stay in 4-bit MLX format on the GPU.

- **Short chunks.** For up to 128 tokens and an output width divisible by 64, `u4_gemm` unpacks groups of 64 weights into shared memory and multiplies them on Tensor Cores. Projections with 32 outputs use cuBLAS.
- **Longer chunks.** Clef unpacks each matrix once per chunk and calls cuBLAS. Both paths use FP16 inputs and FP32 accumulation.
- **Vision.** The image encoder uses FP32 cuBLAS and reuses buffers across layers. Windows supports PNG, JPEG and WebP. Larger images and longer contexts require more VRAM.
- **Decision head.** Clef batches choices across questions. For 64-dimensional attention heads, one CUDA kernel computes scores, softmax and weighted sums for all heads in a single pass. BF16 projections with one to four rows and at least 64 inputs share weights across rows within a warp.

## Tests

Run `cargo test --release --locked` for small GPU tests. With `model/` installed, run `cargo test --release --locked -- --include-ignored` to cover the API, inputs longer than 512 tokens, images and caching with the full model.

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

Pass base64-encoded images in `images`.

## Model

[Download the checkpoint](../../README.md#start-the-clef-server) into `model/` (6.2 GB). Clef uses the 4-bit MLX version of Cloudflare’s [clef-flash](https://huggingface.co/Cloudflare/clef-flash), licensed under Apache 2.0. The benchmark used revision `b5adbe2c3a95200d4bf04a0727c8ec457157d5e1`.

## Source layout

| Path | Responsibility |
|---|---|
| `src/server.rs` | HTTP requests on 127.0.0.1 |
| `src/clef.rs`, `src/clef_gpu.rs`, `native/metal/clef.*` | Question parsing and decision head |
| `src/qwen35.rs`, `native/metal/backbone.*` | 32-layer backbone |
| `src/vision.rs`, `native/metal/vision.*` | Image encoding |
| `src/cuda.rs`, `src/*/cuda.rs`, `native/cuda/` | GPU memory, inference and CUDA kernels |
| `src/checkpoint.rs` | Weight loading |

## Credits

Adapted from [inferrax](https://github.com/erfanzar/inferrax) by Erfan Zare Chavoshi under the [MIT license](LICENSE).
