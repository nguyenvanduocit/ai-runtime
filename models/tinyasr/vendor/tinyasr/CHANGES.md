# Changes from the original

This is [tinyasr](https://github.com/dkaraush/tinyasr) by Dmytro Karaush at commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, under the Apache License 2.0 in [LICENSE](LICENSE). The crate was changed for AI Runtime:

- An `accelerate` feature with vDSP features, matrix products on the Apple matrix unit (M4, A18; asked at run time, NEON otherwise), and hooks for Metal, Core ML and CUDA.
- x86-64: the AVX2 and AVX-512 float kernels use fused multiply-adds, and there is an AVX2 kernel six rows high. Their results differ from the unfused SSE2 and AVX ones by rounding only.
- The relative position scores of attention are added row by row, without a buffer of all positions.
- Integer weights are packed for the CPU straight from the file's bytes (`Quant::from_file`).
- `Transcription` keeps one second of audio before speech. The first word was often wrong when audio came in small blocks, and the text depended on the size of the blocks.
- `Transcription::set_blank_penalty` and `push_blocks`.

The other language models and the C header are left out.
