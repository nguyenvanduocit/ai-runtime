// Kernel entry points are loaded by name from Rust. One warp per reduction.
#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>
using U = unsigned;
using BF = unsigned short;
#define KERNEL extern "C" __global__ void

__device__ inline float bf(BF b) { return __uint_as_float(U(b) << 16); }
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float sum(float x) {
    for (int s = 16; s; s >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, s);
    return x;
}
__device__ inline U index1() { return blockIdx.x * blockDim.x + threadIdx.x; }

// Online softmax always has one weight equal to 1. Evaluate only the
// exponential of the difference and assign it to the smaller of the pair.
__device__ inline float2 update_softmax(float score, float &top, float &total) {
    float scale = expf(-fabsf(score - top));
    float2 weights = score > top ? make_float2(scale, 1.f) : make_float2(1.f, scale);
    top = fmaxf(top, score);
    total = total * weights.x + weights.y;
    return weights;
}

#include "../../kernels/quantization/clef.cuh"
#include "backbone.cuh"
#include "head.cuh"
#include "vision.cuh"
