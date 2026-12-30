// Each MLX word holds eight low-nibble-first weights. Keep the affine
// conversion in FP32 and round only once, identically for both GEMM paths.
struct __align__(16) Eight {
    half values[8];
};

__device__ inline Eight decode_word(const U *w, U i, U words) {
    const BF *sc = reinterpret_cast<const BF *>(w + words);
    float scale = bf(sc[i / 8]), bias = bf(sc[words / 8 + i / 8]);
    U v = w[i];
    Eight result;
#pragma unroll
    for (int j = 0; j < 8; j++)
        result.values[j] = __float2half(float((v >> (4 * j)) & 15) * scale + bias);
    return result;
}

// Long chunks and narrow projections reuse an expanded matrix through cuBLAS.
KERNEL unpack(const U *w, Eight *dst, U words) {
    U i = index1();
    if (i < words)
        dst[i] = decode_word(w, i, words);
}

// X[m,k] times W[n,k]^T. For short chunks a block decodes exactly one
// group per output channel at a time. Four warps share the same X and W
// tiles, each accumulating a 32x32 quadrant. K and N are multiples of 64.
KERNEL u4_gemm(const half *x, const U *w, float *y, U m, U n, U k) {
    using namespace nvcuda;
    constexpr int stride = 72; // skew adjacent rows by 16 bytes across shared memory banks
    __shared__ __align__(32) half a[64][stride], b[64][stride];
    __shared__ __align__(32) float edge[4][16 * 16];
    U tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    U row = blockIdx.y * 64, col = blockIdx.x * 64;
    U r = (warp / 2) * 32, c = (warp % 2) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(acc[i][j], 0.f);

    for (U base = 0; base < k; base += 64) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            U line = tid / 8 + s * 16, offset = (tid % 8) * 8;
            U word = ((col + line) * k + base + offset) / 8;
            *reinterpret_cast<Eight *>(&b[line][offset]) = decode_word(w, word, n * k / 8);
            uint4 input = make_uint4(0, 0, 0, 0);
            if (row + line < m)
                input = *reinterpret_cast<const uint4 *>(x + (row + line) * k + base + offset);
            *reinterpret_cast<uint4 *>(&a[line][offset]) = input;
        }
        __syncthreads();
#pragma unroll
        for (int d = 0; d < 64; d += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> left[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> right[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(left[i], &a[r + i * 16][d], stride);
                wmma::load_matrix_sync(right[i], &b[c + i * 16][d], stride);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(acc[i][j], left[i], right[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        U first = row + r + i * 16;
        if (first >= m)
            continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float *dst = y + first * n + col + c + j * 16;
            if (first + 16 <= m) {
                wmma::store_matrix_sync(dst, acc[i][j], n, wmma::mem_row_major);
            } else {
                // A fragment has an opaque register layout. Stage the last
                // partial fragment to avoid writing past the final token.
                wmma::store_matrix_sync(edge[warp], acc[i][j], 16, wmma::mem_row_major);
                __syncwarp();
                for (U t = lane; t < (m - first) * 16; t += 32)
                    dst[(t / 16) * n + t % 16] = edge[warp][t];
                __syncwarp();
            }
        }
    }
}
