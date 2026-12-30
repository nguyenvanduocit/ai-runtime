struct Params {
    U m, n, k, lda, ldb, ldc, mode, btype, bias;
    float f[4];
};
struct Args {
    float *v[7];
};

__device__ inline float read_value(const float *v, U i, U is_bf) {
    return is_bf ? bf(((const BF *)v)[i]) : v[i];
}

// For 1..4 queries, give a warp one output column. Reuse each BF16
// weight across all rows and reduce in registers without a tile barrier.
KERNEL head_linear_small(Args args, Params p) {
    U col = index1() / 32, lane = threadIdx.x % 32;
    if (col >= p.n)
        return;
    const BF *w = (const BF *)args.v[1] + col * p.ldb;
    float acc[4] = {};
    for (U i = lane; i < p.k; i += 32) {
        float weight = bf(w[i]);
#pragma unroll
        for (U row = 0; row < 4; row++)
            if (row < p.m)
                acc[row] += args.v[0][row * p.lda + i] * weight;
    }
#pragma unroll
    for (U row = 0; row < 4; row++) {
        if (row < p.m) {
            float result = sum(acc[row]);
            if (!lane)
                args.v[2][row * p.ldc + col] = result + (p.bias ? bf(((const BF *)args.v[3])[col]) : 0.f);
        }
    }
}

// One block per (head, query). Each warp streams a disjoint subset of
// the keys and keeps two channels of the unnormalized result per lane.
KERNEL head_attention64(const float *q, const float *kv, float *out, U keys, U q_stride, U kv_stride,
                        U out_stride) {
    U lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
    U col = blockIdx.x * 64 + lane, width = gridDim.x * 64;
    q += blockIdx.y * q_stride + col;
    out += blockIdx.y * out_stride + col;
    float q0 = q[0], q1 = q[32];
    float top = -CUDART_INF_F, total = 0, a = 0, b = 0;
    for (U i = warp; i < keys; i += warps) {
        const float *k = kv + i * kv_stride + col;
        float score = sum(q0 * k[0] + q1 * k[32]) * .125f;
        float2 weights = update_softmax(score, top, total);
        a = a * weights.x + k[width] * weights.y;
        b = b * weights.x + k[width + 32] * weights.y;
    }
    if (warps == 1) {
        out[0] = a / total;
        out[32] = b / total;
        return;
    }

    // Eight nonempty partitions. Rescale to a common maximum before
    // combining their numerators and denominators in the first warp.
    __shared__ float partial[8][64];
    __shared__ float2 stats[8];
    partial[warp][lane] = a;
    partial[warp][lane + 32] = b;
    if (!lane)
        stats[warp] = make_float2(top, total);
    __syncthreads();
    if (warp)
        return;
    float2 part = lane < 8 ? stats[lane] : make_float2(-CUDART_INF_F, 0.f);
    float peak = part.x;
    for (int d = 4; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float scale = lane < 8 ? expf(part.x - peak) : 0.f;
    float denom = sum(scale * part.y);
    a = b = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float factor = __shfl_sync(0xffffffff, scale, i);
        a += partial[i][lane] * factor;
        b += partial[i][lane + 32] * factor;
    }
    out[0] = a / denom;
    out[32] = b / denom;
}

// The decision head uses FP32 accumulation for BF16 weights.
__device__ void matmul(const float *a, const float *b, float *out, const BF *bias, Params p) {
    __shared__ float x[16][16], w[16][17];
    U i = threadIdx.x / 16, j = threadIdx.x % 16, r = blockIdx.y * 16 + i, c = blockIdx.x * 16 + j;
    float v = 0;
    for (U base = 0; base < p.k; base += 16) {
        x[i][j] = (r < p.m && base + j < p.k) ? a[r * p.lda + base + j] : 0;
        if (p.mode) {
            U row = blockIdx.x * 16 + i;
            w[i][j] = (row < p.n && base + j < p.k) ? read_value(b, row * p.ldb + base + j, p.btype) : 0;
        } else {
            w[j][i] = (c < p.n && base + i < p.k) ? read_value(b, (base + i) * p.ldb + c, p.btype) : 0;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; k++)
            v += x[i][k] * w[j][k];
        __syncthreads();
    }
    if (r < p.m && c < p.n)
        out[r * p.ldc + c] = v + (p.bias ? bf(bias[c]) : 0.f);
}

__device__ void norm(const float *x, const BF *w, const BF *b, float *y, U n, float eps) {
    U l = threadIdx.x;
    float s = 0;
    for (U i = l; i < n; i += 32)
        s += x[i];
    float mean = sum(s) / n;
    s = 0;
    for (U i = l; i < n; i += 32) {
        float t = x[i] - mean;
        s += t * t;
    }
    float inv = rsqrtf(sum(s) / n + eps);
    for (U i = l; i < n; i += 32)
        y[i] = (x[i] - mean) * inv * bf(w[i]) + bf(b[i]);
}

__device__ inline float gelu(float v) { return .5f * v * (1.f + erff(v * .7071067811865475f)); }

// Kernel IDs follow src/clef_gpu.rs.
KERNEL head(U op, Args args, Params p) {
    auto v = args.v;
    U lane = threadIdx.x, r = blockIdx.x;
    if (op == 0) {
        matmul(v[0], v[1], v[2], (BF *)v[3], p);
    } else if (op == 1) {
        norm(v[0] + r * p.lda, (BF *)v[1], (BF *)v[2], v[3] + r * p.ldc, p.n, p.f[0]);
    } else if (op == 2) {
        float *x = v[0] + r * p.lda;
        float top = -CUDART_INF_F, s = 0;
        for (U i = lane; i < p.n; i += 32)
            top = fmaxf(top, x[i] * p.f[0]);
        for (int d = 16; d; d >>= 1)
            top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, d));
        for (U i = lane; i < p.n; i += 32) {
            x[i] = expf(x[i] * p.f[0] - top);
            s += x[i];
        }
        float total = sum(s);
        for (U i = lane; i < p.n; i += 32)
            x[i] /= total;
    } else if (op == 7) {
        float dot = 0, aa = 0, bb = 0;
        for (U i = lane; i < p.k; i += 32) {
            float a = v[1][i] + v[2][i], b = v[0][r * p.lda + i];
            dot += a * b;
            aa += a * a;
            bb += b * b;
        }
        float prior = p.f[0] * sum(dot) / fmaxf(sqrtf(sum(aa)), 1e-12f) / fmaxf(sqrtf(sum(bb)), 1e-12f);
        dot = aa = bb = 0;
        for (U i = lane; i < p.n; i += 32) {
            float a = v[3][i], b = v[4][r * p.ldb + i];
            dot += a * b;
            aa += a * a;
            bb += b * b;
        }
        float cosine = sum(dot) / fmaxf(sqrtf(sum(aa)) * sqrtf(sum(bb)), 1e-8f);
        if (!lane)
            v[6][r] = prior + p.f[2] * (p.f[1] * cosine + v[5][r * p.ldc]);
    } else {
        U x = index1(), y = blockIdx.y, i = y * p.lda + x;
        if (x >= p.n)
            return;
        if (op == 3)
            v[0][i] = gelu(v[0][i]);
        if (op == 4)
            v[0][i] += read_value(v[1], (p.mode ? 0 : y) * p.ldb + x, p.btype);
        if (op == 5) {
            uint2 span = ((uint2 *)v[1])[y];
            float s = 0;
            for (U j = span.x; j < span.y; j++)
                s += v[0][j * p.lda + x];
            v[2][y * p.ldc + x] = s / max(1u, span.y - span.x);
        }
        if (op == 6) {
            float f = v[0][x], o = v[1][i];
            float *dst = v[2] + y * p.ldc + x;
            dst[0] = f;
            dst[p.n] = o;
            dst[2 * p.n] = f * o;
            dst[3 * p.n] = fabsf(f - o);
        }
    }
}
