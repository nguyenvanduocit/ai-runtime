// The Clef joint head: FP32 activations over BF16 weights.
//
// Buffers are given as views: the host binds each at its first element and passes the row
// stride (`ld*`), so a head of an attention block or a slice of rows needs no copy.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Params {
    uint m, n, k;
    uint lda, ldb, ldc;
    uint mode;   // gemm: 1 = B is stored N x K (transposed). add: rows of the source.
    uint btype;  // gemm and add, element type of the second operand: 0 = F32, 1 = BF16
    uint has_bias;
    float f0, f1, f2, f3;
};

inline float clef_bf16(ushort bits) { return as_type<float>(uint(bits) << 16); }

inline float clef_load(device const uchar *base, ulong index, uint type) {
    if (type == 0u) return reinterpret_cast<device const float *>(base)[index];
    return clef_bf16(reinterpret_cast<device const ushort *>(base)[index]);
}

inline float4 clef_load4(device const uchar *base, ulong index, uint type) {
    if (type == 0u) return float4(reinterpret_cast<device const packed_float4 *>(base + index * 4u)[0]);
    const ushort4 bits = ushort4(reinterpret_cast<device const packed_ushort4 *>(base + index * 2u)[0]);
    return as_type<float4>(uint4(bits) << 16);
}

// Copy a 32x32 tile whose element (r, s) is base[(r0 + r) * stride + s0 + s] into
// threadgroup memory, four at a time by 128 threads; zero past rows x cols.
inline void clef_stage(threadgroup float *tile, device const uchar *base, uint type, uint stride,
                       uint r0, uint s0, uint rows, uint cols, uint tid) {
    if (r0 + 32u <= rows && s0 + 32u <= cols) {
        for (uint cell = tid; cell < 256u; cell += 128u) {
            const uint r = cell >> 3, s = (cell & 7u) * 4u;
            reinterpret_cast<threadgroup float4 *>(tile)[cell] =
                clef_load4(base, ulong(r0 + r) * stride + s0 + s, type);
        }
        return;
    }
    for (uint at = tid; at < 1024u; at += 128u) {
        const uint r = r0 + (at >> 5), s = s0 + (at & 31u);
        tile[at] = (r < rows && s < cols) ? clef_load(base, ulong(r) * stride + s, type) : 0.0f;
    }
}

// ---------------------------------------------------------------------------- matrix product

// C[m,n] = A[m,k] . B[k,n] (+ bias[n]). One threadgroup of four SIMD-groups computes a 32x32
// tile; each SIMD-group owns a 16x16 quadrant as four 8x8 accumulators. The operands are
// staged in threadgroup memory 32 columns of K at a time, zero padded past the edges. A
// transposed B (stored n x k) is staged as stored and transposed by simdgroup_load.
// Grid in threadgroups: (ceil(n/32), ceil(m/32)). Threads: 128.
kernel void clef_gemm(device const float *a [[buffer(0)]],
                      device const uchar *b [[buffer(1)]],
                      device float *c [[buffer(2)]],
                      device const ushort *bias [[buffer(3)]],
                      constant Params &p [[buffer(8)]],
                      uint2 tgid [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.y * 32u, n0 = tgid.x * 32u;
    threadgroup float A[32 * 32];  // [m][k]
    threadgroup float B[32 * 32];  // as stored: [n][k] when transposed, else [k][n]
    threadgroup float C[4 * 256];

    const uint row = (sg >> 1) * 16u, col = (sg & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        clef_stage(A, reinterpret_cast<device const uchar *>(a), 0u, p.lda, m0, k0, p.m, p.k, tid);
        const bool transposed = p.mode == 1u;
        if (transposed) {
            clef_stage(B, b, p.btype, p.ldb, n0, k0, p.n, p.k, tid);
        } else {
            clef_stage(B, b, p.btype, p.ldb, k0, n0, p.k, p.n, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 am[2], bm[2];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(am[i], A + (row + i * 8u) * 32u + kk, 32u);
                if (transposed) {
                    simdgroup_load(bm[i], B + (col + i * 8u) * 32u + kk, 32u, ulong2(0, 0), true);
                } else {
                    simdgroup_load(bm[i], B + kk * 32u + col + i * 8u, 32u);
                }
            }
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
            }
        }
    }

    threadgroup float *quadrant = C + sg * 256u;  // [16][16]
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], quadrant + i * 128u + j * 8u, 16u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint at = lane; at < 256u; at += 32u) {
        const uint m = m0 + row + (at >> 4), n = n0 + col + (at & 15u);
        if (m < p.m && n < p.n) {
            float value = quadrant[at];
            if (p.has_bias == 1u) value += clef_bf16(bias[n]);
            c[ulong(m) * p.ldc + n] = value;
        }
    }
}

// ---------------------------------------------------------------------------- rows

// Layer norm of each row. Grid in threadgroups: (rows). Threads: 32 (one SIMD-group).
kernel void clef_layer_norm(device const float *x [[buffer(0)]],
                            device const ushort *weight [[buffer(1)]],
                            device const ushort *bias [[buffer(2)]],
                            device float *y [[buffer(3)]],
                            constant Params &p [[buffer(8)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    device const float *in = x + ulong(row) * p.lda;
    device float *out = y + ulong(row) * p.ldc;
    float sum = 0.0f;
    for (uint i = lane; i < p.n; i += 32u) sum += in[i];
    const float mean = simd_sum(sum) / float(p.n);
    float squares = 0.0f;
    for (uint i = lane; i < p.n; i += 32u) squares += (in[i] - mean) * (in[i] - mean);
    const float scale = rsqrt(simd_sum(squares) / float(p.n) + p.f0);
    for (uint i = lane; i < p.n; i += 32u) {
        out[i] = (in[i] - mean) * scale * clef_bf16(weight[i]) + clef_bf16(bias[i]);
    }
}

// Softmax of f0 * row, in place. Grid in threadgroups: (rows). Threads: 32.
kernel void clef_softmax(device float *x [[buffer(0)]],
                         constant Params &p [[buffer(8)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    device float *values = x + ulong(row) * p.lda;
    float top = -INFINITY;
    for (uint i = lane; i < p.n; i += 32u) top = max(top, values[i] * p.f0);
    top = simd_max(top);
    float sum = 0.0f;
    for (uint i = lane; i < p.n; i += 32u) {
        const float e = exp(values[i] * p.f0 - top);
        values[i] = e;
        sum += e;
    }
    const float total = simd_sum(sum);
    for (uint i = lane; i < p.n; i += 32u) values[i] /= total;
}

// ---------------------------------------------------------------------------- elementwise

// Abramowitz and Stegun 7.1.26: |error| < 1.5e-7, the resolution of FP32 near one.
inline float clef_erf(float x) {
    const float a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
                       + t * (-1.453152027f + t * 1.061405429f))));
    return copysign(1.0f - poly * exp(-a * a), x);
}

kernel void clef_gelu(device float *x [[buffer(0)]],
                      constant Params &p [[buffer(8)]],
                      uint2 id [[thread_position_in_grid]]) {
    const ulong at = ulong(id.y) * p.lda + id.x;
    const float v = x[at];
    x[at] = 0.5f * v * (1.0f + clef_erf(v * M_SQRT1_2_F));
}

// y[m,n] += x[m,n], or += x[0,n] when x has one row (mode). Grid: (n, m).
kernel void clef_add(device float *y [[buffer(0)]],
                     device const uchar *x [[buffer(1)]],
                     constant Params &p [[buffer(8)]],
                     uint2 id [[thread_position_in_grid]]) {
    const uint from = p.mode == 1u ? 0u : id.y;
    y[ulong(id.y) * p.lda + id.x] += clef_load(x, ulong(from) * p.ldb + id.x, p.btype);
}

// ---------------------------------------------------------------------------- head specific

// out[span, n] = mean of h[start..end, n]. Grid: (n, spans).
kernel void clef_span_mean(device const float *h [[buffer(0)]],
                           device const uint2 *spans [[buffer(1)]],
                           device float *out [[buffer(2)]],
                           constant Params &p [[buffer(8)]],
                           uint2 id [[thread_position_in_grid]]) {
    const uint2 span = spans[id.y];
    float sum = 0.0f;
    for (uint row = span.x; row < span.y; ++row) sum += h[ulong(row) * p.lda + id.x];
    out[ulong(id.y) * p.ldc + id.x] = sum / float(max(span.y - span.x, 1u));
}

// out[option] = [field, option, field * option, |field - option|]. Grid: (width, options).
kernel void clef_features(device const float *field [[buffer(0)]],
                          device const float *options [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant Params &p [[buffer(8)]],
                          uint2 id [[thread_position_in_grid]]) {
    const float f = field[id.x], o = options[ulong(id.y) * p.lda + id.x];
    device float *row = out + ulong(id.y) * p.ldc;
    row[id.x] = f;
    row[p.n + id.x] = o;
    row[2u * p.n + id.x] = f * o;
    row[3u * p.n + id.x] = fabs(f - o);
}

// logit = f0 * <word, anchor> / |word| + f2 * (f1 * cos(field, option) + residual), where
// anchor is question + global, normalized. p.k is the width of words, p.n of field and option.
kernel void clef_logits(device const float *words [[buffer(0)]],
                        device const float *question [[buffer(1)]],
                        device const float *global_row [[buffer(2)]],
                        device const float *field [[buffer(3)]],
                        device const float *options [[buffer(4)]],
                        device const float *residual [[buffer(5)]],
                        device float *out [[buffer(6)]],
                        constant Params &p [[buffer(8)]],
                        uint j [[thread_position_in_grid]]) {
    device const float *word = words + ulong(j) * p.lda;
    float dot_word = 0.0f, anchor_sq = 0.0f, word_sq = 0.0f;
    for (uint i = 0; i < p.k; ++i) {
        const float anchor = question[i] + global_row[i];
        dot_word += word[i] * anchor;
        anchor_sq += anchor * anchor;
        word_sq += word[i] * word[i];
    }
    const float prior = p.f0 * dot_word / max(sqrt(anchor_sq), 1e-12f) / max(sqrt(word_sq), 1e-12f);

    device const float *option = options + ulong(j) * p.ldb;
    float dot_field = 0.0f, field_sq = 0.0f, option_sq = 0.0f;
    for (uint i = 0; i < p.n; ++i) {
        dot_field += field[i] * option[i];
        field_sq += field[i] * field[i];
        option_sq += option[i] * option[i];
    }
    const float cosine = dot_field / max(sqrt(field_sq) * sqrt(option_sq), 1e-8f);
    out[j] = prior + p.f2 * (p.f1 * cosine + residual[ulong(j) * p.ldc]);
}
