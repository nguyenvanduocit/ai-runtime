// The vision tower's kernels. Every weight and bias is BF16, as the checkpoint stores it.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline float v_unpack_bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float v_read_val(device const uchar *base, ulong idx) {
    return v_unpack_bf16(reinterpret_cast<device const ushort *>(base)[idx]);
}

inline half v_read_half(device const uchar *base, ulong idx) {
    return half(clamp(v_read_val(base, idx), -65504.0f, 65504.0f));
}

inline float v_gelu_tanh(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float k0 = 0.7978845608028654f;
    const float k1 = 0.044715f;
    float inner = k0 * (x + k1 * x * x * x);
    return 0.5f * x * (1.0f + tanh(clamp(inner, -15.0f, 15.0f)));
}

inline float v_erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                       - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return s * y;
}

inline float v_gelu_erf(float x) {
    return 0.5f * x * (1.0f + v_erf_approx(x * 0.7071067811865475f));
}

struct VisionNormParams {
    uint rows, cols;
};

// LayerNorm: y = (x - mean) * rsqrt(var + eps) * weight + bias.
// Grid: (rows, 1, 1), threads: (256, 1, 1).
kernel void vision_layernorm(device const float *x [[buffer(0)]],
                             device const uchar *w [[buffer(1)]],
                             device const uchar *b [[buffer(2)]],
                             device float *y [[buffer(3)]],
                             constant VisionNormParams &p [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float partials[8];
    threadgroup float tg_mean, tg_inv;
    device const float *xr = x + ulong(row) * p.cols;
    device float *yr = y + ulong(row) * p.cols;

    float sum = 0.0f;
    for (uint i = tid; i < p.cols; i += 256u) sum += xr[i];
    float sg_s = simd_sum(sum);
    if (lane == 0u) partials[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) tg_mean = tot / float(p.cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mu = tg_mean;
    float vsum = 0.0f;
    for (uint i = tid; i < p.cols; i += 256u) {
        float d = xr[i] - mu;
        vsum += d * d;
    }
    float sg_v = simd_sum(vsum);
    if (lane == 0u) partials[sg] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) tg_inv = rsqrt(tot / float(p.cols) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = tg_inv;
    for (uint i = tid; i < p.cols; i += 256u) {
        float wv = v_read_val(w, i);
        float bv = v_read_val(b, i);
        // The grouping is spelled out: fast math may otherwise pick another and round differently.
        yr[i] = fma(xr[i] - mu, inv * wv, bv);
    }
}

struct VisionGemmParams {
    uint m, n, k;
    // act_mode: 0 = store, 1 = gelu_tanh, 2 = gelu_erf, 3 = add_residual into y, 4 = add_extra (y = out + extra)
    uint act_mode;
    uint w_off; // bytes from the bound offset to the first weight
};

// FP16 copy of the FP32 activations for `matmul2d`, four at a time.
kernel void vision_f32_to_half(device const float *x [[buffer(0)]],
                               device half *xh [[buffer(1)]],
                               uint gid [[thread_position_in_grid]]) {
    reinterpret_cast<device half4 *>(xh)[gid] = half4(reinterpret_cast<device const float4 *>(x)[gid]);
}

// simdgroup_matrix 64x64x32 GEMM: Y[M,N] = X[M,K] @ W[N,K]^T + bias[N]. It runs where K is not
// a multiple of 64 (the second MLP layer, K = 4304).
// Grid: ((N + 63)/64, (M + 63)/64, 1), threads: (128, 1, 1) (4 simdgroups, each owns 32x32).
kernel void vision_gemm_bias(device const float *x [[buffer(0)]],
                             device const uchar *w_raw [[buffer(1)]],
                             device const uchar *b [[buffer(2)]],
                             device float *y [[buffer(3)]],
                             device const float *extra [[buffer(4)]],
                             constant VisionGemmParams &p [[buffer(5)]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    if (n0 >= p.n || m0 >= p.m) return;
    device const uchar *w = w_raw + p.w_off;

    threadgroup half A_tg[64 * 32];
    threadgroup half W_tg[64 * 32];
    threadgroup float C_tg[4 * 256]; // per-simdgroup 8x32 staging strip

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;

    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gm = m0 + r;
            uint gn = n0 + r;
            uint gk = k0 + c;
            A_tg[idx] = (gm < p.m && gk < p.k) ? half(clamp(x[ulong(gm) * p.k + gk], -65504.0f, 65504.0f)) : half(0.0h);
            W_tg[idx] = (gn < p.n && gk < p.k) ? v_read_half(w, ulong(gn) * p.k + gk) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 am[4], bm[4];
            #pragma clang loop unroll(full)
            for (uint im = 0; im < 4u; ++im) {
                simdgroup_load(am[im], A_tg + (sg_m + im * 8u) * 32u + kk, 32u);
            }
            #pragma clang loop unroll(full)
            for (uint in = 0; in < 4u; ++in) {
                simdgroup_load(bm[in], W_tg + (sg_n + in * 8u) * 32u + kk, 32u, ulong2(0, 0), true);
            }
            #pragma clang loop unroll(full)
            for (uint im = 0; im < 4u; ++im) {
                #pragma clang loop unroll(full)
                for (uint in = 0; in < 4u; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], am[im], bm[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *c_sg = C_tg + sg * 256u;
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            simdgroup_store(acc[im][in], c_sg + in * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lane; idx < 256u; idx += 32u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gm = m0 + sg_m + im * 8u + r;
            uint gn = n0 + sg_n + c;
            if (gm < p.m && gn < p.n) {
                float v = c_sg[idx] + v_read_val(b, gn);
                ulong off = ulong(gm) * p.n + gn;
                if (p.act_mode == 1u) {
                    y[off] = v_gelu_tanh(v);
                } else if (p.act_mode == 2u) {
                    y[off] = v_gelu_erf(v);
                } else if (p.act_mode == 3u) {
                    y[off] += v;
                } else if (p.act_mode == 4u) {
                    y[off] = v + extra[off];
                } else {
                    y[off] = v;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void vision_load_w_tile_64x64(device const uchar *w,
                                     threadgroup half *W_tg,
                                     uint n0, uint k0, uint N, uint K,
                                     uint w_off, uint tid) {
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems each)
    bool aligned8 = (w_off & 7u) == 0u;
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(n0 + r_local, N - 1u);
        ulong base_el = ulong(row_g) * K + k0 + chunk * 16u;
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        if (aligned8) {
            device const ushort4 *src4 = reinterpret_cast<device const ushort4 *>(
                reinterpret_cast<device const ushort *>(w) + base_el);
            dst4[0] = half4(as_type<bfloat4>(src4[0]));
            dst4[1] = half4(as_type<bfloat4>(src4[1]));
            dst4[2] = half4(as_type<bfloat4>(src4[2]));
            dst4[3] = half4(as_type<bfloat4>(src4[3]));
        } else {
            device const ushort *s = reinterpret_cast<device const ushort *>(w) + base_el;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ushort4 u = ushort4(s[j * 4u], s[j * 4u + 1u], s[j * 4u + 2u], s[j * 4u + 3u]);
                dst4[j] = half4(as_type<bfloat4>(u));
            }
        }
    }
}

// Double-buffered 64x64x64 GEMM through the Metal tensor `matmul2d`; K % 64 == 0.
// Grid: ((N + 63)/64, (M + 63)/64, 1), threads: (128, 1, 1).
kernel void vision_gemm_nax(device half *x_h [[buffer(0)]],
                            device const uchar *w_raw [[buffer(1)]],
                            device const uchar *b [[buffer(2)]],
                            device float *y [[buffer(3)]],
                            device const float *extra [[buffer(4)]],
                            constant VisionGemmParams &p [[buffer(5)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup uint smem[4096]; // 16 KB: W0 (8 KB) + W1 (8 KB), aliased with tg_c[64*64] float
    threadgroup half *W0 = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W1 = reinterpret_cast<threadgroup half *>(smem + 2048);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.n) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    device const uchar *w = w_raw + p.w_off;
    int K = int(p.k);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W0, extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W1, extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    vision_load_w_tile_64x64(w, W0, uint(n0), 0u, p.n, p.k, p.w_off, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            vision_load_w_tile_64x64(w, buf == 0 ? W1 : W0, uint(n0), uint(next_k), p.n, p.k, p.w_off, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_c, extents<int, BN, BM>());
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 4096u; idx += 128u) {
        uint r = idx >> 6;
        uint c = idx & 63u;
        if (int(r) < m_len && int(c) < n_rem) {
            uint gm = uint(m0) + r;
            uint gn = uint(n0) + c;
            float v = tg_c[idx] + v_read_val(b, gn);
            ulong off = ulong(gm) * p.n + gn;
            if (p.act_mode == 1u) {
                y[off] = v_gelu_tanh(v);
            } else if (p.act_mode == 2u) {
                y[off] = v_gelu_erf(v);
            } else if (p.act_mode == 3u) {
                y[off] += v;
            } else if (p.act_mode == 4u) {
                y[off] = v + extra[off];
            } else {
                y[off] = v;
            }
        }
    }
}
struct VisionAttnParams {
    uint seq_len, heads, head_dim; // head_dim is 72
    uint seq_pad;
};

// A head is padded to 128 columns, two 64-column `matmul2d` tiles.
constant constexpr uint kHeadPad = 128u;

// Apply 2D RoPE and transpose Q/K/V from [seq_len, 3, heads, D] (FP32) into contiguous
// head-major [3, heads, seq_pad, 128] (FP16) with zero-padded tail rows & cols for the attention.
// `freqs` has shape [seq_len, head_dim / 2].
// Grid: (seq_pad, heads, 1), threads: (32, 1, 1).
kernel void vision_rope_qk_to_half(device const float *qkv [[buffer(0)]],
                                   device const float *freqs [[buffer(1)]],
                                   device half *qkv_h [[buffer(2)]],
                                   constant VisionAttnParams &p [[buffer(3)]],
                                   uint2 gid [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    uint tok = gid.x;
    uint h = gid.y;
    if (tok >= p.seq_pad || h >= p.heads) return;
    uint D = p.head_dim;
    uint half_d = D >> 1;
    ulong plane = ulong(p.heads) * p.seq_pad * kHeadPad;
    ulong dst_off = (ulong(h) * p.seq_pad + tok) * kHeadPad;
    device half *qh = qkv_h + dst_off;
    device half *kh = qkv_h + plane + dst_off;
    device half *vh = qkv_h + 2u * plane + dst_off;

    if (tok >= p.seq_len) {
        for (uint d = lane; d < kHeadPad; d += 32u) {
            qh[d] = half(0.0h);
            kh[d] = half(0.0h);
            vh[d] = half(0.0h);
        }
        return;
    }

    uint hdim_all = p.heads * D;
    device const float *q = qkv + ulong(tok) * (3u * hdim_all) + ulong(h) * D;
    device const float *k = q + hdim_all;
    device const float *v = k + hdim_all;
    device const float *fr = freqs + ulong(tok) * half_d;

    for (uint d = lane; d < half_d; d += 32u) {
        float ang = fr[d];
        float cs = cos(ang), sn = sin(ang);
        float q0 = q[d], q1 = q[d + half_d];
        qh[d]          = half(q0 * cs - q1 * sn);
        qh[d + half_d] = half(q1 * cs + q0 * sn);
        float k0 = k[d], k1 = k[d + half_d];
        kh[d]          = half(k0 * cs - k1 * sn);
        kh[d + half_d] = half(k1 * cs + k0 * sn);
        vh[d]          = half(v[d]);
        vh[d + half_d] = half(v[d + half_d]);
    }
    for (uint d = D + lane; d < kHeadPad; d += 32u) {
        qh[d] = half(0.0h);
        kh[d] = half(0.0h);
        vh[d] = half(0.0h);
    }
}

// Online-softmax attention over the whole image through `matmul2d` (32 queries x 64 keys),
// reading head-major FP16 Q/K/V [3, heads, seq_pad, 128].
// Grid: ((seq_len + 31)/32, heads, 1), threads: (128, 1, 1).
kernel void vision_sdpa_nax(device half *qkv_h [[buffer(0)]],
                            device float *out [[buffer(1)]],
                            constant VisionAttnParams &p [[buffer(2)]],
                            uint2 gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BQ = 32, BK = 64, NSG = 4;
    uint q0 = gid.x * uint(BQ);
    uint h = gid.y;
    if (q0 >= p.seq_len || h >= p.heads) return;
    uint q_len = min(uint(BQ), p.seq_len - q0);

    threadgroup float O_tg[BQ * 128]; // 16 KB running output
    threadgroup float S_tg[BQ * BK];  // 8 KB scores / PV tile staging
    threadgroup half  P_tg[BQ * BK];  // 4 KB softmax probabilities
    threadgroup float tg_m[BQ];
    threadgroup float tg_l[BQ];

    const float NEG_BIG = -1e30f;
    const float VALID_THRESH = -1e29f;

    if (tid < uint(BQ)) {
        tg_m[tid] = NEG_BIG;
        tg_l[tid] = 0.0f;
    }

    uint D = p.head_dim;
    uint o_elems = uint(BQ) * kHeadPad;
    for (uint i = tid; i < o_elems; i += 128u) O_tg[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = rsqrt(float(D));
    ulong plane = ulong(p.heads) * p.seq_pad * kHeadPad;
    ulong h_off = ulong(h) * p.seq_pad * kHeadPad;
    device half *Q_h = qkv_h + h_off + ulong(q0) * kHeadPad;
    device half *K_h = qkv_h + plane + h_off;
    device half *V_h = qkv_h + 2u * plane + h_off;

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BQ, BK, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BQ, 64, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tS_out = tensor<threadgroup float, extents<int, BK, BQ>, tensor_inline>(S_tg, extents<int, BK, BQ>());
    auto tP_in  = tensor<threadgroup half, extents<int, BK, BQ>, tensor_inline>(P_tg, extents<int, BK, BQ>());
    auto tPV_out = tensor<threadgroup float, extents<int, 64, BQ>, tensor_inline>(S_tg, extents<int, 64, BQ>());

    // 4 lanes per query row (128 threads / 32 rows), each lane owns 16 keys of BK=64.
    uint row = tid >> 2;          // 0..31
    uint sub = tid & 3u;          // 0..3
    uint c0  = sub * 16u;

    for (uint k0 = 0u; k0 < p.seq_len; k0 += uint(BK)) {
        // 1. S[32, 64] = Q[32, 128] @ K[64, 128]^T directly on NAX from device half!
        auto tQ0 = tensor<device half, dextents<int, 2>, tensor_inline>(
            Q_h, dextents<int, 2>(64, BQ), array<int, 2>{1, int(kHeadPad)});
        auto tK0 = tensor<device half, dextents<int, 2>, tensor_inline>(
            K_h + ulong(k0) * kHeadPad, dextents<int, 2>(64, BK), array<int, 2>{1, int(kHeadPad)});
        auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;

        op_qk.run(tQ0, tK0, s_acc);
        auto tQ1 = tensor<device half, dextents<int, 2>, tensor_inline>(
            Q_h + 64, dextents<int, 2>(64, BQ), array<int, 2>{1, int(kHeadPad)});
        auto tK1 = tensor<device half, dextents<int, 2>, tensor_inline>(
            K_h + ulong(k0) * kHeadPad + 64, dextents<int, 2>(64, BK), array<int, 2>{1, int(kHeadPad)});
        op_qk.run(tQ1, tK1, s_acc);
        s_acc.store(tS_out);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online softmax across 32 rows (4 lanes/row, 16 keys/lane) -> P_tg[32, 64] + rescale O_tg.
        float sv[16];
        float mx = NEG_BIG;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            uint gk = k0 + c0 + j;
            float v = (row < q_len && gk < p.seq_len)
                ? (S_tg[row * uint(BK) + c0 + j] * scale)
                : NEG_BIG;
            sv[j] = v;
            mx = max(mx, v);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1u));
        mx = max(mx, simd_shuffle_xor(mx, 2u));

        float m_old = tg_m[row];
        float m_new = max(m_old, mx);
        float alpha = (m_old > VALID_THRESH && m_new > VALID_THRESH) ? exp(m_old - m_new) : 0.0f;
        float psum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            float pv = (sv[j] > VALID_THRESH && m_new > VALID_THRESH) ? exp(sv[j] - m_new) : 0.0f;
            P_tg[row * uint(BK) + c0 + j] = half(pv);
            psum += pv;
        }
        psum += simd_shuffle_xor(psum, 1u);
        psum += simd_shuffle_xor(psum, 2u);
        if (sub == 0u) {
            tg_m[row] = m_new;
            tg_l[row] = tg_l[row] * alpha + psum;
        }
        if (k0 > 0u && alpha != 1.0f) {
            threadgroup float *orow = O_tg + row * kHeadPad;
            for (uint d = sub * 16u; d < kHeadPad; d += 64u) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) orow[d + j] *= alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. O_tg[32, 128] += P_tg[32, 64] @ V[64, 128], in two 64-column halves.
        for (uint d0 = 0u; d0 < kHeadPad; d0 += 64u) {
            auto tV = tensor<device half, dextents<int, 2>, tensor_inline>(
                V_h + ulong(k0) * kHeadPad + d0, dextents<int, 2>(64, BK), array<int, 2>{1, int(kHeadPad)});
            auto pv_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP_in), decltype(tV), float>();
            op_pv.run(tP_in, tV, pv_acc);
            pv_acc.store(tPV_out);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float *orow = O_tg + row * kHeadPad + d0 + c0;
            threadgroup float *srow = S_tg + row * 64u + c0;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) orow[j] += srow[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. Normalize by tg_l and write out [seq_len, heads, D].
    if (row < q_len) {
        float inv_l = (tg_l[row] > 0.0f) ? (1.0f / tg_l[row]) : 0.0f;
        uint hdim_all = p.heads * D;
        device float *out_r = out + ulong(q0 + row) * hdim_all + ulong(h) * D;
        threadgroup float *orow = O_tg + row * kHeadPad;
        for (uint d = sub * 16u; d < kHeadPad; d += 64u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                if (d + j < D) out_r[d + j] = orow[d + j] * inv_l;
            }
        }
    }
}
