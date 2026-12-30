#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
// Packed parameters are BF16 bit patterns. Keep them packed in 16-bit lanes
// to halve register pressure across wide tiles, widening each scalar on use.
inline float unpack_bf16_1(ushort bits) {
    return float(as_type<bfloat>(bits));
}
// Sequential uint4 BF16 group-64 dot product (the MLX layout as stored, no repacking). Each lane
// owns 8 contiguous nibbles, all in one group (g = col/64 + (lane>>3)): 1 scale/bias unpack per
// lane + 2 float4 X loads.
struct Seq4Row {
    device const uint *words;
    device const ushort *scales, *biases;
};
inline Seq4Row seq4_row(device const uint *words, device const ushort *scales,
                        device const ushort *biases, uint cols, uint row) {
    ulong offset = ulong(row) * cols;
    return {words + offset / 8, scales + offset / 64, biases + offset / 64};
}
template <uint R, uint N, uint S>
inline void seq4_dot(device const float *x, thread const Seq4Row (&rows)[R],
                     uint cols, uint lane, thread float (&sum)[N][R]) {
    uint lg = lane >> 3;
    uint cols4 = cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    for (uint col = 0; col < cols; col += 256 * S) {
        uint pk[S][R];
        float sc[S][R], bi[S][R];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint wi = (col >> 3) + k * 32 + lane;
            uint gi = (col >> 6) + k * 4 + lg;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < R; ++r) {
                pk[k][r] = rows[r].words[wi];
                sc[k][r] = unpack_bf16_1(rows[r].scales[gi]);
                bi[k][r] = unpack_bf16_1(rows[r].biases[gi]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint xoff4 = ((col >> 2) + k * 64) + lane * 2;
            if constexpr (N == 1) {
                float4 xa = x4[xoff4];
                float4 xb = x4[xoff4 + 1];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint p = pk[k][r];
                    float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sc[k][r], bi[k][r]);
                    float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sc[k][r], bi[k][r]);
                    sum[0][r] += dot(wa, xa) + dot(wb, xb);
                }
            } else {
                float4 wa[R], wb[R];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint p = pk[k][r];
                    wa[r] = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sc[k][r], bi[k][r]);
                    wb[r] = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sc[k][r], bi[k][r]);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(i) * cols4 + xoff4];
                    float4 xb = x4[ulong(i) * cols4 + xoff4 + 1];
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < R; ++r) {
                        sum[i][r] += dot(wa[r], xa) + dot(wb[r], xb);
                    }
                }
            }
        }
    }
    for (uint i = 0; i < N; ++i)
        for (uint r = 0; r < R; ++r) sum[i][r] = simd_sum(sum[i][r]);
}
template <uint R, uint N, uint S = 1>
inline void seq4_tile(device const float *x, device const uint *words, device float *y, uint cols,
                      device const ushort *scales, device const ushort *biases, uint rows, uint lane) {
    float sum[N][R] = {};
    Seq4Row tile[R];
    for (uint r = 0; r < R; ++r) tile[r] = seq4_row(words, scales, biases, cols, r);
    seq4_dot<R, N, S>(x, tile, cols, lane, sum);
    if (lane == 0) {
        for (uint i = 0; i < N; ++i)
            for (uint r = 0; r < R; ++r) y[ulong(i) * rows + r] = sum[i][r];
    }
}
// y = W x for short chunks, PairTile rows of x per threadgroup. `affine_lanes` gives each
// SIMD-group one output row (the 32-output projections), `affine_pairs` two (the wide ones).
// `cols` is 4096 or 12288.
constant uint PairTile [[function_constant(0)]];
kernel void affine_lanes(device const float *x [[buffer(0)]],
                         device const uint *words [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant uint &cols [[buffer(3)]],
                         device const ushort *scales [[buffer(4)]],
                         device const ushort *biases [[buffer(5)]],
                         uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row = pos.x / 32, rows = grid.x / 32, first = pos.y * PairTile;
    x += ulong(first) * cols;
    y += ulong(first) * rows + row;
    words += ulong(row) * (cols / 8);
    scales += ulong(row) * (cols / 64);
    biases += ulong(row) * (cols / 64);
    if (PairTile == 8) seq4_tile<1, 8>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 7) seq4_tile<1, 7>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 6) seq4_tile<1, 6>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 5) seq4_tile<1, 5>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 4) seq4_tile<1, 4>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 3) seq4_tile<1, 3>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 2) seq4_tile<1, 2, 2>(x, words, y, cols, scales, biases, rows, lane);
    else seq4_tile<1, 1, 4>(x, words, y, cols, scales, biases, rows, lane);
}
kernel void affine_pairs(device const float *x [[buffer(0)]],
                         device const uint *words [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant uint &cols [[buffer(3)]],
                         device const ushort *scales [[buffer(4)]],
                         device const ushort *biases [[buffer(5)]],
                         uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row = pos.x / 32 * 2, rows = grid.x / 32 * 2, first = pos.y * PairTile;
    x += ulong(first) * cols;
    y += ulong(first) * rows + row;
    words += ulong(row) * (cols / 8);
    scales += ulong(row) * (cols / 64);
    biases += ulong(row) * (cols / 64);
    if (PairTile == 8) seq4_tile<2, 8>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 7) seq4_tile<2, 7>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 6) seq4_tile<2, 6>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 5) seq4_tile<2, 5>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 4) seq4_tile<2, 4>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 3) seq4_tile<2, 3>(x, words, y, cols, scales, biases, rows, lane);
    else if (PairTile == 2) seq4_tile<2, 2, 2>(x, words, y, cols, scales, biases, rows, lane);
    else seq4_tile<2, 1, 2>(x, words, y, cols, scales, biases, rows, lane);
}
// The concurrent encoder separates dependent attention stages with buffer barriers.
struct AttentionShape {
    uint nk, heads, dk, dv, conv, rotary, pos;
    float eps, theta;
    int rope_delta;
};
// The model interleaves the three position axes over its 32 rotary pairs
// (`mrope_interleaved`, sections 11/11/10): pair i turns by axis i % 3 (time, height, width).
inline uint mrope_axis(uint i) { return i % 3u; }
inline float logistic(float x) { return 1.0f / (1.0f + exp(-x)); }
// qk_read / qk_write select the ping-pong slot (0 or 1) of the shared Q/K convolution
// history, so the per-value-head kernels run race-free in place.
inline uint qk_hist_offset(constant AttentionShape &s, uint slot, uint i) {
    uint channels = 2 * s.nk * s.dk + s.heads * s.dv;
    uint base = s.heads * s.dv * s.dk;
    return slot ? (base + (s.conv - 1) * channels + i) : (base + i);
}
inline uint qk_hist_stride(constant AttentionShape &s, uint slot) {
    return slot ? (2 * s.nk * s.dk) : (2 * s.nk * s.dk + s.heads * s.dv);
}
// Linear attention for a chunk of one token: convolution, normalisation, state update and
// gate in one kernel. One threadgroup of 512 threads per value head; conv 4, dk = dv = 128.
kernel void delta_all_head_1(constant AttentionShape &s [[buffer(0)]],
                             device float *state [[buffer(1)]],
                             device const float *weights [[buffer(2)]],
                             device const float *qkv [[buffer(3)]],
                             device const float *z [[buffer(4)]],
                             device const float *b [[buffer(5)]],
                             device const float *a [[buffer(6)]],
                             device float *out [[buffer(7)]],
                             constant uint2 &qk [[buffer(8)]], // (read, write)
                             device atomic_uint *invalid [[buffer(9)]],
                             uint h [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_v[128];
    threadgroup float tg_dec;
    threadgroup float tg_bet;

    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint ratio = s.heads / s.nk;
    uint kv_h = h / ratio;
    bool is_leader = (h % ratio) == 0;

    if (tid < 384) {
        uint kind = tid >> 7;
        uint ch = tid & 127u;
        uint i = (kind == 0) ? (kv_h * 128 + ch)
               : (kind == 1) ? ((s.nk + kv_h) * 128 + ch)
                             : (2 * s.nk * 128 + h * 128 + ch);
        bool is_qk = (kind < 2);
        uint r_off = is_qk ? qk_hist_offset(s, qk.x, i) : (s.heads * 128 * 128 + i);
        uint w_off = is_qk ? qk_hist_offset(s, qk.y, i) : (s.heads * 128 * 128 + i);
        uint r_stride = is_qk ? qk_hist_stride(s, qk.x) : channels;
        uint w_stride = is_qk ? qk_hist_stride(s, qk.y) : channels;
        device float *history = state + w_off;
        device const float *prev_h = state + r_off;
        device const float *cw = weights + i * 4;
        float t0 = prev_h[0], t1 = prev_h[r_stride], t2 = prev_h[2 * r_stride];
        float x = qkv[i];
        bool write_hist = (kind == 2) || is_leader;
        if (!isfinite(x)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        float sum = t0 * cw[0] + t1 * cw[1] + t2 * cw[2] + x * cw[3];
        threadgroup float *dst = (kind == 0) ? tg_q : (kind == 1) ? tg_k : tg_v;
        dst[ch] = sum * logistic(sum);
        if (write_hist) {
            history[0] = t1;
            history[w_stride] = t2;
            history[2 * w_stride] = x;
        }
    } else if (tid == 384) {
        device const float *dt = weights + channels * 4;
        float dt_bias = dt[h];
        float a_log = exp(dt[s.heads + h]);
        float av = a[h], bv = b[h];
        if (!isfinite(av) || !isfinite(bv)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        float tv = av + dt_bias;
        float ex = exp(-abs(tv)), u = 1.0f + ex;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? ex : log(u) * (ex / (u - 1.0f)));
        float dec = exp(-a_log * softplus);
        tg_dec = dec;
        tg_bet = logistic(bv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) { float v = tg_q[j * 32 + lane]; ss += v * v; }
        float sc = rsqrt(128.0f) * rsqrt(simd_sum(ss) + 1e-6f);
        for (uint j = 0; j < 4; ++j) tg_q[j * 32 + lane] *= sc;
    } else if (sg == 1) {
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) { float v = tg_k[j * 32 + lane]; ss += v * v; }
        float sc = rsqrt(simd_sum(ss) + 1e-6f);
        for (uint j = 0; j < 4; ++j) tg_k[j * 32 + lane] *= sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = reinterpret_cast<threadgroup const float4 *>(tg_q)[lane];
    float4 kv = reinterpret_cast<threadgroup const float4 *>(tg_k)[lane];
    float dec = tg_dec, bet = tg_bet;
    uint passes = 32u / n_sg;
    for (uint pass = 0; pass < passes; ++pass) {
        uint local_row = (sg * passes + pass) * 4;
        uint row = h * 128 + local_row;
        device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
        device const float4 *prev4 = reinterpret_cast<device const float4 *>(state + row * 128);
        float4 local0 = prev4[lane];
        float4 local1 = prev4[32 + lane];
        float4 local2 = prev4[64 + lane];
        float4 local3 = prev4[96 + lane];
        float4 vals = *reinterpret_cast<threadgroup const float4 *>(tg_v + local_row);
        float delta0 = (vals.x - dec * simd_sum(dot(local0, kv))) * bet;
        float delta1 = (vals.y - dec * simd_sum(dot(local1, kv))) * bet;
        float delta2 = (vals.z - dec * simd_sum(dot(local2, kv))) * bet;
        float delta3 = (vals.w - dec * simd_sum(dot(local3, kv))) * bet;
        local0 = dec * local0 + kv * delta0;
        local1 = dec * local1 + kv * delta1;
        local2 = dec * local2 + kv * delta2;
        local3 = dec * local3 + kv * delta3;
        memory4[lane] = local0;
        memory4[32 + lane] = local1;
        memory4[64 + lane] = local2;
        memory4[96 + lane] = local3;
        float y0 = simd_sum(dot(local0, qv));
        float y1 = simd_sum(dot(local1, qv));
        float y2 = simd_sum(dot(local2, qv));
        float y3 = simd_sum(dot(local3, qv));
        if (lane == 0) {
            tg_v[local_row + 0] = y0;
            tg_v[local_row + 1] = y1;
            tg_v[local_row + 2] = y2;
            tg_v[local_row + 3] = y3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        device const float4 *norm4 = reinterpret_cast<device const float4 *>(weights + channels * 4 + 2 * s.heads);
        device const float4 *zt4 = reinterpret_cast<device const float4 *>(z + h * 128);
        device float4 *ot4 = reinterpret_cast<device float4 *>(out + h * 128);
        float4 vv = reinterpret_cast<threadgroup const float4 *>(tg_v)[lane];
        float ss = (vv.x * vv.x + vv.y * vv.y) + (vv.z * vv.z + vv.w * vv.w);
        float scale = rsqrt(simd_sum(ss) / 128.0f + s.eps);
        float4 zv = zt4[lane];
        if (!isfinite(zv.x) || !isfinite(zv.y) || !isfinite(zv.z) || !isfinite(zv.w)) {
            atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        }
        float4 g = float4(logistic(zv.x), logistic(zv.y), logistic(zv.z), logistic(zv.w));
        ot4[lane] = vv * (scale * norm4[lane]) * (zv * g);
    }
}
// Full attention for a chunk of a few tokens (under HalfFrom in backbone.m). Q is packed [head, query | gate]; the KV
// cache is FP16, stored as [position, K | V].
kernel void gqa_prepare(constant AttentionShape &s [[buffer(0)]], device half *kv [[buffer(1)]],
                        device const float *norm [[buffer(2)]], device float *q [[buffer(3)]],
                        device const float *k [[buffer(4)]], device const float *v [[buffer(5)]],
                        device atomic_uint *invalid [[buffer(6)]],
                        uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, time = s.pos + pos.y;
    bool query = h < s.heads;
    uint start = query ? h * 2 * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += pos.y * 2 * s.heads * s.dk;
    k += pos.y * width;
    v += pos.y * width;
    device const float *src = query ? q + start : k + start;
    ulong kv_off = (ulong)2 * width * time + start;
    device float *dst = q + start;
    device half *dst_h = kv + kv_off;
    device const float *w = norm + (query ? 0 : s.dk);
    float sum = 0;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    uint pairs = s.rotary / 2;
    float rope_time = float(int(time) + s.rope_delta);
    // Each lane reads both members of a rotary pair before overwriting either.
    for (uint i = lane; i < pairs; i += 32) {
        float a = src[i] * (scale * w[i]);
        float b = src[i+pairs] * (scale * w[i+pairs]);
        float angle = rope_time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (query) {
            dst[i] = r0;
            dst[i+pairs] = r1;
        } else {
            dst_h[i] = half(r0);
            dst_h[i+pairs] = half(r1);
        }
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32) {
        float rv = src[i] * (scale * w[i]);
        if (query) dst[i] = rv;
        else dst_h[i] = half(rv);
    }
    if (!query) {
        for (uint i = lane; i < s.dk; i += 32) dst_h[width+i] = half(v[start+i]);
    }
}
kernel void gqa_prepare_mrope(constant AttentionShape &s [[buffer(0)]], device half *kv [[buffer(1)]],
                              device const float *norm [[buffer(2)]], device float *q [[buffer(3)]],
                              device const float *k [[buffer(4)]], device const float *v [[buffer(5)]],
                              device atomic_uint *invalid [[buffer(6)]],
                              device const uint *mrope_pos [[buffer(7)]],
                              uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, time = s.pos + pos.y;
    bool query = h < s.heads;
    uint start = query ? h * 2 * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += pos.y * 2 * s.heads * s.dk;
    k += pos.y * width;
    v += pos.y * width;
    device const float *src = query ? q + start : k + start;
    ulong kv_off = (ulong)2 * width * time + start;
    device float *dst = q + start;
    device half *dst_h = kv + kv_off;
    device const float *w = norm + (query ? 0 : s.dk);
    float sum = 0;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    uint pairs = s.rotary / 2;
    device const uint *mp3 = mrope_pos + ulong(pos.y) * 3u;
    for (uint i = lane; i < pairs; i += 32) {
        float a = src[i] * (scale * w[i]);
        float b = src[i+pairs] * (scale * w[i+pairs]);
        float angle = float(mp3[mrope_axis(i)]) * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (query) {
            dst[i] = r0;
            dst[i+pairs] = r1;
        } else {
            dst_h[i] = half(r0);
            dst_h[i+pairs] = half(r1);
        }
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32) {
        float rv = src[i] * (scale * w[i]);
        if (query) dst[i] = rv;
        else dst_h[i] = half(rv);
    }
    if (!query) {
        for (uint i = lane; i < s.dk; i += 32) dst_h[width+i] = half(v[start+i]);
    }
}
// Online softmax over the cache, 256 positions at a time, one query token per threadgroup.
kernel void gqa_flash(constant AttentionShape &s [[buffer(0)]],
                      device const half *kv [[buffer(1)]],
                      device const float *q [[buffer(2)]],
                      device float *out [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_q[256];
    threadgroup float tg_scores[256];
    threadgroup float tg_m_new, tg_alpha, tg_tile_sum;

    uint h = group.x;
    uint tok = group.y;
    uint length = s.pos + tok + 1;
    q += tok * 2 * s.heads * s.dk;
    out += tok * s.heads * s.dk;
    if (tid < s.dk) tg_q[tid] = q[2 * h * s.dk + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_h = h / (s.heads / s.nk);
    ulong kv_stride = (ulong)2 * s.nk * s.dk;
    ulong k_base = (ulong)kv_h * s.dk;
    ulong v_base = (ulong)(s.nk + kv_h) * s.dk + tid;
    float inv_sqrt_dk = rsqrt(float(s.dk));

    float acc = 0.0f;
    float m_prev = -INFINITY;
    float l_sum = 0.0f;

    for (uint tile_start = 0; tile_start < length; tile_start += 256) {
        uint tile_len = min(256u, length - tile_start);
        for (uint j = sg; j < tile_len; j += 8) {
            uint tpos = tile_start + j;
            float sum = 0.0f;
            ulong base = ulong(tpos) * kv_stride + k_base;
            for (uint i = lane; i < s.dk; i += 32) sum += tg_q[i] * float(kv[base + i]);
            float score = simd_sum(sum) * inv_sqrt_dk;
            if (lane == 0) tg_scores[j] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            float m_tile = -INFINITY;
            for (uint j = lane; j < tile_len; j += 32) m_tile = max(m_tile, tg_scores[j]);
            m_tile = simd_max(m_tile);
            float m_new = max(m_prev, m_tile);
            float alpha = (m_prev == -INFINITY) ? 0.0f : exp(m_prev - m_new);
            float tsum = 0.0f;
            for (uint j = lane; j < tile_len; j += 32) {
                float p = isfinite(m_new) ? exp(tg_scores[j] - m_new) : 0.0f;
                tg_scores[j] = p;
                tsum += p;
            }
            tsum = simd_sum(tsum);
            if (lane == 0) {
                tg_m_new = m_new;
                tg_alpha = alpha;
                tg_tile_sum = tsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha = tg_alpha;
        m_prev = tg_m_new;
        l_sum = l_sum * alpha + tg_tile_sum;
        if (tid < s.dk) {
            float y = acc * alpha;
            uint j = 0;
            for (; j + 3 < tile_len; j += 4) {
                float v0 = float(kv[(ulong)(tile_start + j + 0) * kv_stride + v_base]);
                float v1 = float(kv[(ulong)(tile_start + j + 1) * kv_stride + v_base]);
                float v2 = float(kv[(ulong)(tile_start + j + 2) * kv_stride + v_base]);
                float v3 = float(kv[(ulong)(tile_start + j + 3) * kv_stride + v_base]);
                y += tg_scores[j + 0] * v0;
                y += tg_scores[j + 1] * v1;
                y += tg_scores[j + 2] * v2;
                y += tg_scores[j + 3] * v3;
            }
            for (; j < tile_len; ++j) {
                y += tg_scores[j] * float(kv[(ulong)(tile_start + j) * kv_stride + v_base]);
            }
            acc = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < s.dk) {
        out[h * s.dk + tid] = (acc / l_sum) * logistic(q[(2 * h + 1) * s.dk + tid]);
    }
}
// Kernels for longer chunks (HalfFrom tokens or more).

struct PrefillGemmParams {
    uint m, rows, cols;
};
struct PrefillGqaParams {
    uint nk, heads, dk, span, pos, rotary;
    float eps, theta;
    int rope_delta;
};
struct PrefillCastParams {
    uint m, cols;
};
// FP16 copy of x[M, K], shared by the projections that follow.
kernel void prefill_f32_to_half(device const float *x [[buffer(0)]],
                                device half *x_h [[buffer(1)]],
                                constant PrefillCastParams &p [[buffer(2)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint g = gid.x;
    uint r = gid.y;
    uint K = p.cols;
    uint G = K >> 6;
    if (r >= p.m || g >= G) return;
    ulong base = ulong(r) * K + ulong(g) * 64u + ulong(lane) * 2u;
    x_h[base] = half(clamp(x[base], -65504.0f, 65504.0f));
    x_h[base + 1u] = half(clamp(x[base + 1u], -65504.0f, 65504.0f));
}
inline half4 prefill_decode_u4_u16(ushort pk) {
    return half4(half(pk & 15u), half((pk >> 4) & 15u),
                 half((pk >> 8) & 15u), half((pk >> 12) & 15u));
}
// Double-buffered 64x64 4-bit group-64 affine tile loader into threadgroup half[64*64] (8 KB).
// 128 threads (NSG=4): each thread loads 2 rows x 16 elems = 32 elems via 2 vectorized ushort4 reads!
inline void prefill_load_u4_tile(device const uchar *w_u4,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 threadgroup half *W_tg,
                                 int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems each)
    uint col_u16 = (uint(k) + chunk * 16u) >> 2;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        device const ushort *w_row = reinterpret_cast<device const ushort *>(w_u4 + ulong(row_g) * (K >> 1));
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + col_u16);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = prefill_decode_u4_u16(pk.x) * sc + bi;
        dst4[1] = prefill_decode_u4_u16(pk.y) * sc + bi;
        dst4[2] = prefill_decode_u4_u16(pk.z) * sc + bi;
        dst4[3] = prefill_decode_u4_u16(pk.w) * sc + bi;
    }
}
// 4-bit affine matrix product through the Metal tensor `matmul2d`: BM x 64 x 64 tiles, the
// weights dequantized into two alternating threadgroup buffers. A tile costs the same however
// few of its BM rows are used, so the rows left over after the 64s go to a smaller one.
template <int BM>
kernel void prefill_u4_nax(device half *x_h [[buffer(0)]],
                           device uchar *w_u4 [[buffer(1)]],
                           device const ushort *scales [[buffer(2)]],
                           device const ushort *biases [[buffer(3)]],
                           device float *y [[buffer(4)]],
                           constant PrefillGemmParams &p [[buffer(5)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BN = 64, BK = 64, NSG = 4;
    threadgroup half W_tg[2][BN * BK]; // 16 KB double-buffered!

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    prefill_load_u4_tile(w_u4, scales, biases, W_tg[0], n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            prefill_load_u4_tile(w_u4, scales, biases, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc.store(tY);
}
template [[host_name("prefill_u4_8")]] kernel decltype(prefill_u4_nax<8>) prefill_u4_nax<8>;
template [[host_name("prefill_u4_16")]] kernel decltype(prefill_u4_nax<16>) prefill_u4_nax<16>;
template [[host_name("prefill_u4_24")]] kernel decltype(prefill_u4_nax<24>) prefill_u4_nax<24>;
template [[host_name("prefill_u4_32")]] kernel decltype(prefill_u4_nax<32>) prefill_u4_nax<32>;
template [[host_name("prefill_u4_40")]] kernel decltype(prefill_u4_nax<40>) prefill_u4_nax<40>;
template [[host_name("prefill_u4_48")]] kernel decltype(prefill_u4_nax<48>) prefill_u4_nax<48>;
template [[host_name("prefill_u4_56")]] kernel decltype(prefill_u4_nax<56>) prefill_u4_nax<56>;
template [[host_name("prefill_u4_64")]] kernel decltype(prefill_u4_nax<64>) prefill_u4_nax<64>;
// Batched DeltaNet depthwise causal convolution over a span of tokens.
kernel void prefill_delta_conv(constant AttentionShape &s [[buffer(0)]],
                               device float *state [[buffer(1)]],
                               device const float *weights [[buffer(2)]],
                               device float *qkv [[buffer(3)]],
                               constant uint3 &win [[buffer(4)]], // (span, qk_read, qk_write)
                               device atomic_uint *invalid [[buffer(5)]],
                               uint i [[thread_position_in_grid]]) {
    uint qk_ch = 2u * s.nk * s.dk;
    uint channels = qk_ch + s.heads * s.dv;
    if (i >= channels) return;
    uint span = win.x, qk_read = win.y, qk_write = win.z;
    bool is_qk = i < qk_ch;
    uint r_off = is_qk ? qk_hist_offset(s, qk_read, i) : (s.heads * s.dv * s.dk + i);
    uint w_off = is_qk ? qk_hist_offset(s, qk_write, i) : (s.heads * s.dv * s.dk + i);
    uint r_stride = is_qk ? qk_hist_stride(s, qk_read) : channels;
    uint w_stride = is_qk ? qk_hist_stride(s, qk_write) : channels;

    device const float *w = weights + ulong(i) * s.conv;
    float taps[4]; // conv is 4
    for (uint j = 0; j + 1u < s.conv; ++j) taps[j] = state[r_off + j * r_stride];
    for (uint t = 0; t < span; ++t) {
        ulong idx = ulong(t) * channels + i;
        float cur = qkv[idx];
        if (!isfinite(cur)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        taps[s.conv - 1u] = cur;
        float sum = 0.0f;
        for (uint j = 0; j < s.conv; ++j) {
            sum += taps[j] * w[j];
            if (j) taps[j - 1u] = taps[j];
        }
        qkv[idx] = sum * logistic(sum);
    }
    for (uint j = 0; j + 1u < s.conv; ++j) state[w_off + j * w_stride] = taps[j];
}
// Batched DeltaNet L2 Q/K normalization + decay/beta preparation for a span of tokens.
kernel void prefill_delta_prepare(constant AttentionShape &s [[buffer(0)]],
                                  device const float *weights [[buffer(1)]],
                                  device float *qkv [[buffer(2)]],
                                  device float *b [[buffer(3)]],
                                  device float *a [[buffer(4)]],
                                  device atomic_uint *invalid [[buffer(5)]],
                                  uint2 pos [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint t = pos.y;
    uint channels = 2u * s.nk * s.dk + s.heads * s.dv;
    qkv += ulong(t) * channels;
    a += ulong(t) * s.heads;
    b += ulong(t) * s.heads;
    if (h < 2u * s.nk) {
        device float *v = qkv + h * s.dk;
        float sum = 0.0f;
        for (uint i = lane; i < s.dk; i += 32u) sum += v[i] * v[i];
        float scale = (h < s.nk ? rsqrt(float(s.dk)) : 1.0f) * rsqrt(simd_sum(sum) + 1e-6f);
        for (uint i = lane; i < s.dk; i += 32u) v[i] *= scale;
    } else if (lane == 0) {
        uint i = h - 2u * s.nk;
        if (!isfinite(a[i]) || !isfinite(b[i])) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        device const float *dt = weights + ulong(channels) * s.conv;
        float tv = a[i] + dt[i];
        float x = exp(-abs(tv)), u = 1.0f + x;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? x : log(u) * (x / (u - 1.0f)));
        a[i] = exp(-exp(dt[s.heads + i]) * softplus);
        b[i] = logistic(b[i]);
    }
}
// Batched DeltaNet recurrent state update for a span of tokens.
// Keeps 4 value rows x 128 cols in registers across the entire slab: reads/writes state ONCE!
kernel void prefill_delta_update(constant AttentionShape &s [[buffer(0)]],
                                 device float *state [[buffer(1)]],
                                 device float *qkv [[buffer(2)]],
                                 device const float *beta [[buffer(3)]],
                                 device const float *decay [[buffer(4)]],
                                 constant uint &span [[buffer(5)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint channels = 2u * s.nk * s.dk + s.heads * s.dv;
    uint ratio = s.heads / s.nk;
    uint row = group * 4u; // dk = dv = 128: four rows of the state at a time
    uint h = row / s.dv;
    uint kh = h / ratio;
    device float4 *mem4 = reinterpret_cast<device float4 *>(state + ulong(row) * 128u);
    float4 local[4];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) local[r] = mem4[r * 32u + lane];
    for (uint t = 0; t < span; ++t) {
        device float *cur = qkv + ulong(t) * channels;
        float4 qv = reinterpret_cast<device const float4 *>(cur + kh * 128u)[lane];
        float4 kv = reinterpret_cast<device const float4 *>(cur + (s.nk + kh) * 128u)[lane];
        device float *vals = cur + 2u * s.nk * 128u + row;
        uint hi = t * s.heads + h;
        float dec = decay[hi], bet = beta[hi];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            float delta = (vals[r] - dec * simd_sum(dot(local[r], kv))) * bet;
            local[r] = dec * local[r] + kv * delta;
            float out_v = simd_sum(dot(local[r], qv));
            if (lane == 0) vals[r] = out_v;
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) mem4[r * 32u + lane] = local[r];
}
// Batched DeltaNet gated RMSNorm output for a span of tokens.
kernel void prefill_delta_gate(constant AttentionShape &s [[buffer(0)]],
                               device const float *weights [[buffer(1)]],
                               device const float *qkv [[buffer(2)]],
                               device const float *z [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               device atomic_uint *invalid [[buffer(5)]],
                               uint2 pos [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, t = pos.y;
    uint channels = 2u * s.nk * s.dk + s.heads * s.dv;
    device const float *v = qkv + ulong(t) * channels + 2u * s.nk * s.dk + h * s.dv;
    device const float *zv = z + (ulong(t) * s.heads + h) * s.dv;
    device float *dst = out + (ulong(t) * s.heads + h) * s.dv;
    device const float *norm = weights + ulong(channels) * s.conv + 2u * s.heads;
    float sum = 0.0f;
    bool bad = false;
    for (uint i = lane; i < s.dv; i += 32u) {
        float x = v[i], g = zv[i];
        bad |= !isfinite(x) || !isfinite(g);
        sum += x * x;
    }
    float scale = rsqrt(simd_sum(sum) / float(s.dv) + s.eps);
    for (uint i = lane; i < s.dv; i += 32u) {
        float g = zv[i];
        float gate = g * logistic(g);
        float y = v[i] * scale * norm[i] * gate;
        bad |= !isfinite(y);
        dst[i] = y;
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}
// Q/K RMSNorm, rotary embedding and KV append. Queries also go to `q_h`, FP16, grouped as
// [64-token block, head, token] for the attention kernel; K and V go to the FP16 cache.
inline ulong prefill_qh_row_index(uint tok, uint h, uint heads, uint dk) {
    return ulong(((tok >> 6) * heads + h) * 64u + (tok & 63u)) * dk;
}
kernel void prefill_gqa_prepare(constant PrefillGqaParams &s [[buffer(0)]],
                                device half *kv_h [[buffer(1)]],
                                device const float *norm [[buffer(2)]],
                                device float *q [[buffer(3)]],
                                device const float *k [[buffer(4)]],
                                device const float *v [[buffer(5)]],
                                device atomic_uint *invalid [[buffer(6)]],
                                device half *q_h [[buffer(7)]],
                                uint2 pos [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint tok = pos.y;
    bool query = h < s.heads;
    // Zero-pad the tail rows of q_h when span is not a multiple of 64.
    if (tok >= s.span) {
        if (query) {
            ulong qh_row = prefill_qh_row_index(tok, h, s.heads, s.dk);
            for (uint i = lane; i < s.dk; i += 32u) q_h[qh_row + i] = half(0.0f);
        }
        return;
    }
    uint time = s.pos + tok;
    uint start = query ? h * 2u * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += ulong(tok) * 2u * s.heads * s.dk;
    k += ulong(tok) * width;
    v += ulong(tok) * width;
    device const float *src = query ? (q + start) : (k + start);
    device float *dst = q + start;
    device half *dst_h = query
        ? (q_h + prefill_qh_row_index(tok, h, s.heads, s.dk))
        : (kv_h + ulong(2u * width) * time + start);
    device const float *w = norm + (query ? 0u : s.dk);
    float sum = 0.0f;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32u) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    uint pairs = s.rotary / 2u;
    float rope_time = float(int(time) + s.rope_delta);
    for (uint i = lane; i < pairs; i += 32u) {
        float a = src[i] * (scale * w[i]);
        float b = src[i + pairs] * (scale * w[i + pairs]);
        float angle = rope_time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (query) {
            dst[i] = r0;
            dst[i + pairs] = r1;
        }
        dst_h[i] = half(clamp(r0, -65504.0f, 65504.0f));
        dst_h[i + pairs] = half(clamp(r1, -65504.0f, 65504.0f));
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32u) {
        float rv = src[i] * (scale * w[i]);
        if (query) dst[i] = rv;
        dst_h[i] = half(clamp(rv, -65504.0f, 65504.0f));
    }
    if (!query) {
        for (uint i = lane; i < s.dk; i += 32u) dst_h[width + i] = half(clamp(v[start + i], -65504.0f, 65504.0f));
    }
}
kernel void prefill_gqa_prepare_mrope(constant PrefillGqaParams &s [[buffer(0)]],
                                      device half *kv_h [[buffer(1)]],
                                      device const float *norm [[buffer(2)]],
                                      device float *q [[buffer(3)]],
                                      device const float *k [[buffer(4)]],
                                      device const float *v [[buffer(5)]],
                                      device atomic_uint *invalid [[buffer(6)]],
                                      device half *q_h [[buffer(7)]],
                                      device const uint *mrope_pos [[buffer(8)]],
                                      uint2 pos [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint tok = pos.y;
    bool query = h < s.heads;
    if (tok >= s.span) {
        if (query) {
            ulong qh_row = prefill_qh_row_index(tok, h, s.heads, s.dk);
            for (uint i = lane; i < s.dk; i += 32u) q_h[qh_row + i] = half(0.0f);
        }
        return;
    }
    uint time = s.pos + tok;
    uint start = query ? h * 2u * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += ulong(tok) * 2u * s.heads * s.dk;
    k += ulong(tok) * width;
    v += ulong(tok) * width;
    device const float *src = query ? (q + start) : (k + start);
    device float *dst = q + start;
    device half *dst_h = query
        ? (q_h + prefill_qh_row_index(tok, h, s.heads, s.dk))
        : (kv_h + ulong(2u * width) * time + start);
    device const float *w = norm + (query ? 0u : s.dk);
    float sum = 0.0f;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32u) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    uint pairs = s.rotary / 2u;
    device const uint *mp3 = mrope_pos + ulong(tok) * 3u;
    for (uint i = lane; i < pairs; i += 32u) {
        float a = src[i] * (scale * w[i]);
        float b = src[i + pairs] * (scale * w[i + pairs]);
        float angle = float(mp3[mrope_axis(i)]) * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (query) {
            dst[i] = r0;
            dst[i + pairs] = r1;
        }
        dst_h[i] = half(clamp(r0, -65504.0f, 65504.0f));
        dst_h[i + pairs] = half(clamp(r1, -65504.0f, 65504.0f));
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32u) {
        float rv = src[i] * (scale * w[i]);
        if (query) dst[i] = rv;
        dst_h[i] = half(clamp(rv, -65504.0f, 65504.0f));
    }
    if (!query) {
        for (uint i = lane; i < s.dk; i += 32u) dst_h[width + i] = half(clamp(v[start + i], -65504.0f, 65504.0f));
    }
}
// FlashAttention through the Metal tensor `matmul2d`: one threadgroup per query head and
// 64 query tokens, 64 cache positions at a time, Q, K and V read as FP16 from device memory.
kernel void prefill_gqa_flash_nax(constant PrefillGqaParams &s [[buffer(0)]],
                                  device half *kv_h [[buffer(1)]],
                                  device half *q_h [[buffer(2)]],
                                  device const float *q_gate [[buffer(3)]],
                                  device float *out [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BK = 64, BD = 64, NSG = 8;
    threadgroup uint smem[4096];        // 16 KB: tg_s[64*64] float aliased with tg_out[64*64] float
    threadgroup float *tg_s = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *tg_out = reinterpret_cast<threadgroup float *>(smem);
    threadgroup half tg_p[BM * BK];     // 8 KB
    threadgroup float tg_m[BM];         // 256 B
    threadgroup float tg_l[BM];         // 256 B
    threadgroup float tg_alpha[BM];     // 256 B -> 24.75 KB total SRAM!

    uint dk = s.dk;
    uint dk4 = dk >> 2;
    int d_chunks = int(dk / 64u); // 4
    uint h = group.x;
    uint q0 = group.y * 64u;
    if (h >= s.heads || q0 >= s.span) return;
    uint q_len = min(64u, s.span - q0);
    uint kv_h_idx = h / (s.heads / s.nk);
    int kv_stride = int(2u * s.nk * dk);
    ulong k_base = ulong(kv_h_idx * dk);
    ulong v_base = ulong((s.nk + kv_h_idx) * dk);
    float inv_sqrt_dk = rsqrt(float(dk));
    device half *qh_base = q_h + ulong((group.y * s.heads + h) * 64u) * dk;

    if (tid < uint(BM)) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tQ0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        qh_base, dextents<int, 2>(BD, BM), array<int, 2>{1, int(dk)});
    auto tK0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        kv_h + k_base, dextents<int, 2>(BD, BK), array<int, 2>{1, kv_stride});
    auto tP = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());
    auto tV0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        kv_h + v_base, dextents<int, 2>(BD, BK), array<int, 2>{1, kv_stride});

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    uchar o_row[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
            o_row[i] = uchar(o0.get_multidimensional_index(i)[1]);
        }
    }

    uint max_kv_len = s.pos + q0 + q_len;
    for (uint k0 = 0; k0 < max_kv_len; k0 += uint(BK)) {
        uint k_len = min(uint(BK), max_kv_len - k0);

        // 1. S = Q @ K^T via direct device half* NAX DMA across d_chunks (ZERO barriers in dc loop!).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        ulong k_row_off = ulong(k0) * ulong(kv_stride) + k_base;
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d0 = uint(dc) * 64u;
            auto tQc = tensor<device half, dextents<int, 2>, tensor_inline>(
                qh_base + d0, dextents<int, 2>(BD, BM), array<int, 2>{1, int(dk)});
            auto tKc = tensor<device half, dextents<int, 2>, tensor_inline>(
                kv_h + k_row_off + d0, dextents<int, 2>(BD, int(k_len)), array<int, 2>{1, kv_stride});
            op_qk.run(tQc, tKc, s_acc);
        }

        auto tS = tensor<threadgroup float, extents<int, BK, BM>, tensor_inline>(tg_s, extents<int, BK, BM>());
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Causal mask + exact FP32 online softmax (8 simdgroups x 8 rows = 64 rows, 2 KV cols/lane).
        for (uint r = sg; r < uint(BM); r += 8u) {
            uint q_abs = s.pos + q0 + r;
            uint ka = k0 + lane;
            uint kb = k0 + lane + 32u;
            bool va = (r < q_len) && (lane < k_len) && (ka <= q_abs);
            bool vb = (r < q_len) && (lane + 32u < k_len) && (kb <= q_abs);
            float sa = va ? (tg_s[r * 64u + lane] * inv_sqrt_dk) : -INFINITY;
            float sb = vb ? (tg_s[r * 64u + lane + 32u] * inv_sqrt_dk) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O accumulators and run O += P @ V via direct device half* NAX DMA (ZERO dc barriers!).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                float al = tg_alpha[o_row[i]];
                o0[i] *= al;
                o1[i] *= al;
                o2[i] *= al;
                o3[i] *= al;
            }
        }
        ulong v_row_off = ulong(k0) * ulong(kv_stride) + v_base;
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d0 = uint(dc) * 64u;
            auto tVc = tensor<device half, dextents<int, 2>, tensor_inline>(
                kv_h + v_row_off + d0, dextents<int, 2>(BD, int(k_len)), array<int, 2>{1, kv_stride});
            if (dc == 0) op_pv.run(tP, tVc, o0);
            else if (dc == 1) op_pv.run(tP, tVc, o1);
            else if (dc == 2) op_pv.run(tP, tVc, o2);
            else op_pv.run(tP, tVc, o3);
        }
    }

    // 4. Normalize by l_row, apply the sigmoid output gate, write out[q0..q0+q_len, h, dk].
    auto tO = tensor<threadgroup float, extents<int, BD, BM>, tensor_inline>(tg_out, extents<int, BD, BM>());
    device const float4 *qg4 = reinterpret_cast<device const float4 *>(q_gate);
    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    for (int dc = 0; dc < d_chunks; ++dc) {
        if (dc == 0) o0.store(tO);
        else if (dc == 1) o1.store(tO);
        else if (dc == 2) o2.store(tO);
        else o3.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d4 = uint(dc) * 16u;
        for (uint idx = tid; idx < uint(BM * 16); idx += 256u) {
            uint r = idx >> 4;
            uint dl4 = idx & 15u;
            if (r < q_len) {
                float denom = tg_l[r];
                float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                float4 y = reinterpret_cast<threadgroup const float4 *>(tg_out)[idx] * inv_l;
                float4 g = qg4[(ulong(q0 + r) * 2u * s.heads + 2u * h + 1u) * dk4 + d4 + dl4];
                y *= float4(logistic(g.x), logistic(g.y), logistic(g.z), logistic(g.w));
                out4[(ulong(q0 + r) * s.heads + h) * dk4 + d4 + dl4] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// Dense Qwen3.5 kernels.

struct Q35NormShape {
    uint width, count, w_off;
    uint add; // add resid to x first
    float eps;
};
// Fused optional residual add (x += resid) + RMSNorm (out = rms_norm(x) * w).
// Grid: (count, 1, 1), TG: (256, 1, 1).
kernel void q35_add_rms_norm(constant Q35NormShape &s [[buffer(0)]],
                             device float *x [[buffer(1)]],
                             device const float *resid [[buffer(2)]],
                             device const float *aux [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             device atomic_uint *invalid [[buffer(5)]],
                             uint token [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (token >= s.count) return;
    threadgroup float partials[8], inv;
    uint w4 = s.width >> 2;
    ulong row_off4 = ulong(token) * w4;
    device float4 *x4 = reinterpret_cast<device float4 *>(x) + row_off4;
    device const float4 *r4 = reinterpret_cast<device const float4 *>(resid) + row_off4;
    device const float4 *w4_ptr = reinterpret_cast<device const float4 *>(aux + s.w_off);
    device float4 *o4 = reinterpret_cast<device float4 *>(out) + row_off4;
    bool do_add = s.add != 0u;

    float sum_sq = 0.0f;
    for (uint i = tid; i < w4; i += 256u) {
        float4 v = x4[i];
        if (do_add) {
            v += r4[i];
            x4[i] = v;
        }
        sum_sq += dot(v, v);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
            inv = rsqrt(tot / float(s.width) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    bool bad = false;
    for (uint i = tid; i < w4; i += 256u) {
        float4 y = x4[i] * iv * w4_ptr[i];
        bad |= !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
        o4[i] = y;
    }
    if (simd_any(bad) && lane == 0u) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}
// SwiGLU in place: gate[i] = silu(gate[i]) * up[i].
kernel void q35_swiglu_vec(device float4 *gate [[buffer(0)]],
                           device const float4 *up [[buffer(1)]],
                           constant uint &n4 [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= n4) return;
    float4 g = gate[i];
    float4 u = up[i];
    float4 s = float4(g.x * logistic(g.x), g.y * logistic(g.y),
                      g.z * logistic(g.z), g.w * logistic(g.w));
    gate[i] = s * u;
}
