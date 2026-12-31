// All projections following a norm share a single FP16 input. The final
// norm writes FP32 back to x instead, for the decision head.
KERNEL rms(float *x, const float *residual, const float *w, half *out, float eps) {
    U off = blockIdx.x * 4096, lane = threadIdx.x;
    float ss = 0;
    for (U i = lane; i < 4096; i += 32) {
        float v = x[off + i];
        if (residual)
            x[off + i] = v += residual[off + i];
        ss += v * v;
    }
    float inv = rsqrtf(sum(ss) / 4096 + eps);
    for (U i = lane; i < 4096; i += 32) {
        float value = x[off + i] * inv * w[i];
        if (out)
            out[off + i] = __float2half(value);
        else
            x[off + i] = value;
    }
}

// Every thread that finds an infinity or a NaN stores the same value.
KERNEL find_non_finite(const U *x, U *found, U len) {
    U i = index1();
    if (i < len && (x[i] & 0x7fffffff) >= 0x7f800000)
        *found = 1;
}

KERNEL swiglu(const float *gate, const float *up, half *out) {
    U i = index1();
    out[i] = __float2half(gate[i] * (sigmoid(gate[i]) * up[i]));
}

// DeltaNet state: [32,128,128] followed by the last three raw QKV rows.
// A channel has a single writer, so history can be updated in place.
KERNEL conv(float *qkv, float *state, const float *w, U count) {
    U i = index1();
    float *prev = state + 4096 * 128 + i;
    float a = prev[0], b = prev[8192], c = prev[16384];
    w += i * 4;
    for (U t = 0; t < count; t++) {
        U j = t * 8192 + i;
        float d = qkv[j], x = a * w[0] + b * w[1] + c * w[2] + d * w[3];
        qkv[j] = x * sigmoid(x);
        a = b;
        b = c;
        c = d;
    }
    prev[0] = a;
    prev[8192] = b;
    prev[16384] = c;
}

KERNEL prepare(float *qkv, float *beta, float *a, const float *w) {
    U h = blockIdx.x, lane = threadIdx.x, t = blockIdx.y;
    float *x = qkv + t * 8192 + h * 128;
    float ss = 0;
    for (U i = lane; i < 128; i += 32)
        ss += x[i] * x[i];
    float scale = rsqrtf(sum(ss) + 1.e-6f) * (h < 16 ? rsqrtf(128.f) : 1.f);
    for (U i = lane; i < 128; i += 32)
        x[i] *= scale;
    if (lane == 0) {
        U i = t * 32 + h;
        const float *dt = w + 8192 * 4;
        float v = a[i] + dt[h];
        a[i] = expf(-expf(dt[32 + h]) * (fmaxf(v, 0.f) + log1pf(expf(-fabsf(v)))));
        beta[i] = sigmoid(beta[i]);
    }
}

// A warp keeps one recurrent row in registers over the entire chunk.
KERNEL delta(float *qkv, float *state, const float *beta, const float *a, U count) {
    U row = blockIdx.x, h = row / 128, lane = threadIdx.x;
    auto mem = (float4 *)state + row * 32 + lane;
    float4 s = *mem;
    for (U t = 0; t < count; t++) {
        float *cur = qkv + t * 8192;
        auto q = (float4 *)cur + (h / 2) * 32 + lane;
        float4 x = q[0], k = q[16 * 32];
        U i = t * 32 + h;
        float dec = a[i], v = cur[4096 + row];
        float d = (v - dec * sum(s.x * k.x + s.y * k.y + s.z * k.z + s.w * k.w)) * beta[i];
        s = make_float4(s.x * dec + k.x * d, s.y * dec + k.y * d, s.z * dec + k.z * d, s.w * dec + k.w * d);
        float value = sum(s.x * x.x + s.y * x.y + s.z * x.z + s.w * x.w);
        if (!lane)
            cur[4096 + row] = value;
    }
    *mem = s;
}

KERNEL gate_delta(const float *qkv, const float *z, const float *w, half *out, float eps) {
    U lane = threadIdx.x, h = blockIdx.x;
    const float *v = qkv + blockIdx.y * 8192 + 4096 + h * 128;
    z += blockIdx.y * 4096 + h * 128;
    out += blockIdx.y * 4096 + h * 128;
    float ss = 0;
    for (U i = lane; i < 128; i += 32)
        ss += v[i] * v[i];
    float inv = rsqrtf(sum(ss) / 128 + eps);
    for (U i = lane; i < 128; i += 32)
        out[i] = __float2half(v[i] * inv * w[8192 * 4 + 64 + i] * z[i] * sigmoid(z[i]));
}

// Q is [token, head, query | gate]. KV is [position, K | V] in half precision.
KERNEL rope(float *q, const float *k, const float *v, half *kv, const float *w, U base, int delta_pos,
            const U *pos, float theta, float eps) {
    U h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    bool query = h < 16;
    U off = query ? t * 8192 + h * 512 : t * 1024 + (h - 16) * 256;
    const float *x = query ? q + off : k + off;
    if (!query)
        w += 256;
    float ss = 0;
    for (U i = lane; i < 256; i += 32)
        ss += x[i] * x[i];
    float inv = rsqrtf(sum(ss) / 256 + eps);
    float time = pos ? float(pos[t * 3 + lane % 3]) : float(int(base + t) + delta_pos);
    float sn, cs;
    sincosf(time * powf(theta, -float(lane) / 32), &sn, &cs);
    float a = x[lane] * inv * w[lane], b = x[lane + 32] * inv * w[lane + 32];
    for (U i = lane; i < 256; i += 32) {
        float r = i < 32 ? a * cs - b * sn : i < 64 ? b * cs + a * sn : x[i] * inv * w[i];
        if (query)
            q[off + i] = r;
        else {
            U dst = (base + t) * 2048 + (h - 16) * 256 + i;
            kv[dst] = __float2half(r);
            kv[dst + 1024] = __float2half(v[off + i]);
        }
    }
}

// Causal grouped-query attention, online softmax with constant working memory.
KERNEL attend(const float *q, const half *kv, half *out, U base) {
    U lane = threadIdx.x, h = blockIdx.x, t = blockIdx.y;
    q += t * 8192 + h * 512 + lane;
    out += t * 4096 + h * 256 + lane;
    float query[8], acc[8] = {}, top = -CUDART_INF_F, total = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
        query[i] = q[i * 32];
    for (U j = 0; j <= base + t; j++) {
        const half *k = kv + j * 2048 + (h / 4) * 256 + lane;
        float dot = 0;
#pragma unroll
        for (int i = 0; i < 8; i++)
            dot += query[i] * __half2float(k[i * 32]);
        float2 weights = update_softmax(sum(dot) / 16.f, top, total);
#pragma unroll
        for (int i = 0; i < 8; i++)
            acc[i] = weights.x * acc[i] + weights.y * __half2float(k[1024 + i * 32]);
    }
    for (int i = 0; i < 8; i++)
        out[i * 32] = __float2half(acc[i] / total * sigmoid(q[256 + i * 32]));
}
