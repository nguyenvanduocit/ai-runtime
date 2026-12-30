KERNEL vision_expand(const BF *src, float *dst, U len) {
    U i = index1();
    if (i < len)
        dst[i] = bf(src[i]);
}

KERNEL vision_norm(const float *x, const BF *w, const BF *b, float *out, U n) {
    U off = blockIdx.x * n;
    norm(x + off, w, b, out + off, n, 1e-6f);
}

// A single pass over each projection applies bias and optional residual or GELU.
KERNEL vision_post(float *x, const BF *bias, float *residual, U len, U cols, U mode) {
    U i = index1();
    if (i >= len)
        return;
    float v = x[i] + bf(bias[i % cols]);
    if (mode == 1)
        residual[i] += v;
    else if (mode == 2)
        x[i] = .5f * v * (1.f + tanhf(.79788456f * (v + .044715f * v * v * v)));
    else
        x[i] = mode == 3 ? gelu(v) : v;
}

KERNEL vision_rope(float *qkv, const float *freq, U h) {
    U i = threadIdx.x, t = blockIdx.y;
    if (i >= 36)
        return;
    float *q = qkv + t * 3 * h + blockIdx.x * 72 + i;
    float a = q[0], b = q[36], sn, cs;
    sincosf(freq[t * 36 + i], &sn, &cs);
    q[0] = a * cs - b * sn;
    q[36] = b * cs + a * sn;
}

// One warp handles the 72 channels of a query without an M x M score buffer.
KERNEL vision_attend(const float *qkv, float *out, U m, U h) {
    U t = blockIdx.y, off = blockIdx.x * 72 + threadIdx.x;
    const float *q = qkv + t * 3 * h + off;
    float q0 = q[0], q1 = q[32], q2 = threadIdx.x < 8 ? q[64] : 0.f;
    float acc[3] = {}, total = 0, top = -CUDART_INF_F;
    for (U j = 0; j < m; j++) {
        const float *k = qkv + j * 3 * h + h + off;
        float dot = q0 * k[0] + q1 * k[32];
        if (threadIdx.x < 8)
            dot += q2 * k[64];
        float2 weights = update_softmax(sum(dot) * rsqrtf(72.f), top, total);
        for (U i = 0; i < 3; i++)
            if (i < 2 || threadIdx.x < 8)
                acc[i] = acc[i] * weights.x + weights.y * k[h + i * 32];
    }
    for (U i = 0; i < 3; i++)
        if (i < 2 || threadIdx.x < 8)
            out[t * h + off + i * 32] = acc[i] / total;
}
