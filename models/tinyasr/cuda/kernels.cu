// TinyASR kernels. Every launch reads the current sizes from a `Run` in GPU memory, so one recorded
// graph serves every recording up to its size: blocks past the end return at once.
#include <cuda_runtime.h>
#include <math.h>

typedef unsigned int u32;

struct Run {
    int rows[8]; // see the Rows enum in lib.rs
    int chunk[8], left;
    int last;    // the last embedding row; rows after it repeat it
};
struct Step {
    int m;       // index into Run::rows
    int n, k, flags;
    float a, b, c, e;
    int width, fo, cin, st, sf, pf; // convolution: input and output bins, input channels, strides, padding
};
enum { ADD = 1, SILU = 2, TRIPLE = 4, BIAS = 8, SWASH = 16, INIT = 32, SCALE = 64, CLAMP = 128 };

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float swash(float x) {
    float y = 4.f * x - 1.f;
    return 0.25f * (fmaxf(y, 0.f) + log1pf(expf(-fabsf(y)))) - 0.08f * x - 0.07831542f;
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(~0u, x, i);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, i));
    return x;
}

// ---- matrix products

// A thread makes C outputs for R rows, and all threads of a warp read few different lines. The warps of a block
// share out the inputs, so a wide matrix takes no longer than a narrow one; their sums meet in shared memory.
// While a warp works on 64 inputs, the weights of its next 64 are on their way.
template <int R>
__device__ __forceinline__ void finish(const Run *run, const Step &s, int r0, int n, const float *acc, const float *bias, const float *skip, float *out, float *out2) {
    int m = run->rows[s.m];
#pragma unroll
    for (int i = 0; i < R; i++) {
        int r = r0 + i;
        if (r >= m) break;
        size_t at = (size_t)r * s.n + n;
        float v = acc[i];
        if (s.flags & TRIPLE) v *= 3.f;
        if (s.flags & BIAS) v += bias[n];
        if (s.flags & SILU) v *= sigmoid(v);
        if (s.flags & SWASH) v = swash(v);
        if (s.flags & SCALE) v = v * s.a + skip[n];
        if (s.flags & ADD) v += skip[at];
        if (s.flags & INIT) {
            out2[at] = v * s.b;
            v *= s.a;
        }
        out[at] = v;
    }
}
__device__ __forceinline__ float dot(float4 a, const float *w, float sum) {
    return fmaf(a.w, w[3], fmaf(a.z, w[2], fmaf(a.y, w[1], fmaf(a.x, w[0], sum))));
}
// Brings a cache line closer without waiting for it.
__device__ __forceinline__ void touch(const void *p) { asm volatile("prefetch.global.L1 [%0];" ::"l"(p)); }

template <int C, class T4, class T>
__device__ __forceinline__ void load(T (&v)[C], const T *p) {
    if (C == 4) {
        T4 x = *(const T4 *)p;
        v[0] = x.x, v[1 % C] = x.y, v[2 % C] = x.z, v[3 % C] = x.w;
    } else
#pragma unroll
        for (int c = 0; c < C; c++) v[c] = p[c];
}

// INT4 in panels of 64 outputs. A word holds 8 inputs of one output, the low nibbles first, and a scale covers 64
// inputs.
template <int C>
struct Codes {
    const u32 *w;
    const float *scale;
    struct Group {
        u32 word[8][C];
        float unit[C];
    };
    __device__ __forceinline__ Codes(const Step &s, const u32 *w, const float *scale, int n)
        : w(w + (size_t)(n / 64) * s.k * 8 + n % 64), scale(scale + (n / 64) * s.k + n % 64) {}
    __device__ __forceinline__ void fetch(Group &v, int g) const {
#pragma unroll
        for (int j = 0; j < 8; j++) load<C, uint4>(v.word[j], w + (g * 8 + j) * 64);
        load<C, float4>(v.unit, scale + g * 64);
    }
    // Eight inputs. (code + 8) / 16 goes into the fraction of a float in [1, 2), which takes no conversion.
    __device__ __forceinline__ static void expand(const Group &v, int j, int c, float *f) {
        u32 x = v.word[j][c] ^ 0x88888888u;
#pragma unroll
        for (int l = 0; l < 8; l++) {
            int shift = 19 - (l % 4) * 8 - l / 4 * 4;
            f[l] = __uint_as_float(((shift >= 0 ? x << (shift & 31) : x >> (-shift & 31)) & 0x780000) | 0x3f800000) - 1.5f;
        }
    }
    __device__ __forceinline__ static float unit(const Group &v, int c) { return 256.f * v.unit[c]; } // stored for 16 times the code
};
template <int R, int C, class W, class E>
__device__ __forceinline__ void product(const Run *run, const Step &s, W w, const float *x, int last, int r0, int n0, E end) {
    int part = threadIdx.x / 64, parts = blockDim.x / 64, groups = s.k / 64;
    int g = part * groups / parts, to = (part + 1) * groups / parts;
    const float4 *row[R];
#pragma unroll
    for (int i = 0; i < R; i++) row[i] = (const float4 *)(x + (size_t)min(r0 + i, last) * s.k);
    float acc[C][R] = {};
    typename W::Group next;
    w.fetch(next, g);
    for (; g < to; g++) {
        typename W::Group now = next;
        float sum[C][R] = {};
        if (g + 1 < to) {
            w.fetch(next, g + 1);
#pragma unroll
            for (int i = 0; i < R; i++) touch(row[i] + (g + 1) * 16), touch(row[i] + (g + 1) * 16 + 8);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 p[R], q[R];
#pragma unroll
            for (int i = 0; i < R; i++) p[i] = row[i][g * 16 + j * 2], q[i] = row[i][g * 16 + j * 2 + 1];
#pragma unroll
            for (int c = 0; c < C; c++) {
                float f[8];
                W::expand(now, j, c, f);
#pragma unroll
                for (int i = 0; i < R; i++) sum[c][i] = dot(q[i], f + 4, dot(p[i], f, sum[c][i]));
            }
        }
#pragma unroll
        for (int c = 0; c < C; c++) {
            float f = W::unit(now, c);
#pragma unroll
            for (int i = 0; i < R; i++) acc[c][i] = fmaf(sum[c][i], f, acc[c][i]);
        }
    }
    end(acc, part, parts);
}
// Adds the parts of a block. Only its first 64 threads return true.
template <int R, int C>
__device__ __forceinline__ bool gather(float (&acc)[C][R], int part, int parts) {
    __shared__ float sums[7][64][C][R];
    int tid = threadIdx.x % 64;
    if (parts == 1) return true;
    if (part)
#pragma unroll
        for (int c = 0; c < C; c++)
#pragma unroll
            for (int i = 0; i < R; i++) sums[part - 1][tid][c][i] = acc[c][i];
    __syncthreads();
    if (part) return false;
    for (int p = 1; p < parts; p++)
#pragma unroll
        for (int c = 0; c < C; c++)
#pragma unroll
            for (int i = 0; i < R; i++) acc[c][i] += sums[p - 1][tid][c][i];
    return true;
}

// A block makes 64 outputs by 8 rows.
extern "C" __global__ void linear_int4(const Run *run, Step s, const float *x, const u32 *w, const float *scale, const float *bias, const float *skip, float *out, float *out2) {
    enum { R = 4, C = 2 };
    int m = run->rows[s.m], tid = threadIdx.x % 64;
    int r0 = blockIdx.y * 8 + tid / 32 * R, n0 = blockIdx.x * 64 + tid % 32 * C;
    if (blockIdx.y * 8 >= m) return;
    product<R, C>(run, s, Codes<C>(s, w, scale, n0), x, m - 1, r0, n0, [&](float (&acc)[C][R], int part, int parts) {
        if (!gather<R, C>(acc, part, parts)) return;
#pragma unroll
        for (int c = 0; c < C; c++)
            if (n0 + c < s.n) finish<R>(run, s, r0, n0 + c, acc[c], bias, skip, out, out2);
    });
}
// Floats in panels of 64 outputs. A block makes 64 outputs by 16 rows.
extern "C" __global__ void linear_float(const Run *run, Step s, const float *x, const float *w, const float *bias, const float *skip, float *out, float *out2) {
    enum { R = 4, C = 4 };
    int m = run->rows[s.m], tid = threadIdx.x % 64;
    int r0 = blockIdx.y * 16 + tid / 16 * R, n0 = blockIdx.x * 64 + tid % 16 * C;
    if (blockIdx.y * 16 >= m) return;
    int part = threadIdx.x / 64, parts = blockDim.x / 64, groups = s.k / 32;
    int from = part * groups / parts, to = (part + 1) * groups / parts;
    int last = s.flags & CLAMP ? run->last : m - 1;
    const float4 *row[R];
#pragma unroll
    for (int i = 0; i < R; i++) row[i] = (const float4 *)(x + (size_t)min(r0 + i, last) * s.k);
    w += (size_t)(n0 / 64) * s.k * 64 + n0 % 64;
    float acc[C][R] = {};
    for (int g = from; g < to; g++) {
        if (g + 1 < to) {
#pragma unroll
            for (int k = 0; k < 32; k++) touch(w + (g * 32 + 32 + k) * 64);
#pragma unroll
            for (int i = 0; i < R; i++) touch(row[i] + g * 8 + 8);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 a[R], b[4];
#pragma unroll
            for (int i = 0; i < R; i++) a[i] = row[i][g * 8 + j];
#pragma unroll
            for (int l = 0; l < 4; l++) b[l] = *(const float4 *)(w + (g * 32 + j * 4 + l) * 64);
#pragma unroll
            for (int i = 0; i < R; i++) {
                float p[4] = {a[i].x, a[i].y, a[i].z, a[i].w};
#pragma unroll
                for (int l = 0; l < 4; l++) {
                    acc[0][i] = fmaf(p[l], b[l].x, acc[0][i]);
                    acc[1][i] = fmaf(p[l], b[l].y, acc[1][i]);
                    acc[2][i] = fmaf(p[l], b[l].z, acc[2][i]);
                    acc[3][i] = fmaf(p[l], b[l].w, acc[3][i]);
                }
            }
        }
    }
    if (!gather<R, C>(acc, part, parts)) return;
#pragma unroll
    for (int c = 0; c < C; c++)
        if (n0 + c < s.n) finish<R>(run, s, r0, n0 + c, acc[c], bias, skip, out, out2);
}

// 3 x 3 taps over (time, bin), channels last. A row of the product is one output position.
extern "C" __global__ void conv3(const Run *run, Step s, const float *x, const float *w, const float *bias, float *out) {
    enum { R = 8 };
    int m = run->rows[s.m], r0 = blockIdx.y * R, n = blockIdx.x * 64 + threadIdx.x;
    if (r0 >= m || n >= s.n) return;
    w += (size_t)(n / 64) * s.k * 64 + n % 64;
    int time[R], bin[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
        int r = min(r0 + i, m - 1);
        time[i] = r / s.fo * s.st;
        bin[i] = r % s.fo * s.sf - s.pf;
    }
    float acc[R] = {};
    for (int tap = 0; tap < 9; tap++) {
        const float *row[R];
        bool inside[R];
#pragma unroll
        for (int i = 0; i < R; i++) {
            int b = bin[i] + tap % 3;
            inside[i] = b >= 0 && b < s.width;
            row[i] = x + ((size_t)(time[i] + tap / 3) * s.width + (inside[i] ? b : 0)) * s.cin;
        }
        const float *q = w + tap * s.cin * 64;
        if (s.cin == 1) {
#pragma unroll
            for (int i = 0; i < R; i++) acc[i] += inside[i] ? *row[i] * *q : 0.f;
            continue;
        }
#pragma unroll 4
        for (int k = 0; k < s.cin / 4; k++, q += 256) {
            float f[4] = {q[0], q[64], q[128], q[192]};
#pragma unroll
            for (int i = 0; i < R; i++) {
                float v = dot(((const float4 *)row[i])[k], f, 0.f);
                acc[i] += inside[i] ? v : 0.f;
            }
        }
    }
    finish<R>(run, s, r0, n, acc, bias, (const float *)0, out, (float *)0);
}

// ---- front end

extern "C" __global__ void copy(const Run *run, Step s, const float *x, float *y) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < (size_t)run->rows[s.m] * s.n) y[i] = x[i];
}

// 7 x 7 taps for every one of 128 channels, a block per (time, bin).
extern "C" __global__ void depthwise(const Run *run, Step s, const float *x, const float *w, const float *bias, float *y) {
    int i = blockIdx.x, c = threadIdx.x;
    if (i >= run->rows[s.m]) return;
    int t = i / s.fo, f = i % s.fo, rows = run->rows[s.m] / s.fo;
    float v = bias[c];
#pragma unroll 7
    for (int j = 0; j < 49; j++) {
        int a = t + j / 7 - 3, b = f + j % 7 - 3;
        if (a >= 0 && a < rows && b >= 0 && b < s.fo) v += w[j * 128 + c] * x[((size_t)a * s.fo + b) * 128 + c];
    }
    y[(size_t)i * 128 + c] = v;
}

// ---- encoder

extern "C" __global__ void rms(const Run *run, Step s, const float *x, float *y) {
    int r = blockIdx.x;
    if (r >= run->rows[s.m]) return;
    const float *p = x + (size_t)r * s.n;
    float ss = 0;
#pragma unroll 4
    for (int j = threadIdx.x; j < s.n; j += 64) ss += p[j] * p[j];
    __shared__ float part[2];
    ss = warp_sum(ss);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = ss;
    __syncthreads();
    float f = s.a * rsqrtf((part[0] + part[1]) / s.n + s.b);
#pragma unroll 4
    for (int j = threadIdx.x; j < s.n; j += 64) y[(size_t)r * s.n + j] = p[j] * f;
}

// The causal running mean of a channel: 8 warps sum strips of the time axis, then add the strips before.
template <class F, class G>
__device__ __forceinline__ void running(int rows, F value, G store) {
    __shared__ float total[8][32];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, strip = (rows + 7) / 8;
    int from = min(warp * strip, rows), to = min(from + strip, rows);
    float sum = 0;
#pragma unroll 4
    for (int r = from; r < to; r++) sum += value(r);
    total[warp][lane] = sum;
    __syncthreads();
    sum = 0;
    for (int i = 0; i < warp; i++) sum += total[i][lane];
#pragma unroll 4
    for (int r = from; r < to; r++) {
        float v = value(r);
        sum += v;
        store(r, v, sum / (r + 1));
    }
}
extern "C" __global__ void gates(const Run *run, Step s, const float *vg, const float *w, float *v, float *mean) {
    int c = blockIdx.x * 32 + threadIdx.x % 32;
    running(run->rows[s.m],
        [=](int r) { size_t j = (size_t)r * 768 + c; return vg[j] * sigmoid(vg[j + 256]); },
        [=](int r, float x, float avg) { v[(size_t)r * 256 + c] = x; mean[(size_t)r * 256 + c] = avg * w[c]; });
}
extern "C" __global__ void means(const Run *run, Step s, const float *xy, const float *w, float *mean) {
    int c = blockIdx.x * 32 + threadIdx.x % 32, d = s.n;
    running(run->rows[s.m],
        [=](int r) { return xy[(size_t)r * 2 * d + c]; },
        [=](int r, float, float avg) { mean[(size_t)r * d + c] = avg * w[c]; });
}

// A block per (time, head). The table of relative positions is centered at s.n - 1.
extern "C" __global__ void attention(const Run *run, Step s, const float *qkp, const float *v, const float *mean, const float *vg, const float *rel, float *out) {
    __shared__ float score[1536], part[4];
    __shared__ float4 query[12];
    int rows = run->rows[s.m], t = blockIdx.y, head = blockIdx.x;
    if (t >= rows) return;
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int lo = 0, hi = rows, chunk = run->chunk[s.m];
    if (chunk > 0) {
        int c = t / chunk;
        lo = max(c - run->left, 0) * chunk;
        hi = min(hi, (c + 1) * chunk);
    }
    const float4 *all = (const float4 *)qkp;
    if (tid < 12) query[tid] = all[t * 100 + head * 12 + tid];
    __syncthreads();
    float4 pos = all[t * 100 + 96 + head];
    float best = -INFINITY;
    for (int j = lo + tid; j < hi; j += 128) {
        const float4 *key = all + j * 100 + 48 + head * 12;
        float x = 0;
#pragma unroll
        for (int l = 0; l < 12; l++) {
            float4 q = query[l], k = key[l];
            x += q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w;
        }
        x *= 0.14433756729740643f; // 1 / sqrt(48)
        const float *table = rel + head * 4 * (2 * s.n - 1) + s.n - 1 + j - t;
        size_t row = 2 * s.n - 1;
        x += pos.x * table[0] + pos.y * table[row] + pos.z * table[2 * row] + pos.w * table[3 * row];
        score[j] = x;
        best = fmaxf(best, x);
    }
    best = warp_max(best);
    if (lane == 0) part[warp] = best;
    __syncthreads();
    best = fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3]));
    __syncthreads();
    float sum = 0;
    for (int j = lo + tid; j < hi; j += 128) {
        float x = expf(score[j] - best);
        score[j] = x;
        sum += x;
    }
    sum = warp_sum(sum);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    if (tid < 64) {
        int c = head * 64 + tid;
        float acc = 0;
#pragma unroll 8
        for (int j = lo; j < hi; j++) acc += score[j] * v[(size_t)j * 256 + c];
        size_t at = (size_t)t * 256 + c;
        out[at] = (acc / (part[0] + part[1] + part[2] + part[3]) + mean[at]) * sigmoid(vg[(size_t)t * 768 + 512 + c]);
    }
}

// 31 causal taps, a block per 128 channels of one row.
extern "C" __global__ void depth(const Run *run, Step s, const float *xy, const float *mean, const float *w, float *y) {
    int t = blockIdx.y, c = blockIdx.x * 128 + threadIdx.x, d = s.n;
    if (t >= run->rows[s.m]) return;
    float x = 0;
#pragma unroll 8
    for (int j = 0; j < 31; j++)
        if (j <= t) x += w[(30 - j) * d + c] * xy[(size_t)(t - j) * 2 * d + c];
    x = (x + mean[(size_t)t * d + c]) * sigmoid(xy[(size_t)t * 2 * d + d + c]);
    y[(size_t)t * d + c] = x * sigmoid(x);
}
extern "C" __global__ void mix(const Run *run, Step s, float *src, const float *end, float *power) {
    int r = blockIdx.x;
    if (r >= run->rows[s.m]) return;
    float sum = 0;
#pragma unroll 4
    for (int j = threadIdx.x; j < s.n; j += 32) {
        size_t i = (size_t)r * s.n + j;
        float v = src[i] + 0.25f * (end[i] - src[i]);
        src[i] = v;
        sum += v * v;
    }
    sum = warp_sum(sum);
    if (threadIdx.x == 0) power[r] = sum / s.n;
}
extern "C" __global__ void sequence(const Run *run, Step s, float *src, const float *power, float *bypass, float residual) {
    int r = blockIdx.x;
    if (r >= run->rows[s.m]) return;
    float sum = 0;
#pragma unroll 4
    for (int j = threadIdx.x; j <= r; j += 32) sum += power[j];
    float f = s.a * sqrtf((s.c + r + 1) / fmaxf(s.e + warp_sum(sum), 1e-12f)) + s.b;
#pragma unroll 4
    for (int j = threadIdx.x; j < s.n; j += 32) {
        size_t i = (size_t)r * s.n + j;
        float v = fminf(fmaxf(src[i] * f, -5.f), 5.f);
        src[i] = v;
        bypass[i] += residual * v;
    }
}

// ---- token and duration search

// The beam search and the greedy search of the reference engine, one round of both at a time: `advance` makes the
// decoder state of every row, `vote` scores the tokens, `decide` extends the paths and picks the next rows.
typedef unsigned long long u64;
enum { BEAM = 4, LINES = BEAM + 1, TOKENS = 2080, DIM = 512, WARPS = TOKENS / 32, ROUNDS = 6, SPAN = 5, PATHS = 128, NODES = 65536, FOUND = 4096 };

struct Token { u32 id, frame; float logp; };
struct Node { Token token; int parent; };
struct Path { u64 text; float logp; int node; u32 context[6]; };
struct Paths { int count; Path at[PATHS]; };
struct Line { int active, frame; u32 context[6]; };
struct Votes { float value[4]; u32 id[4]; float sum; }; // of 32 tokens, `sum` relative to the best
struct Search {
    Line line[LINES]; // the last one is the greedy search
    int frames, frame, round, rows, nodes, broken, beam_done;
    int greedy_run, greedy_count;
    Path now[BEAM];
    Paths ahead[SPAN], stay, done; // by frame modulo SPAN
    Node node[NODES];
};
struct Found { // in host memory
    int state, count, greedy; // state: 0 more rounds, 1 done, 2 out of space
    Token beam[FOUND], first[FOUND];
};

// Four INT8 codes over 256, as in `Codes::expand`.
__device__ __forceinline__ void expand8(u32 x, float *f) {
    x ^= 0x80808080u;
    f[0] = __uint_as_float((x << 15 & 0x7f8000) | 0x3f800000) - 1.5f;
    f[1] = __uint_as_float((x << 7 & 0x7f8000) | 0x3f800000) - 1.5f;
    f[2] = __uint_as_float((x >> 1 & 0x7f8000) | 0x3f800000) - 1.5f;
    f[3] = __uint_as_float((x >> 9 & 0x7f8000) | 0x3f800000) - 1.5f;
}
// Four outputs from `n` on times R rows of inputs, `count` inputs from `k` on. INT8 in panels of 64 outputs, words of
// 4 inputs. Few loads feed many products this way; the threads of a block share out the inputs instead.
template <int R>
__device__ __forceinline__ void quad8(const u32 *w, int width, int n, int k, int count, const float *x, float (&acc)[4][R]) {
    const uint4 *p = (const uint4 *)(w + (n / 64) * width * 16 + k * 16 + n % 64);
    for (int j = 0; j < count / 4; j += 8) {
        uint4 word[8];
#pragma unroll
        for (int i = 0; i < 8; i++) word[i] = p[(j + i) * 16];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float4 v[R];
#pragma unroll
            for (int r = 0; r < R; r++) v[r] = *(const float4 *)(x + r * DIM + k + (j + i) * 4);
            u32 q[4] = {word[i].x, word[i].y, word[i].z, word[i].w};
#pragma unroll
            for (int c = 0; c < 4; c++) {
                float f[4];
                expand8(q[c], f);
#pragma unroll
                for (int r = 0; r < R; r++) acc[c][r] = dot(v[r], f, acc[c][r]);
            }
        }
    }
}
// y = W x + bias for 512 outputs, by 512 threads: 128 fours of outputs by 4 parts of the inputs.
__device__ __forceinline__ void apply8(const u32 *w, const float *scale, const float *bias, int width, const float *x, float *y) {
    __shared__ float sums[4][DIM];
    int c = threadIdx.x, n = c % 128 * 4, part = c / 128, count = width / 4;
    float total[4] = {};
    for (int k = part * count; k < (part + 1) * count; k += 64) {
        float acc[4][1] = {};
        quad8<1>(w, width, n, k, 64, x, acc);
        float4 f = *(const float4 *)(scale + (n / 64) * width + k + n % 64);
        total[0] += acc[0][0] * f.x, total[1] += acc[1][0] * f.y, total[2] += acc[2][0] * f.z, total[3] += acc[3][0] * f.w;
    }
    *(float4 *)(sums[part] + n) = make_float4(total[0], total[1], total[2], total[3]);
    __syncthreads();
    y[c] = 256.f * (sums[0][c] + sums[1][c] + sums[2][c] + sums[3][c]) + bias[c];
    __syncthreads();
}

// A block of 512 threads per row, a thread per value.
extern "C" __global__ void advance(const Search *s, const float *ep, const float *embed, const float *conv, const float *dw, const float *dw_bias,
                                   const u32 *enter, const float *enter_scale, const float *enter_bias, const u32 *leave, const float *leave_scale, const float *leave_bias,
                                   const u32 *context, const float *context_scale, const float *context_bias, const float *lang, float gate, float *h) {
    __shared__ __align__(16) float a[DIM], b[DIM];
    const Line &line = s->line[blockIdx.x];
    int c = threadIdx.x, group = c / 4;
    if (!line.active) return;
    // A grouped convolution over six token embeddings, then a causal depthwise one.
    float4 e[6];
    float f[3][4], v = dw_bias[c], last = 0;
#pragma unroll
    for (int t = 0; t < 6; t++) e[t] = *(const float4 *)(embed + line.context[t] * DIM + group * 4);
#pragma unroll
    for (int k = 0; k < 3; k++)
#pragma unroll
        for (int l = 0; l < 4; l++) f[k][l] = conv[(group * 3 + k) * 16 + l * 4 + c % 4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
        last = fmaxf(dot(e[t + 2], f[2], dot(e[t + 1], f[1], dot(e[t], f[0], 0.f))), 0.f);
        v += dw[c * 4 + t] * last;
    }
    float row = ep[(size_t)line.frame * DIM + c];
    a[c] = v;
    __syncthreads();
    apply8(enter, enter_scale, enter_bias, DIM, a, b);
    if (c < DIM / 2) {
        float g = b[c + DIM / 2];
        a[c] = b[c] * (g * sigmoid(g));
    }
    __syncthreads();
    apply8(leave, leave_scale, leave_bias, DIM / 2, a, b);
    a[c] = last + gate * b[c] + lang[c];
    __syncthreads();
    apply8(context, context_scale, context_bias, DIM, a, b);
    h[blockIdx.x * DIM + c] = tanhf(row + b[c]);
}

// 64 outputs a block, all rows at once: 16 fours of outputs by 16 parts of the inputs. Then the first two warps report
// their four best tokens each; the last warp has the five durations instead.
extern "C" __global__ void vote(const Search *s, const float *h, const u32 *w, const float *scale, const float *bias, const float *dur, const float *dur_bias, Votes *votes, float *durations) {
    __shared__ float sums[16][LINES][64];
    int tid = threadIdx.x, part = tid / 16, n0 = blockIdx.x * 64 + tid % 16 * 4;
    if (s->beam_done && !s->line[BEAM].active) return;
    float four[4][LINES] = {};
    if (n0 < TOKENS)
        quad8<LINES>(w, DIM, n0, part * 32, 32, h, four);
    else if (n0 < TOKENS + 8) {
        for (int k = part * 32; k < part * 32 + 32; k++)
#pragma unroll
            for (int c = 0; c < 4; c++)
#pragma unroll
                for (int r = 0; r < LINES; r++)
                    if (n0 + c < TOKENS + 5) four[c][r] += h[r * DIM + k] * dur[(n0 + c - TOKENS) * DIM + k];
    }
#pragma unroll
    for (int r = 0; r < LINES; r++)
#pragma unroll
        for (int c = 0; c < 4; c++) sums[part][r][tid % 16 * 4 + c] = four[c][r];
    __syncthreads();
    if (tid >= 64) return;
    int lane = tid % 32, warp = blockIdx.x * 2 + tid / 32, n = blockIdx.x * 64 + tid;
    float acc[LINES] = {};
#pragma unroll
    for (int p = 0; p < 16; p++)
#pragma unroll
        for (int r = 0; r < LINES; r++) acc[r] += sums[p][r][tid];
    if (warp >= WARPS) {
        if (lane < 5)
#pragma unroll
            for (int r = 0; r < LINES; r++) durations[r * 5 + lane] = acc[r] + dur_bias[lane];
        return;
    }
#pragma unroll 1
    for (int r = 0; r < LINES; r++) {
        Votes &out = votes[r * WARPS + warp];
        float v = acc[r] * (256.f * scale[n]) + bias[n];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float best = warp_max(v);
            u32 who = __ballot_sync(~0u, v == best);
            if (i == 0) {
                float sum = warp_sum(expf(v - best));
                if (lane == 0) out.sum = sum;
            }
            if (lane == __ffs(who) - 1) {
                out.value[i] = best;
                out.id[i] = n;
                v = -INFINITY;
            }
        }
    }
}

__device__ __forceinline__ u64 extend(u64 text, u32 id) {
    text = (text + id + 1) * 0x9e3779b97f4a7c15ull;
    return text ^ text >> 32;
}
// The lists as `decide` works on them: the probabilities and texts in shared memory, the rest of a path stays behind.
enum { STAY = SPAN, DONE = SPAN + 1, LISTS = SPAN + 2 };
struct Desk {
    int count[LISTS], broken;
    float logp[LISTS][PATHS];
    u64 text[LISTS][PATHS];
};
struct Best { float token[4], duration[5]; u32 id[4]; };

__device__ __forceinline__ Paths *list_of(Search *s, int list) { return list < SPAN ? s->ahead + list : list == STAY ? &s->stay : &s->done; }

// The four best tokens of a row with their log probabilities, and its durations. By one warp.
__device__ __forceinline__ void read_votes(const Votes *votes, const float *durations, Best &b) {
    int lane = threadIdx.x % 32, head[3] = {};
    Votes v[3];
#pragma unroll
    for (int i = 0; i < 3; i++) {
        int w = lane + i * 32;
        if (w < WARPS) v[i] = votes[w];
        else {
            v[i].sum = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) v[i].value[j] = -INFINITY, v[i].id[j] = TOKENS;
        }
    }
    float top = warp_max(fmaxf(v[0].value[0], fmaxf(v[1].value[0], v[2].value[0])));
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 3; i++) sum += v[i].sum * expf(v[i].value[0] - top);
    float norm = top + logf(warp_sum(sum));
    float token[4];
    u32 ids[4];
#pragma unroll
    for (int p = 0; p < 4; p++) {
        // Each list falls, so its best is at its head. The smaller id wins a tie.
        float mine = -INFINITY;
        u32 id = TOKENS;
        int from = 0;
#pragma unroll
        for (int i = 0; i < 3; i++) {
            float x = -INFINITY;
            u32 k = TOKENS;
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (head[i] == j) x = v[i].value[j], k = v[i].id[j];
            if (x > mine) mine = x, id = k, from = i;
        }
        float best = warp_max(mine);
        u32 least = mine == best ? id : TOKENS;
#pragma unroll
        for (int i = 16; i; i >>= 1) least = min(least, __shfl_xor_sync(~0u, least, i));
#pragma unroll
        for (int i = 0; i < 3; i++)
            if (mine == best && id == least && from == i) head[i]++;
        ids[p] = least;
        token[p] = best - norm;
    }
    float d = lane < 5 ? durations[lane] : -INFINITY, m = warp_max(d);
    d -= m + logf(warp_sum(expf(d - m)));
    if (lane < 4) b.id[lane] = ids[lane], b.token[lane] = token[lane];
    if (lane < 5) b.duration[lane] = d;
}
// Adds a path, or its probability to the path with the same text. One warp works on the lists in step: every lane
// takes the same decisions, and the lanes share out the searches.
__device__ __forceinline__ void push(Search *s, Desk &desk, int list, const Path &p) {
    int lane = threadIdx.x, count = desk.count[list], at = count;
    for (int base = 0; base < count; base += 32) {
        int i = base + lane;
        u32 same = __ballot_sync(~0u, i < count && desk.text[list][min(i, PATHS - 1)] == p.text);
        if (same) {
            at = base + __ffs(same) - 1;
            break;
        }
    }
    if (lane == 0) {
        Path *to = list_of(s, list)->at + at;
        if (at < count) {
            float o = desk.logp[list][at], a = fmaxf(o, p.logp), b = fminf(o, p.logp);
            desk.logp[list][at] = a + logf(1.f + expf(b - a));
        } else if (count < PATHS) {
            *to = p;
            desk.logp[list][at] = p.logp;
            desk.text[list][at] = p.text;
            desk.count[list] = count + 1;
        } else
            desk.broken = 1;
    }
    __syncwarp();
}
// Moves the best paths of a list into the rows, in the order of the reference: each place swaps with the best left.
__device__ __forceinline__ void select(Search *s, Desk &desk, int list, int frame) {
    __shared__ int order[PATHS];
    int lane = threadIdx.x, count = desk.count[list], keep = min(count, (int)BEAM);
    for (int i = lane; i < count; i += 32) order[i] = i;
    __syncwarp();
    for (int j = 0; j < keep; j++) {
        float best = -INFINITY;
        int at = PATHS;
        for (int i = lane; i < count; i += 32)
            if (i >= j && desk.logp[list][order[i]] > best) best = desk.logp[list][order[i]], at = i;
        if (best != warp_max(best)) at = PATHS;
#pragma unroll
        for (int i = 16; i; i >>= 1) at = min(at, __shfl_xor_sync(~0u, at, i));
        if (lane == 0) {
            if (at == PATHS) desk.broken = 1, at = j;
            int i = order[at];
            order[at] = order[j];
            order[j] = i;
        }
        __syncwarp();
    }
    if (lane < keep) {
        int i = order[lane];
        Path p = list_of(s, list)->at[i];
        p.logp = desk.logp[list][i];
        s->now[lane] = p;
        Line &line = s->line[lane];
        line.frame = frame;
#pragma unroll
        for (int k = 0; k < 6; k++) line.context[k] = p.context[k];
    }
    if (lane < BEAM) s->line[lane].active = lane < keep;
    if (lane == 0) {
        s->rows = keep;
        desk.count[list] = 0;
    }
    __syncwarp();
}
__device__ void finish_beam(Search *s, Desk &desk, Found *found) {
    if (threadIdx.x) return;
    for (int j = 0; j < BEAM; j++) s->line[j].active = 0;
    s->beam_done = 1;
    float best = -INFINITY;
    int at = -1, count = 0;
    for (int i = 0; i < desk.count[DONE]; i++) // the last of equals
        if (desk.logp[DONE][i] >= best) best = desk.logp[DONE][i], at = i;
    int node = at < 0 ? -1 : s->done.at[at].node;
    for (int i = node; i >= 0; i = s->node[i].parent) count++;
    found->count = count;
    if (count > FOUND) desk.broken = 1;
    else
        for (int i = node; i >= 0; i = s->node[i].parent) found->beam[--count] = s->node[i].token;
}

extern "C" __global__ void begin(Search *s, const Run *run, int m, Found *found) {
    if (threadIdx.x) return;
    s->frames = run->rows[m];
    s->frame = s->round = s->nodes = s->broken = s->beam_done = 0;
    s->greedy_run = s->greedy_count = 0;
    s->rows = 1;
    for (int i = 0; i < LISTS; i++) list_of(s, i)->count = 0;
    Path p = {};
    p.node = -1;
    s->now[0] = p;
    for (int j = 0; j < LINES; j++) {
        s->line[j].active = j == 0 || j == BEAM;
        s->line[j].frame = 0;
        for (int k = 0; k < 6; k++) s->line[j].context[k] = 0;
    }
    found->state = 0;
}

// Five warps read a row's votes each. The last one then steps the greedy search, the first one the beam.
extern "C" __global__ void decide(Search *s, const Votes *votes, const float *durations, Found *found) {
    __shared__ Best rows[LINES];
    __shared__ Desk desk;
    __shared__ int greedy_open, greedy_broken;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, frames = s->frames, beam_done = s->beam_done;
    if (s->broken || (beam_done && !s->line[BEAM].active)) return;
    if (s->line[warp].active) read_votes(votes + warp * WARPS, durations + warp * 5, rows[warp]);
    __syncwarp();
    if (warp == BEAM && lane == 0) {
        Line &line = s->line[BEAM];
        greedy_broken = 0;
        greedy_open = line.active;
        if (greedy_open) {
            const Best &b = rows[BEAM];
            u32 id = b.id[0];
            int d = id == 0, n = s->greedy_count, frame = line.frame;
            for (int j = d + 1; j < 5; j++)
                if (b.duration[j] > b.duration[d]) d = j;
            if (id) {
                if (n < FOUND) found->first[n] = {id, (u32)frame, b.token[0]};
                else greedy_broken = 1;
                s->greedy_count = ++n;
                for (int k = 0; k < 5; k++) line.context[k] = line.context[k + 1];
                line.context[5] = id;
            }
            int again = d == 0 ? s->greedy_run + 1 : 0;
            if (again >= ROUNDS - 1) d = 1, again = 0;
            s->greedy_run = again;
            line.frame = frame + d;
            line.active = greedy_open = frame + d < frames;
            found->greedy = n;
        }
    }
    // The texts and probabilities of all lists, one list a warp and then two more.
    if (!beam_done)
        for (int list = warp; list < LISTS; list += LINES) {
            const Paths *from = list_of(s, list);
            int count = from->count;
            for (int i = lane; i < count; i += 32) desk.logp[list][i] = from->at[i].logp, desk.text[list][i] = from->at[i].text;
            if (lane == 0) desk.count[list] = count;
        }
    if (threadIdx.x == 0) desk.broken = 0;
    __syncthreads();
    if (warp) return;
    if (!beam_done) {
        int count = s->rows, frame = s->frame, nodes = s->nodes;
        Path now[BEAM];
#pragma unroll
        for (int r = 0; r < BEAM; r++) now[r] = s->now[r];
        for (int r = 0; r < count; r++) {
            Path from = now[0];
#pragma unroll
            for (int i = 1; i < BEAM; i++)
                if (r == i) from = now[i];
            const Best &b = rows[r];
            // The best pairs of token and duration, the first of equals: a pair's place is the number of pairs before it.
            int token = lane / 5, step = lane % 5;
            float mine = lane < 20 && !(b.id[min(token, 3)] == 0 && step == 0) ? from.logp + b.token[min(token, 3)] + b.duration[step] : -INFINITY;
#pragma unroll
            for (int c = 0; c < BEAM; c++) {
                float score = warp_max(mine);
                if (score == -INFINITY) break;
                int who = __ffs(__ballot_sync(~0u, mine == score)) - 1;
                if (lane == who) mine = -INFINITY;
                Path to = from;
                u32 id = b.id[who / 5];
                int d = who % 5;
                to.logp = score;
                if (id) {
                    to.text = extend(from.text, id);
#pragma unroll
                    for (int k = 0; k < 5; k++) to.context[k] = from.context[k + 1];
                    to.context[5] = id;
                    to.node = nodes;
                    if (lane == 0) {
                        if (nodes < NODES) s->node[nodes] = {{id, (u32)frame, b.token[who / 5]}, from.node};
                        else desk.broken = 1;
                    }
                    nodes++;
                }
                push(s, desk, d == 0 ? STAY : frame + d >= frames ? DONE : (frame + d) % SPAN, to);
            }
        }
        int round = s->round + 1, left = desk.count[STAY];
        if (round < ROUNDS && left) select(s, desk, STAY, frame);
        else {
            // Paths still on this frame move on by one.
            for (int i = 0; i < left; i++) {
                Path p = s->stay.at[i];
                p.logp = desk.logp[STAY][i];
                push(s, desk, frame + 1 >= frames ? DONE : (frame + 1) % SPAN, p);
            }
            if (lane == 0) desk.count[STAY] = 0;
            __syncwarp();
            round = 0;
            do frame++;
            while (frame < frames && desk.count[frame % SPAN] == 0);
            if (frame < frames) select(s, desk, frame % SPAN, frame);
            else finish_beam(s, desk, found), beam_done = 1;
        }
        __syncwarp();
        if (lane == 0) s->round = round, s->nodes = nodes, s->frame = frame;
        // Merged probabilities and new counts go back.
        if (lane < LISTS) {
            Paths *to = list_of(s, lane);
            if (to->count != desk.count[lane]) to->count = desk.count[lane];
        }
        for (int list = 0; list < LISTS; list++)
            for (int i = lane; i < desk.count[list]; i += 32) list_of(s, list)->at[i].logp = desk.logp[list][i];
    }
    if (lane == 0) {
        if (desk.broken || greedy_broken) s->broken = 1, found->state = 2;
        else if (beam_done && !greedy_open) found->state = 1;
    }
}
