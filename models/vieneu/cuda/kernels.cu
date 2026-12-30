// Kernels of the VieNeu CUDA engine. src/model.rs documents the buffers and launches them.
//
// Weight matrices are stored in panels of 32 output rows: w[panel][column / 2][row % 32][column % 2].
// One warp owns one panel, so each load of a warp reads whole neighbouring cache lines.
#include <cuda_fp16.h>

constexpr int LANES = 32, WARPS = 8, THREADS = LANES * WARPS;
constexpr int H = 768, CODES = 1024, CHANNELS = 16;

__device__ __forceinline__ float2 widen(half2 v) { return __half22float2(v); }
__device__ __forceinline__ float2 widen(float2 v) { return v; }
__device__ __forceinline__ float2 widen(char2 v) { return {float(v.x), float(v.y)}; }

__device__ __forceinline__ float warp_sum(float v) {
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(~0u, v, i);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int i = 16; i; i >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, i));
    return v;
}

// Row `id` of a panel matrix with `cols` columns.
template <class Pair>
__device__ __forceinline__ float element(const Pair* w, int cols, int id, int c) {
    float2 v = widen(w[((id / LANES) * (cols / 2) + c / 2) * LANES + id % LANES]);
    return c & 1 ? v.y : v.x;
}

enum Input { PLAIN, RMS, LAYER };
enum Output { SET, ADD, GELU, SWIGLU };

// y = f(g(x) W^T) for `rows` rows of `cols` values. g normalizes and f is the activation or the
// residual sum. Grid: (ceil(outs / 32 / P), ceil(rows / R)). A block computes P panels for R rows,
// and its eight warps split the columns. `unit` scales the outputs of an INT8 matrix.
template <class Pair, int R, int P>
__device__ __forceinline__ void project(const float* __restrict__ x, const Pair* __restrict__ w,
                                        float* __restrict__ y, int rows, int cols, int outs,
                                        int input, const float* __restrict__ scale,
                                        const float* __restrict__ shift, int output,
                                        const float* __restrict__ gain,
                                        const float* __restrict__ unit) {
    __shared__ float part[WARPS][P][R][LANES];
    const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES;
    const int first = blockIdx.y * R;
    const float* in[R];
    float mean[R], inv[R], acc[P][R];
    for (int r = 0; r < R; r++) {
        // The last group repeats its last row, and only writes it once.
        in[r] = x + size_t(min(first + r, rows - 1)) * cols;
        mean[r] = 0;
        inv[r] = 1;
        for (int p = 0; p < P; p++) acc[p][r] = 0;
    }
    if (input != PLAIN) {
        for (int pass = input == LAYER ? 0 : 1; pass < 2; pass++) {
            for (int r = 0; r < R; r++) {
                float sum = 0;
                for (int c = threadIdx.x; c < cols; c += THREADS) {
                    float v = in[r][c] - mean[r];
                    sum += pass ? v * v : v;
                }
                sum = warp_sum(sum);
                if (lane == 0) part[warp][0][r][0] = sum;
            }
            __syncthreads();
            for (int r = 0; r < R; r++) {
                float sum = 0;
                for (int i = 0; i < WARPS; i++) sum += part[i][0][r][0];
                sum /= cols;
                if (pass) inv[r] = 1.f / sqrtf(sum + (input == LAYER ? 1e-5f : 1e-6f));
                else mean[r] = sum;
            }
            __syncthreads();
        }
    }
    // The scales move into the weights, so a row costs nothing but its products:
    // ((x - mean) * inv * scale + shift) w = inv * (x (scale w) - mean * (scale w)) + shift w.
    float scaled[P], shifted[P];
    for (int p = 0; p < P; p++) scaled[p] = shifted[p] = 0;
    const int half = cols / 2, pairs = half / WARPS, start = warp * pairs;
    const Pair* from = w + (size_t(blockIdx.x) * P * half + start) * LANES + lane;
#pragma unroll 2
    for (int i = 0; i < pairs; i += 2) {
        const int c = 2 * (start + i);
        float2 a[P][2];
        for (int p = 0; p < P; p++) {
            for (int j = 0; j < 2; j++) a[p][j] = widen(from[(p * half + i + j) * LANES]);
        }
        if (input == LAYER) {
            const float4 b = *reinterpret_cast<const float4*>(shift + c);
            for (int p = 0; p < P; p++) {
                shifted[p] += a[p][0].x * b.x + a[p][0].y * b.y + a[p][1].x * b.z + a[p][1].y * b.w;
            }
        }
        if (input != PLAIN) {
            const float4 s = *reinterpret_cast<const float4*>(scale + c);
            for (int p = 0; p < P; p++) {
                a[p][0].x *= s.x, a[p][0].y *= s.y, a[p][1].x *= s.z, a[p][1].y *= s.w;
                if (input == LAYER) scaled[p] += a[p][0].x + a[p][0].y + a[p][1].x + a[p][1].y;
            }
        }
        for (int r = 0; r < R; r++) {
            const float4 v = *reinterpret_cast<const float4*>(in[r] + c);
            for (int p = 0; p < P; p++) {
                float t = fmaf(a[p][0].x, v.x, acc[p][r]);
                t = fmaf(a[p][0].y, v.y, t);
                t = fmaf(a[p][1].x, v.z, t);
                acc[p][r] = fmaf(a[p][1].y, v.w, t);
            }
        }
    }
    for (int p = 0; p < P; p++) {
        for (int r = 0; r < R; r++) {
            part[warp][p][r][lane] = inv[r] * (acc[p][r] - mean[r] * scaled[p]) + shifted[p];
        }
    }
    __syncthreads();
    // One warp finishes each row.
    if (warp >= R || first + warp >= rows) return;
    y += size_t(first + warp) * (output == SWIGLU ? outs / 2 : outs);
    for (int p = 0; p < P; p++) {
        const int panel = blockIdx.x * P + p, at = panel * LANES + lane;
        float v = 0;
        for (int i = 0; i < WARPS; i++) v += part[i][p][warp][lane];
        if (unit) v *= unit[at];
        if (output == SWIGLU) {
            // Lanes 0 to 15 hold gates and lanes 16 to 31 the values they scale.
            const float up = __shfl_xor_sync(~0u, v, 16);
            if (lane < 16) y[panel * 16 + lane] = v / (1.f + expf(-v)) * up;
        } else if (at < outs) {
            if (output == SET) y[at] = gain ? v + gain[at] : v;
            if (output == ADD) y[at] += gain ? v * gain[at] : v;
            if (output == GELU) y[at] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
        }
    }
}

#define PROJECT(NAME, PAIR, R, P)                                                                 \
    extern "C" __global__ void NAME(const float* x, const PAIR* w, float* y, int rows, int cols,  \
                                    int outs, int input, const float* scale, const float* shift,  \
                                    int output, const float* gain, const float* unit) {           \
        project<PAIR, R, P>(x, w, y, rows, cols, outs, input, scale, shift, output, gain, unit);  \
    }
PROJECT(project_half_1, half2, 1, 1)
PROJECT(project_half_8, half2, 8, 4)
PROJECT(project_byte_1, char2, 1, 1)
PROJECT(project_float_1, float2, 1, 1)
PROJECT(project_float_8, float2, 8, 4)

// Every kernel takes the place of its rows from the GPU, `*at * step`, so one recorded graph
// serves all frames.
extern "C" __global__ void advance(int* cursor, int count, int by) {
    if (int(threadIdx.x) < count) cursor[threadIdx.x] += by;
}

// Moves one row to the front.
extern "C" __global__ void take(float* x, int row) {
    for (int c = threadIdx.x; c < H; c += THREADS) x[c] = x[size_t(row) * H + c];
}

enum Rope { NONE, HALVES, PAIRS };

// Splits [q, k, v] rows, normalizes and rotates q and k, and appends k and v to the ring cache.
// Grid: rows. One warp per head of q, then one per head of k.
template <int D>
__device__ __forceinline__ void split(const float* __restrict__ qkv, float* __restrict__ q,
                                      float* __restrict__ keys, float* __restrict__ values,
                                      const float* __restrict__ qn, const float* __restrict__ kn,
                                      const float* __restrict__ table, int pos, int width, int kv,
                                      int capacity, int rope) {
    constexpr int N = D / LANES;
    const int lane = threadIdx.x % LANES, head = threadIdx.x / LANES, row = blockIdx.x;
    const int heads = width / D, slot = (pos + row) % capacity;
    const float* in = qkv + size_t(row) * (width + 2 * kv) + head * D + lane;
    const bool key = head >= heads;
    float v[N];
    for (int i = 0; i < N; i++) v[i] = in[i * LANES];
    const float* norm = key ? kn : qn;
    if (norm) {
        float sum = 0;
        for (int i = 0; i < N; i++) sum += v[i] * v[i];
        const float inv = 1.f / sqrtf(warp_sum(sum) / D + 1e-6f);
        for (int i = 0; i < N; i++) v[i] *= inv * norm[lane + i * LANES];
    }
    const float* angles = table + size_t(pos + row) * 64;
    if (rope == HALVES) {
        const float s = angles[2 * lane], c = angles[2 * lane + 1], a = v[0], b = v[1];
        v[0] = a * c - b * s;
        v[1] = a * s + b * c;
    } else if (rope == PAIRS) {
        for (int i = 0; i < N; i++) {
            const int pair = (lane + i * LANES) / 2;
            const float s = angles[2 * pair], c = angles[2 * pair + 1];
            const float other = __shfl_xor_sync(~0u, v[i], 1);
            v[i] = lane & 1 ? other * s + v[i] * c : v[i] * c - other * s;
        }
    }
    const int at = (key ? head - heads : head) * D + lane;
    float* out = key ? keys + size_t(slot) * kv : q + size_t(row) * width;
    for (int i = 0; i < N; i++) out[at + i * LANES] = v[i];
    if (key) {
        for (int i = 0; i < N; i++) values[size_t(slot) * kv + at + i * LANES] = in[kv + i * LANES];
    }
}

#define SPLIT(NAME, D)                                                                            \
    extern "C" __global__ void NAME(const float* qkv, float* q, float* keys, float* values,       \
                                    const float* qn, const float* kn, const float* table,         \
                                    const int* at, int step, int width, int kv, int capacity,     \
                                    int rope) {                                                   \
        split<D>(qkv, q, keys, values, qn, kn, table, *at * step, width, kv, capacity, rope);     \
    }
SPLIT(split_64, 64)
SPLIT(split_96, 96)

constexpr int WINDOW = 1600;

// Causal attention of one head and row. Grid: (heads, rows).
template <int D>
__device__ __forceinline__ void attend(const float* __restrict__ q, const float* __restrict__ keys,
                                       const float* __restrict__ values, float* __restrict__ out,
                                       int pos, int width, int kv, int window, int capacity) {
    constexpr int N = D / LANES;
    __shared__ float score[WINDOW], part[WARPS][D];
    const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES;
    const int head = blockIdx.x, row = blockIdx.y;
    const int base = head / (width / kv) * D + lane;
    const int end = pos + row + 1, begin = max(0, end - window), n = end - begin;
    float a[N], acc[N];
    for (int i = 0; i < N; i++) {
        a[i] = q[size_t(row) * width + head * D + lane + i * LANES];
        acc[i] = 0;
    }
    const float scale = 1.f / sqrtf(float(D));
    for (int t = warp; t < n; t += WARPS) {
        const float* k = keys + size_t((begin + t) % capacity) * kv + base;
        float sum = 0;
        for (int i = 0; i < N; i++) sum = fmaf(a[i], k[i * LANES], sum);
        sum = warp_sum(sum);
        if (lane == 0) score[t] = sum * scale;
    }
    __syncthreads();
    float peak = -INFINITY;
    for (int t = threadIdx.x; t < n; t += THREADS) peak = fmaxf(peak, score[t]);
    peak = warp_max(peak);
    if (lane == 0) part[warp][0] = peak;
    __syncthreads();
    for (int i = 0; i < WARPS; i++) peak = fmaxf(peak, part[i][0]);
    __syncthreads();
    float total = 0;
    for (int t = threadIdx.x; t < n; t += THREADS) {
        const float e = expf(score[t] - peak);
        score[t] = e;
        total += e;
    }
    total = warp_sum(total);
    if (lane == 0) part[warp][0] = total;
    __syncthreads();
    total = 0;
    for (int i = 0; i < WARPS; i++) total += part[i][0];
    __syncthreads();
    for (int t = warp; t < n; t += WARPS) {
        const float* v = values + size_t((begin + t) % capacity) * kv + base;
        const float s = score[t];
        for (int i = 0; i < N; i++) acc[i] = fmaf(s, v[i * LANES], acc[i]);
    }
    for (int i = 0; i < N; i++) part[warp][lane + i * LANES] = acc[i];
    __syncthreads();
    if (threadIdx.x < D) {
        float v = 0;
        for (int i = 0; i < WARPS; i++) v += part[i][threadIdx.x];
        out[size_t(row) * width + head * D + threadIdx.x] = v / total;
    }
}

#define ATTEND(NAME, D)                                                                           \
    extern "C" __global__ void NAME(const float* q, const float* keys, const float* values,       \
                                    float* out, const int* at, int step, int width, int kv,       \
                                    int window, int capacity) {                                   \
        attend<D>(q, keys, values, out, *at * step, width, kv, window, capacity);                 \
    }
ATTEND(attend_64, 64)
ATTEND(attend_96, 96)

// Backbone input: text token, sixteen audio codes unless the first is negative, and the voice.
// Grid: rows, 256 threads.
extern "C" __global__ void embed(const int* tokens, const int* codes, const int* at,
                                 const half2* text, const half2* audio, const float* anchor,
                                 float* x) {
    const int row = blockIdx.x;
    const int* frame = codes + (*at + row) * CHANNELS;
    for (int c = threadIdx.x; c < H; c += THREADS) {
        float v = element(text, H, tokens[row], c);
        if (frame[0] >= 0) {
            for (int ch = 0; ch < CHANNELS; ch++) {
                v += element(audio + size_t(ch) * CODES * H / 2, H, frame[ch], c);
            }
        }
        x[size_t(row) * H + c] = v + anchor[c];
    }
}

// First two rows of the acoustic layer: the normalized backbone state and the speech token.
extern "C" __global__ void acoustic_begin(const float* x, const float* scale, const half2* text,
                                          const float* slot, float* out, int token) {
    __shared__ float part[WARPS];
    float sum = 0;
    for (int c = threadIdx.x; c < H; c += THREADS) sum += x[c] * x[c];
    sum = warp_sum(sum);
    if (threadIdx.x % LANES == 0) part[threadIdx.x / LANES] = sum;
    __syncthreads();
    sum = 0;
    for (int i = 0; i < WARPS; i++) sum += part[i];
    const float inv = 1.f / sqrtf(sum / H + 1e-6f);
    for (int c = threadIdx.x; c < H; c += THREADS) {
        out[c] = x[c] * inv * scale[c] + slot[c];
        out[H + c] = element(text, H, token, c) + slot[H + c];
    }
}

// Bit 0 of the status: the end token has the best score. The last of equal scores wins.
extern "C" __global__ void find_end(const float* logits, int* status, const int* at, int n,
                                    int token) {
    __shared__ int found;
    if (threadIdx.x == 0) found = 0;
    __syncthreads();
    const float target = logits[token];
    bool beaten = !isfinite(target);
    for (int i = threadIdx.x; i < n; i += THREADS) {
        beaten |= logits[i] > target || (logits[i] == target && i > token);
    }
    if (beaten) found = 1;
    __syncthreads();
    if (threadIdx.x == 0) status[*at] = !found;
}

struct Best {
    float score;
    int id;
};
__device__ __forceinline__ bool better(Best a, Best b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

// Draws the code of one channel like vieneu_sampler::sample does, then writes the next input row.
// Bit 1 of the status: a score was not finite. `forced` keeps the code that is already there.
extern "C" __global__ void sample(const float* logits, int* codes, const double* draws, int* status,
                                  const half2* audio, const float* slot, float* next,
                                  const int* at, int channel, int forced) {
    constexpr int TOP = 25, HISTORY = 64, OWN = CODES / THREADS;
    constexpr float PENALTY = 1.2f, TEMPERATURE = 0.8f, NUCLEUS = 0.95f;
    __shared__ Best top[WARPS + 1];
    __shared__ float kept[TOP];
    __shared__ int ids[TOP], bad, chosen;
    const int tid = threadIdx.x, lane = tid % LANES, warp = tid / LANES, frame = *at;
    if (tid == 0) bad = 0;
    __syncthreads();
    Best own[OWN];
    for (int i = 0; i < OWN; i++) own[i] = {logits[tid + i * THREADS], tid + i * THREADS};
    bool seen[OWN] = {};
    for (int f = max(0, frame - HISTORY); f < frame; f++) {
        const int code = codes[f * CHANNELS + channel];
        if (code % THREADS == tid) seen[code / THREADS] = true;
    }
    for (int i = 0; i < OWN; i++) {
        if (seen[i]) own[i].score = own[i].score < 0 ? own[i].score * PENALTY : own[i].score / PENALTY;
        own[i].score /= TEMPERATURE;
        if (!isfinite(own[i].score)) bad = 1;
    }
    for (int rank = 0; rank < TOP; rank++) {
        Best best = {-INFINITY, CODES};
        for (int i = 0; i < OWN; i++) {
            if (better(own[i], best)) best = own[i];
        }
        for (int i = 16; i; i >>= 1) {
            const Best other = {__shfl_xor_sync(~0u, best.score, i), __shfl_xor_sync(~0u, best.id, i)};
            if (better(other, best)) best = other;
        }
        if (lane == 0) top[warp] = best;
        __syncthreads();
        for (int i = 0; i < WARPS; i++) {
            if (better(top[i], best)) best = top[i];
        }
        if (tid == 0) {
            kept[rank] = best.score;
            ids[rank] = best.id;
        }
        // The chosen entry leaves the race.
        if (best.id % THREADS == tid && best.id < CODES) own[best.id / THREADS].score = -INFINITY;
        __syncthreads();
    }
    if (tid == 0) {
        int code = 0;
        if (bad) {
            status[frame] |= 2;
        } else {
            const float peak = kept[0];
            float sum = 0;
            for (int i = 0; i < TOP; i++) {
                kept[i] = expf(kept[i] - peak);
                sum += kept[i];
            }
            double mass = 0;
            int n = 0;
            while (n < TOP) {
                mass += kept[n++];
                if (mass >= double(NUCLEUS * sum)) break;
            }
            double point = draws[frame * CHANNELS + channel] * mass;
            code = ids[n - 1];
            for (int i = 0; i < n; i++) {
                point -= kept[i];
                if (point < 0) {
                    code = ids[i];
                    break;
                }
            }
        }
        if (forced) code = codes[frame * CHANNELS + channel];
        codes[frame * CHANNELS + channel] = code;
        chosen = code;
    }
    __syncthreads();
    if (channel + 1 == CHANNELS) return;
    const half2* rows = audio + size_t(channel) * CODES * H / 2;
    for (int c = tid; c < H; c += THREADS) {
        next[c] = element(rows, H, chosen, c) + slot[(channel + 2) * H + c];
    }
}

// MOSS decoder input: the eight-value code vectors of each channel. Grid: frames, 128 threads.
extern "C" __global__ void lookup(const int* codes, const int* at, const float* table, float* x) {
    const int c = threadIdx.x, ch = c / 8;
    const int code = codes[(*at + blockIdx.x) * CHANNELS + ch];
    x[blockIdx.x * 128 + c] = table[(size_t(ch) * CODES + code) * 8 + c % 8];
}

// Turns each row of 768 values into `factor` rows, which take every factor-th value.
// Grid: input rows, 256 threads.
extern "C" __global__ void unfold(const float* x, float* y, int factor) {
    const size_t row = size_t(blockIdx.x) * H;
    for (int c = threadIdx.x; c < H; c += THREADS) {
        y[row + (c % factor) * (H / factor) + c / factor] = x[row + c];
    }
}

// Averages the two interleaved channels. Grid: ceil(n / 256), 256 threads.
extern "C" __global__ void mono(const float* x, float* y, int n) {
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if (i < n) y[i] = 0.5f * (x[2 * i] + x[2 * i + 1]);
}
