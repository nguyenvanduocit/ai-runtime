// Matrix products on the matrix unit (SME2) of M4 and A18 chips. Every kernel performs the same
// fused multiply-adds in the same order as the NEON code it replaces, so the
// results are equal bit for bit.
#include <arm_sme.h>
#include <sys/sysctl.h>

// The kernels assume 64-byte streaming vectors, as on every M4 and A18.
int ta_supported(void) {
    int sme2 = 0, bytes = 0;
    size_t a = sizeof sme2, b = sizeof bytes;
    return !sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &a, NULL, 0) && sme2 &&
           !sysctlbyname("hw.optional.arm.sme_max_svl_b", &bytes, &b, NULL, 0) && bytes == 64;
}

// out (m x n) = a (m x k) * W + bias. w holds ceil(n / 16) panels of k x 16, padded
// with zeros. Each ZA tile accumulates 16 rows of one panel. columns is scratch
// space for 16 rows by k rounded up to 16.
__arm_new("za") __arm_locally_streaming
void ta_float(const float *a, const float *w, const float *bias, float *out, float *columns,
              size_t m, size_t n, size_t k) {
    const svbool_t all = svptrue_b32();
    const svcount_t four = svptrue_c32();
    for (size_t r = 0; r < m; r += 16) {
        const size_t count = m - r < 16 ? m - r : 16;
        const svbool_t rows = svwhilelt_b32((uint64_t)0, (uint64_t)count);
        for (size_t i = 0; i < k; i += 16) {
            const svbool_t some = svwhilelt_b32((uint64_t)i, (uint64_t)k);
            svzero_mask_za(0x11);
            for (size_t j = 0; j < count; j++)
                svld1_hor_za32(0, j, some, a + (r + j) * k + i);
            for (size_t j = 0; j < 16; j += 4)
                svst1_f32_x4(four, columns + (i + j) * 16, svread_ver_za32_f32_vg4(0, j));
        }
        for (size_t g = 0; g < n; g += 64) {
            const size_t panels = n - g > 48 ? 4 : (n - g + 15) / 16;
            const float *p = w + g * k;
            float *o = out + r * n + g;
#define EACH(X) X(0) if (panels > 1) { X(1) } if (panels > 2) { X(2) } if (panels > 3) { X(3) }
#define SOME(t) svwhilelt_b32((uint64_t)(g + 16 * t), (uint64_t)n)
#define START(t)                                                               \
    {                                                                          \
        svfloat32_t v = bias ? svld1(SOME(t), bias + g + 16 * t) : svdup_f32(0); \
        for (size_t j = 0; j < 16; j += 4)                                     \
            svwrite_hor_za32_f32_vg4(t, j, svcreate4(v, v, v, v));             \
    }
            EACH(START)
            size_t i = 0;
            if (panels == 4) {
                for (; i + 4 <= k; i += 4) {
                    svfloat32x4_t x = svld1_f32_x4(four, columns + i * 16);
                    svfloat32x4_t p0 = svld1_f32_x4(four, p + i * 16);
                    svfloat32x4_t p1 = svld1_f32_x4(four, p + (k + i) * 16);
                    svfloat32x4_t p2 = svld1_f32_x4(four, p + (2 * k + i) * 16);
                    svfloat32x4_t p3 = svld1_f32_x4(four, p + (3 * k + i) * 16);
#define STEP(q)                                                                \
    svmopa_za32_m(0, rows, all, svget4(x, q), svget4(p0, q));                  \
    svmopa_za32_m(1, rows, all, svget4(x, q), svget4(p1, q));                  \
    svmopa_za32_m(2, rows, all, svget4(x, q), svget4(p2, q));                  \
    svmopa_za32_m(3, rows, all, svget4(x, q), svget4(p3, q));
                    STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
                }
            }
            for (; i < k; i++) {
                svfloat32_t x = svld1(all, columns + i * 16);
#define ADD(t) svmopa_za32_m(t, rows, all, x, svld1(all, p + (t * k + i) * 16));
                EACH(ADD)
            }
            for (size_t j = 0; j < count; j++) {
#define STORE(t) svst1_hor_za32(t, j, SOME(t), o + j * n + 16 * t);
                EACH(STORE)
            }
#undef STORE
#undef ADD
#undef START
#undef SOME
#undef EACH
        }
    }
}

// rows (1, 2, 4 or 8) x 64 outputs. Every 256 bytes of a panel hold 64 outputs x
// 4 inputs of INT8 weights, or x 8 inputs of INT4 weights with the first four
// inputs in the low nibbles and the rest in the high ones.
// Even ZA slices hold the INT32 sums of one group, odd slices the FP32 totals.
__arm_locally_streaming __attribute__((always_inline))
static inline void panel(const int8_t *a, const float *sa, const int8_t *w, const float *sw,
                        const float *bias, float *out, size_t rows, size_t cols, size_t n,
                        size_t k, size_t group, int four) __arm_inout("za") {
    const svcount_t bytes = svptrue_c8(), words = svptrue_c32();
    const svbool_t all = svptrue_b8(), lanes = svptrue_b32();
    const size_t groups = k / group;
    svzero_za();
    for (size_t c = 0; c < groups; c++) {
        svzero_mask_za(0x55);
        for (size_t i = 0; i < group; i += 16, a += 16) {
#define ROW(r) svint8_t v##r = svld1rq_s8(all, a + (rows > r ? r * k : 0));
            ROW(0) ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7)
#undef ROW
#define DOT(r, p, lane) if (rows > r) svdot_lane_za32_s8_vg1x4(2 * r, p, v##r, lane);
#define DOTS(p, lane)                                                          \
    DOT(0, p, lane) DOT(1, p, lane) DOT(2, p, lane) DOT(3, p, lane)            \
    DOT(4, p, lane) DOT(5, p, lane) DOT(6, p, lane) DOT(7, p, lane)
#define LOW(j) svlsl_x(all, svget4(q, j), 4)
#define HIGH(j) svand_x(all, svget4(q, j), (int8_t)0xf0)
#define STEP(lane)                                                             \
    {                                                                          \
        svint8x4_t q = svld1_s8_x4(bytes, w);                                  \
        w += 256;                                                              \
        svint8x4_t low = svcreate4(LOW(0), LOW(1), LOW(2), LOW(3));            \
        DOTS(low, lane)                                                        \
        svint8x4_t high = svcreate4(HIGH(0), HIGH(1), HIGH(2), HIGH(3));       \
        DOTS(high, lane + 1)                                                   \
    }
#define BYTE(lane)                                                             \
    {                                                                          \
        svint8x4_t q = svld1_s8_x4(bytes, w);                                  \
        w += 256;                                                              \
        DOTS(q, lane)                                                          \
    }
            if (four) {
                STEP(0) STEP(2)
            } else {
                BYTE(0) BYTE(1) BYTE(2) BYTE(3)
            }
#undef BYTE
#undef STEP
#undef HIGH
#undef LOW
#undef DOTS
#undef DOT
        }
        svfloat32x4_t s = svld1_f32_x4(words, sw + c * 64);
#pragma unroll
        for (size_t r = 0; r < rows; r++) {
            const float x = sa[r * groups + c];
            svfloat32x4_t scale =
                svcreate4(svmul_x(lanes, svget4(s, 0), x), svmul_x(lanes, svget4(s, 1), x),
                          svmul_x(lanes, svget4(s, 2), x), svmul_x(lanes, svget4(s, 3), x));
            svmla_za32_f32_vg1x4(2 * r + 1, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(2 * r)), scale);
        }
    }
    const svcount_t some = svwhilelt_c32((uint64_t)0, (uint64_t)cols, 4);
    svfloat32x4_t b = svld1_f32_x4(some, bias);
#pragma unroll
    for (size_t r = 0; r < rows; r++) {
        svfloat32x4_t v = svread_za32_f32_vg1x4(2 * r + 1);
        svst1_f32_x4(some, out + r * n,
                     svcreate4(svadd_x(lanes, svget4(v, 0), svget4(b, 0)),
                               svadd_x(lanes, svget4(v, 1), svget4(b, 1)),
                               svadd_x(lanes, svget4(v, 2), svget4(b, 2)),
                               svadd_x(lanes, svget4(v, 3), svget4(b, 3))));
    }
}

// One block of up to 64 outputs: out (rows x cols, n apart) = quantized rows x panel + bias.
__arm_new("za") __arm_locally_streaming
void ta_quant(const int8_t *a, const float *sa, const int8_t *w, const float *sw,
              const float *bias, float *out, size_t rows, size_t cols, size_t n, size_t k,
              size_t group, int four) {
    const size_t groups = k / group;
    size_t r = 0;
#define ROWS(count, four)                                                      \
    panel(a + r * k, sa + r * groups, w, sw, bias, out + r * n, count, cols, n, k, group, four);
#define RUN(count)                                                             \
    if (four) { ROWS(count, 1) } else { ROWS(count, 0) }                       \
    r += count;
    while (r + 8 <= rows) { RUN(8) }
    if (r + 4 <= rows) { RUN(4) }
    if (r + 2 <= rows) { RUN(2) }
    if (r < rows) { RUN(1) }
#undef RUN
#undef ROWS
}
