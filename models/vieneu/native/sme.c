// INT8 projections on the M4 matrix unit (SME2). One thread is enough: the
// backbone weights stream from memory at the bandwidth limit, and splitting the
// small acoustic projections across cores cost more than the arithmetic.
// Every sum is an exact INT32, so the results do not depend on the layout.
#include <arm_sme.h>
#include <sys/sysctl.h>

// The kernels assume 64-byte streaming vectors, as on every M4.
int vn_supported(void) {
    int sme2 = 0, bytes = 0;
    size_t a = sizeof sme2, b = sizeof bytes;
    return !sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &a, NULL, 0) && sme2 &&
           !sysctlbyname("hw.optional.arm.sme_max_svl_b", &bytes, &b, NULL, 0) && bytes == 64;
}

// Weights stored one output after another, eight outputs at a time. The mapped
// file already has this layout. n is a multiple of 8 and k of 256.
__arm_new("za") __arm_locally_streaming
void vn_rows(const int8_t *x, const int8_t *w, int32_t *y, int m, int n, int k) {
    const svcount_t all = svptrue_c8();
    const svbool_t words = svptrue_b32();
    for (int row = 0; row < m; row++, x += k, y += n) {
        for (int g = 0; g < n; g += 8) {
            const int8_t *b = w + (size_t)g * k;
            svzero_za();
            for (int i = 0; i < k; i += 256) {
                svint8x4_t v = svld1_s8_x4(all, x + i);
#pragma unroll
                for (int j = 0; j < 8; j++)
                    svdot_za32_s8_vg1x4(j, v, svld1_s8_x4(all, b + (size_t)j * k + i));
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                svint32x4_t r = svread_za32_s32_vg1x4(j);
                svint32_t lo = svadd_x(words, svget4(r, 0), svget4(r, 1));
                svint32_t hi = svadd_x(words, svget4(r, 2), svget4(r, 3));
                y[g + j] = (int32_t)svaddv_s32(words, svadd_x(words, lo, hi));
            }
        }
    }
}

// Panels of 64 outputs hold four consecutive inputs per output, so one load of
// 256 bytes feeds every lane. Two panels keep the dot products of one row busy.
__arm_locally_streaming
static void one_row(const int8_t *x, const int8_t *w, int32_t *y, int n, int k) __arm_inout("za") {
    const svcount_t all = svptrue_c8();
    for (int g = 0; g < n; g += 128) {
        const int two = g + 64 < n;
        const int8_t *a = w + (size_t)g * k, *b = a + (size_t)64 * k;
        svzero_za();
        for (int i = 0; i < k; i += 16) {
            svint8_t v = svld1rq_s8(svptrue_b8(), x + i);
#define STEP(lane)                                                             \
    svdot_lane_za32_s8_vg1x4(0, svld1_s8_x4(all, a), v, lane);                 \
    a += 256;                                                                  \
    if (two) {                                                                 \
        svdot_lane_za32_s8_vg1x4(1, svld1_s8_x4(all, b), v, lane);             \
        b += 256;                                                              \
    }
            STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
        }
        svst1_s32_x4(svptrue_c32(), y + g, svread_za32_s32_vg1x4(0));
        if (two)
            svst1_s32_x4(svptrue_c32(), y + g + 64, svread_za32_s32_vg1x4(1));
    }
}

// Four speculative rows share each load of the weights.
__arm_locally_streaming
static void four_rows(const int8_t *x, const int8_t *w, int32_t *y, int n, int k) __arm_inout("za") {
    const svcount_t all = svptrue_c8();
    const svbool_t bytes = svptrue_b8();
    for (int g = 0; g < n; g += 64) {
        svzero_za();
        for (int i = 0; i < k; i += 16) {
            svint8_t v0 = svld1rq_s8(bytes, x + i), v1 = svld1rq_s8(bytes, x + k + i);
            svint8_t v2 = svld1rq_s8(bytes, x + 2 * k + i), v3 = svld1rq_s8(bytes, x + 3 * k + i);
#define STEP(lane)                                                             \
    {                                                                          \
        svint8x4_t p = svld1_s8_x4(all, w);                                    \
        w += 256;                                                              \
        svdot_lane_za32_s8_vg1x4(0, p, v0, lane);                              \
        svdot_lane_za32_s8_vg1x4(1, p, v1, lane);                              \
        svdot_lane_za32_s8_vg1x4(2, p, v2, lane);                              \
        svdot_lane_za32_s8_vg1x4(3, p, v3, lane);                              \
    }
            STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
        }
#pragma unroll
        for (int r = 0; r < 4; r++)
            svst1_s32_x4(svptrue_c32(), y + (size_t)r * n + g, svread_za32_s32_vg1x4(r));
    }
}

// n is a multiple of 64 and k of 16.
__arm_new("za")
void vn_panels(const int8_t *x, const int8_t *w, int32_t *y, int m, int n, int k) {
    int row = 0;
    for (; row + 4 <= m; row += 4)
        four_rows(x + (size_t)row * k, w, y + (size_t)row * n, n, k);
    for (; row < m; row++)
        one_row(x + (size_t)row * k, w, y + (size_t)row * n, n, k);
}
