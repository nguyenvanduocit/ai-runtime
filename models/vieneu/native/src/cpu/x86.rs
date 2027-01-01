//! INT8 kernels for x86-64.
//!
//! VNNI multiplies unsigned by signed bytes, so those kernels flip the sign bit of the
//! activations, which adds 128, and take 128 times the total of the weights off at the end.
//! Without VNNI the bytes are widened to 16 bits first: the byte multiply of AVX2 saturates.
use super::int8::{Call, OUTPUTS};
use core::arch::x86_64::*;

/// Runs `$row` for every row and every group of eight outputs, and lets it fill `sums`.
macro_rules! each_group {
    ($c:ident, |$x:ident, $w:ident, $g:ident| $row:block) => {
        for $g in $c.cols.clone().step_by(OUTPUTS) {
            for row in 0..$c.m {
                // SAFETY: the caller checked every shape.
                unsafe {
                    let $x = $c.x.add(row * $c.k);
                    let $w = $c.w.add($g * $c.k);
                    let sums: [i32; OUTPUTS] = $row;
                    std::ptr::copy_nonoverlapping(
                        sums.as_ptr(),
                        $c.y.add(row * $c.n + $g),
                        OUTPUTS,
                    );
                }
            }
        }
    };
}

#[inline(never)]
pub unsafe fn sse2(c: &Call) {
    // Sign extension by doubling each byte and shifting the copy out.
    #[inline(always)]
    unsafe fn widen(v: __m128i) -> [__m128i; 2] {
        unsafe {
            [
                _mm_srai_epi16(_mm_unpacklo_epi8(v, v), 8),
                _mm_srai_epi16(_mm_unpackhi_epi8(v, v), 8),
            ]
        }
    }
    each_group!(c, |x, w, g| {
        let mut acc = [_mm_setzero_si128(); OUTPUTS];
        for i in (0..c.k).step_by(16) {
            let [lo, hi] = widen(_mm_loadu_si128(x.add(i).cast()));
            for (j, acc) in acc.iter_mut().enumerate() {
                let [a, b] = widen(_mm_loadu_si128(w.add(j * c.k + i).cast()));
                *acc = _mm_add_epi32(
                    *acc,
                    _mm_add_epi32(_mm_madd_epi16(a, lo), _mm_madd_epi16(b, hi)),
                );
            }
        }
        acc.map(|a| {
            let a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0b01_00_11_10));
            _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 0b10_11_00_01)))
        })
    });
}

/// The sum of each of eight registers of eight lanes.
#[inline(always)]
unsafe fn totals(a: [__m256i; OUTPUTS]) -> [i32; OUTPUTS] {
    // SAFETY: only called from functions with AVX2.
    unsafe {
        let quad = |a: &[__m256i]| {
            let v = _mm256_hadd_epi32(_mm256_hadd_epi32(a[0], a[1]), _mm256_hadd_epi32(a[2], a[3]));
            _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1))
        };
        let mut out = [0i32; OUTPUTS];
        _mm_storeu_si128(out.as_mut_ptr().cast(), quad(&a[..4]));
        _mm_storeu_si128(out.as_mut_ptr().add(4).cast(), quad(&a[4..]));
        out
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn avx2(c: &Call) {
    each_group!(c, |x, w, g| {
        let mut acc = [_mm256_setzero_si256(); OUTPUTS];
        // k is a multiple of 64, so two steps at a time always fit.
        for i in (0..c.k).step_by(32) {
            let a = _mm256_cvtepi8_epi16(_mm_loadu_si128(x.add(i).cast()));
            let b = _mm256_cvtepi8_epi16(_mm_loadu_si128(x.add(i + 16).cast()));
            for (j, acc) in acc.iter_mut().enumerate() {
                let w = w.add(j * c.k + i);
                let u = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.cast()));
                let v = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.add(16).cast()));
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(u, a));
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(v, b));
            }
        }
        totals(acc)
    });
}

/// Takes back the 128 that was added to every activation.
#[inline(always)]
unsafe fn unshift(c: &Call, g: usize, mut sums: [i32; OUTPUTS]) -> [i32; OUTPUTS] {
    for (j, s) in sums.iter_mut().enumerate() {
        // SAFETY: `sum` has one total for each output.
        *s = s.wrapping_sub(unsafe { *c.sum.add(g + j) }.wrapping_mul(128));
    }
    sums
}

#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn avx_vnni(c: &Call) {
    let flip = _mm256_set1_epi8(i8::MIN);
    each_group!(c, |x, w, g| {
        let mut acc = [_mm256_setzero_si256(); OUTPUTS];
        for i in (0..c.k).step_by(64) {
            let a = _mm256_xor_si256(_mm256_loadu_si256(x.add(i).cast()), flip);
            let b = _mm256_xor_si256(_mm256_loadu_si256(x.add(i + 32).cast()), flip);
            for (j, acc) in acc.iter_mut().enumerate() {
                let w = w.add(j * c.k + i);
                *acc = _mm256_dpbusd_avx_epi32(*acc, a, _mm256_loadu_si256(w.cast()));
                *acc = _mm256_dpbusd_avx_epi32(*acc, b, _mm256_loadu_si256(w.add(32).cast()));
            }
        }
        unshift(c, g, totals(acc))
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn avx512(c: &Call) {
    let flip = _mm512_set1_epi8(i8::MIN);
    each_group!(c, |x, w, g| {
        let mut acc = [_mm512_setzero_si512(); OUTPUTS];
        for i in (0..c.k).step_by(64) {
            let a = _mm512_xor_si512(_mm512_loadu_si512(x.add(i).cast()), flip);
            for (j, acc) in acc.iter_mut().enumerate() {
                let w = w.add(j * c.k + i);
                *acc = _mm512_dpbusd_epi32(*acc, a, _mm512_loadu_si512(w.cast()));
            }
        }
        let halves = acc
            .map(|a| _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)));
        unshift(c, g, totals(halves))
    });
}
