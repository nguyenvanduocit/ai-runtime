//! Sixteen `f32` lanes on every instruction set. A kernel written once over [`Simd`] and run
//! through [`dispatch`] gives the same bits on all of them: the same operations in the same
//! order, with fused multiply-add everywhere but on SSE2, which has none.
//!
//! Every method is `unsafe` for one reason: it may only run where its instructions exist, which
//! [`dispatch`] with a detected [`Level`] guarantees. The pointer methods also need their
//! sixteen values to be in bounds.

use super::Level;

pub(crate) const LANES: usize = 16;

pub(crate) trait Simd {
    type V: Copy;
    unsafe fn load(p: *const f32) -> Self::V;
    unsafe fn store(p: *mut f32, v: Self::V);
    unsafe fn splat(x: f32) -> Self::V;
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
    /// `a * b + c`.
    unsafe fn fma(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn min(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn abs(a: Self::V) -> Self::V;
    /// To the nearest integer, ties to even, for values that fit an `i32`.
    unsafe fn round(a: Self::V) -> Self::V;
    /// `2^n` for integers `n` from -126 to 127.
    unsafe fn pow2(n: Self::V) -> Self::V;
    /// Sixteen BF16 values.
    unsafe fn load_bf16(p: *const u8) -> Self::V;
    /// Sixteen FP16 values.
    unsafe fn load_f16(p: *const u16) -> Self::V;
    unsafe fn store_f16(p: *mut u16, v: Self::V);

    #[inline(always)]
    unsafe fn lanes(v: Self::V) -> [f32; LANES] {
        let mut out = [0.0; LANES];
        // SAFETY: the array holds sixteen values.
        unsafe { Self::store(out.as_mut_ptr(), v) };
        out
    }

    /// The sum of the lanes, always added in the same pairs.
    #[inline(always)]
    unsafe fn sum(v: Self::V) -> f32 {
        // SAFETY: as for the caller.
        let l = unsafe { Self::lanes(v) };
        let h: [f32; 8] = std::array::from_fn(|i| l[i] + l[i + 8]);
        let q: [f32; 4] = std::array::from_fn(|i| h[i] + h[i + 4]);
        (q[0] + q[2]) + (q[1] + q[3])
    }

    /// Up to sixteen values, the rest zero.
    #[inline(always)]
    unsafe fn load_part(p: *const f32, n: usize) -> Self::V {
        let mut all = [0.0f32; LANES];
        // SAFETY: the caller has `n` values at `p`.
        unsafe {
            std::ptr::copy_nonoverlapping(p, all.as_mut_ptr(), n.min(LANES));
            Self::load(all.as_ptr())
        }
    }

    #[inline(always)]
    unsafe fn store_part(p: *mut f32, v: Self::V, n: usize) {
        // SAFETY: the caller has room for `n` values at `p`.
        unsafe {
            let all = Self::lanes(v);
            std::ptr::copy_nonoverlapping(all.as_ptr(), p, n.min(LANES));
        }
    }
}

/// Work that is compiled once for each instruction set. Implementations are `#[inline(always)]`,
/// so that the instructions of the level are used in them.
pub(crate) trait Kernel {
    type Out;
    unsafe fn run<S: Simd>(self) -> Self::Out;
}

/// Run `kernel` with the instructions of `level`.
#[inline]
pub(crate) fn dispatch<K: Kernel>(level: Level, kernel: K) -> K::Out {
    // SAFETY (all arms): a `Level` is only made for instructions the processor has.
    match level {
        #[cfg(target_arch = "aarch64")]
        Level::Neon | Level::DotProd | Level::I8mm => unsafe { kernel.run::<neon::Neon>() },
        #[cfg(target_arch = "x86_64")]
        Level::Sse2 => unsafe { kernel.run::<sse2::Sse2>() },
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 | Level::AvxVnni => unsafe { avx2::enter(kernel) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 | Level::Avx512Vnni => unsafe { avx512::enter(kernel) },
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        Level::Scalar => unsafe { kernel.run::<scalar::Scalar>() },
    }
}

/// Plain Rust, the reference of the tests and the kernels of other processors.
#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
pub(crate) mod scalar {
    use super::*;

    pub(crate) struct Scalar;

    type V = [f32; LANES];

    #[inline(always)]
    fn zip(a: V, b: V, f: impl Fn(f32, f32) -> f32) -> V {
        std::array::from_fn(|i| f(a[i], b[i]))
    }

    impl Simd for Scalar {
        type V = V;
        #[inline(always)]
        unsafe fn load(p: *const f32) -> V {
            unsafe { p.cast::<V>().read_unaligned() }
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: V) {
            unsafe { p.cast::<V>().write_unaligned(v) }
        }
        #[inline(always)]
        unsafe fn splat(x: f32) -> V {
            [x; LANES]
        }
        #[inline(always)]
        unsafe fn add(a: V, b: V) -> V {
            zip(a, b, |a, b| a + b)
        }
        #[inline(always)]
        unsafe fn sub(a: V, b: V) -> V {
            zip(a, b, |a, b| a - b)
        }
        #[inline(always)]
        unsafe fn mul(a: V, b: V) -> V {
            zip(a, b, |a, b| a * b)
        }
        #[inline(always)]
        unsafe fn div(a: V, b: V) -> V {
            zip(a, b, |a, b| a / b)
        }
        #[inline(always)]
        unsafe fn fma(a: V, b: V, c: V) -> V {
            std::array::from_fn(|i| a[i].mul_add(b[i], c[i]))
        }
        #[inline(always)]
        unsafe fn max(a: V, b: V) -> V {
            zip(a, b, |a, b| if a > b { a } else { b })
        }
        #[inline(always)]
        unsafe fn min(a: V, b: V) -> V {
            zip(a, b, |a, b| if a < b { a } else { b })
        }
        #[inline(always)]
        unsafe fn abs(a: V) -> V {
            a.map(f32::abs)
        }
        #[inline(always)]
        unsafe fn round(a: V) -> V {
            a.map(f32::round_ties_even)
        }
        #[inline(always)]
        unsafe fn pow2(n: V) -> V {
            n.map(|n| f32::from_bits(((n as i32 + 127) as u32) << 23))
        }
        #[inline(always)]
        unsafe fn load_bf16(p: *const u8) -> V {
            let bits = unsafe { p.cast::<[u16; LANES]>().read_unaligned() };
            bits.map(|b| f32::from_bits(u32::from(u16::from_le(b)) << 16))
        }
        #[inline(always)]
        unsafe fn load_f16(p: *const u16) -> V {
            let bits = unsafe { p.cast::<[u16; LANES]>().read_unaligned() };
            bits.map(|b| half::f16::from_bits(b).to_f32())
        }
        #[inline(always)]
        unsafe fn store_f16(p: *mut u16, v: V) {
            let bits = v.map(|v| half::f16::from_f32(v).to_bits());
            unsafe { p.cast::<[u16; LANES]>().write_unaligned(bits) }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;
    use std::arch::asm;

    pub(super) struct Neon;

    #[derive(Clone, Copy)]
    pub(super) struct V(float32x4_t, float32x4_t, float32x4_t, float32x4_t);

    macro_rules! each {
        ($f:ident, $($a:ident),+) => {
            V($f($($a.0),+), $f($($a.1),+), $f($($a.2),+), $f($($a.3),+))
        };
    }

    /// Four FP16 values to FP32. Part of every Armv8 processor, but not yet of stable Rust.
    #[inline(always)]
    unsafe fn widen_f16(p: *const u16) -> float32x4_t {
        let out: float32x4_t;
        // SAFETY: reads eight bytes at `p`.
        unsafe {
            asm!("ldr {t:d}, [{p}]", "fcvtl {o:v}.4s, {t:v}.4h",
                p = in(reg) p, t = out(vreg) _, o = lateout(vreg) out,
                options(nostack, readonly, preserves_flags));
        }
        out
    }

    #[inline(always)]
    unsafe fn narrow_f16(p: *mut u16, v: float32x4_t) {
        // SAFETY: writes eight bytes at `p`.
        unsafe {
            asm!("fcvtn {t:v}.4h, {v:v}.4s", "str {t:d}, [{p}]",
                p = in(reg) p, v = in(vreg) v, t = out(vreg) _,
                options(nostack, preserves_flags));
        }
    }

    impl Simd for Neon {
        type V = V;
        #[inline(always)]
        unsafe fn load(p: *const f32) -> V {
            unsafe {
                V(
                    vld1q_f32(p),
                    vld1q_f32(p.add(4)),
                    vld1q_f32(p.add(8)),
                    vld1q_f32(p.add(12)),
                )
            }
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: V) {
            unsafe {
                vst1q_f32(p, v.0);
                vst1q_f32(p.add(4), v.1);
                vst1q_f32(p.add(8), v.2);
                vst1q_f32(p.add(12), v.3);
            }
        }
        #[inline(always)]
        unsafe fn splat(x: f32) -> V {
            let v = unsafe { vdupq_n_f32(x) };
            V(v, v, v, v)
        }
        #[inline(always)]
        unsafe fn add(a: V, b: V) -> V {
            unsafe { each!(vaddq_f32, a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: V, b: V) -> V {
            unsafe { each!(vsubq_f32, a, b) }
        }
        #[inline(always)]
        unsafe fn mul(a: V, b: V) -> V {
            unsafe { each!(vmulq_f32, a, b) }
        }
        #[inline(always)]
        unsafe fn div(a: V, b: V) -> V {
            unsafe { each!(vdivq_f32, a, b) }
        }
        #[inline(always)]
        unsafe fn fma(a: V, b: V, c: V) -> V {
            unsafe { each!(vfmaq_f32, c, a, b) }
        }
        #[inline(always)]
        unsafe fn max(a: V, b: V) -> V {
            unsafe { each!(vmaxq_f32, a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: V, b: V) -> V {
            unsafe { each!(vminq_f32, a, b) }
        }
        #[inline(always)]
        unsafe fn abs(a: V) -> V {
            unsafe { each!(vabsq_f32, a) }
        }
        #[inline(always)]
        unsafe fn round(a: V) -> V {
            unsafe { each!(vrndnq_f32, a) }
        }
        #[inline(always)]
        unsafe fn pow2(n: V) -> V {
            #[inline(always)]
            unsafe fn one(n: float32x4_t) -> float32x4_t {
                unsafe {
                    let e = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
                    vreinterpretq_f32_s32(vshlq_n_s32::<23>(e))
                }
            }
            unsafe { each!(one, n) }
        }
        #[inline(always)]
        unsafe fn load_bf16(p: *const u8) -> V {
            unsafe {
                let a = vreinterpretq_u16_u8(vld1q_u8(p));
                let b = vreinterpretq_u16_u8(vld1q_u8(p.add(16)));
                V(
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(a))),
                    vreinterpretq_f32_u32(vshll_high_n_u16::<16>(a)),
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(b))),
                    vreinterpretq_f32_u32(vshll_high_n_u16::<16>(b)),
                )
            }
        }
        #[inline(always)]
        unsafe fn load_f16(p: *const u16) -> V {
            unsafe {
                V(
                    widen_f16(p),
                    widen_f16(p.add(4)),
                    widen_f16(p.add(8)),
                    widen_f16(p.add(12)),
                )
            }
        }
        #[inline(always)]
        unsafe fn store_f16(p: *mut u16, v: V) {
            unsafe {
                narrow_f16(p, v.0);
                narrow_f16(p.add(4), v.1);
                narrow_f16(p.add(8), v.2);
                narrow_f16(p.add(12), v.3);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    pub(super) struct Avx2;

    #[derive(Clone, Copy)]
    pub(super) struct V(__m256, __m256);

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn enter<K: Kernel>(kernel: K) -> K::Out {
        // SAFETY: as for the caller.
        unsafe { kernel.run::<Avx2>() }
    }

    macro_rules! each {
        ($f:ident, $($a:ident),+) => {
            V($f($($a.0),+), $f($($a.1),+))
        };
    }

    impl Simd for Avx2 {
        type V = V;
        #[inline(always)]
        unsafe fn load(p: *const f32) -> V {
            unsafe { V(_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))) }
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: V) {
            unsafe {
                _mm256_storeu_ps(p, v.0);
                _mm256_storeu_ps(p.add(8), v.1);
            }
        }
        #[inline(always)]
        unsafe fn splat(x: f32) -> V {
            let v = unsafe { _mm256_set1_ps(x) };
            V(v, v)
        }
        #[inline(always)]
        unsafe fn add(a: V, b: V) -> V {
            unsafe { each!(_mm256_add_ps, a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: V, b: V) -> V {
            unsafe { each!(_mm256_sub_ps, a, b) }
        }
        #[inline(always)]
        unsafe fn mul(a: V, b: V) -> V {
            unsafe { each!(_mm256_mul_ps, a, b) }
        }
        #[inline(always)]
        unsafe fn div(a: V, b: V) -> V {
            unsafe { each!(_mm256_div_ps, a, b) }
        }
        #[inline(always)]
        unsafe fn fma(a: V, b: V, c: V) -> V {
            unsafe { each!(_mm256_fmadd_ps, a, b, c) }
        }
        #[inline(always)]
        unsafe fn max(a: V, b: V) -> V {
            unsafe { each!(_mm256_max_ps, a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: V, b: V) -> V {
            unsafe { each!(_mm256_min_ps, a, b) }
        }
        #[inline(always)]
        unsafe fn abs(a: V) -> V {
            unsafe {
                let m = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
                V(_mm256_and_ps(a.0, m), _mm256_and_ps(a.1, m))
            }
        }
        #[inline(always)]
        unsafe fn round(a: V) -> V {
            const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
            unsafe {
                V(
                    _mm256_round_ps::<NEAREST>(a.0),
                    _mm256_round_ps::<NEAREST>(a.1),
                )
            }
        }
        #[inline(always)]
        unsafe fn pow2(n: V) -> V {
            #[inline(always)]
            unsafe fn one(n: __m256) -> __m256 {
                unsafe {
                    let e = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127));
                    _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e))
                }
            }
            unsafe { each!(one, n) }
        }
        #[inline(always)]
        unsafe fn load_bf16(p: *const u8) -> V {
            #[inline(always)]
            unsafe fn one(p: *const u8) -> __m256 {
                unsafe {
                    let wide = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()));
                    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(wide))
                }
            }
            unsafe { V(one(p), one(p.add(16))) }
        }
        #[inline(always)]
        unsafe fn load_f16(p: *const u16) -> V {
            unsafe {
                V(
                    _mm256_cvtph_ps(_mm_loadu_si128(p.cast())),
                    _mm256_cvtph_ps(_mm_loadu_si128(p.add(8).cast())),
                )
            }
        }
        #[inline(always)]
        unsafe fn store_f16(p: *mut u16, v: V) {
            const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT;
            unsafe {
                _mm_storeu_si128(p.cast(), _mm256_cvtps_ph::<NEAREST>(v.0));
                _mm_storeu_si128(p.add(8).cast(), _mm256_cvtps_ph::<NEAREST>(v.1));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::*;
    use std::arch::x86_64::*;

    pub(super) struct Avx512;

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma,f16c")]
    pub(super) unsafe fn enter<K: Kernel>(kernel: K) -> K::Out {
        // SAFETY: as for the caller.
        unsafe { kernel.run::<Avx512>() }
    }

    impl Simd for Avx512 {
        type V = __m512;
        #[inline(always)]
        unsafe fn load(p: *const f32) -> __m512 {
            unsafe { _mm512_loadu_ps(p) }
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: __m512) {
            unsafe { _mm512_storeu_ps(p, v) }
        }
        #[inline(always)]
        unsafe fn splat(x: f32) -> __m512 {
            unsafe { _mm512_set1_ps(x) }
        }
        #[inline(always)]
        unsafe fn add(a: __m512, b: __m512) -> __m512 {
            unsafe { _mm512_add_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: __m512, b: __m512) -> __m512 {
            unsafe { _mm512_sub_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn mul(a: __m512, b: __m512) -> __m512 {
            unsafe { _mm512_mul_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn div(a: __m512, b: __m512) -> __m512 {
            unsafe { _mm512_div_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn fma(a: __m512, b: __m512, c: __m512) -> __m512 {
            unsafe { _mm512_fmadd_ps(a, b, c) }
        }
        #[inline(always)]
        unsafe fn max(a: __m512, b: __m512) -> __m512 {
            unsafe { _mm512_max_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: __m512, b: __m512) -> __m512 {
            unsafe { _mm512_min_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn abs(a: __m512) -> __m512 {
            unsafe { _mm512_abs_ps(a) }
        }
        #[inline(always)]
        unsafe fn round(a: __m512) -> __m512 {
            const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
            unsafe { _mm512_roundscale_ps::<NEAREST>(a) }
        }
        #[inline(always)]
        unsafe fn pow2(n: __m512) -> __m512 {
            unsafe {
                let e = _mm512_add_epi32(_mm512_cvttps_epi32(n), _mm512_set1_epi32(127));
                _mm512_castsi512_ps(_mm512_slli_epi32::<23>(e))
            }
        }
        #[inline(always)]
        unsafe fn load_bf16(p: *const u8) -> __m512 {
            unsafe {
                let wide = _mm512_cvtepu16_epi32(_mm256_loadu_si256(p.cast()));
                _mm512_castsi512_ps(_mm512_slli_epi32::<16>(wide))
            }
        }
        #[inline(always)]
        unsafe fn load_f16(p: *const u16) -> __m512 {
            unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(p.cast())) }
        }
        #[inline(always)]
        unsafe fn store_f16(p: *mut u16, v: __m512) {
            const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT;
            unsafe { _mm256_storeu_si256(p.cast(), _mm512_cvtps_ph::<NEAREST>(v)) }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use super::*;
    use std::arch::x86_64::*;

    pub(super) struct Sse2;

    #[derive(Clone, Copy)]
    pub(super) struct V(__m128, __m128, __m128, __m128);

    macro_rules! each {
        ($f:expr, $($a:ident),+) => {
            V($f($($a.0),+), $f($($a.1),+), $f($($a.2),+), $f($($a.3),+))
        };
    }

    impl Simd for Sse2 {
        type V = V;
        #[inline(always)]
        unsafe fn load(p: *const f32) -> V {
            unsafe {
                V(
                    _mm_loadu_ps(p),
                    _mm_loadu_ps(p.add(4)),
                    _mm_loadu_ps(p.add(8)),
                    _mm_loadu_ps(p.add(12)),
                )
            }
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: V) {
            unsafe {
                _mm_storeu_ps(p, v.0);
                _mm_storeu_ps(p.add(4), v.1);
                _mm_storeu_ps(p.add(8), v.2);
                _mm_storeu_ps(p.add(12), v.3);
            }
        }
        #[inline(always)]
        unsafe fn splat(x: f32) -> V {
            let v = unsafe { _mm_set1_ps(x) };
            V(v, v, v, v)
        }
        #[inline(always)]
        unsafe fn add(a: V, b: V) -> V {
            unsafe { each!(|a, b| _mm_add_ps(a, b), a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: V, b: V) -> V {
            unsafe { each!(|a, b| _mm_sub_ps(a, b), a, b) }
        }
        #[inline(always)]
        unsafe fn mul(a: V, b: V) -> V {
            unsafe { each!(|a, b| _mm_mul_ps(a, b), a, b) }
        }
        #[inline(always)]
        unsafe fn div(a: V, b: V) -> V {
            unsafe { each!(|a, b| _mm_div_ps(a, b), a, b) }
        }
        #[inline(always)]
        unsafe fn fma(a: V, b: V, c: V) -> V {
            unsafe { each!(|a, b, c| _mm_add_ps(_mm_mul_ps(a, b), c), a, b, c) }
        }
        #[inline(always)]
        unsafe fn max(a: V, b: V) -> V {
            unsafe { each!(|a, b| _mm_max_ps(a, b), a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: V, b: V) -> V {
            unsafe { each!(|a, b| _mm_min_ps(a, b), a, b) }
        }
        #[inline(always)]
        unsafe fn abs(a: V) -> V {
            unsafe {
                each!(
                    |a| _mm_and_ps(a, _mm_castsi128_ps(_mm_set1_epi32(i32::MAX))),
                    a
                )
            }
        }
        #[inline(always)]
        unsafe fn round(a: V) -> V {
            // Under the default rounding mode, which is to nearest, ties to even.
            unsafe { each!(|a| _mm_cvtepi32_ps(_mm_cvtps_epi32(a)), a) }
        }
        #[inline(always)]
        unsafe fn pow2(n: V) -> V {
            unsafe {
                each!(
                    |n| _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(
                        _mm_cvttps_epi32(n),
                        _mm_set1_epi32(127)
                    ))),
                    n
                )
            }
        }
        #[inline(always)]
        unsafe fn load_bf16(p: *const u8) -> V {
            unsafe {
                let a = _mm_loadu_si128(p.cast());
                let b = _mm_loadu_si128(p.add(16).cast());
                let zero = _mm_setzero_si128();
                V(
                    _mm_castsi128_ps(_mm_unpacklo_epi16(zero, a)),
                    _mm_castsi128_ps(_mm_unpackhi_epi16(zero, a)),
                    _mm_castsi128_ps(_mm_unpacklo_epi16(zero, b)),
                    _mm_castsi128_ps(_mm_unpackhi_epi16(zero, b)),
                )
            }
        }
        #[inline(always)]
        unsafe fn load_f16(p: *const u16) -> V {
            unsafe {
                let bits = p.cast::<[u16; LANES]>().read_unaligned();
                let all = bits.map(|b| half::f16::from_bits(b).to_f32_const());
                Self::load(all.as_ptr())
            }
        }
        #[inline(always)]
        unsafe fn store_f16(p: *mut u16, v: V) {
            unsafe {
                let bits = Self::lanes(v).map(|v| half::f16::from_f32_const(v).to_bits());
                p.cast::<[u16; LANES]>().write_unaligned(bits)
            }
        }
    }
}

/// `exp(x)`, within 2 units in the last place; 0 below -87.3 and never above `exp(88)`.
#[inline(always)]
pub(crate) unsafe fn exp<S: Simd>(x: S::V) -> S::V {
    // SAFETY: as for the caller.
    unsafe {
        let low = S::splat(-87.336_54);
        let high = S::splat(88.0);
        let clamped = S::min(S::max(x, low), high);
        let n = S::round(S::mul(clamped, S::splat(std::f32::consts::LOG2_E)));
        // x - n ln 2, with ln 2 split so that the first product is exact.
        let r = S::fma(n, S::splat(-0.693_359_4), clamped);
        let r = S::fma(n, S::splat(2.121_944_4e-4), r);
        let mut p = S::splat(1.987_569_2e-4);
        p = S::fma(p, r, S::splat(1.398_199_9e-3));
        p = S::fma(p, r, S::splat(8.333_452e-3));
        p = S::fma(p, r, S::splat(4.166_579_6e-2));
        p = S::fma(p, r, S::splat(0.166_666_66));
        p = S::fma(p, r, S::splat(0.5));
        let y = S::fma(S::mul(r, r), p, S::add(r, S::splat(1.0)));
        // n is -126 to 127 after the clamp.
        let y = S::mul(y, S::pow2(n));
        // Below `low` the result is too small for a normal number.
        let tiny = S::min(S::max(S::sub(x, low), S::splat(0.0)), S::splat(1.0));
        let keep = S::min(S::mul(tiny, S::splat(1e38)), S::splat(1.0));
        S::mul(y, keep)
    }
}

/// `1 / (1 + exp(-x))`.
#[inline(always)]
pub(crate) unsafe fn logistic<S: Simd>(x: S::V) -> S::V {
    // SAFETY: as for the caller.
    unsafe {
        let e = exp::<S>(S::sub(S::splat(0.0), x));
        S::div(S::splat(1.0), S::add(S::splat(1.0), e))
    }
}
