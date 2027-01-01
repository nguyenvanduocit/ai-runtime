//! SSE2, AVX2, AVX-VNNI and AVX-512 kernels. The weights are the unsigned operand of
//! `maddubs` and `dpbusd`.

use super::{Call, Digits, GROUP, TINY, Width};
use std::arch::x86_64::*;

#[inline]
pub(super) unsafe fn quantize_sse2(
    x: &[f32; GROUP],
    width: Width,
    q: &mut Digits,
) -> Option<(f32, i32)> {
    // SAFETY: SSE2 is part of the architecture; the loads and stores stay inside the arrays.
    unsafe {
        let v: [__m128; 16] = std::array::from_fn(|i| _mm_loadu_ps(x.as_ptr().add(4 * i)));
        let sign = _mm_set1_ps(-0.0);
        let (mut top, mut zero) = (_mm_setzero_ps(), _mm_setzero_ps());
        for v in v {
            top = _mm_max_ps(top, _mm_andnot_ps(sign, v));
            // NaN for NaN and infinity, which `max` may drop.
            zero = _mm_add_ps(zero, _mm_mul_ps(v, _mm_setzero_ps()));
        }
        if _mm_movemask_ps(_mm_cmpeq_ps(zero, _mm_setzero_ps())) != 15 {
            return None;
        }
        let pairs = _mm_max_ps(top, _mm_movehl_ps(top, top));
        let m = _mm_cvtss_f32(_mm_max_ss(pairs, _mm_shuffle_ps::<1>(pairs, pairs)));
        if m < TINY {
            *q = [[0; GROUP]; 2];
            return Some((0.0, 0));
        }
        let top = width.top();
        let inverse = _mm_set1_ps(top / m);
        let mut total = _mm_setzero_si128();
        let pack = |n: [__m128i; 4]| {
            _mm_packs_epi16(_mm_packs_epi32(n[0], n[1]), _mm_packs_epi32(n[2], n[3]))
        };
        for (i, four) in v.as_chunks::<4>().0.iter().enumerate() {
            let n: [__m128i; 4] =
                std::array::from_fn(|j| _mm_cvtps_epi32(_mm_mul_ps(four[j], inverse)));
            let sum = _mm_add_epi32(_mm_add_epi32(n[0], n[1]), _mm_add_epi32(n[2], n[3]));
            total = _mm_add_epi32(total, sum);
            let to = |byte: usize, q: &mut Digits, v: __m128i| {
                _mm_storeu_si128(q[byte].as_mut_ptr().add(16 * i).cast(), v)
            };
            match width {
                Width::One => to(0, q, pack(n)),
                Width::Two => {
                    let high =
                        n.map(|n| _mm_srai_epi32::<8>(_mm_add_epi32(n, _mm_set1_epi32(128))));
                    let low: [__m128i; 4] =
                        std::array::from_fn(|j| _mm_sub_epi32(n[j], _mm_slli_epi32::<8>(high[j])));
                    to(0, q, pack(high));
                    to(1, q, pack(low));
                }
            }
        }
        total = _mm_add_epi32(total, _mm_unpackhi_epi64(total, total));
        total = _mm_add_epi32(total, _mm_shuffle_epi32::<1>(total));
        Some((m / top, _mm_cvtsi128_si32(total)))
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn quantize_avx2(
    x: &[f32; GROUP],
    width: Width,
    q: &mut Digits,
) -> Option<(f32, i32)> {
    // SAFETY: the loads and stores stay inside the two arrays.
    unsafe {
        let v: [__m256; 8] = std::array::from_fn(|i| _mm256_loadu_ps(x.as_ptr().add(8 * i)));
        let sign = _mm256_set1_ps(-0.0);
        let (mut top, mut zero) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for v in v {
            top = _mm256_max_ps(top, _mm256_andnot_ps(sign, v));
            zero = _mm256_add_ps(zero, _mm256_mul_ps(v, _mm256_setzero_ps()));
        }
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(zero, _mm256_setzero_ps())) != 255 {
            return None;
        }
        let four = _mm_max_ps(_mm256_castps256_ps128(top), _mm256_extractf128_ps::<1>(top));
        let pairs = _mm_max_ps(four, _mm_movehl_ps(four, four));
        let m = _mm_cvtss_f32(_mm_max_ss(pairs, _mm_shuffle_ps::<1>(pairs, pairs)));
        if m < TINY {
            *q = [[0; GROUP]; 2];
            return Some((0.0, 0));
        }
        let top = width.top();
        let inverse = _mm256_set1_ps(top / m);
        // The packs work on each half of a register: put the fours back in order.
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let pack = |n: [__m256i; 4]| {
            let a = _mm256_packs_epi32(n[0], n[1]);
            let b = _mm256_packs_epi32(n[2], n[3]);
            _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order)
        };
        let mut total = _mm256_setzero_si256();
        for (i, four) in v.as_chunks::<4>().0.iter().enumerate() {
            let n: [__m256i; 4] =
                std::array::from_fn(|j| _mm256_cvtps_epi32(_mm256_mul_ps(four[j], inverse)));
            let sum = _mm256_add_epi32(_mm256_add_epi32(n[0], n[1]), _mm256_add_epi32(n[2], n[3]));
            total = _mm256_add_epi32(total, sum);
            let to = |byte: usize, q: &mut Digits, v: __m256i| {
                _mm256_storeu_si256(q[byte].as_mut_ptr().add(32 * i).cast(), v)
            };
            match width {
                Width::One => to(0, q, pack(n)),
                Width::Two => {
                    let half = _mm256_set1_epi32(128);
                    let high = n.map(|n| _mm256_srai_epi32::<8>(_mm256_add_epi32(n, half)));
                    let low: [__m256i; 4] = std::array::from_fn(|j| {
                        _mm256_sub_epi32(n[j], _mm256_slli_epi32::<8>(high[j]))
                    });
                    to(0, q, pack(high));
                    to(1, q, pack(low));
                }
            }
        }
        let mut half = _mm_add_epi32(
            _mm256_castsi256_si128(total),
            _mm256_extracti128_si256::<1>(total),
        );
        half = _mm_add_epi32(half, _mm_unpackhi_epi64(half, half));
        half = _mm_add_epi32(half, _mm_shuffle_epi32::<1>(half));
        Some((m / top, _mm_cvtsi128_si32(half)))
    }
}

/// Eight rows as `[chunk of 4][row][4]`, the next chunk `stride` bytes on.
pub(super) unsafe fn unpack_sse2(rows: &[*const u8], to: *mut u8) {
    // SAFETY: eight rows of 32 bytes, and `to` holds 512.
    unsafe {
        let low = _mm_set1_epi8(15);
        for (half, four) in rows.as_chunks::<4>().0.iter().enumerate() {
            let r: [[__m128i; 4]; 4] = std::array::from_fn(|i| {
                let a = _mm_loadu_si128(four[i].cast());
                let b = _mm_loadu_si128(four[i].add(16).cast());
                let a_low = _mm_and_si128(a, low);
                let a_high = _mm_and_si128(_mm_srli_epi16::<4>(a), low);
                let b_low = _mm_and_si128(b, low);
                let b_high = _mm_and_si128(_mm_srli_epi16::<4>(b), low);
                [
                    _mm_unpacklo_epi8(a_low, a_high),
                    _mm_unpackhi_epi8(a_low, a_high),
                    _mm_unpacklo_epi8(b_low, b_high),
                    _mm_unpackhi_epi8(b_low, b_high),
                ]
            });
            for (i, ((a, b), (c, d))) in r[0]
                .iter()
                .zip(&r[1])
                .zip(r[2].iter().zip(&r[3]))
                .enumerate()
            {
                let [a, b, c, d] = [*a, *b, *c, *d];
                let (t0, t1) = (_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
                let (t2, t3) = (_mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
                let units = [
                    _mm_unpacklo_epi64(t0, t2),
                    _mm_unpackhi_epi64(t0, t2),
                    _mm_unpacklo_epi64(t1, t3),
                    _mm_unpackhi_epi64(t1, t3),
                ];
                for (u, unit) in units.into_iter().enumerate() {
                    let at = (4 * i + u) * 32 + half * 16;
                    _mm_storeu_si128(to.add(at).cast(), unit);
                }
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn unpack_eight(rows: &[*const u8], to: *mut u8, stride: usize) {
    // SAFETY: eight rows of 32 bytes; sixteen chunks of 32 bytes are written.
    unsafe {
        let low = _mm256_set1_epi8(15);
        let mut first = [_mm256_setzero_si256(); 8];
        let mut second = first;
        for r in 0..8 {
            let v = _mm256_loadu_si256(rows[r].cast());
            let a = _mm256_and_si256(v, low);
            let b = _mm256_and_si256(_mm256_srli_epi16::<4>(v), low);
            // Each half of the register interleaves on its own.
            let x = _mm256_unpacklo_epi8(a, b);
            let y = _mm256_unpackhi_epi8(a, b);
            first[r] = _mm256_permute2x128_si256::<0x20>(x, y);
            second[r] = _mm256_permute2x128_si256::<0x31>(x, y);
        }
        for (from, chunks) in [(first, 0), (second, 8)] {
            for (c, unit) in transpose(from).into_iter().enumerate() {
                _mm256_storeu_si256(to.add((chunks + c) * stride).cast(), unit);
            }
        }
    }
}

/// An 8 x 8 matrix of 32-bit values.
#[target_feature(enable = "avx2")]
unsafe fn transpose(r: [__m256i; 8]) -> [__m256i; 8] {
    let t: [__m256i; 8] = std::array::from_fn(|i| {
        let (a, b) = (r[i & !1], r[i | 1]);
        if i % 2 == 0 {
            _mm256_unpacklo_epi32(a, b)
        } else {
            _mm256_unpackhi_epi32(a, b)
        }
    });
    let u: [__m256i; 8] = std::array::from_fn(|i| {
        let (four, column) = (i / 4 * 4, i % 4);
        let (a, b) = (t[four + column / 2], t[four + 2 + column / 2]);
        if column % 2 == 0 {
            _mm256_unpacklo_epi64(a, b)
        } else {
            _mm256_unpackhi_epi64(a, b)
        }
    });
    std::array::from_fn(|i| {
        let (a, b) = (u[i % 4], u[i % 4 + 4]);
        if i < 4 {
            _mm256_permute2x128_si256::<0x20>(a, b)
        } else {
            _mm256_permute2x128_si256::<0x31>(a, b)
        }
    })
}

/// Eight or sixteen rows as `[chunk of 4][row][4]`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_avx2(rows: &[*const u8], to: *mut u8) {
    // SAFETY: as for the caller: 32 bytes a row, 64 written for each.
    unsafe {
        if rows.len() == 8 {
            unpack_eight(rows, to, 32);
        } else {
            unpack_eight(&rows[..8], to, 64);
            unpack_eight(&rows[8..16], to.add(32), 64);
        }
    }
}

pub(super) unsafe fn sse2(call: &Call) {
    // SAFETY: as for `kernel`.
    unsafe {
        let zero = _mm_setzero_si128();
        for t in 0..4 {
            let out = call.y[t];
            let mut y = [_mm_loadu_ps(out), _mm_loadu_ps(out.add(4))];
            for g in 0..call.groups {
                let w = call.w.add(g * GROUP * 8);
                // Two rows each, as [first row c0c1, c2c3, second row c0c1, c2c3].
                let mut acc = [zero; 4];
                for byte in 0..call.bytes {
                    let x = call.x[t].add((g * call.bytes + byte) * GROUP);
                    acc = acc.map(|acc| _mm_slli_epi32::<8>(acc));
                    for c in 0..16 {
                        let four = _mm_cvtsi32_si128(x.add(4 * c).cast::<i32>().read_unaligned());
                        let wide = _mm_srai_epi16::<8>(_mm_unpacklo_epi8(four, four));
                        let x = _mm_unpacklo_epi64(wide, wide);
                        for half in 0..2 {
                            let w = _mm_loadu_si128(w.add(c * 32 + half * 16).cast());
                            let low = _mm_madd_epi16(_mm_unpacklo_epi8(w, zero), x);
                            let high = _mm_madd_epi16(_mm_unpackhi_epi8(w, zero), x);
                            acc[2 * half] = _mm_add_epi32(acc[2 * half], low);
                            acc[2 * half + 1] = _mm_add_epi32(acc[2 * half + 1], high);
                        }
                    }
                }
                let sx = _mm_set1_ps(*call.scale[t].add(g));
                let u = _mm_set1_ps(*call.sum[t].add(g));
                for half in 0..2 {
                    let a = _mm_castsi128_ps(acc[2 * half]);
                    let b = _mm_castsi128_ps(acc[2 * half + 1]);
                    let even = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(a, b));
                    let odd = _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(a, b));
                    let dot = _mm_cvtepi32_ps(_mm_add_epi32(even, odd));
                    let d = _mm_mul_ps(dot, sx);
                    let s = _mm_loadu_ps(call.s.add(g * 8 + half * 4));
                    let b = _mm_loadu_ps(call.b.add(g * 8 + half * 4));
                    y[half] = _mm_add_ps(_mm_mul_ps(d, s), y[half]);
                    y[half] = _mm_add_ps(_mm_mul_ps(u, b), y[half]);
                }
            }
            _mm_storeu_ps(out, y[0]);
            _mm_storeu_ps(out.add(4), y[1]);
        }
    }
}

/// Without VNNI, products are added up in 16 bits for eight chunks, which fits:
/// `8 * 2 * 15 * 128 < 32768`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn avx2(call: &Call) {
    const T: usize = 4;
    // SAFETY: as for `kernel`.
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut y: [__m256; T] = std::array::from_fn(|t| _mm256_loadu_ps(call.y[t]));
        for g in 0..call.groups {
            let w = call.w.add(g * GROUP * 8);
            let mut dot = [_mm256_setzero_si256(); T];
            for byte in 0..call.bytes {
                dot = dot.map(|dot| _mm256_slli_epi32::<8>(dot));
                let at = (g * call.bytes + byte) * GROUP;
                for half in 0..2 {
                    let mut acc = [_mm256_setzero_si256(); T];
                    for c in half * 8..half * 8 + 8 {
                        let w = _mm256_loadu_si256(w.add(c * 32).cast());
                        for t in 0..T {
                            let x = call.x[t].add(at + c * 4).cast::<i32>();
                            let x = _mm256_set1_epi32(x.read_unaligned());
                            acc[t] = _mm256_add_epi16(acc[t], _mm256_maddubs_epi16(w, x));
                        }
                    }
                    for t in 0..T {
                        dot[t] = _mm256_add_epi32(dot[t], _mm256_madd_epi16(acc[t], ones));
                    }
                }
            }
            let s = _mm256_loadu_ps(call.s.add(g * 8));
            let b = _mm256_loadu_ps(call.b.add(g * 8));
            for t in 0..T {
                let sx = _mm256_set1_ps(*call.scale[t].add(g));
                let d = _mm256_mul_ps(_mm256_cvtepi32_ps(dot[t]), sx);
                y[t] = _mm256_fmadd_ps(d, s, y[t]);
                y[t] = _mm256_fmadd_ps(_mm256_set1_ps(*call.sum[t].add(g)), b, y[t]);
            }
        }
        for t in 0..T {
            _mm256_storeu_ps(call.y[t], y[t]);
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
pub(super) unsafe fn avx_vnni(call: &Call) {
    const T: usize = 6;
    // SAFETY: as for `kernel`.
    unsafe {
        let mut y: [__m256; T] = std::array::from_fn(|t| _mm256_loadu_ps(call.y[t]));
        for g in 0..call.groups {
            let w = call.w.add(g * GROUP * 8);
            let mut dot = [_mm256_setzero_si256(); T];
            for byte in 0..call.bytes {
                dot = dot.map(|dot| _mm256_slli_epi32::<8>(dot));
                let at = (g * call.bytes + byte) * GROUP;
                for c in 0..16 {
                    let w = _mm256_loadu_si256(w.add(c * 32).cast());
                    for t in 0..T {
                        let x = call.x[t].add(at + c * 4).cast::<i32>();
                        let x = _mm256_set1_epi32(x.read_unaligned());
                        dot[t] = _mm256_dpbusd_avx_epi32(dot[t], w, x);
                    }
                }
            }
            let s = _mm256_loadu_ps(call.s.add(g * 8));
            let b = _mm256_loadu_ps(call.b.add(g * 8));
            for t in 0..T {
                let sx = _mm256_set1_ps(*call.scale[t].add(g));
                let d = _mm256_mul_ps(_mm256_cvtepi32_ps(dot[t]), sx);
                y[t] = _mm256_fmadd_ps(d, s, y[t]);
                y[t] = _mm256_fmadd_ps(_mm256_set1_ps(*call.sum[t].add(g)), b, y[t]);
            }
        }
        for t in 0..T {
            _mm256_storeu_ps(call.y[t], y[t]);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
pub(super) unsafe fn avx512(call: &Call) {
    const T: usize = 8;
    // SAFETY: as for `kernel`.
    unsafe {
        let ones = _mm512_set1_epi16(1);
        let mut y: [__m512; T] = std::array::from_fn(|t| _mm512_loadu_ps(call.y[t]));
        for g in 0..call.groups {
            let w = call.w.add(g * GROUP * 16);
            let mut dot = [_mm512_setzero_si512(); T];
            for byte in 0..call.bytes {
                dot = dot.map(|dot| _mm512_slli_epi32::<8>(dot));
                let at = (g * call.bytes + byte) * GROUP;
                for half in 0..2 {
                    let mut acc = [_mm512_setzero_si512(); T];
                    for c in half * 8..half * 8 + 8 {
                        let w = _mm512_loadu_si512(w.add(c * 64).cast());
                        for t in 0..T {
                            let x = call.x[t].add(at + c * 4).cast::<i32>();
                            let x = _mm512_set1_epi32(x.read_unaligned());
                            acc[t] = _mm512_add_epi16(acc[t], _mm512_maddubs_epi16(w, x));
                        }
                    }
                    for t in 0..T {
                        dot[t] = _mm512_add_epi32(dot[t], _mm512_madd_epi16(acc[t], ones));
                    }
                }
            }
            let s = _mm512_loadu_ps(call.s.add(g * 16));
            let b = _mm512_loadu_ps(call.b.add(g * 16));
            for t in 0..T {
                let sx = _mm512_set1_ps(*call.scale[t].add(g));
                let d = _mm512_mul_ps(_mm512_cvtepi32_ps(dot[t]), sx);
                y[t] = _mm512_fmadd_ps(d, s, y[t]);
                y[t] = _mm512_fmadd_ps(_mm512_set1_ps(*call.sum[t].add(g)), b, y[t]);
            }
        }
        for t in 0..T {
            _mm512_storeu_ps(call.y[t], y[t]);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
pub(super) unsafe fn avx512_vnni(call: &Call) {
    const T: usize = 8;
    // SAFETY: as for `kernel`.
    unsafe {
        let mut y: [__m512; T] = std::array::from_fn(|t| _mm512_loadu_ps(call.y[t]));
        for g in 0..call.groups {
            let w = call.w.add(g * GROUP * 16);
            let mut dot = [_mm512_setzero_si512(); T];
            for byte in 0..call.bytes {
                dot = dot.map(|dot| _mm512_slli_epi32::<8>(dot));
                let at = (g * call.bytes + byte) * GROUP;
                for c in 0..16 {
                    let w = _mm512_loadu_si512(w.add(c * 64).cast());
                    for t in 0..T {
                        let x = call.x[t].add(at + c * 4).cast::<i32>();
                        let x = _mm512_set1_epi32(x.read_unaligned());
                        dot[t] = _mm512_dpbusd_epi32(dot[t], w, x);
                    }
                }
            }
            let s = _mm512_loadu_ps(call.s.add(g * 16));
            let b = _mm512_loadu_ps(call.b.add(g * 16));
            for t in 0..T {
                let sx = _mm512_set1_ps(*call.scale[t].add(g));
                let d = _mm512_mul_ps(_mm512_cvtepi32_ps(dot[t]), sx);
                y[t] = _mm512_fmadd_ps(d, s, y[t]);
                y[t] = _mm512_fmadd_ps(_mm512_set1_ps(*call.sum[t].add(g)), b, y[t]);
            }
        }
        for t in 0..T {
            _mm512_storeu_ps(call.y[t], y[t]);
        }
    }
}
