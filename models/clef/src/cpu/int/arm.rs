//! NEON, dot product and int8 matrix multiply kernels. The last two are inline assembly: stable
//! Rust has no intrinsics for them.

use super::{Call, Digits, GROUP, TINY, Width};
use std::arch::aarch64::*;
use std::arch::asm;

/// # Safety
/// NEON, which every Armv8 processor has.
#[inline]
pub(super) unsafe fn quantize(
    x: &[f32; GROUP],
    width: Width,
    q: &mut Digits,
) -> Option<(f32, i32)> {
    // SAFETY: the loads and stores stay inside the two arrays.
    unsafe {
        let v: [float32x4_t; 16] = std::array::from_fn(|i| vld1q_f32(x.as_ptr().add(4 * i)));
        let mut top = vdupq_n_f32(0.0);
        for v in v {
            // Keeps NaN and infinity.
            top = vmaxq_f32(top, vabsq_f32(v));
        }
        let m = vmaxvq_f32(top);
        if !m.is_finite() {
            return None;
        }
        if m < TINY {
            *q = [[0; GROUP]; 2];
            return Some((0.0, 0));
        }
        let top = width.top();
        let inverse = top / m;
        let mut total = vdupq_n_s32(0);
        let pack = |n: [int32x4_t; 4]| {
            let a = vcombine_s16(vqmovn_s32(n[0]), vqmovn_s32(n[1]));
            let b = vcombine_s16(vqmovn_s32(n[2]), vqmovn_s32(n[3]));
            vcombine_s8(vqmovn_s16(a), vqmovn_s16(b))
        };
        for (i, four) in v.as_chunks::<4>().0.iter().enumerate() {
            let n: [int32x4_t; 4] =
                std::array::from_fn(|j| vcvtnq_s32_f32(vmulq_n_f32(four[j], inverse)));
            total = vaddq_s32(
                total,
                vaddq_s32(vaddq_s32(n[0], n[1]), vaddq_s32(n[2], n[3])),
            );
            match width {
                Width::One => vst1q_s8(q[0].as_mut_ptr().add(16 * i), pack(n)),
                Width::Two => {
                    let high = n.map(|n| vshrq_n_s32::<8>(vaddq_s32(n, vdupq_n_s32(128))));
                    let low: [int32x4_t; 4] =
                        std::array::from_fn(|j| vsubq_s32(n[j], vshlq_n_s32::<8>(high[j])));
                    vst1q_s8(q[0].as_mut_ptr().add(16 * i), pack(high));
                    vst1q_s8(q[1].as_mut_ptr().add(16 * i), pack(low));
                }
            }
        }
        Some((m / top, vaddvq_s32(total)))
    }
}

/// The 64 weights of a row, in order.
#[inline(always)]
unsafe fn nibbles(row: *const u8) -> [uint8x16_t; 4] {
    // SAFETY: the row has 32 bytes.
    unsafe {
        let low = vdupq_n_u8(15);
        let (a, b) = (vld1q_u8(row), vld1q_u8(row.add(16)));
        let (a_low, a_high) = (vandq_u8(a, low), vshrq_n_u8::<4>(a));
        let (b_low, b_high) = (vandq_u8(b, low), vshrq_n_u8::<4>(b));
        [
            vzip1q_u8(a_low, a_high),
            vzip2q_u8(a_low, a_high),
            vzip1q_u8(b_low, b_high),
            vzip2q_u8(b_low, b_high),
        ]
    }
}

/// Eight rows as `[chunk of 4][row][4]`.
pub(super) unsafe fn unpack4(rows: &[*const u8], to: *mut u8) {
    // SAFETY: eight rows of 32 bytes, and `to` holds 512.
    unsafe {
        for (half, four) in rows.as_chunks::<4>().0.iter().enumerate() {
            let r: [[uint8x16_t; 4]; 4] = std::array::from_fn(|i| nibbles(four[i]));
            for (i, ((a, b), (c, d))) in r[0]
                .iter()
                .zip(&r[1])
                .zip(r[2].iter().zip(&r[3]))
                .enumerate()
            {
                let [a, b, c, d] = [*a, *b, *c, *d].map(|v| vreinterpretq_u32_u8(v));
                let (t0, t1) = (vtrn1q_u32(a, b), vtrn2q_u32(a, b));
                let (t2, t3) = (vtrn1q_u32(c, d), vtrn2q_u32(c, d));
                let pair = |x: uint32x4_t| vreinterpretq_u64_u32(x);
                let units = [
                    vtrn1q_u64(pair(t0), pair(t2)),
                    vtrn1q_u64(pair(t1), pair(t3)),
                    vtrn2q_u64(pair(t0), pair(t2)),
                    vtrn2q_u64(pair(t1), pair(t3)),
                ];
                for (u, unit) in units.into_iter().enumerate() {
                    let at = (4 * i + u) * 32 + half * 16;
                    vst1q_u8(to.add(at), vreinterpretq_u8_u64(unit));
                }
            }
        }
    }
}

/// Eight rows as `[chunk of 8][row][8]`.
pub(super) unsafe fn unpack8(rows: &[*const u8], to: *mut u8) {
    // SAFETY: eight rows of 32 bytes, and `to` holds 512.
    unsafe {
        for (r, &row) in rows.iter().enumerate() {
            for (i, v) in nibbles(row).into_iter().enumerate() {
                vst1_u8(to.add(2 * i * 64 + r * 8), vget_low_u8(v));
                vst1_u8(to.add((2 * i + 1) * 64 + r * 8), vget_high_u8(v));
            }
        }
    }
}

/// Without the dot product instructions: 8 x 8 bit products, summed in 16 bits.
pub(super) unsafe fn neon(call: &Call) {
    // SAFETY: as for `kernel`.
    unsafe {
        for t in 0..4 {
            let y = call.y[t];
            let mut out = [vld1q_f32(y), vld1q_f32(y.add(4))];
            for g in 0..call.groups {
                let w = call.w.add(g * GROUP * 8).cast::<i8>();
                let mut dots = [vdupq_n_s32(0); 2];
                for byte in 0..call.bytes {
                    let x = call.x[0].add((g * call.bytes + byte) * GROUP * 4);
                    // Rows 0-1, 2-3, 4-5 and 6-7, four columns each. Sixteen products of at
                    // most 15 * 128 fit in 16 bits.
                    let mut acc = [vdupq_n_s16(0); 4];
                    for c in 0..16 {
                        let four = x.add((c * 4 + t) * 4).cast::<i32>().read_unaligned();
                        let x = vreinterpretq_s8_s32(vdupq_n_s32(four));
                        for half in 0..2 {
                            let w = vld1q_s8(w.add(c * 32 + half * 16));
                            acc[2 * half] = vmlal_s8(acc[2 * half], vget_low_s8(w), vget_low_s8(x));
                            acc[2 * half + 1] = vmlal_high_s8(acc[2 * half + 1], w, x);
                        }
                    }
                    for (half, dot) in dots.iter_mut().enumerate() {
                        let part =
                            vpaddq_s32(vpaddlq_s16(acc[2 * half]), vpaddlq_s16(acc[2 * half + 1]));
                        *dot = vaddq_s32(vshlq_n_s32::<8>(*dot), part);
                    }
                }
                let sx = *call.scale[0].add(g * 4 + t);
                let u = *call.sum[0].add(g * 4 + t);
                for (half, dot) in dots.into_iter().enumerate() {
                    let d = vmulq_n_f32(vcvtq_f32_s32(dot), sx);
                    let s = vld1q_f32(call.s.add(g * 8 + half * 4));
                    let b = vld1q_f32(call.b.add(g * 8 + half * 4));
                    out[half] = vfmaq_f32(out[half], d, s);
                    out[half] = vfmaq_n_f32(out[half], b, u);
                }
            }
            vst1q_f32(y, out[0]);
            vst1q_f32(y.add(4), out[1]);
        }
    }
}

/// Between the two bytes of a group: the sums move up eight bits, and the weights start over.
macro_rules! next_byte {
    () => {
        concat!(
            "shl v0.4s, v0.4s, #8\n",
            "shl v1.4s, v1.4s, #8\n",
            "shl v2.4s, v2.4s, #8\n",
            "shl v3.4s, v3.4s, #8\n",
            "shl v4.4s, v4.4s, #8\n",
            "shl v5.4s, v5.4s, #8\n",
            "shl v6.4s, v6.4s, #8\n",
            "shl v7.4s, v7.4s, #8\n",
            "sub {w}, {w}, #512\n",
        )
    };
}

/// One chunk of four values: four tokens against eight rows.
macro_rules! sdot_chunk {
    () => {
        concat!(
            "ldr q24, [{x}], #16\n",
            "ldp q25, q26, [{w}], #32\n",
            "sdot v0.4s, v25.16b, v24.4b[0]\n",
            "sdot v1.4s, v26.16b, v24.4b[0]\n",
            "sdot v2.4s, v25.16b, v24.4b[1]\n",
            "sdot v3.4s, v26.16b, v24.4b[1]\n",
            "sdot v4.4s, v25.16b, v24.4b[2]\n",
            "sdot v5.4s, v26.16b, v24.4b[2]\n",
            "sdot v6.4s, v25.16b, v24.4b[3]\n",
            "sdot v7.4s, v26.16b, v24.4b[3]\n",
        )
    };
}

/// The end of a group: the sums in `v0`-`v7` (token, four rows), scaled into `v16`-`v23`.
/// `v27` holds the scales and `v28` the sums of four tokens, `v29`, `v30` the weight scales and
/// `v31`, `v8` the biases of eight rows.
macro_rules! group_end {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal, $r4:literal, $r5:literal, $r6:literal,
     $r7:literal) => {
        concat!(
            "scvtf ",
            $r0,
            ".4s, ",
            $r0,
            ".4s\n",
            "scvtf ",
            $r1,
            ".4s, ",
            $r1,
            ".4s\n",
            "scvtf ",
            $r2,
            ".4s, ",
            $r2,
            ".4s\n",
            "scvtf ",
            $r3,
            ".4s, ",
            $r3,
            ".4s\n",
            "scvtf ",
            $r4,
            ".4s, ",
            $r4,
            ".4s\n",
            "scvtf ",
            $r5,
            ".4s, ",
            $r5,
            ".4s\n",
            "scvtf ",
            $r6,
            ".4s, ",
            $r6,
            ".4s\n",
            "scvtf ",
            $r7,
            ".4s, ",
            $r7,
            ".4s\n",
            "fmul ",
            $r0,
            ".4s, ",
            $r0,
            ".4s, v27.s[0]\n",
            "fmul ",
            $r1,
            ".4s, ",
            $r1,
            ".4s, v27.s[0]\n",
            "fmul ",
            $r2,
            ".4s, ",
            $r2,
            ".4s, v27.s[1]\n",
            "fmul ",
            $r3,
            ".4s, ",
            $r3,
            ".4s, v27.s[1]\n",
            "fmul ",
            $r4,
            ".4s, ",
            $r4,
            ".4s, v27.s[2]\n",
            "fmul ",
            $r5,
            ".4s, ",
            $r5,
            ".4s, v27.s[2]\n",
            "fmul ",
            $r6,
            ".4s, ",
            $r6,
            ".4s, v27.s[3]\n",
            "fmul ",
            $r7,
            ".4s, ",
            $r7,
            ".4s, v27.s[3]\n",
            "fmla v16.4s, ",
            $r0,
            ".4s, v29.4s\n",
            "fmla v17.4s, ",
            $r1,
            ".4s, v30.4s\n",
            "fmla v18.4s, ",
            $r2,
            ".4s, v29.4s\n",
            "fmla v19.4s, ",
            $r3,
            ".4s, v30.4s\n",
            "fmla v20.4s, ",
            $r4,
            ".4s, v29.4s\n",
            "fmla v21.4s, ",
            $r5,
            ".4s, v30.4s\n",
            "fmla v22.4s, ",
            $r6,
            ".4s, v29.4s\n",
            "fmla v23.4s, ",
            $r7,
            ".4s, v30.4s\n",
            "fmla v16.4s, v31.4s, v28.s[0]\n",
            "fmla v17.4s, v8.4s, v28.s[0]\n",
            "fmla v18.4s, v31.4s, v28.s[1]\n",
            "fmla v19.4s, v8.4s, v28.s[1]\n",
            "fmla v20.4s, v31.4s, v28.s[2]\n",
            "fmla v21.4s, v8.4s, v28.s[2]\n",
            "fmla v22.4s, v31.4s, v28.s[3]\n",
            "fmla v23.4s, v8.4s, v28.s[3]\n",
        )
    };
}

macro_rules! load_outputs {
    () => {
        concat!(
            "ldp q16, q17, [{y0}]\n",
            "ldp q18, q19, [{y1}]\n",
            "ldp q20, q21, [{y2}]\n",
            "ldp q22, q23, [{y3}]\n",
        )
    };
}

macro_rules! store_outputs {
    () => {
        concat!(
            "stp q16, q17, [{y0}]\n",
            "stp q18, q19, [{y1}]\n",
            "stp q20, q21, [{y2}]\n",
            "stp q22, q23, [{y3}]\n",
        )
    };
}

#[target_feature(enable = "dotprod")]
pub(super) unsafe fn dotprod(call: &Call) {
    // SAFETY: each group takes 512 bytes of the panel, 256 of the four tokens' values, four
    // scales and sums and eight weight scales and biases; the outputs hold eight values each.
    unsafe {
        asm!(
            load_outputs!(),
            "2:",
            "movi v0.4s, #0",
            "movi v1.4s, #0",
            "movi v2.4s, #0",
            "movi v3.4s, #0",
            "movi v4.4s, #0",
            "movi v5.4s, #0",
            "movi v6.4s, #0",
            "movi v7.4s, #0",
            "mov {d:w}, {bytes:w}",
            "3:",
            "mov {c:w}, #4",
            "4:",
            sdot_chunk!(),
            sdot_chunk!(),
            sdot_chunk!(),
            sdot_chunk!(),
            "subs {c:w}, {c:w}, #1",
            "b.ne 4b",
            "subs {d:w}, {d:w}, #1",
            "b.eq 5f",
            next_byte!(),
            "b 3b",
            "5:",
            "ldr q27, [{scale}], #16",
            "ldr q28, [{sum}], #16",
            "ldp q29, q30, [{s}], #32",
            "ldp q31, q8, [{b}], #32",
            group_end!("v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"),
            "subs {g}, {g}, #1",
            "b.ne 2b",
            store_outputs!(),
            w = inout(reg) call.w => _,
            x = inout(reg) call.x[0] => _,
            scale = inout(reg) call.scale[0] => _,
            sum = inout(reg) call.sum[0] => _,
            s = inout(reg) call.s => _,
            b = inout(reg) call.b => _,
            g = inout(reg) call.groups => _,
            c = out(reg) _,
            d = out(reg) _,
            bytes = in(reg) call.bytes,
            y0 = in(reg) call.y[0],
            y1 = in(reg) call.y[1],
            y2 = in(reg) call.y[2],
            y3 = in(reg) call.y[3],
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v8") _, out("v16") _, out("v17") _, out("v18") _,
            out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _,
            out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _,
            out("v31") _,
            options(nostack),
        );
    }
}

/// One chunk of eight values: two pairs of tokens against four pairs of rows.
macro_rules! smmla_chunk {
    () => {
        concat!(
            "ldr q24, [{x0}], #16\n",
            "ldr q25, [{x1}], #16\n",
            "ldp q26, q27, [{w}], #32\n",
            "ldp q28, q29, [{w}], #32\n",
            "smmla v0.4s, v24.16b, v26.16b\n",
            "smmla v4.4s, v25.16b, v26.16b\n",
            "smmla v1.4s, v24.16b, v27.16b\n",
            "smmla v5.4s, v25.16b, v27.16b\n",
            "smmla v2.4s, v24.16b, v28.16b\n",
            "smmla v6.4s, v25.16b, v28.16b\n",
            "smmla v3.4s, v24.16b, v29.16b\n",
            "smmla v7.4s, v25.16b, v29.16b\n",
        )
    };
}

#[target_feature(enable = "i8mm")]
pub(super) unsafe fn i8mm(call: &Call) {
    // SAFETY: as for `dotprod`, with the tokens in two pairs, each with its own pointers.
    unsafe {
        asm!(
            load_outputs!(),
            "2:",
            "movi v0.4s, #0",
            "movi v1.4s, #0",
            "movi v2.4s, #0",
            "movi v3.4s, #0",
            "movi v4.4s, #0",
            "movi v5.4s, #0",
            "movi v6.4s, #0",
            "movi v7.4s, #0",
            "mov {d:w}, {bytes:w}",
            "3:",
            "mov {c:w}, #4",
            "4:",
            smmla_chunk!(),
            smmla_chunk!(),
            "subs {c:w}, {c:w}, #1",
            "b.ne 4b",
            "subs {d:w}, {d:w}, #1",
            "b.eq 5f",
            next_byte!(),
            "b 3b",
            "5:",
            // From [t0r0 t0r1 t1r0 t1r1] to four rows of one token.
            "zip1 v24.2d, v0.2d, v1.2d",
            "zip1 v25.2d, v2.2d, v3.2d",
            "zip2 v26.2d, v0.2d, v1.2d",
            "zip2 v0.2d, v2.2d, v3.2d",
            "zip1 v28.2d, v4.2d, v5.2d",
            "zip1 v29.2d, v6.2d, v7.2d",
            "zip2 v30.2d, v4.2d, v5.2d",
            "zip2 v1.2d, v6.2d, v7.2d",
            "ldr d27, [{scale0}], #8",
            "ld1 {{v27.d}}[1], [{scale1}], #8",
            "mov v2.16b, v28.16b",
            "ldr d28, [{sum0}], #8",
            "ld1 {{v28.d}}[1], [{sum1}], #8",
            "mov v3.16b, v29.16b",
            "mov v4.16b, v30.16b",
            "ldp q29, q30, [{s}], #32",
            "ldp q31, q8, [{b}], #32",
            group_end!("v24", "v25", "v26", "v0", "v2", "v3", "v4", "v1"),
            "subs {g}, {g}, #1",
            "b.ne 2b",
            store_outputs!(),
            w = inout(reg) call.w => _,
            x0 = inout(reg) call.x[0] => _,
            x1 = inout(reg) call.x[1] => _,
            scale0 = inout(reg) call.scale[0] => _,
            scale1 = inout(reg) call.scale[1] => _,
            sum0 = inout(reg) call.sum[0] => _,
            sum1 = inout(reg) call.sum[1] => _,
            s = inout(reg) call.s => _,
            b = inout(reg) call.b => _,
            g = inout(reg) call.groups => _,
            c = out(reg) _,
            d = out(reg) _,
            bytes = in(reg) call.bytes,
            y0 = in(reg) call.y[0],
            y1 = in(reg) call.y[1],
            y2 = in(reg) call.y[2],
            y3 = in(reg) call.y[3],
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v8") _, out("v16") _, out("v17") _, out("v18") _,
            out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _,
            out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _,
            out("v31") _,
            options(nostack),
        );
    }
}
