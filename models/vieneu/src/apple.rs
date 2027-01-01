//! 64-bit ARM: expand lossless BF16 table entries directly in NEON registers.
use super::{VOCAB, sample};
use core::{arch::aarch64::*, slice};
const H: usize = 768;
const CHANNELS: usize = 16;
const TABLE: usize = H * VOCAB;

// Little-endian ARM64: interleave zero low words with the BF16 high words.
#[inline(always)]
unsafe fn expand(p: *const u16) -> (float32x4_t, float32x4_t) {
    unsafe {
        let w = vld1q_u16(p);
        let zero = vdupq_n_u16(0);
        (
            vreinterpretq_f32_u16(vzip1q_u16(zero, w)),
            vreinterpretq_f32_u16(vzip2q_u16(zero, w)),
        )
    }
}

pub fn project(w: &[u16], x: &[f32], logits: &mut [f32; VOCAB]) {
    project_rows(w, x, logits)
}

/// The dot product of `x` with each row of `w`, four rows or a multiple of four.
// Four simultaneous rows share each load from the 768-element hidden state.
pub fn project_rows(w: &[u16], x: &[f32], logits: &mut [f32]) {
    assert!(logits.len().is_multiple_of(4) && w.len() == logits.len() * H);
    assert_eq!(x.len(), H);
    // SAFETY: every group has four complete rows and H is divisible by eight.
    unsafe {
        for base in (0..logits.len()).step_by(4) {
            let mut lo = [vdupq_n_f32(0.); 4];
            let mut hi = lo;
            for i in (0..H).step_by(8) {
                let u = vld1q_f32(x.as_ptr().add(i));
                let v = vld1q_f32(x.as_ptr().add(i + 4));
                for j in 0..4 {
                    let (a, b) = expand(w.as_ptr().add((base + j) * H + i));
                    lo[j] = vfmaq_f32(lo[j], a, u);
                    hi[j] = vfmaq_f32(hi[j], b, v);
                }
            }
            for j in 0..4 {
                logits[base + j] = vaddvq_f32(vaddq_f32(lo[j], hi[j]));
            }
        }
    }
}

/// Project, sample, and prepare the next acoustic input without unpacking a full table.
///
/// # Safety
/// w is a TABLE-element BF16 matrix, x is H floats, seen is len distinct
/// codes (or null for len=0), and next is H disjoint writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn apple_step(
    w: *const u16,
    x: *const f32,
    next: *mut f32,
    seen: *const i32,
    len: usize,
    penalty: f32,
    temp: f32,
    k: usize,
    p: f32,
    draw: f64,
) -> i32 {
    if w.is_null() || x.is_null() || next.is_null() || len > VOCAB || (len != 0 && seen.is_null()) {
        return -1;
    }
    // SAFETY: all pointers are backed by contiguous arrays owned by the caller.
    unsafe {
        let table = slice::from_raw_parts(w, TABLE);
        let x = slice::from_raw_parts(x, H);
        let hist = if len == 0 {
            &[]
        } else {
            slice::from_raw_parts(seen, len)
        };
        let mut logits = [0.; VOCAB];
        project(table, x, &mut logits);
        let Some(id) = sample(&logits, hist, penalty, temp, k, p, draw) else {
            return -1;
        };
        let row = w.add(id as usize * H);
        for i in (0..H).step_by(8) {
            let (a, b) = expand(row.add(i));
            vst1q_f32(next.add(i), a);
            vst1q_f32(next.add(i + 4), b);
        }
        id
    }
}

/// Add all selected code embeddings in the reference FP32 order, skipping padding.
///
/// # Safety
/// w points to CHANNELS contiguous tables, codes to rows*CHANNELS i64 values,
/// and out to rows*H disjoint writable floats initialized with the text embedding.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn apple_embed(
    w: *const u16,
    codes: *const i64,
    rows: usize,
    out: *mut f32,
) -> i32 {
    if w.is_null() || codes.is_null() || out.is_null() || rows > isize::MAX as usize / (H * 4) {
        return -1;
    }
    unsafe {
        for r in 0..rows {
            let dst = out.add(r * H);
            for ch in 0..CHANNELS {
                let code = *codes.add(r * CHANNELS + ch) as usize;
                if code == VOCAB {
                    continue;
                }
                if code > VOCAB {
                    return -1;
                }
                let row = w.add(ch * TABLE + code * H);
                for i in (0..H).step_by(8) {
                    let (a, b) = expand(row.add(i));
                    let p = dst.add(i);
                    vst1q_f32(p, vaddq_f32(vld1q_f32(p), a));
                    vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), b));
                }
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_matches_scalar() {
        let w: Vec<u16> = (0..TABLE)
            .map(|i| (((i * 71 % 103) as f32 / 48. - 1.).to_bits() >> 16) as u16)
            .collect();
        let x: Vec<f32> = (0..H).map(|i| (i * 23 % 113) as f32 / 53. - 1.).collect();
        let mut logits = [0.; VOCAB];
        project(&w, &x, &mut logits);
        for (row, got) in w.as_chunks::<H>().0.iter().zip(logits) {
            let want: f64 = row
                .iter()
                .zip(&x)
                .map(|(&b, &v)| f32::from_bits(u32::from(b) << 16) as f64 * v as f64)
                .sum();
            assert!((got as f64 - want).abs() < 0.00003);
        }
    }
}
