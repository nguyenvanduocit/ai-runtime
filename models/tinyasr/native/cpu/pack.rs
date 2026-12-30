//! Direct TZF INT4 -> SDOT panel conversion for the Apple Silicon encoder.
use super::{Lay, Path, Quant, path};
use core::arch::aarch64::*;

pub(crate) fn dot4(raw: &[u8], scales: &[f32], n: usize, k: usize) -> Option<Quant> {
    if path() != Path::Dot || n % 8 != 0 || k % 64 != 0 || k == 0 {
        return None;
    }
    let len = n.checked_mul(k)?;
    if raw.len() != len / 2 || scales.len() != len / 64 {
        return None;
    }
    let mut w = vec![0; raw.len()];
    let mut s = vec![0.; scales.len()];
    let ng = k / 64;
    for panel in 0..n / 8 {
        let offset = panel * k * 4;
        for g in 0..ng {
            for row in 0..8 {
                s[(panel * ng + g) * 8 + row] = scales[(panel * 8 + row) * ng + g] * 0.0625;
            }
        }
        // Each load consumes 32 codes from one of eight rows. Four pairs
        // of rows are interleaved to make four consecutive 32-byte steps.
        for col in (0..k / 2).step_by(16) {
            // SAFETY: n and k are complete panels. All 16-byte loads stay
            // within their row. Both 64-byte stores fit the panel's 4*k bytes.
            unsafe {
                let row = |i: usize| {
                    let p = raw.as_ptr().add(offset + i * (k / 2) + col);
                    let v = veorq_u8(vld1q_u8(p), vdupq_n_u8(0x88));
                    // The two nibbles of each destination byte are four
                    // input channels apart, rather than adjacent channels.
                    let lo = vqtbl1q_u8(
                        v,
                        vld1q_u8([0, 0, 1, 1, 4, 4, 5, 5, 8, 8, 9, 9, 12, 12, 13, 13].as_ptr()),
                    );
                    let hi = vqtbl1q_u8(
                        v,
                        vld1q_u8([2, 2, 3, 3, 6, 6, 7, 7, 10, 10, 11, 11, 14, 14, 15, 15].as_ptr()),
                    );
                    let low = vshlq_u8(lo, vreinterpretq_s8_u16(vdupq_n_u16(0xfc00)));
                    let high = vshlq_u8(hi, vreinterpretq_s8_u16(vdupq_n_u16(0x0004)));
                    vreinterpretq_u32_u8(vbslq_u8(vdupq_n_u8(15), low, high))
                };
                let (a, b, c, d) = (row(0), row(1), row(2), row(3));
                let (e, f, g, h) = (row(4), row(5), row(6), row(7));
                let dst = w.as_mut_ptr().add(offset + col * 8).cast::<u64>();
                let pair = |x| vreinterpretq_u64_u32(x);
                vst4q_u64(
                    dst,
                    uint64x2x4_t(
                        pair(vzip1q_u32(a, b)),
                        pair(vzip1q_u32(c, d)),
                        pair(vzip1q_u32(e, f)),
                        pair(vzip1q_u32(g, h)),
                    ),
                );
                vst4q_u64(
                    dst.add(8),
                    uint64x2x4_t(
                        pair(vzip2q_u32(a, b)),
                        pair(vzip2q_u32(c, d)),
                        pair(vzip2q_u32(e, f)),
                        pair(vzip2q_u32(g, h)),
                    ),
                );
            }
        }
    }
    Some(Quant {
        n,
        k,
        group: 64,
        int4: true,
        lay: Lay::Dot4,
        w,
        s,
    })
}

#[test]
fn packed_bytes_match_reference() {
    if path() != Path::Dot {
        return;
    }
    for (n, k) in [(8, 64), (16, 256), (400, 384), (512, 1536)] {
        let raw: Vec<_> = (0..n * k / 2)
            .map(|i| ((i * 37) ^ (i / 11)) as u8)
            .collect();
        let scales: Vec<_> = (0..n * k / 64).map(|i| (i + 1) as f32 * 0.001).collect();
        let reference = Quant::new(
            n,
            k,
            64,
            true,
            |r, c| {
                let v = raw[(r * k + c) / 2];
                ((v >> (4 * (c % 2))) & 15) as i8 - 8
            },
            |r, c| scales[r * (k / 64) + c],
        );
        let fast = dot4(&raw, &scales, n, k).unwrap();
        assert_eq!(fast.w, reference.w);
        assert_eq!(fast.s, reference.s);
    }
}
