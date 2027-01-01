//! VieNeu produces 48 kHz mono. Decimate by three, preserving filter history
//! across arbitrary input boundaries and compensating the group delay.
const HALF: usize = 63;
const TAPS: usize = 2 * HALF + 1;
// TinyASR consumes exactly 40 ms at a time. One transform per complete
// frame, regardless of the boundaries of incoming writes.
const OUT: usize = 640;
const INPUT: usize = 3 * (OUT - 1) + TAPS;

#[cfg(all(
    feature = "accelerate",
    target_arch = "aarch64",
    target_vendor = "apple"
))]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_desamp(x: *const f32, step: isize, w: *const f32, y: *mut f32, n: usize, taps: usize);
}

/// The filter's sum, in eight lanes so that it compiles to vector instructions. Like vDSP's on Apple chips, it rounds
/// differently from a sum taken one product after another.
#[cfg(not(all(
    feature = "accelerate",
    target_arch = "aarch64",
    target_vendor = "apple"
)))]
fn dot(x: &[f32], taps: &[f32; TAPS]) -> f32 {
    let mut lanes = [0f32; 8];
    let (x8, x1) = x.as_chunks::<8>();
    let (w8, w1) = taps.as_chunks::<8>();
    for (a, b) in x8.iter().zip(w8) {
        for l in 0..8 {
            lanes[l] += a[l] * b[l];
        }
    }
    let rest: f32 = x1.iter().zip(w1).map(|(a, b)| a * b).sum();
    lanes.iter().sum::<f32>() + rest
}

pub struct Decimator {
    taps: [f32; TAPS],
    input: [f32; INPUT],
    used: usize,
}

impl Decimator {
    pub fn new() -> Self {
        use std::f64::consts::PI;
        // Symmetric Blackman-windowed sinc, 7.2 kHz cutoff. Normalize DC gain.
        let mut taps = std::array::from_fn(|i| {
            let x = (i as f64 - HALF as f64) * PI;
            let window = 0.42 + 0.5 * (x / HALF as f64).cos() + 0.08 * (2. * x / HALF as f64).cos();
            (window * if i == HALF { 0.3 } else { (0.3 * x).sin() / x }) as f32
        });
        let gain = taps.iter().sum::<f32>();
        for w in &mut taps {
            *w /= gain;
        }
        Self {
            taps,
            input: [0.; INPUT],
            used: HALF,
        }
    }

    pub fn push(&mut self, x: &[f32], emit: impl FnMut(&[f32])) {
        self.feed(x, false, emit);
    }

    fn feed(&mut self, mut x: &[f32], flush: bool, mut emit: impl FnMut(&[f32])) {
        let mut out = [0.; OUT];
        while !x.is_empty() {
            let take = x.len().min(INPUT - self.used);
            self.input[self.used..self.used + take].copy_from_slice(&x[..take]);
            self.used += take;
            x = &x[take..];
            if self.used < TAPS || (!flush && self.used < INPUT) {
                break;
            }
            let n = 1 + (self.used - TAPS) / 3;
            #[cfg(all(
                feature = "accelerate",
                target_arch = "aarch64",
                target_vendor = "apple"
            ))]
            // SAFETY: (n-1)*3 + TAPS <= used <= INPUT and n <= OUT. Buffers are disjoint.
            unsafe {
                vDSP_desamp(
                    self.input.as_ptr(),
                    3,
                    self.taps.as_ptr(),
                    out.as_mut_ptr(),
                    n,
                    TAPS,
                );
            }
            #[cfg(not(all(
                feature = "accelerate",
                target_arch = "aarch64",
                target_vendor = "apple"
            )))]
            for (i, y) in out[..n].iter_mut().enumerate() {
                *y = dot(&self.input[3 * i..3 * i + TAPS], &self.taps);
            }
            emit(&out[..n]);
            self.input.copy_within(n * 3..self.used, 0);
            self.used -= n * 3;
        }
    }
    pub fn finish(mut self, emit: impl FnMut(&[f32])) {
        self.feed(&[0.; HALF], true, emit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_scalar_convolution_at_irregular_boundaries() {
        let input: Vec<_> = (0..12491).map(|i| (i as f32 * 0.32).sin()).collect();
        let mut d = Decimator::new();
        let taps = d.taps;
        let mut output = vec![];
        for block in input.chunks(199) {
            d.push(block, |x| {
                assert_eq!(x.len(), OUT);
                output.extend_from_slice(x);
            });
        }
        d.finish(|x| output.extend_from_slice(x));
        assert_eq!(output.len(), input.len().div_ceil(3));
        for (i, y) in output.iter().enumerate() {
            let expected: f32 = taps
                .iter()
                .enumerate()
                .map(|(j, w)| {
                    w * input
                        .get((i * 3 + j).wrapping_sub(HALF))
                        .copied()
                        .unwrap_or_default()
                })
                .sum();
            assert!((expected - y).abs() < 1e-5);
        }
    }
}

/// Whichever way this computer adds (vDSP or eight lanes), the result is within f32 rounding of the exact sum.
#[test]
fn filter_sum_is_within_rounding() {
    let mut seed = 7u32;
    let mut noise = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608. - 1.
    };
    let input: Vec<f32> = (0..9000).map(|_| noise()).collect();
    let mut d = Decimator::new();
    let taps = d.taps;
    let mut output = vec![];
    d.push(&input, |x| output.extend_from_slice(x));
    d.finish(|x| output.extend_from_slice(x));
    assert_eq!(output.len(), input.len().div_ceil(3));
    for (i, &y) in output.iter().enumerate() {
        let (mut sum, mut size) = (0f64, 0f64);
        for (j, &w) in taps.iter().enumerate() {
            let x = input.get((i * 3 + j).wrapping_sub(HALF));
            let v = f64::from(w) * f64::from(x.copied().unwrap_or_default());
            sum += v;
            size += v.abs();
        }
        // one rounding per product and per addition, each at most half an f32 step of what was added
        let bound = TAPS as f64 * f64::from(f32::EPSILON) * size;
        assert!((sum - f64::from(y)).abs() <= bound, "{i}: {y} {sum}");
    }
}

#[test]
fn output_is_independent_of_input_block_sizes() {
    let samples: Vec<_> = (0..12491).map(|i| (0.041 * i as f32).cos()).collect();
    for len in [0, 1, 62, 63, 1919, 1920, 1921, 1980, 1981, 1982, 12491] {
        let run = |size| {
            let mut d = Decimator::new();
            let mut result = vec![];
            for chunk in samples[..len].chunks(size) {
                d.push(chunk, |x| result.extend_from_slice(x));
            }
            d.finish(|x| result.extend_from_slice(x));
            result
        };
        let expected = run(samples.len());
        assert_eq!(expected.len(), len.div_ceil(3));
        for size in [1, 127, 1919, 4096] {
            assert_eq!(run(size), expected, "len={len}, chunk={size}");
        }
    }
}
