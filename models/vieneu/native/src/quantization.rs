//! INT8 dynamic quantization, projections and dequantization.
use super::{Compute, IntScratch, Stored, Weights, ensure};

/// The distance between two of the 256 levels of a range. A range of nothing, of next to
/// nothing or of more than an f32 holds has none, and takes 1.
fn step(min: f32, max: f32) -> f32 {
    let step = (max - min) / 255.;
    if step > 0. && step.is_finite() {
        step
    } else {
        1.
    }
}

#[derive(Default)]
pub struct Quant {
    q: Vec<i8>,
    factors: Vec<(f32, i32)>,
    ints: Vec<i32>,
    scratch: IntScratch,
}
impl Quant {
    pub fn reserve(&mut self, rows: usize, mid: usize) {
        ensure(&mut self.q, rows * mid);
        ensure(&mut self.factors, rows);
        ensure(&mut self.ints, rows * mid * 2);
        self.scratch.reserve(rows * mid);
    }
}
pub struct Linear<'a> {
    per_row: bool,
    weights: Stored<'a>,
    scale: &'a [f32],
    sum: &'a [i32],
}
impl<'a> Linear<'a> {
    pub fn new(blob: &'a Weights, key: &str) -> Self {
        let scale = blob.f(&format!("{key}.scale"));
        Self {
            per_row: key.ends_with("out") || key.ends_with("down") || key == "a.qkv",
            weights: Stored::new(blob, key, scale.len()),
            scale,
            sum: blob.get(&format!("{key}.sum")),
        }
    }
    pub fn width(&self) -> usize {
        self.scale.len()
    }
    pub fn run(&self, cx: &Compute, x: &[f32], y: &mut Vec<f32>, temp: &mut Quant, verify: bool) {
        let n = self.scale.len();
        let k = self.weights.len() / n;
        let m = x.len() / k;
        assert!(
            k.is_multiple_of(256)
                && n.is_multiple_of(32)
                && n * k == self.weights.len()
                && self.sum.len() == n
                && m * k == x.len()
                && m > 0
                && m <= 2048
                && n <= 6144
                && k <= 3072
        );
        // ORT's optimized DynamicQuantizeMatMul chooses a range per row.
        // Shared inputs of distinct projections use DynamicQuantizeLinear globally.
        let Quant {
            q,
            factors,
            ints,
            scratch,
        } = temp;
        q.clear();
        factors.clear();
        for chunk in x.chunks(if verify || self.per_row { k } else { x.len() }) {
            let (min, max) = cx.range(chunk);
            let step = step(min, max);
            let zp = (-min / step).round_ties_even().clamp(0., 255.) as i32 - 128;
            cx.quantize(chunk, step, zp, q);
            factors.push((step, zp));
        }
        ints.resize(m * n, 0);
        cx.products(q, &self.weights, self.sum, m, ints, scratch);
        y.resize(m * n, 0.);
        for ((row, raw), &(step, zp)) in y
            .chunks_exact_mut(n)
            .zip(ints.chunks_exact(n))
            .zip(factors.iter().cycle())
        {
            cx.dequantize(raw, self.scale, self.sum, step, zp, row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Compute, step};

    #[test]
    fn a_range_without_levels_takes_a_step_of_one() {
        let tiny = f32::from_bits(1);
        for (min, max) in [
            (0., 0.),
            (-tiny, tiny),
            (-3e38, 3e38),
            (f32::NEG_INFINITY, 1.),
        ] {
            assert_eq!(step(min, max), 1., "{min} {max}");
        }
        assert_eq!(step(-1., 1.), 2. / 255.);
    }

    #[test]
    fn values_far_outside_the_range_saturate() {
        let _device = crate::math::DEVICE_TEST.lock().unwrap();
        let cx = Compute::new(0);
        for (zp, value) in [(127, f32::MAX), (-128, -f32::MAX)] {
            let mut q = vec![];
            cx.quantize(&[value; 19], 1., zp, &mut q);
            assert_eq!(q, [zp as i8; 19]);
        }
    }
}
