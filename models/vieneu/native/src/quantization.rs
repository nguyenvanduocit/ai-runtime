//! INT8 dynamic quantization, projections and dequantization.
use super::{Weights, ensure, vn_prefill, vn_q8};

#[derive(Default)]
pub struct Quant {
    q: Vec<i8>,
    factors: Vec<(f32, i32)>,
    ints: Vec<i32>,
}
impl Quant {
    pub fn reserve(&mut self, rows: usize, mid: usize) {
        ensure(&mut self.q, rows * mid);
        ensure(&mut self.factors, rows);
        ensure(&mut self.ints, rows * mid * 2);
    }
}
pub struct Linear<'a> {
    per_row: bool,
    w: &'a [i8],
    scale: &'a [f32],
    sum: &'a [i32],
}
impl<'a> Linear<'a> {
    pub fn new(blob: &'a Weights, key: &str) -> Self {
        Self {
            per_row: key.ends_with("out") || key.ends_with("down") || key == "a.qkv",
            w: blob.get(&format!("{key}.w")),
            scale: blob.f(&format!("{key}.scale")),
            sum: blob.get(&format!("{key}.sum")),
        }
    }
    pub fn width(&self) -> usize {
        self.scale.len()
    }
    pub fn run(&self, x: &[f32], y: &mut Vec<f32>, temp: &mut Quant, verify: bool) {
        let n = self.scale.len();
        let k = self.w.len() / n;
        let m = x.len() / k;
        assert!(
            k.is_multiple_of(32)
                && n.is_multiple_of(32)
                && n * k == self.w.len()
                && m * k == x.len()
                && m > 0
                && m <= 2048
                && n <= 6144
                && k <= 3072
        );
        // ORT's optimized DynamicQuantizeMatMul chooses a range per row.
        // Shared inputs of distinct projections use DynamicQuantizeLinear globally.
        let Quant { q, factors, ints } = temp;
        q.clear();
        factors.clear();
        for chunk in x.chunks(if verify || self.per_row { k } else { x.len() }) {
            let (min, max) = chunk
                .iter()
                .fold((0f32, 0f32), |(a, b), &v| (a.min(v), b.max(v)));
            let step = if max > min { (max - min) / 255. } else { 1. };
            let zp = (-min / step).round_ties_even().clamp(0., 255.) as i32 - 128;
            q.extend(
                chunk
                    .iter()
                    .map(|&v| ((v / step).round_ties_even() as i32 + zp).clamp(-128, 127) as i8),
            );
            factors.push((step, zp));
        }
        ints.resize(m * n, 0);
        // SAFETY: contiguous m*k and n*k buffers, outputs m*n, all tile constraints checked above.
        unsafe {
            if m < 16
                || vn_prefill(
                    q.as_ptr(),
                    self.w.as_ptr(),
                    ints.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    k as i32,
                ) == 0
            {
                vn_q8(
                    q.as_ptr(),
                    self.w.as_ptr(),
                    ints.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    k as i32,
                );
            }
        }
        y.resize(m * n, 0.);
        for ((row, raw), &(step, zp)) in y
            .chunks_exact_mut(n)
            .zip(ints.chunks_exact(n))
            .zip(factors.iter().cycle())
        {
            for (((v, t), s), sum) in row.iter_mut().zip(raw).zip(self.scale).zip(self.sum) {
                *v = (*t - zp * sum) as f32 * (step * s)
            }
        }
    }
}
