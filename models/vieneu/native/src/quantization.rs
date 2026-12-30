//! INT8 dynamic quantization, projections and dequantization.
use super::{Weights, ensure, vn_panels, vn_prefill, vn_rows};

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
/// Regroup row-major weights into panels of 64 outputs by four inputs.
pub fn panels(w: &[i8], k: usize) -> Vec<i8> {
    assert!(k.is_multiple_of(16) && w.len().is_multiple_of(64 * k));
    let mut out = vec![0; w.len()];
    for (panel, rows) in out.chunks_exact_mut(64 * k).zip(w.chunks_exact(64 * k)) {
        for (j, row) in rows.chunks_exact(k).enumerate() {
            for (i, inputs) in row.as_chunks::<4>().0.iter().enumerate() {
                panel[i * 256 + j * 4..][..4].copy_from_slice(inputs);
            }
        }
    }
    out
}
pub struct Linear<'a> {
    per_row: bool,
    w: &'a [i8],
    /// Only for the acoustic layer. It runs 16 times per frame from the cache,
    /// where panels are twice as fast. The backbone is limited by memory
    /// bandwidth instead and keeps using the mapped file.
    packed: Option<Vec<i8>>,
    scale: &'a [f32],
    sum: &'a [i32],
}
impl<'a> Linear<'a> {
    pub fn new(blob: &'a Weights, key: &str) -> Self {
        let w: &[i8] = blob.get(&format!("{key}.w"));
        let scale = blob.f(&format!("{key}.scale"));
        Self {
            per_row: key.ends_with("out") || key.ends_with("down") || key == "a.qkv",
            w,
            packed: key
                .starts_with("a.")
                .then(|| panels(w, w.len() / scale.len())),
            scale,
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
            k.is_multiple_of(256)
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
        let (a, b, c) = (q.as_ptr(), self.w.as_ptr(), ints.as_mut_ptr());
        let [m32, n32, k32] = [m, n, k].map(|v| v as i32);
        // SAFETY: contiguous m*k and n*k buffers, outputs m*n, all tile constraints checked above.
        unsafe {
            if let Some(packed) = &self.packed {
                vn_panels(a, packed.as_ptr(), c, m32, n32, k32);
            } else if m < 16 || vn_prefill(a, b, c, m32, n32, k32) == 0 {
                vn_rows(a, b, c, m32, n32, k32);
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
