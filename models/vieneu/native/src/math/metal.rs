//! Metal, Accelerate and the matrix unit of an M4 Mac, through `apple.m` and `sme.c`.
use super::{GemmShape, Weights};
use std::ffi::CString;

unsafe extern "C" {
    fn vn_mm(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        ldx: i32,
        ldw: i32,
        ldy: i32,
        trans: i32,
    );
    fn vn_init(src: *const i8) -> i32;
    fn vn_prefill(x: *const i8, w: *const i8, y: *mut i32, m: i32, n: i32, k: i32) -> i32;
    fn vn_supported() -> i32;
    fn vn_rows(x: *const i8, w: *const i8, y: *mut i32, m: i32, n: i32, k: i32);
    fn vn_panels(x: *const i8, w: *const i8, y: *mut i32, m: i32, n: i32, k: i32);
    fn vvexpf(dst: *mut f32, src: *const f32, n: *const i32);
    fn erff(x: f32) -> f32;
}

/// The system picks its own threads here, so there is nothing to hold.
pub struct Compute;
impl Compute {
    pub fn new(_threads: usize) -> Self {
        Self
    }
}
/// Accelerate needs no buffers from the caller.
#[derive(Default)]
pub struct GemmScratch {}
impl GemmScratch {
    pub fn reserve(&mut self, _values: usize) {}
}
/// Buffers for one projection that only some processors need.
#[derive(Default)]
pub struct IntScratch;
impl IntScratch {
    pub fn reserve(&mut self, _values: usize) {}
}

/// The projections need the matrix unit that arrived with the M4.
pub fn supported() -> bool {
    unsafe { vn_supported() != 0 }
}
pub fn metal() -> bool {
    let src = CString::new(include_str!("../../metal/project.metal")).unwrap();
    unsafe { vn_init(src.as_ptr()) != 0 }
}

impl Compute {
    /// `shape` was checked against the lengths of the slices.
    pub(super) fn gemm(
        &self,
        x: &[f32],
        w: &[f32],
        y: &mut [f32],
        shape: GemmShape,
        _scratch: &mut GemmScratch,
    ) {
        let GemmShape {
            m,
            n,
            k,
            ldx,
            ldw,
            ldy,
            transposed,
        } = shape;
        // SAFETY: the shapes and last addressed elements are checked by the caller.
        unsafe {
            vn_mm(
                x.as_ptr(),
                w.as_ptr(),
                y.as_mut_ptr(),
                m as i32,
                n as i32,
                k as i32,
                ldx as i32,
                ldw as i32,
                ldy as i32,
                transposed as i32,
            )
        }
    }
    /// The softmax of `(x - largest) * scale`, in place.
    pub fn softmax(&self, x: &mut [f32], scale: f32) {
        let peak = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for v in x.iter_mut() {
            *v = (*v - peak) * scale
        }
        if x.len() > 16 {
            // vForce supports in-place exponential.
            unsafe { vvexpf(x.as_mut_ptr(), x.as_ptr(), &(x.len() as i32)) };
        } else {
            for v in x.iter_mut() {
                *v = v.exp()
            }
        }
        let inv = x.iter().sum::<f32>().recip();
        for v in x {
            *v *= inv
        }
    }
    /// Softmax of one row for each attention query.
    pub fn each_row(&self, rows: &mut [f32], width: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
        for (i, row) in rows.chunks_exact_mut(width).enumerate() {
            f(i, row)
        }
    }
    /// GELU with the exact error function, in place.
    pub fn gelu(&self, x: &mut [f32]) {
        for v in x {
            *v *= 0.5 * (1. + unsafe { erff(*v * std::f32::consts::FRAC_1_SQRT_2) });
        }
    }
    /// `gate / (1 + e^-gate) * up` for one row, appended to `out`.
    pub fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut Vec<f32>) {
        out.extend(
            gate.iter()
                .zip(up)
                .map(|(&g, &u)| g / (1. + (-g).exp()) * u),
        );
    }
    /// Scale, and with `bias` also center, each row of `x`. See [`super::norm`].
    pub fn moments(&self, row: &[f32], center: bool) -> (f32, f32) {
        let n = row.len() as f32;
        let mean = if center {
            row.iter().sum::<f32>() / n
        } else {
            0.
        };
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        (mean, var)
    }
    /// The range of the values and zero.
    pub fn range(&self, x: &[f32]) -> (f32, f32) {
        x.iter()
            .fold((0f32, 0f32), |(a, b), &v| (a.min(v), b.max(v)))
    }
    pub fn quantize(&self, x: &[f32], step: f32, zp: i32, out: &mut Vec<i8>) {
        out.extend(x.iter().map(|&v| {
            ((v / step).round_ties_even() as i32)
                .saturating_add(zp)
                .clamp(-128, 127) as i8
        }));
    }
    pub fn dequantize(
        &self,
        raw: &[i32],
        scale: &[f32],
        sum: &[i32],
        step: f32,
        zp: i32,
        out: &mut [f32],
    ) {
        for (((v, t), s), sum) in out.iter_mut().zip(raw).zip(scale).zip(sum) {
            *v = (*t - zp * sum) as f32 * (step * s)
        }
    }
    /// Exact integer products of `m` rows of activations with all `n` outputs.
    pub(super) fn products(
        &self,
        x: &[i8],
        weights: &Stored,
        _sum: &[i32],
        m: usize,
        out: &mut [i32],
        _scratch: &mut IntScratch,
    ) {
        let n = out.len() / m;
        let k = x.len() / m;
        assert!(
            out.len() == m * n && x.len() == m * k && weights.w.len() == n * k && n * k > 0,
            "projection shape"
        );
        let (a, b, c) = (x.as_ptr(), weights.w.as_ptr(), out.as_mut_ptr());
        let [m32, n32, k32] = [m, n, k].map(|v| v as i32);
        // SAFETY: contiguous m*k and n*k buffers, outputs m*n, the caller checked the tile
        // constraints.
        unsafe {
            if let Some(packed) = &weights.packed {
                vn_panels(a, packed.as_ptr(), c, m32, n32, k32);
            } else if m < 16 || vn_prefill(a, b, c, m32, n32, k32) == 0 {
                vn_rows(a, b, c, m32, n32, k32);
            }
        }
    }
    /// The dot product of `x` with each of the 1024 rows of a BF16 table.
    pub fn project(&self, w: &[u16], x: &[f32], logits: &mut [f32; 1024]) {
        vieneu_sampler::apple::project(w, x, logits)
    }
}

/// Regroup row-major weights into panels of 64 outputs by four inputs.
pub(super) fn panels(w: &[i8], k: usize) -> Vec<i8> {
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

/// The INT8 weights of one projection as this backend reads them.
pub(super) struct Stored<'a> {
    w: &'a [i8],
    /// Only for the acoustic layer. It runs 16 times per frame from the cache,
    /// where panels are twice as fast. The backbone is limited by memory
    /// bandwidth instead and keeps using the mapped file.
    packed: Option<Vec<i8>>,
}
impl<'a> Stored<'a> {
    pub fn new(blob: &'a Weights, key: &str, outputs: usize) -> Self {
        let w: &[i8] = blob.get(&format!("{key}.w"));
        Self {
            w,
            packed: key.starts_with("a.").then(|| panels(w, w.len() / outputs)),
        }
    }
    pub fn len(&self) -> usize {
        self.w.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::DEVICE_TEST;

    // Includes both INT8 extremes, so the largest sums are covered.
    fn inputs(m: usize, n: usize, k: usize) -> (Vec<i8>, Vec<i8>, Vec<i32>) {
        let mut x: Vec<i8> = (0..m * k).map(|i| (i * 19) as i8).collect();
        let mut w: Vec<i8> = (0..n * k).map(|i| (i * 77 + i / k * 5 + 3) as i8).collect();
        // The first dot hits 2^24 at 1024 terms. The second exercises
        // an odd integer above that bound after partial sums are merged.
        x[..k].fill(-128);
        w[..2 * k].fill(-128);
        if k > 1024 && m > 1 {
            x[k..2 * k].fill(-128);
            x[k + 1024] = 1;
            w[k + 1024] = 1;
        }
        let y = crate::cpu::int8::scalar(&x, &w, k);
        (x, w, y)
    }
    #[test]
    fn matrix_unit_matches_scalar() {
        assert!(supported());
        // Every projection shape in the model, with each number of rows it can get.
        for (n, k) in [(1280, 768), (768, 768), (6144, 768), (768, 3072)] {
            for m in [1, 3] {
                let (x, w, expected) = inputs(m, n, k);
                let mut got = vec![0; m * n];
                unsafe {
                    vn_rows(
                        x.as_ptr(),
                        w.as_ptr(),
                        got.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                    )
                };
                assert!(got == expected, "rows m={m} n={n} k={k}");
            }
        }
        for (n, k) in [(2304, 768), (768, 768), (4096, 768), (768, 2048), (64, 16)] {
            for m in 1..=5 {
                let (x, w, expected) = inputs(m, n, k);
                let w = panels(&w, k);
                let mut got = vec![0; m * n];
                unsafe {
                    vn_panels(
                        x.as_ptr(),
                        w.as_ptr(),
                        got.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                    )
                };
                assert!(got == expected, "panels m={m} n={n} k={k}");
            }
        }
    }
    #[test]
    fn metal_matches_scalar() {
        let _device = DEVICE_TEST.lock().unwrap();
        assert!(metal());
        for (m, n, k) in [(33, 128, 768), (16, 32, 3072), (63, 96, 2048), (16, 32, 32)] {
            let (x, w, expected) = inputs(m, n, k);
            let mut got = vec![0i32; m * n];
            let ok = unsafe {
                vn_prefill(
                    x.as_ptr(),
                    w.as_ptr(),
                    got.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    k as i32,
                )
            };
            if k % 64 != 0 {
                assert_eq!(ok, 0);
                assert!(got.iter().all(|&v| v == 0));
                continue;
            }
            assert_eq!(ok, 1);
            assert!(got == expected);
        }
    }
}
