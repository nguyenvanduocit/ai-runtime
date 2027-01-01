//! Row-major tensor views and operations of the Clef decision head.
//! Read results after Run::finish completes the GPU work.

use std::sync::Arc;

#[cfg_attr(backend = "cuda", path = "clef_gpu/cuda.rs")]
#[cfg_attr(backend = "metal", path = "clef_gpu/metal.rs")]
#[cfg_attr(backend = "cpu", path = "clef_gpu/cpu.rs")]
mod backend;
use backend::Handle;
pub(crate) use backend::{Gpu, Run};

/// Order shared by native/metal/clef.m and native/cuda/head.cuh.
#[repr(u32)]
#[derive(Clone, Copy)]
enum Kernel {
    Gemm,
    LayerNorm,
    Softmax,
    Gelu,
    Add,
    SpanMean,
    Features,
    Logits,
}

/// Shared by native/metal/clef.metal and native/cuda/head.cuh.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Params {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    mode: u32,
    btype: u32,
    has_bias: u32,
    f: [f32; 4],
}

/// Element type of a view: activations are F32, weights BF16 as stored.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dtype {
    F32,
    Bf16,
}

impl Dtype {
    fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }
}

/// `rows x cols` elements, `stride` apart from row to row, starting `offset` elements in.
#[derive(Clone)]
pub(crate) struct Tensor {
    buffer: Arc<Handle>,
    offset: usize,
    pub rows: usize,
    pub cols: usize,
    stride: usize,
    dtype: Dtype,
}

impl Tensor {
    pub fn row(&self, i: usize) -> Tensor {
        self.slice_rows(i, 1)
    }
    pub fn slice_rows(&self, start: usize, rows: usize) -> Tensor {
        assert!(start + rows <= self.rows, "row slice out of range");
        Tensor {
            offset: self.offset + start * self.stride,
            rows,
            ..self.clone()
        }
    }
    pub fn slice_cols(&self, start: usize, cols: usize) -> Tensor {
        assert!(start + cols <= self.cols, "column slice out of range");
        Tensor {
            offset: self.offset + start,
            cols,
            ..self.clone()
        }
    }
    fn byte_offset(&self) -> usize {
        self.offset * self.dtype.bytes()
    }
}

impl Gpu {
    pub fn zeros(&self, rows: usize, cols: usize) -> Result<Tensor, String> {
        self.alloc(rows, cols, Dtype::F32)
    }

    pub fn floats(&self, rows: usize, cols: usize, values: &[f32]) -> Result<Tensor, String> {
        let t = self.zeros(rows, cols)?;
        t.write(values)?;
        Ok(t)
    }

    /// BF16 weights, as stored.
    pub fn weights(&self, rows: usize, cols: usize, bytes: &[u8]) -> Result<Tensor, String> {
        let t = self.alloc(rows, cols, Dtype::Bf16)?;
        if bytes.len() != rows * cols * Dtype::Bf16.bytes() {
            return Err("decision head weight size does not match its shape".into());
        }
        t.write_weights(bytes)?;
        Ok(t)
    }
}

impl Run {
    /// `out = a . b (+ bias)`, or `a . bᵀ` when `transposed`.
    pub fn gemm_into(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        transposed: bool,
        bias: Option<&Tensor>,
        out: &Tensor,
    ) {
        let (inner, n) = if transposed {
            (b.cols, b.rows)
        } else {
            (b.rows, b.cols)
        };
        assert!(
            a.dtype == Dtype::F32 && out.dtype == Dtype::F32,
            "activations are F32"
        );
        assert!(
            a.cols == inner && out.rows == a.rows && out.cols == n,
            "head matmul shape"
        );
        assert!(
            bias.is_none_or(|t| t.dtype == Dtype::Bf16),
            "head biases are BF16"
        );
        let params = Params {
            m: a.rows as u32,
            n: n as u32,
            k: inner as u32,
            lda: a.stride as u32,
            ldb: b.stride as u32,
            ldc: out.stride as u32,
            mode: u32::from(transposed),
            btype: u32::from(b.dtype == Dtype::Bf16),
            has_bias: u32::from(bias.is_some()),
            ..Params::default()
        };
        // Without a bias the slot still needs a buffer: `b` stands in and is not read.
        let grid = [n.div_ceil(32), a.rows.div_ceil(32)];
        self.dispatch(
            Kernel::Gemm,
            &[a, b, out, bias.unwrap_or(b)],
            params,
            grid,
            128,
        );
    }

    pub fn gemm(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        transposed: bool,
        bias: Option<&Tensor>,
    ) -> Result<Tensor, String> {
        let out = self
            .gpu
            .zeros(a.rows, if transposed { b.rows } else { b.cols })?;
        self.gemm_into(a, b, transposed, bias, &out);
        Ok(out)
    }

    pub fn layer_norm(
        &mut self,
        x: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        epsilon: f32,
    ) -> Result<Tensor, String> {
        assert!(
            weight.cols == x.cols && bias.cols == x.cols,
            "head norm shape"
        );
        assert!(
            weight.dtype == Dtype::Bf16 && bias.dtype == Dtype::Bf16,
            "head norms are BF16"
        );
        let out = self.gpu.zeros(x.rows, x.cols)?;
        let params = Params {
            n: x.cols as u32,
            lda: x.stride as u32,
            ldc: out.stride as u32,
            f: [epsilon, 0.0, 0.0, 0.0],
            ..Params::default()
        };
        self.dispatch(
            Kernel::LayerNorm,
            &[x, weight, bias, &out],
            params,
            [x.rows, 1],
            32,
        );
        Ok(out)
    }

    /// Softmax of `scale * row` over every row, in place.
    pub fn softmax(&mut self, x: &Tensor, scale: f32) {
        let params = Params {
            n: x.cols as u32,
            lda: x.stride as u32,
            f: [scale, 0.0, 0.0, 0.0],
            ..Params::default()
        };
        self.dispatch(Kernel::Softmax, &[x], params, [x.rows, 1], 32);
    }

    pub fn gelu(&mut self, x: &Tensor) {
        let params = Params {
            lda: x.stride as u32,
            ..Params::default()
        };
        self.dispatch(Kernel::Gelu, &[x], params, [x.cols, x.rows], 0);
    }

    /// `y += x`; a single-row `x` is added to every row.
    pub fn add(&mut self, y: &Tensor, x: &Tensor) {
        assert!(
            x.cols == y.cols && (x.rows == y.rows || x.rows == 1),
            "head add shape"
        );
        let params = Params {
            lda: y.stride as u32,
            ldb: x.stride as u32,
            mode: u32::from(x.rows == 1),
            btype: u32::from(x.dtype == Dtype::Bf16),
            ..Params::default()
        };
        self.dispatch(Kernel::Add, &[y, x], params, [y.cols, y.rows], 0);
    }

    /// One row per span: the mean of those rows of `h`.
    pub fn span_means(&mut self, h: &Tensor, spans: &[(usize, usize)]) -> Result<Tensor, String> {
        assert!(
            spans
                .iter()
                .all(|&(start, end)| start <= end && end <= h.rows),
            "span out of range"
        );
        let pairs = self.gpu.zeros(spans.len(), 2)?;
        // `uint2` in the kernel: the bit patterns, not the values.
        let bits: Vec<f32> = spans
            .iter()
            .flat_map(|&(s, e)| [s, e])
            .map(|v| f32::from_bits(v as u32))
            .collect();
        pairs.write(&bits)?;
        let out = self.gpu.zeros(spans.len(), h.cols)?;
        let params = Params {
            lda: h.stride as u32,
            ldc: out.stride as u32,
            ..Params::default()
        };
        self.dispatch(
            Kernel::SpanMean,
            &[h, &pairs, &out],
            params,
            [h.cols, spans.len()],
            0,
        );
        Ok(out)
    }

    /// `[field, option, field * option, |field - option|]` for every row of `options`.
    pub fn features_into(&mut self, field: &Tensor, options: &Tensor, out: &Tensor) {
        assert!(
            field.rows == 1 && field.cols == options.cols,
            "head feature shape"
        );
        assert!(
            out.rows == options.rows && out.cols == options.cols * 4 && out.dtype == Dtype::F32
        );
        let params = Params {
            n: options.cols as u32,
            lda: options.stride as u32,
            ldc: out.stride as u32,
            ..Params::default()
        };
        self.dispatch(
            Kernel::Features,
            &[field, options, out],
            params,
            [options.cols, options.rows],
            0,
        );
    }

    /// One logit per option; see `clef_logits` for the formula.
    // One buffer per argument of the kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn logits_into(
        &mut self,
        words: &Tensor,
        question: &Tensor,
        global: &Tensor,
        field: &Tensor,
        options: &Tensor,
        residual: &Tensor,
        [prior_scale, joint_scale, gate]: [f32; 3],
        out: &Tensor,
    ) {
        assert!(
            words.rows == options.rows && residual.rows == options.rows,
            "head logit rows"
        );
        assert!(
            question.cols == words.cols && global.cols == words.cols && field.cols == options.cols
        );
        assert!(
            out.rows == options.rows && out.cols == 1 && out.stride == 1 && out.dtype == Dtype::F32
        );
        let params = Params {
            n: options.cols as u32,
            k: words.cols as u32,
            lda: words.stride as u32,
            ldb: options.stride as u32,
            ldc: residual.stride as u32,
            f: [prior_scale, joint_scale, gate, 0.0],
            ..Params::default()
        };
        let tensors = [words, question, global, field, options, residual, out];
        self.dispatch(Kernel::Logits, &tensors, params, [options.rows, 1], 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed, uneven pattern, so that a wrong index shows.
    fn values(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 + seed) % 101) as f32 / 101.0 - 0.5)
            .collect()
    }

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect()
    }

    #[test]
    fn matmul_matches_a_plain_loop_across_tile_edges() {
        let gpu = Gpu::new().unwrap();
        for (m, k, n) in [(1, 1, 1), (33, 65, 31), (5, 4096, 1), (70, 64, 129)] {
            let (a, b) = (values(m * k, 1), values(n * k, 2));
            // Rounded to what BF16 holds, so the loop below reads the same numbers.
            let bias: Vec<f32> = values(n, 3)
                .into_iter()
                .map(|v| half::bf16::from_f32(v).to_f32())
                .collect();
            let ta = gpu.floats(m, k, &a).unwrap();
            let tb = gpu.floats(n, k, &b).unwrap();
            let tbias = gpu.weights(1, n, &bf16_bytes(&bias)).unwrap();
            let mut run = gpu.run().unwrap();
            let out = run.gemm(&ta, &tb, true, Some(&tbias)).unwrap();
            run.finish().unwrap();
            for (at, got) in out.read().unwrap().into_iter().enumerate() {
                let (i, j) = (at / n, at % n);
                let want: f32 = (0..k).map(|x| a[i * k + x] * b[j * k + x]).sum::<f32>() + bias[j];
                assert!(
                    (got - want).abs() < 1e-3,
                    "{m}x{k}x{n} at {i},{j}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn matmul_reads_bf16_weights_and_column_views() {
        let gpu = Gpu::new().unwrap();
        let weights = gpu
            .weights(2, 2, &bf16_bytes(&[1.0, -2.0, 0.5, 4.0]))
            .unwrap();
        let x = gpu
            .floats(2, 4, &[9.0, 1.0, 1.0, 9.0, 9.0, 2.0, 3.0, 9.0])
            .unwrap();
        let out = gpu.zeros(2, 4).unwrap();
        let mut run = gpu.run().unwrap();
        run.gemm_into(
            &x.slice_cols(1, 2),
            &weights,
            false,
            None,
            &out.slice_cols(2, 2),
        );
        run.finish().unwrap();
        assert_eq!(
            out.read().unwrap(),
            [0.0, 0.0, 1.5, 2.0, 0.0, 0.0, 3.5, 8.0]
        );
    }

    #[test]
    fn small_bf16_projections_support_strides_and_bias() {
        let gpu = Gpu::new().unwrap();
        for (m, k, n) in [
            (1, 64, 1),
            (2, 65, 9),
            (3, 1024, 17),
            (4, 4096, 8),
            (5, 129, 11),
        ] {
            let a = values(m * (k + 2), 5);
            let bf = |len, seed| {
                values(len, seed)
                    .into_iter()
                    .map(|x| half::bf16::from_f32(x).to_f32())
                    .collect::<Vec<_>>()
            };
            let b = bf(n * (k + 1), 13);
            let bias = bf(n, 17);
            let x = gpu.floats(m, k + 2, &a).unwrap().slice_cols(1, k);
            let w = gpu
                .weights(n, k + 1, &bf16_bytes(&b))
                .unwrap()
                .slice_cols(1, k);
            let offset = gpu.weights(1, n, &bf16_bytes(&bias)).unwrap();
            let out = gpu.zeros(m, n + 2).unwrap();
            let mut run = gpu.run().unwrap();
            run.gemm_into(
                &x,
                &w,
                true,
                (m % 2 == 0).then_some(&offset),
                &out.slice_cols(1, n),
            );
            run.finish().unwrap();
            for (r, row) in out.read().unwrap().chunks_exact(n + 2).enumerate() {
                assert_eq!((row[0], row[n + 1]), (0., 0.));
                for c in 0..n {
                    let want = (0..k)
                        .map(|i| a[r * (k + 2) + 1 + i] * b[c * (k + 1) + 1 + i])
                        .sum::<f32>()
                        + if m % 2 == 0 { bias[c] } else { 0. };
                    assert!((row[c + 1] - want).abs() < 1e-3, "{m}x{k}x{n} at {r},{c}");
                }
            }
        }
    }

    #[cfg(backend = "cuda")]
    #[test]
    fn streaming_attention_matches_separate_heads() {
        let gpu = Gpu::new().unwrap();
        let d = 3 * 64;
        for keys in [1, 3, 8, 9, 17, 257, 1025] {
            // Interleaved QKV with large positive and negative logits.
            let mut data = values(keys * 3 * d, keys);
            for row in data.chunks_exact_mut(3 * d) {
                for x in &mut row[..2 * d] {
                    *x *= 16.;
                }
            }
            let qkv = gpu.floats(keys, 3 * d, &data).unwrap();
            let rows = keys.min(4);
            let q = qkv.slice_rows(0, rows).slice_cols(0, d);
            let kv = qkv.slice_cols(d, 2 * d);
            let expected = gpu.zeros(rows, d).unwrap();
            let actual = gpu.zeros(rows, d).unwrap();
            let mut run = gpu.run().unwrap();
            run.attention64(&q, &kv, &actual);
            for i in (0..d).step_by(64) {
                let scores = run
                    .gemm(&q.slice_cols(i, 64), &kv.slice_cols(i, 64), true, None)
                    .unwrap();
                run.softmax(&scores, 0.125);
                run.gemm_into(
                    &scores,
                    &kv.slice_cols(d + i, 64),
                    false,
                    None,
                    &expected.slice_cols(i, 64),
                );
            }
            run.finish().unwrap();
            for (got, want) in actual
                .read()
                .unwrap()
                .into_iter()
                .zip(expected.read().unwrap())
            {
                assert!((got - want).abs() < 2e-5, "{keys} keys: {got} vs {want}");
            }
        }
    }

    #[test]
    fn softmax_and_gelu_match_their_definitions() {
        let gpu = Gpu::new().unwrap();
        let x = values(3 * 71, 5);
        let soft = gpu.floats(3, 71, &x).unwrap();
        let gelu = gpu.floats(3, 71, &x).unwrap();
        let mut run = gpu.run().unwrap();
        run.softmax(&soft, 2.0);
        run.gelu(&gelu);
        run.finish().unwrap();
        for (row, got) in soft.read().unwrap().chunks(71).zip(x.chunks(71)) {
            let total: f32 = got.iter().map(|v| (2.0 * v).exp()).sum();
            assert!(
                row.iter()
                    .zip(got)
                    .all(|(a, v)| (a - (2.0 * v).exp() / total).abs() < 1e-6)
            );
        }
        // gelu(x) = x * Phi(x); spot values from the exact function.
        let spots = gpu.floats(1, 3, &[-1.0, 0.0, 2.0]).unwrap();
        let mut run = gpu.run().unwrap();
        run.gelu(&spots);
        run.finish().unwrap();
        for (got, want) in spots
            .read()
            .unwrap()
            .into_iter()
            .zip([-0.158_655_26, 0.0, 1.954_499_7])
        {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }
}
