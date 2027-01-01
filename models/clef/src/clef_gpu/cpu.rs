//! The kernels of `clef.metal` on the CPU. Each dispatch runs at once.

use super::*;
use crate::cpu::dense::{self, Matrix, bf16};
use crate::cpu::ops;
use crate::cpu::simd::dispatch;
use crate::cpu::{Device, SharedPtr};

/// Zeroed memory that views share and kernels write through.
pub(super) struct Handle {
    ptr: SharedPtr<u8>,
    /// Owns what `ptr` points at.
    _values: Vec<f32>,
}

#[derive(Clone)]
pub(crate) struct Gpu(Device);

pub(crate) struct Run {
    pub(super) gpu: Gpu,
}

impl Tensor {
    fn pointer(&self) -> *mut u8 {
        // SAFETY: `offset` lies inside the buffer the view was made from.
        unsafe { self.buffer.ptr.get().add(self.byte_offset()) }
    }

    /// Row `i` of an F32 view.
    ///
    /// # Safety
    /// Nothing writes the row while the slice lives.
    unsafe fn values<'a>(&self, i: usize) -> &'a [f32] {
        assert!(self.dtype == Dtype::F32 && i < self.rows);
        // SAFETY: the row is inside the view.
        unsafe {
            std::slice::from_raw_parts(self.pointer().cast::<f32>().add(i * self.stride), self.cols)
        }
    }

    /// Row `i` of an F32 view, to write.
    ///
    /// # Safety
    /// Nothing else touches the row while the slice lives.
    unsafe fn values_mut<'a>(&self, i: usize) -> &'a mut [f32] {
        assert!(self.dtype == Dtype::F32 && i < self.rows);
        // SAFETY: as for the caller.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.pointer().cast::<f32>().add(i * self.stride),
                self.cols,
            )
        }
    }

    /// Row `i` of a view of either type, as F32.
    fn decode(&self, i: usize) -> Vec<f32> {
        assert!(i < self.rows);
        match self.dtype {
            // SAFETY: kernels do not write their inputs.
            Dtype::F32 => unsafe { self.values(i) }.to_vec(),
            Dtype::Bf16 => (0..self.cols)
                // SAFETY: the element is inside the view.
                .map(|j| unsafe { bf16(self.pointer().add(2 * (i * self.stride + j))) })
                .collect(),
        }
    }

    fn matrix(&self) -> Matrix {
        let values = match self.dtype {
            Dtype::F32 => dense::Values::F32(self.pointer().cast()),
            Dtype::Bf16 => dense::Values::Bf16(self.pointer()),
        };
        Matrix {
            values,
            rows: self.rows,
            cols: self.cols,
            stride: self.stride,
        }
    }

    /// The values of a contiguous F32 view.
    pub fn read(&self) -> Result<Vec<f32>, String> {
        assert!(self.dtype == Dtype::F32 && (self.stride == self.cols || self.rows == 1));
        // SAFETY: a contiguous view of `rows * cols` floats, not being written any more.
        Ok(unsafe {
            std::slice::from_raw_parts(self.pointer().cast::<f32>(), self.rows * self.cols)
        }
        .to_vec())
    }

    /// Fill the first rows from another contiguous F32 view.
    pub fn copy_from(&self, other: &Tensor) -> Result<(), String> {
        assert!(
            self.cols == other.cols && other.rows <= self.rows,
            "tensor copy shape"
        );
        assert!(self.dtype == Dtype::F32 && other.dtype == Dtype::F32);
        assert!(self.stride == self.cols && other.stride == other.cols);
        // SAFETY: both views are contiguous and in separate buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(
                other.pointer(),
                self.pointer(),
                other.rows * other.cols * 4,
            );
        }
        Ok(())
    }

    /// Fill a contiguous F32 view.
    pub fn write(&self, values: &[f32]) -> Result<(), String> {
        assert!(self.dtype == Dtype::F32 && (self.stride == self.cols || self.rows == 1));
        assert_eq!(values.len(), self.rows * self.cols, "tensor write size");
        // SAFETY: the view holds exactly `values.len()` floats.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr(),
                self.pointer().cast::<f32>(),
                values.len(),
            )
        }
        Ok(())
    }

    pub(super) fn write_weights(&self, bytes: &[u8]) -> Result<(), String> {
        // SAFETY: the new buffer holds exactly the supplied number of bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.pointer(), bytes.len()) }
        Ok(())
    }
}

impl Gpu {
    pub fn new() -> Result<Self, String> {
        Device::new().map(Self)
    }

    pub(super) fn alloc(&self, rows: usize, cols: usize, dtype: Dtype) -> Result<Tensor, String> {
        let bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(dtype.bytes()));
        let len = bytes
            .ok_or("decision head tensor is too large")?
            .div_ceil(4);
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|_| "out of memory in the decision head")?;
        values.resize(len, 0.0f32);
        let ptr = SharedPtr(values.as_mut_ptr().cast::<u8>());
        Ok(Tensor {
            buffer: Arc::new(Handle {
                ptr,
                _values: values,
            }),
            offset: 0,
            rows,
            cols,
            stride: cols,
            dtype,
        })
    }

    pub fn run(&self) -> Result<Run, String> {
        Ok(Run { gpu: self.clone() })
    }
}

// SAFETY: the memory behind a `Handle` is its own; who may write it when is up to the kernels,
// which run one at a time.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl Run {
    pub(super) fn dispatch(
        &mut self,
        kernel: Kernel,
        tensors: &[&Tensor],
        p: Params,
        grid: [usize; 2],
        _group: u32,
    ) {
        if grid[0] == 0 || grid[1] == 0 {
            return;
        }
        let Device { level, pool } = &self.gpu.0;
        let level = *level;
        // Each task of the row-wise kernels writes rows of its own, and reads other buffers.
        match kernel {
            Kernel::Gemm => {
                let (a, b, out) = (tensors[0], tensors[1], tensors[2]);
                let (m, n, k) = (p.m as usize, p.n as usize, p.k as usize);
                // `dense` wants the outputs in the rows of the weights.
                let turned;
                let weights = if p.mode == 1 {
                    b.matrix()
                } else {
                    let columns: Vec<Vec<f32>> = (0..k).map(|i| b.decode(i)).collect();
                    turned = (0..n)
                        .flat_map(|j| columns.iter().map(move |row| row[j]))
                        .collect::<Vec<f32>>();
                    Matrix::f32(&turned, k)
                };
                let mut x = a.matrix();
                (x.rows, x.cols) = (m, k);
                let weights = Matrix {
                    rows: n,
                    cols: k,
                    ..weights
                };
                let bias = (p.has_bias == 1).then(|| tensors[3].pointer().cast_const());
                // SAFETY: `out` is `m x n` with its stride, and no input shares its memory.
                unsafe {
                    dense::multiply(
                        level,
                        pool,
                        x,
                        weights,
                        bias,
                        out.pointer().cast(),
                        out.stride,
                    )
                }
            }
            Kernel::LayerNorm => {
                let (x, out) = (tensors[0], tensors[3]);
                let (weight, bias) = (tensors[1].decode(0), tensors[2].decode(0));
                pool.run(x.rows, |row| {
                    let kernel = ops::LayerNorm {
                        // SAFETY: see above.
                        x: unsafe { x.values(row) },
                        weight: &weight,
                        bias: &bias,
                        eps: p.f[0],
                        // SAFETY: see above.
                        out: unsafe { out.values_mut(row) },
                    };
                    dispatch(level, kernel);
                });
            }
            Kernel::Softmax => {
                let x = tensors[0];
                pool.run(x.rows, |row| {
                    let kernel = ops::Softmax {
                        // SAFETY: see above.
                        row: unsafe { x.values_mut(row) },
                        scale: p.f[0],
                    };
                    dispatch(level, kernel);
                });
            }
            Kernel::Gelu => {
                let x = tensors[0];
                pool.run(x.rows, |row| {
                    // SAFETY: see above.
                    dispatch(level, ops::Gelu(unsafe { x.values_mut(row) }));
                });
            }
            Kernel::Add => {
                let (y, x) = (tensors[0], tensors[1]);
                pool.run(y.rows, |row| {
                    let from = x.decode(if p.mode == 1 { 0 } else { row });
                    // SAFETY: see above.
                    let to = unsafe { y.values_mut(row) };
                    to.iter_mut().zip(from).for_each(|(y, x)| *y += x);
                });
            }
            Kernel::SpanMean => {
                let (h, spans, out) = (tensors[0], tensors[1], tensors[2]);
                pool.run(out.rows, |i| {
                    // SAFETY: see above.
                    let (span, to) = unsafe { (spans.values(i), out.values_mut(i)) };
                    let (start, end) = (span[0].to_bits() as usize, span[1].to_bits() as usize);
                    to.fill(0.0);
                    for row in start..end {
                        // SAFETY: see above.
                        let from = unsafe { h.values(row) };
                        to.iter_mut().zip(from).for_each(|(sum, x)| *sum += x);
                    }
                    let len = (end - start).max(1) as f32;
                    to.iter_mut().for_each(|sum| *sum /= len);
                });
            }
            Kernel::Features => {
                let (field, options, out) = (tensors[0], tensors[1], tensors[2]);
                let n = options.cols;
                pool.run(options.rows, |row| {
                    // SAFETY: see above.
                    let (f, o, to) =
                        unsafe { (field.values(0), options.values(row), out.values_mut(row)) };
                    for (i, (&f, &o)) in f.iter().zip(o).enumerate() {
                        to[i] = f;
                        to[n + i] = o;
                        to[2 * n + i] = f * o;
                        to[3 * n + i] = (f - o).abs();
                    }
                });
            }
            Kernel::Logits => {
                let [words, question, global, field, options, residual, out] = tensors else {
                    unreachable!("seven tensors for the logits");
                };
                let [prior_scale, joint_scale, gate, _] = p.f;
                pool.run(options.rows, |j| {
                    // SAFETY: see above.
                    let (word, question, global) =
                        unsafe { (words.values(j), question.values(0), global.values(0)) };
                    let (mut dot_word, mut anchor_sq, mut word_sq) = (0.0f32, 0.0f32, 0.0f32);
                    for ((&w, &q), &g) in word.iter().zip(question).zip(global) {
                        let anchor = q + g;
                        dot_word += w * anchor;
                        anchor_sq += anchor * anchor;
                        word_sq += w * w;
                    }
                    let prior = prior_scale * dot_word
                        / anchor_sq.sqrt().max(1e-12)
                        / word_sq.sqrt().max(1e-12);
                    // SAFETY: see above.
                    let (field, option) = unsafe { (field.values(0), options.values(j)) };
                    let (mut dot_field, mut field_sq, mut option_sq) = (0.0f32, 0.0f32, 0.0f32);
                    for (&f, &o) in field.iter().zip(option) {
                        dot_field += f * o;
                        field_sq += f * f;
                        option_sq += o * o;
                    }
                    let cosine = dot_field / (field_sq.sqrt() * option_sq.sqrt()).max(1e-8);
                    // SAFETY: see above.
                    let (residual, out) = unsafe { (residual.values(j), out.values_mut(j)) };
                    out[0] = prior + gate * (joint_scale * cosine + residual[0]);
                });
            }
        }
    }

    pub fn finish(self) -> Result<(), String> {
        Ok(())
    }
}
