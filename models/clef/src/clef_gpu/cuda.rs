use super::*;
use crate::gpu::{Device, Hidden, Packed, err, launch};
use cuda_core::bytemuck::cast_slice;

pub(super) type Handle = Packed;

#[derive(Clone)]
pub(crate) struct Gpu(Device);

pub(crate) struct Run {
    pub(super) gpu: Gpu,
    error: Option<String>,
}

impl Tensor {
    /// A view of backbone states with `cols` values per token.
    pub fn of_states(hidden: &Hidden, cols: usize) -> Self {
        Self {
            buffer: hidden.0.clone(),
            offset: 0,
            rows: hidden.len() / cols,
            cols,
            stride: cols,
            dtype: Dtype::F32,
        }
    }

    pub fn read(&self) -> Result<Vec<f32>, String> {
        assert!(self.dtype == Dtype::F32 && (self.cols == self.stride || self.rows == 1));
        let mut v = vec![0.; self.rows * self.cols];
        self.buffer.read(self.byte_offset(), &mut v)?;
        Ok(v)
    }

    pub fn write(&self, values: &[f32]) -> Result<(), String> {
        assert!(self.dtype == Dtype::F32 && (self.cols == self.stride || self.rows == 1));
        assert_eq!(self.rows * self.cols, values.len());
        self.buffer.write(self.byte_offset(), cast_slice(values))
    }

    pub(super) fn write_weights(&self, bytes: &[u8]) -> Result<(), String> {
        self.buffer.write(self.byte_offset(), bytes)
    }

    pub fn copy_from(&self, other: &Tensor) -> Result<(), String> {
        assert!(self.dtype == Dtype::F32 && other.dtype == Dtype::F32);
        assert!(
            other.rows <= self.rows
                && self.cols == other.cols
                && self.stride == self.cols
                && other.stride == other.cols
        );
        self.buffer.copy(
            self.byte_offset(),
            &other.buffer,
            other.byte_offset(),
            other.rows * other.cols * 4,
        )
    }
}

impl Gpu {
    pub fn new() -> Result<Self, String> {
        Ok(Self(Device::new()?))
    }

    pub(super) fn alloc(&self, rows: usize, cols: usize, dtype: Dtype) -> Result<Tensor, String> {
        let bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(dtype.bytes()))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or("decision tensor too large")?;
        let buffer = Arc::new(self.0.alloc(bytes)?);
        Ok(Tensor {
            buffer,
            offset: 0,
            rows,
            cols,
            stride: cols,
            dtype,
        })
    }

    pub fn run(&self) -> Result<Run, String> {
        Ok(Run {
            gpu: self.clone(),
            error: None,
        })
    }
}

impl Run {
    pub(super) fn dispatch(
        &mut self,
        kernel: Kernel,
        tensors: &[&Tensor],
        mut p: Params,
        grid: [usize; 2],
        _: u32,
    ) {
        if self.error.is_some() || grid.contains(&0) {
            return;
        }
        let mut addr = [0u64; 7];
        for (a, t) in addr.iter_mut().zip(tensors) {
            *a = t.buffer.ptr() + t.byte_offset() as u64;
        }
        let [x, y] = grid.map(|n| n as u32);
        if matches!(kernel, Kernel::Gemm) && p.mode == 1 && p.btype == 1 && p.m <= 4 && p.k >= 64 {
            // SAFETY: transposed BF16 weights, one warp per output column.
            let blocks = (p.n.div_ceil(8), 1);
            self.error =
                unsafe { launch!(self.gpu.0, "head_linear_small", blocks, 256, addr, p) }.err();
            return;
        }
        let (blocks, threads) = match kernel {
            Kernel::Gemm => ((p.n.div_ceil(16), p.m.div_ceil(16)), 256),
            Kernel::LayerNorm | Kernel::Softmax | Kernel::Logits => ((x, 1), 32),
            _ => {
                p.m = y;
                p.n = x;
                ((x.div_ceil(256), y), 256)
            }
        };
        // SAFETY: shared Tensor operations validate strides and shapes. Params
        // and the seven addresses match the by-value arguments of head.cuh.
        self.error =
            unsafe { launch!(self.gpu.0, "head", blocks, threads, kernel as u32, addr, p) }.err();
    }

    pub fn attention64(&mut self, q: &Tensor, kv: &Tensor, out: &Tensor) {
        assert!([q, kv, out].iter().all(|t| t.dtype == Dtype::F32));
        assert!(q.cols.is_multiple_of(64) && q.cols > 0 && kv.cols == 2 * q.cols && kv.rows > 0);
        assert!(out.rows == q.rows && out.cols == q.cols);
        if self.error.is_some() || q.rows == 0 {
            return;
        }
        let ptr = |t: &Tensor| t.buffer.ptr() + t.byte_offset() as u64;
        let blocks = ((q.cols / 64) as u32, q.rows as u32);
        let threads = if kv.rows <= 8 { 32 } else { 256 };
        // SAFETY: K and V share each row, with V starting q.cols elements
        // after K. The one- and eight-warp variants always have nonempty keys.
        self.error = unsafe {
            launch!(
                self.gpu.0,
                "head_attention64",
                blocks,
                threads,
                ptr(q),
                ptr(kv),
                ptr(out),
                kv.rows as u32,
                q.stride as u32,
                kv.stride as u32,
                out.stride as u32
            )
        }
        .err();
    }

    pub fn finish(self) -> Result<(), String> {
        self.gpu.0.stream.synchronize().map_err(err)?;
        self.error.map_or(Ok(()), Err)
    }
}
