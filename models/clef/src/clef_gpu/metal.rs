use super::*;
use std::ffi::{c_char, c_void};
use std::ptr::NonNull;

use crate::metal_error;

const SHADER: &str = concat!(include_str!("../../native/metal/clef.metal"), "\0");

unsafe extern "C" {
    fn clef_head_new(source: *const c_char, error: *mut c_char, cap: usize) -> *mut c_void;
    fn clef_head_buffer(gpu: *mut c_void, bytes: usize) -> *mut c_void;
    fn clef_head_contents(buffer: *mut c_void) -> *mut u8;
    fn clef_head_release(object: *mut c_void);
    fn clef_head_begin(gpu: *mut c_void) -> *mut c_void;
    fn clef_head_dispatch(
        run: *mut c_void,
        kernel: u32,
        buffers: *const *mut c_void,
        offsets: *const usize,
        count: u32,
        params: *const Params,
        params_bytes: usize,
        grid: *const u32,
        group: u32,
    );
    fn clef_head_finish(run: *mut c_void, error: *mut c_char, cap: usize) -> bool;
}

pub(super) struct Handle(NonNull<c_void>);

// SAFETY: the handles are Metal devices, queues, pipelines and buffers, which Metal allows
// to be used from any thread. A buffer's contents are only touched by its owner.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: created retained by the bridge, released once here.
        unsafe { clef_head_release(self.0.as_ptr()) }
    }
}

#[derive(Clone)]
pub(crate) struct Gpu(Arc<Handle>);

impl Tensor {
    fn pointer(&self) -> *mut u8 {
        // SAFETY: `offset` lies inside the buffer the view was made from.
        unsafe { clef_head_contents(self.buffer.0.as_ptr()).add(self.byte_offset()) }
    }

    /// The values of a contiguous F32 view. Only valid once the run that wrote it finished.
    pub fn read(&self) -> Result<Vec<f32>, String> {
        assert!(self.dtype == Dtype::F32 && (self.stride == self.cols || self.rows == 1));
        // SAFETY: a contiguous view of `rows * cols` floats, not being written any more.
        Ok(unsafe {
            std::slice::from_raw_parts(self.pointer().cast::<f32>(), self.rows * self.cols)
        }
        .to_vec())
    }

    /// Fill the first rows from another contiguous F32 view, before any run that reads them.
    pub fn copy_from(&self, other: &Tensor) -> Result<(), String> {
        assert!(
            self.cols == other.cols && other.rows <= self.rows,
            "tensor copy shape"
        );
        assert!(self.dtype == Dtype::F32 && other.dtype == Dtype::F32);
        assert!(self.stride == self.cols && other.stride == other.cols);
        // SAFETY: both views are contiguous, in separate buffers, with no run using them.
        unsafe {
            std::ptr::copy_nonoverlapping(
                other.pointer(),
                self.pointer(),
                other.rows * other.cols * 4,
            );
        }
        Ok(())
    }

    /// Fill a contiguous F32 view from the host, before any run that reads it.
    pub fn write(&self, values: &[f32]) -> Result<(), String> {
        assert!(self.dtype == Dtype::F32 && (self.stride == self.cols || self.rows == 1));
        assert_eq!(values.len(), self.rows * self.cols, "tensor write size");
        // SAFETY: the view holds exactly `values.len()` floats and nothing is using them.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr(),
                self.pointer().cast::<f32>(),
                values.len(),
            )
        }
        Ok(())
    }
}

impl Gpu {
    pub fn new() -> Result<Self, String> {
        let mut error = [0u8; 2048];
        // SAFETY: SHADER is NUL terminated and `error` is writable for its length.
        let raw = unsafe {
            clef_head_new(
                SHADER.as_ptr().cast(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        NonNull::new(raw)
            .map(|p| Self(Arc::new(Handle(p))))
            .ok_or_else(|| metal_error(&error))
    }

    pub(super) fn alloc(&self, rows: usize, cols: usize, dtype: Dtype) -> Result<Tensor, String> {
        let bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(dtype.bytes()));
        let bytes = bytes.filter(|_| u32::try_from(rows).is_ok() && u32::try_from(cols).is_ok());
        let bytes = bytes.ok_or("decision head tensor is too large")?;
        // SAFETY: a live GPU handle.
        let raw = unsafe { clef_head_buffer(self.0.0.as_ptr(), bytes) };
        let buffer = NonNull::new(raw).ok_or("out of GPU memory in the decision head")?;
        Ok(Tensor {
            buffer: Arc::new(Handle(buffer)),
            offset: 0,
            rows,
            cols,
            stride: cols,
            dtype,
        })
    }
    pub fn run(&self) -> Result<Run, String> {
        // SAFETY: a live GPU handle.
        let raw = unsafe { clef_head_begin(self.0.0.as_ptr()) };
        let raw = NonNull::new(raw).ok_or("could not start a Metal command buffer")?;
        Ok(Run {
            gpu: self.clone(),
            raw: Some(raw),
        })
    }
}

pub(crate) struct Run {
    pub(super) gpu: Gpu,
    raw: Option<NonNull<c_void>>,
}

impl Drop for Run {
    fn drop(&mut self) {
        // An abandoned run is still ended properly: Metal asserts on an open encoder.
        if let Some(raw) = self.raw.take() {
            let mut error = [0u8; 256];
            // SAFETY: the run is live and released by this call.
            unsafe { clef_head_finish(raw.as_ptr(), error.as_mut_ptr().cast(), error.len()) };
        }
    }
}

impl Run {
    pub(super) fn dispatch(
        &mut self,
        kernel: Kernel,
        tensors: &[&Tensor],
        params: Params,
        grid: [usize; 2],
        group: u32,
    ) {
        if grid[0] == 0 || grid[1] == 0 {
            return;
        }
        let buffers: Vec<_> = tensors.iter().map(|t| t.buffer.0.as_ptr()).collect();
        let offsets: Vec<_> = tensors.iter().map(|t| t.byte_offset()).collect();
        let grid = [grid[0] as u32, grid[1] as u32];
        let raw = self.raw.expect("run already finished");
        // SAFETY: the arrays have `tensors.len()` entries and the command buffer keeps the
        // buffers alive until it has run.
        unsafe {
            clef_head_dispatch(
                raw.as_ptr(),
                kernel as u32,
                buffers.as_ptr(),
                offsets.as_ptr(),
                buffers.len() as u32,
                &params,
                size_of::<Params>(),
                grid.as_ptr(),
                group,
            );
        }
    }

    pub fn finish(mut self) -> Result<(), String> {
        let raw = self.raw.take().expect("run already finished");
        let mut error = [0u8; 1024];
        // SAFETY: the run is live and released by this call.
        let ok = unsafe { clef_head_finish(raw.as_ptr(), error.as_mut_ptr().cast(), error.len()) };
        if ok {
            Ok(())
        } else {
            Err(format!("decision head on the GPU: {}", metal_error(&error)))
        }
    }
}
impl Tensor {
    pub(super) fn write_weights(&self, bytes: &[u8]) -> Result<(), String> {
        // SAFETY: the new buffer holds exactly the supplied number of bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.pointer(), bytes.len()) }
        Ok(())
    }
}
