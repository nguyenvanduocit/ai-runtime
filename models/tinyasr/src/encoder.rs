//! Upload the immutable program once. One synchronous command buffer per
//! Zapformer pass, with the original embedding retained on every failure.
use std::{
    ffi::{CString, c_char, c_void},
    ptr::NonNull,
    sync::Mutex,
};
use tinyasr::graph::{Buffer, Graph, Grid, MAX_ROWS};

#[repr(C)]
struct Dispatch {
    ds: u32,
    grid: u32,
    width: u32,
    threads: u32,
    count: u32,
    slots: [u32; 6],
    dims: [u32; 4],
    factors: [f32; 4],
}

unsafe extern "C" {
    fn encoder_open(source: *const c_char) -> *mut c_void;
    fn encoder_free(handle: *mut c_void);
    fn encoder_buffer(handle: *mut c_void, data: *const c_void, len: usize) -> i32;
    fn encoder_step(handle: *mut c_void, name: *const c_char, step: *const Dispatch) -> i32;
    fn encoder_run(
        handle: *mut c_void,
        features: *mut f32,
        rows: usize,
        chunk: u32,
        left: u32,
    ) -> i32;
}

struct Encoder(NonNull<c_void>);
// SAFETY: Metal objects are transferable and the mutex serializes scratch reuse.
unsafe impl Send for Encoder {}
impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: release the retained context exactly once.
        unsafe { encoder_free(self.0.as_ptr()) }
    }
}
impl Encoder {
    fn open(graph: Graph<'_>) -> Result<Self, String> {
        let src = CString::new(include_str!("../native/metal/encoder.metal")).unwrap();
        // SAFETY: synchronous UTF-8 copy. All pointers below are copied at upload.
        let gpu = Self(
            NonNull::new(unsafe { encoder_open(src.as_ptr()) })
                .ok_or("Cannot compile Metal encoder")?,
        );
        let handle = gpu.0.as_ptr();
        for buffer in graph.buffers {
            let (data, size) = match &buffer {
                Buffer::Temp(n) => (std::ptr::null(), n * 4),
                Buffer::Codes(v) => (v.as_ptr().cast(), v.len()),
                Buffer::Values(v) => (v.as_ptr().cast(), size_of_val(*v)),
                Buffer::Relative(v) => (v.as_ptr().cast(), v.len() * 4),
            };
            // SAFETY: size is the size in bytes of the live slice, or row size for null.
            if unsafe { encoder_buffer(handle, data, size) } == 0 {
                return Err("Metal encoder weight upload failed".into());
            }
        }
        for op in graph.steps {
            let (grid, width, threads) = match op.grid {
                Grid::Elements(n) => (0, n, 128),
                Grid::Groups(g, t) => (1, g, t),
                Grid::Matmul => (2, 0, 128),
                Grid::Channels(n) => (3, n * 32, 128),
            };
            let mut desc = Dispatch {
                ds: op.ds as u32,
                grid,
                width: width as u32,
                threads: threads as u32,
                count: op.buffers.len() as u32,
                slots: [0; 6],
                dims: op.dims,
                factors: op.factors,
            };
            for (slot, b) in desc.slots.iter_mut().zip(op.buffers) {
                *slot = b as u32;
            }
            let name = CString::new(op.name).unwrap();
            // SAFETY: ZapStep has the same C layout, and both inputs remain live through the call.
            if unsafe { encoder_step(handle, name.as_ptr(), &desc) } == 0 {
                return Err(format!("Cannot install Metal operation {}", op.name));
            }
        }
        Ok(gpu)
    }
    fn run(&mut self, x: &mut [f32], chunk: usize, left: usize) -> bool {
        let rows = x.len() / 256;
        if rows > MAX_ROWS || !rows.is_multiple_of(4) || rows * 256 != x.len() {
            return false;
        }
        // SAFETY: the native function consumes exactly rows*256 floats and
        // waits for completion before copying back a fully validated result.
        unsafe {
            encoder_run(
                self.0.as_ptr(),
                x.as_mut_ptr(),
                rows,
                chunk as u32,
                left as u32,
            ) != 0
        }
    }
}

pub fn install(models: &mut tinyasr::Models) -> Result<(), String> {
    let state = Mutex::new(Some(Encoder::open(models.encoder_graph()?)?));
    let reported = std::sync::atomic::AtomicBool::new(false);
    models
        .set_encoder_backend(Box::new(move |features, chunk, left| {
            let mut guard = state.lock().unwrap();
            let Some(gpu) = guard.as_mut() else {
                return false;
            };
            if features.len() / 256 > MAX_ROWS {
                eprintln!(
                    "Metal encoder window exceeds {MAX_ROWS} rows, using CPU for this window"
                );
                return false;
            }
            if !gpu.run(features, chunk, left) {
                eprintln!("Metal encoder prediction failed, switching to CPU");
                *guard = None;
                return false;
            }
            if !reported.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::note("Metal encoder completed 23/23 Zapformer layers");
            }
            true
        }))
        .map_err(str::to_owned)
}
