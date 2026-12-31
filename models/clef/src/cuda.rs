//! NVIDIA CUDA Rust owns the context, stream, buffers and PTX module. All work for
//! an engine is ordered on device 0's default stream, including cuBLAS calls.
use cuda_core::{CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer, memory};
use std::{
    cell::RefCell,
    collections::{HashMap, hash_map::Entry},
    ffi::c_void,
    ops::Deref,
    ptr,
    rc::{Rc, Weak},
    sync::Arc,
};

// CUDA copies argument values during launch. Borrow temporaries through the call.
macro_rules! launch {
    ($dev:expr, $name:expr, $grid:expr, $threads:expr, $($arg:expr),+ $(,)?) => {
        $dev.launch($name,$grid,$threads,&mut [$(std::ptr::from_ref(&$arg).cast_mut().cast()),+])
    };
}
pub(crate) use launch;

// cudaDataType_t tags used by cublasGemmEx.
#[repr(i32)]
#[derive(Clone, Copy)]
pub(crate) enum MatrixType {
    F32 = 0,
    F16 = 2,
}

pub(crate) type Snapshot = Vec<Packed>;
pub(crate) struct Packed(DeviceBuffer<u8>);
/// Backbone states that stay on the GPU, where the head reads them.
pub(crate) struct Hidden(pub Arc<Packed>);

impl Hidden {
    /// How many values there are.
    pub fn len(&self) -> usize {
        self.0.bytes() / 4
    }
}

pub(crate) struct Projection {
    pub cols: usize,
    pub rows: usize,
    pub ptr: u64,
}

impl Projection {
    pub fn new(cols: usize, rows: usize, data: &Packed) -> Self {
        Self {
            cols,
            rows,
            ptr: data.ptr(),
        }
    }
}

pub(crate) fn err(e: cuda_core::DriverError) -> String {
    format!("CUDA: {e:?}")
}

impl Packed {
    pub fn ptr(&self) -> u64 {
        self.0.cu_deviceptr()
    }
    pub fn bytes(&self) -> usize {
        self.0.len()
    }

    pub fn write(&self, offset: usize, bytes: &[u8]) -> Result<(), String> {
        assert!(offset <= self.bytes() && bytes.len() <= self.bytes() - offset);
        // SAFETY: bounded device range and synchronous copy on the engine thread.
        unsafe { memory::memcpy_htod_sync(self.ptr() + offset as u64, bytes.as_ptr(), bytes.len()) }
            .map_err(err)
    }

    pub fn copy(&self, offset: usize, src: &Self, start: usize, len: usize) -> Result<(), String> {
        assert!(offset <= self.bytes() && len <= self.bytes() - offset);
        assert!(start <= src.bytes() && len <= src.bytes() - start);
        // SAFETY: both allocations and their frees are ordered on the same stream.
        unsafe {
            memory::memcpy_dtod_async(
                self.ptr() + offset as u64,
                src.ptr() + start as u64,
                len,
                ptr::null_mut(),
            )
        }
        .map_err(err)
    }

    pub fn read(&self, offset: usize, dest: &mut [f32]) -> Result<(), String> {
        let len = size_of_val(dest);
        assert!(offset <= self.bytes() && len <= self.bytes() - offset);
        // SAFETY: synchronous download to a live contiguous destination.
        unsafe {
            cuda_core::IntoResult::result(cuda_core::sys::cuMemcpyDtoH_v2(
                dest.as_mut_ptr().cast(),
                self.ptr() + offset as u64,
                len,
            ))
        }
        .map_err(err)
    }
}

unsafe extern "C" {
    fn cublasCreate_v2(handle: *mut *mut c_void) -> i32;
    fn cublasDestroy_v2(handle: *mut c_void) -> i32;
    fn cublasGemmEx(
        handle: *mut c_void,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f32,
        a: u64,
        at: i32,
        lda: i32,
        b: u64,
        bt: i32,
        ldb: i32,
        beta: *const f32,
        c: u64,
        ct: i32,
        ldc: i32,
        compute: i32,
        algo: i32,
    ) -> i32;
}

thread_local! {
    static OPEN: RefCell<Weak<Engine>> = const { RefCell::new(Weak::new()) };
}

/// The GPU of this thread. Head and backbone run on one thread and share one [`Engine`], so the
/// kernels are loaded once and cuBLAS keeps one workspace.
#[derive(Clone)]
pub(crate) struct Device(Rc<Engine>);

impl Deref for Device {
    type Target = Engine;
    fn deref(&self) -> &Engine {
        &self.0
    }
}

impl Device {
    pub fn new() -> Result<Self, String> {
        OPEN.with_borrow_mut(|open| {
            if let Some(engine) = open.upgrade() {
                return Ok(Self(engine));
            }
            let engine = Rc::new(Engine::new()?);
            *open = Rc::downgrade(&engine);
            Ok(Self(engine))
        })
    }
}

pub(crate) struct Engine {
    pub stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    kernels: RefCell<HashMap<&'static str, CudaFunction>>,
    blas: *mut c_void,
    /// How often each kernel ran, and "scratch" for the allocations.
    #[cfg(test)]
    pub launches: RefCell<HashMap<&'static str, usize>>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: each successful create is paired with one destroy.
        unsafe {
            cublasDestroy_v2(self.blas);
        }
    }
}

impl Engine {
    fn new() -> Result<Self, String> {
        let ctx = CudaContext::new(0).map_err(err)?;
        let stream = ctx.default_stream();
        let module = ctx
            .load_module_from_ptx_src(include_str!(concat!(env!("OUT_DIR"), "/clef.ptx")))
            .map_err(err)?;
        let mut blas = ptr::null_mut();
        // SAFETY: context 0 is current, output pointer is writable.
        let status = unsafe { cublasCreate_v2(&mut blas) };
        if status != 0 {
            return Err(format!("cublasCreate: {status}"));
        }
        Ok(Self {
            stream,
            module,
            blas,
            kernels: RefCell::default(),
            #[cfg(test)]
            launches: RefCell::default(),
        })
    }

    /// The caller must initialize every region on this stream before reading it.
    pub unsafe fn scratch(&self, bytes: usize) -> Result<Packed, String> {
        #[cfg(test)]
        {
            *self.launches.borrow_mut().entry("scratch").or_default() += 1;
        }
        unsafe { DeviceBuffer::<u8>::uninitialized_async(&self.stream, bytes) }
            .map(Packed)
            .map_err(err)
    }

    pub fn alloc(&self, bytes: usize) -> Result<Packed, String> {
        // SAFETY: zeroed on the allocation stream before returning.
        let mut b = unsafe { self.scratch(bytes)? };
        b.0.zero_async(&self.stream).map_err(err)?;
        Ok(b)
    }

    pub fn pack_plain(&self, data: &[u8]) -> Result<Packed, String> {
        // SAFETY: the entire allocation is written before it can be read.
        let b = unsafe { self.scratch(data.len())? };
        b.write(0, data)?;
        Ok(b)
    }

    pub fn pack_4bit(&self, w: &[u8], scales: &[u8], biases: &[u8]) -> Result<Packed, String> {
        if w.len() != 16 * scales.len() || scales.len() != biases.len() {
            return Err("bad MLX group size".into());
        }
        // SAFETY: the following three writes cover the entire allocation.
        let b = unsafe { self.scratch(w.len() + 2 * scales.len())? };
        b.write(0, w)?;
        b.write(w.len(), scales)?;
        b.write(w.len() + scales.len(), biases)?;
        Ok(b)
    }

    /// Callers supply the exact argument types and allocation sizes in native/cuda.
    pub unsafe fn launch(
        &self,
        name: &'static str,
        grid: (u32, u32),
        threads: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        #[cfg(test)]
        {
            *self.launches.borrow_mut().entry(name).or_default() += 1;
        }
        let mut cache = self.kernels.borrow_mut();
        let function = match cache.entry(name) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(self.module.load_function(name).map_err(err)?),
        };
        unsafe {
            cuda_core::launch_kernel_on_stream(
                function,
                (grid.0, grid.1, 1),
                (threads, 1, 1),
                0,
                &self.stream,
                args,
            )
        }
        .map_err(|e| format!("{name}: {e:?}"))
    }

    /// Whether the first `len` FP32 values of `x` are finite. Waits for the GPU.
    pub fn all_finite(&self, x: &Packed, len: usize) -> Result<bool, String> {
        assert!(len <= x.bytes() / 4 && len <= u32::MAX as usize);
        if len == 0 {
            return Ok(true);
        }
        let found = self.alloc(4)?;
        let len = len as u32;
        // SAFETY: the kernel reads `len` values of `x` and writes one word.
        unsafe {
            let grid = (len.div_ceil(256), 1);
            launch!(
                self,
                "find_non_finite",
                grid,
                256,
                x.ptr(),
                found.ptr(),
                len
            )?;
        }
        let mut word = [0f32];
        found.read(0, &mut word)?;
        Ok(word[0].to_bits() == 0)
    }

    /// Row-major Y = X W^T with FP32 accumulation and output.
    pub unsafe fn project(
        &self,
        x: u64,
        w: u64,
        y: u64,
        (m, n, k): (u32, u32, u32),
        dtype: MatrixType,
    ) -> Result<(), String> {
        let input = dtype as i32;
        const COMPUTE_32F: i32 = 68;
        let (m, n, k) = (m as i32, n as i32, k as i32);
        // cuBLAS sees the transposed row-major output, with W as the left operand.
        let status = unsafe {
            cublasGemmEx(
                self.blas,
                1,
                0,
                n,
                m,
                k,
                &1.,
                w,
                input,
                k,
                x,
                input,
                k,
                &0.,
                y,
                MatrixType::F32 as i32,
                n,
                COMPUTE_32F,
                -1,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(format!("cublasGemmEx {m}x{k}x{n}: {status}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_has_one_engine() {
        let (head, backbone) = (Device::new().unwrap(), Device::new().unwrap());
        assert!(Rc::ptr_eq(&head.0, &backbone.0));
        // It outlives either user, and the next one after both gets a working engine again.
        drop(head);
        assert!(Rc::ptr_eq(&backbone.0, &Device::new().unwrap().0));
        drop(backbone);
        assert!(OPEN.with_borrow(|open| open.upgrade().is_none()));
        let mut value = [0.; 2];
        let data = [0u8, 0, 128, 63, 0, 0, 0, 64];
        Device::new()
            .unwrap()
            .pack_plain(&data)
            .unwrap()
            .read(0, &mut value)
            .unwrap();
        assert_eq!(value, [1., 2.]);
    }

    #[test]
    fn finds_values_that_are_not_finite() {
        let gpu = Device::new().unwrap();
        for len in [1usize, 255, 256, 257, 5000] {
            // One more value than is looked at, and that one is bad.
            let mut values = [f32::MAX, -f32::MAX, 1e-45, 0., -0.].repeat(1001);
            values[len] = f32::NAN;
            let finite = |values: &[f32]| {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.all_finite(&gpu.pack_plain(&bytes).unwrap(), len)
                    .unwrap()
            };
            assert!(finite(&values), "{len}");
            for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for at in [0, len / 2, len - 1] {
                    let mut values = values.clone();
                    values[at] = bad;
                    assert!(!finite(&values), "{bad} at {at} of {len}");
                }
            }
        }
    }
}
