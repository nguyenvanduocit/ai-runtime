//! Device 0 through NVIDIA CUDA Rust. All work is ordered on one stream.
use cuda_core::{
    CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer, IntoResult, memory, sys,
};
use std::{cell::RefCell, collections::HashMap, ffi::c_void, sync::Arc};

pub type Result<T> = std::result::Result<T, String>;

pub(crate) fn err(e: cuda_core::DriverError) -> String {
    format!("CUDA: {e:?}")
}

/// A device allocation. Offsets and lengths are in bytes.
pub struct Buffer(DeviceBuffer<u8>);

impl Buffer {
    pub fn ptr(&self) -> u64 {
        self.0.cu_deviceptr()
    }
}

/// Recorded launches that replay as one.
pub struct Graph {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    context: Arc<CudaContext>,
}

impl Drop for Graph {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() {
            // SAFETY: both handles are owned. The driver keeps a graph that still runs.
            unsafe {
                sys::cuGraphExecDestroy(self.exec);
                sys::cuGraphDestroy(self.graph);
            }
        }
    }
}

pub struct Gpu {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    kernels: RefCell<HashMap<&'static str, CudaFunction>>,
}

// CUDA copies the argument values during the launch, so temporaries may be borrowed.
macro_rules! launch {
    ($gpu:expr, $name:expr, $grid:expr, $threads:expr, $($arg:expr),+ $(,)?) => {
        $gpu.launch($name, $grid, $threads, &mut [$(std::ptr::from_ref(&$arg).cast_mut().cast()),+])
    };
}
pub(crate) use launch;

impl Gpu {
    pub fn new() -> Result<Self> {
        let context = CudaContext::new(0).map_err(err)?;
        let module = context
            .load_module_from_ptx_src(include_str!(concat!(env!("OUT_DIR"), "/vieneu.ptx")))
            .map_err(err)?;
        Ok(Self {
            // The default stream cannot record.
            stream: context.new_stream().map_err(err)?,
            module,
            kernels: RefCell::default(),
        })
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buffer> {
        // SAFETY: zeroed on the same stream before any other use.
        let mut buffer =
            unsafe { DeviceBuffer::<u8>::uninitialized_async(&self.stream, bytes) }.map_err(err)?;
        buffer.zero_async(&self.stream).map_err(err)?;
        Ok(Buffer(buffer))
    }

    /// Waits for the queued work and for the copy.
    pub fn write<T: bytemuck::Pod>(&self, to: &Buffer, offset: usize, data: &[T]) -> Result<()> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        assert!(offset <= to.0.len() && bytes.len() <= to.0.len() - offset);
        self.wait()?;
        // SAFETY: the range is inside the allocation and the source outlives a synchronous copy.
        unsafe { memory::memcpy_htod_sync(to.ptr() + offset as u64, bytes.as_ptr(), bytes.len()) }
            .map_err(err)
    }

    /// Waits for the queued work, then copies.
    pub fn read<T: bytemuck::Pod>(
        &self,
        from: &Buffer,
        offset: usize,
        data: &mut [T],
    ) -> Result<()> {
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(data);
        assert!(offset <= from.0.len() && bytes.len() <= from.0.len() - offset);
        self.wait()?;
        // SAFETY: as above, with a live and unique destination.
        unsafe {
            IntoResult::result(sys::cuMemcpyDtoH_v2(
                bytes.as_mut_ptr().cast(),
                from.ptr() + offset as u64,
                bytes.len(),
            ))
        }
        .map_err(err)
    }

    /// Records what `work` launches instead of running it. Buffers must outlive the graph.
    pub fn record(&self, work: impl FnOnce() -> Result<()>) -> Result<Graph> {
        self.wait()?;
        // SAFETY: every begun capture is ended, and each handle is freed once.
        unsafe {
            self.stream
                .begin_capture(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(err)?;
            let done = work();
            let graph = self.stream.end_capture().map_err(err);
            done?;
            let graph = graph?;
            let mut exec = std::ptr::null_mut();
            let made = IntoResult::result(sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0));
            if let Err(e) = made {
                sys::cuGraphDestroy(graph);
                return Err(err(e));
            }
            let context = self.stream.context().clone();
            let graph = Graph {
                graph,
                exec,
                context,
            };
            IntoResult::result(sys::cuGraphUpload(graph.exec, self.stream.cu_stream()))
                .map_err(err)?;
            Ok(graph)
        }
    }

    pub fn replay(&self, graph: &Graph) -> Result<()> {
        self.stream.context().bind_to_thread().map_err(err)?;
        // SAFETY: the graph was made on this stream and its buffers are alive.
        unsafe { IntoResult::result(sys::cuGraphLaunch(graph.exec, self.stream.cu_stream())) }
            .map_err(err)
    }

    pub fn wait(&self) -> Result<()> {
        self.stream.synchronize().map_err(err)
    }

    /// # Safety
    /// The arguments must have the types in kernels.cu and point to large enough live buffers.
    pub unsafe fn launch(
        &self,
        name: &'static str,
        grid: (usize, usize),
        threads: u32,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        let mut kernels = self.kernels.borrow_mut();
        if !kernels.contains_key(name) {
            let kernel = self.module.load_function(name).map_err(err)?;
            kernels.insert(name, kernel);
        }
        let grid = (grid.0 as u32, grid.1 as u32, 1);
        // SAFETY: the caller guarantees the arguments. The driver checks the shape.
        unsafe {
            cuda_core::launch_kernel_on_stream(
                &kernels[name],
                grid,
                (threads, 1, 1),
                0,
                &self.stream,
                args,
            )
        }
        .map_err(|e| format!("{name}: {e:?}"))
    }
}
