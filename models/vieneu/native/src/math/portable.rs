//! The same work on the CPU alone, with the kernels in [`crate::cpu`].
use super::{GemmShape, Weights, holds};
use crate::cpu::{Cpu, cores, float, int8, pool::Pool};

/// What the model computes with: the features of this processor and the helper threads.
pub struct Compute {
    cpu: Cpu,
    pool: Pool,
}

/// Products smaller than this many multiplications stay on the calling thread: handing
/// them out costs more than it saves.
const SHARED: usize = 200_000;
/// Pieces per thread, so that a fast core can take more of them than a slow one.
const PIECES: usize = 4;

#[derive(Default)]
pub struct GemmScratch([Vec<f32>; 2]);
impl GemmScratch {
    pub fn reserve(&mut self, values: usize) {
        for v in &mut self.0 {
            super::ensure(v, values);
        }
    }
}
#[derive(Default)]
pub struct IntScratch(Vec<i8>);
impl IntScratch {
    pub fn reserve(&mut self, values: usize) {
        super::ensure(&mut self.0, values);
    }
}

pub fn supported() -> bool {
    // On a Mac the minimum stays the M4, whichever way the model runs.
    if cfg!(target_os = "macos") {
        cfg!(target_arch = "aarch64") && Cpu::detect().level().name() == "sme2"
    } else {
        true
    }
}

/// Pointers handed to helper threads, which write separate parts.
#[derive(Clone, Copy)]
struct Shared<T>(*mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}
impl<T> Shared<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

impl Compute {
    /// `threads` of 0 takes the fast cores of this device.
    pub fn new(threads: usize) -> Self {
        let threads = match threads {
            0 => cores::default_threads(),
            n => n.min(64),
        };
        Self::with(Cpu::from_env(), threads)
    }
    pub fn with(cpu: Cpu, threads: usize) -> Self {
        Self {
            cpu,
            // The generator and the decoder are two of the threads.
            pool: Pool::new(threads.saturating_sub(2), prioritize),
        }
    }
    /// Calls `f` on ranges that cover `0..count` in units of `step`.
    fn split(&self, count: usize, step: usize, f: impl Fn(std::ops::Range<usize>) + Sync) {
        let units = count.div_ceil(step);
        let pieces = units.min(self.pool.threads() * PIECES);
        if pieces <= 1 || self.pool.threads() == 1 {
            return f(0..count);
        }
        self.pool.run(pieces, &|i| {
            let at = |i: usize| (units * i / pieces * step).min(count);
            f(at(i)..at(i + 1))
        });
    }

    pub(super) fn gemm(
        &self,
        x: &[f32],
        w: &[f32],
        y: &mut [f32],
        s: GemmShape,
        scratch: &mut GemmScratch,
    ) {
        let shape = float::Shape {
            m: s.m,
            n: s.n,
            k: s.k,
        };
        let product = float::Product::new(
            self.cpu,
            x,
            s.ldx,
            w,
            s.ldw,
            s.transposed,
            shape,
            &mut scratch.0,
        );
        assert!(holds(y.len(), s.m, s.ldy, s.n) && s.ldy >= s.n);
        let out = Shared(y.as_mut_ptr());
        // SAFETY: y holds m rows, and each range of rows is computed once.
        let run = |rows| unsafe { product.rows(out.get(), s.ldy, rows) };
        if product.divisible() && s.m * s.n * s.k >= SHARED {
            self.split(s.m, product.row_step(), run);
        } else {
            run(0..s.m);
        }
    }
    /// The softmax of `(x - largest) * scale`, in place.
    pub fn softmax(&self, x: &mut [f32], scale: f32) {
        float::softmax(self.cpu, x, scale)
    }
    /// Calls `f` for each row, on several threads when the rows are long enough to pay.
    pub fn each_row(&self, rows: &mut [f32], width: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
        let count = rows.len() / width;
        let out = Shared(rows.as_mut_ptr());
        let run = |range: std::ops::Range<usize>| {
            for i in range {
                // SAFETY: each row is inside the slice and handed out once.
                let row =
                    unsafe { std::slice::from_raw_parts_mut(out.get().add(i * width), width) };
                f(i, row)
            }
        };
        if rows.len() >= 16_384 {
            self.split(count, 1, run);
        } else {
            run(0..count);
        }
    }
    pub fn gelu(&self, x: &mut [f32]) {
        let len = x.len();
        let out = Shared(x.as_mut_ptr());
        let run = |range: std::ops::Range<usize>| {
            // SAFETY: the ranges are inside the slice and do not overlap.
            let part =
                unsafe { std::slice::from_raw_parts_mut(out.get().add(range.start), range.len()) };
            float::gelu(self.cpu, part)
        };
        if len >= 32_768 {
            self.split(len, 4096, run);
        } else {
            run(0..len);
        }
    }
    pub fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut Vec<f32>) {
        float::swiglu(self.cpu, gate, up, out)
    }
    /// The mean, if `center`, and the variance of a row.
    pub fn moments(&self, row: &[f32], center: bool) -> (f32, f32) {
        float::moments(self.cpu, row, center)
    }
    pub fn range(&self, x: &[f32]) -> (f32, f32) {
        float::range(self.cpu, x)
    }
    pub fn quantize(&self, x: &[f32], step: f32, zp: i32, out: &mut Vec<i8>) {
        float::quantize(self.cpu, x, step, zp, out)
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
        float::dequantize(self.cpu, raw, scale, sum, step, zp, out)
    }
    /// Exact integer products of `m` rows of activations with all outputs.
    pub(super) fn products(
        &self,
        x: &[i8],
        weights: &Stored,
        sum: &[i32],
        m: usize,
        out: &mut [i32],
        scratch: &mut IntScratch,
    ) {
        let n = out.len() / m;
        assert!(out.len() == m * n);
        let rows = int8::Rows::new(self.cpu, x, m, &mut scratch.0);
        let y = Shared(out.as_mut_ptr());
        // SAFETY: out has m rows of n columns, and each column is computed once.
        let run =
            |cols| unsafe { int8::columns(self.cpu, &rows, weights.w, sum, y.get(), n, cols) };
        // The cores of a cluster share one matrix unit.
        if !int8::matrix_unit(self.cpu, m) && x.len() * n >= SHARED {
            self.split(n, int8::OUTPUTS, run);
        } else {
            run(0..n);
        }
    }
    /// The dot product of `x` with each of the 1024 rows of a BF16 table.
    pub fn project(&self, w: &[u16], x: &[f32], logits: &mut [f32; 1024]) {
        let y = Shared(logits.as_mut_ptr());
        let run = |rows: std::ops::Range<usize>| {
            // SAFETY: the rows are inside the array and handed out once.
            let out =
                unsafe { std::slice::from_raw_parts_mut(y.get().add(rows.start), rows.len()) };
            let w = &w[rows.start * x.len()..rows.end * x.len()];
            #[cfg(target_arch = "aarch64")]
            vieneu_sampler::apple::project_rows(w, x, out);
            #[cfg(target_arch = "x86_64")]
            float::project(self.cpu, w, x, out);
        };
        assert!(w.len() == x.len() * logits.len());
        self.split(logits.len(), 128, run);
    }
}

/// Asks for the fast cores. Elsewhere the scheduler decides by itself.
pub fn prioritize() {
    #[cfg(target_vendor = "apple")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(class: u32, priority: i32) -> i32;
        }
        const USER_INITIATED: u32 = 0x19;
        // SAFETY: changes only the calling thread.
        unsafe { pthread_set_qos_class_self_np(USER_INITIATED, 0) };
    }
}

/// The INT8 weights of one projection, read from the mapped file.
pub(super) struct Stored<'a> {
    w: &'a [i8],
}
impl<'a> Stored<'a> {
    pub fn new(blob: &'a Weights, key: &str, _outputs: usize) -> Self {
        Self {
            w: blob.get(&format!("{key}.w")),
        }
    }
    pub fn len(&self) -> usize {
        self.w.len()
    }
}
