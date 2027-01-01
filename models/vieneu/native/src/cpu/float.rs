//! Float kernels: matrix multiply for the MOSS decoder, the exponential and error
//! functions, and the loops around the INT8 products.
// Kernels take the operands and the shape of a product as plain arguments.
#![allow(clippy::too_many_arguments)]
use super::{Cpu, Level};
use std::ops::Range;

/// Compiles the body once for the plain processor and again for each wider instruction set,
/// so the compiler can vectorize it for the one that runs. ARM needs only the plain one.
use crate::math::holds;

macro_rules! wide {
    ($cpu:expr, ($($p:ident: $t:ty = $a:expr),*) $(-> $r:ty)? $body:block) => {{
        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        fn plain($($p: $t),*) $(-> $r)? $body
        #[cfg(target_arch = "x86_64")]
        {
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn avx2($($p: $t),*) $(-> $r)? {
                plain($($p),*)
            }
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl")]
            unsafe fn avx512($($p: $t),*) $(-> $r)? {
                plain($($p),*)
            }
            // SAFETY: a `Cpu` only names levels that are present.
            match $cpu.level() {
                Level::Sse2 => plain($($a),*),
                Level::Avx2 | Level::AvxVnni => unsafe { avx2($($a),*) },
                Level::Avx512 => unsafe { avx512($($a),*) },
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _: Cpu = $cpu;
            plain($($a),*)
        }
    }};
}

/// Vectors of floats of one instruction set.
trait Simd {
    type V: Copy;
    const LANES: usize;
    unsafe fn zero() -> Self::V;
    unsafe fn load(p: *const f32) -> Self::V;
    unsafe fn splat(p: *const f32) -> Self::V;
    /// `acc + a * b`
    unsafe fn fma(acc: Self::V, a: Self::V, b: Self::V) -> Self::V;
    unsafe fn store(p: *mut f32, v: Self::V);
    /// `MR` rows of `a` against `NV` vectors of columns of `b`, whose groups of columns are
    /// `stride` apart. Each value of `a` is broadcast, which x86 does as it loads.
    #[inline(always)]
    unsafe fn tile<const MR: usize, const NV: usize>(
        a: *const f32,
        lda: usize,
        b: *const f32,
        stride: usize,
        c: *mut f32,
        ldc: usize,
        k: usize,
        cols: usize,
    ) where
        Self: Sized,
    {
        // SAFETY: the caller's shapes.
        unsafe {
            let mut acc = [[Self::zero(); NV]; MR];
            for l in 0..k {
                let mut w = [Self::zero(); NV];
                for (v, w) in w.iter_mut().enumerate() {
                    *w = Self::load(b.add(l * stride + v * Self::LANES));
                }
                for (i, acc) in acc.iter_mut().enumerate() {
                    let x = Self::splat(a.add(i * lda + l));
                    for (acc, &w) in acc.iter_mut().zip(&w) {
                        *acc = Self::fma(*acc, x, w);
                    }
                }
            }
            put::<Self, MR, NV>(&acc, c, ldc, cols);
        }
    }
}

macro_rules! simd {
    ($name:ident, $v:ty, $lanes:literal, $zero:expr, |$p:ident| $load:expr, $splat:expr,
     |$acc:ident, $a:ident, $b:ident| $fma:expr, |$to:ident, $from:ident| $store:expr
     $(, tile = $tile:ident)?) => {
        struct $name;
        impl Simd for $name {
            type V = $v;
            const LANES: usize = $lanes;
            #[inline(always)]
            unsafe fn zero() -> $v {
                unsafe { $zero }
            }
            #[inline(always)]
            unsafe fn load($p: *const f32) -> $v {
                unsafe { $load }
            }
            #[inline(always)]
            unsafe fn splat($p: *const f32) -> $v {
                unsafe { $splat }
            }
            #[inline(always)]
            unsafe fn fma($acc: $v, $a: $v, $b: $v) -> $v {
                unsafe { $fma }
            }
            #[inline(always)]
            unsafe fn store($to: *mut f32, $from: $v) {
                unsafe { $store }
            }
            $(
                #[inline(always)]
                unsafe fn tile<const MR: usize, const NV: usize>(
                    a: *const f32,
                    lda: usize,
                    b: *const f32,
                    stride: usize,
                    c: *mut f32,
                    ldc: usize,
                    k: usize,
                    cols: usize,
                ) {
                    // SAFETY: the caller's shapes.
                    unsafe { $tile::<MR, NV>(a, lda, b, stride, c, ldc, k, cols) }
                }
            )?
        }
    };
}

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
simd!(
    Neon,
    float32x4_t,
    4,
    vdupq_n_f32(0.),
    |p| vld1q_f32(p),
    vld1q_dup_f32(p),
    |acc, a, b| vfmaq_f32(acc, a, b),
    |to, from| vst1q_f32(to, from),
    tile = lane_tile
);
#[cfg(target_arch = "x86_64")]
simd!(
    Sse,
    __m128,
    4,
    _mm_setzero_ps(),
    |p| _mm_loadu_ps(p),
    _mm_set1_ps(*p),
    |acc, a, b| _mm_add_ps(acc, _mm_mul_ps(a, b)),
    |to, from| _mm_storeu_ps(to, from)
);
#[cfg(target_arch = "x86_64")]
simd!(
    Avx2,
    __m256,
    8,
    _mm256_setzero_ps(),
    |p| _mm256_loadu_ps(p),
    _mm256_set1_ps(*p),
    |acc, a, b| _mm256_fmadd_ps(a, b, acc),
    |to, from| _mm256_storeu_ps(to, from)
);
#[cfg(target_arch = "x86_64")]
simd!(
    Avx512,
    __m512,
    16,
    _mm512_setzero_ps(),
    |p| _mm512_loadu_ps(p),
    _mm512_set1_ps(*p),
    |acc, a, b| _mm512_fmadd_ps(a, b, acc),
    |to, from| _mm512_storeu_ps(to, from)
);

/// The shape of one matrix product `c[m][n] = a[m][k] * b[k][n]`.
#[derive(Clone, Copy)]
pub struct Shape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// The NEON tile. Four values of each row of `a` share one load and are picked by lane,
/// which is about 1.3 times faster than broadcasting them one at a time.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn lane_tile<const MR: usize, const NV: usize>(
    a: *const f32,
    lda: usize,
    b: *const f32,
    stride: usize,
    c: *mut f32,
    ldc: usize,
    k: usize,
    cols: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.); NV]; MR];
        let whole = k - k % 4;
        for l in (0..whole).step_by(4) {
            let mut x = [vdupq_n_f32(0.); MR];
            for (i, x) in x.iter_mut().enumerate() {
                *x = vld1q_f32(a.add(i * lda + l));
            }
            macro_rules! lane {
                ($lane:literal) => {
                    for v in 0..NV {
                        let w = vld1q_f32(b.add((l + $lane) * stride + v * 4));
                        for (acc, &x) in acc.iter_mut().zip(&x) {
                            acc[v] = vfmaq_laneq_f32::<$lane>(acc[v], w, x);
                        }
                    }
                };
            }
            lane!(0);
            lane!(1);
            lane!(2);
            lane!(3);
        }
        for l in whole..k {
            for v in 0..NV {
                let w = vld1q_f32(b.add(l * stride + v * 4));
                for (i, acc) in acc.iter_mut().enumerate() {
                    acc[v] = vfmaq_n_f32(acc[v], w, *a.add(i * lda + l));
                }
            }
        }
        put::<Neon, MR, NV>(&acc, c, ldc, cols);
    }
}

/// Writes a tile's sums to `cols` columns of `MR` rows.
#[inline(always)]
unsafe fn put<S: Simd, const MR: usize, const NV: usize>(
    acc: &[[S::V; NV]; MR],
    c: *mut f32,
    ldc: usize,
    cols: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe {
        for (i, acc) in acc.iter().enumerate() {
            let row = c.add(i * ldc);
            if cols == NV * S::LANES {
                for (v, &acc) in acc.iter().enumerate() {
                    S::store(row.add(v * S::LANES), acc);
                }
            } else {
                let mut all = [0f32; 64];
                for (v, &acc) in acc.iter().enumerate() {
                    S::store(all.as_mut_ptr().add(v * S::LANES), acc);
                }
                std::ptr::copy_nonoverlapping(all.as_ptr(), row, cols);
            }
        }
    }
}

/// Where the groups of columns of `b` are.
#[derive(Clone, Copy)]
struct Panels {
    at: *const f32,
    /// Floats from one group to the next one.
    stride: usize,
    /// Floats from the first column of one block of columns to the next one's.
    step: usize,
}

/// All blocks of columns for the rows in `rows`, `MR` rows at a time.
#[inline(always)]
unsafe fn tiles<S: Simd, const MR: usize, const NV: usize>(
    a: *const f32,
    lda: usize,
    b: Panels,
    c: *mut f32,
    ldc: usize,
    s: Shape,
    rows: Range<usize>,
) {
    let width = NV * S::LANES;
    let mut row = rows.start;
    while row < rows.end {
        let left = rows.end - row;
        for (block, col) in (0..s.n).step_by(width).enumerate() {
            // SAFETY: the caller's shapes. Each block holds k groups of `width` values.
            unsafe {
                let a = a.add(row * lda);
                let panel = b.at.add(block * b.step);
                let c = c.add(row * ldc + col);
                let cols = width.min(s.n - col);
                macro_rules! rows {
                    ($n:literal) => {
                        S::tile::<$n, NV>(a, lda, panel, b.stride, c, ldc, s.k, cols)
                    };
                }
                match left.min(MR) {
                    1 => rows!(1),
                    2 => rows!(2),
                    3 => rows!(3),
                    4 => rows!(4),
                    5 => rows!(5),
                    6 => rows!(6),
                    7 => rows!(7),
                    _ => rows!(8),
                }
            }
        }
        row += left.min(MR);
    }
}

/// `c[i][j]` as the dot product of row i of `a` and row j of `b`, for the few rows of `a`
/// of one attention query. Nothing is rearranged, which would cost as much as the product.
#[inline(always)]
unsafe fn dots<S: Simd>(
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    s: Shape,
    rows: Range<usize>,
) {
    let whole = s.k - s.k % S::LANES;
    // Four rows of `b` at a time keep the adders busy.
    #[inline(always)]
    unsafe fn group<S: Simd, const N: usize>(
        a: *const f32,
        b: *const f32,
        ldb: usize,
        out: *mut f32,
        k: usize,
        whole: usize,
    ) {
        // SAFETY: the caller's shapes.
        unsafe {
            let mut acc = [S::zero(); N];
            for l in (0..whole).step_by(S::LANES) {
                let x = S::load(a.add(l));
                for (j, acc) in acc.iter_mut().enumerate() {
                    *acc = S::fma(*acc, x, S::load(b.add(j * ldb + l)));
                }
            }
            for (j, acc) in acc.into_iter().enumerate() {
                let mut lanes = [0f32; 16];
                S::store(lanes.as_mut_ptr(), acc);
                let mut sum = lanes.iter().take(S::LANES).sum::<f32>();
                for l in whole..k {
                    sum += *a.add(l) * *b.add(j * ldb + l);
                }
                *out.add(j) = sum;
            }
        }
    }
    for i in rows {
        // SAFETY: the caller's shapes.
        unsafe {
            let (a, c) = (a.add(i * lda), c.add(i * ldc));
            let fours = s.n - s.n % 4;
            for j in (0..fours).step_by(4) {
                group::<S, 4>(a, b.add(j * ldb), ldb, c.add(j), s.k, whole);
            }
            for j in fours..s.n {
                group::<S, 1>(a, b.add(j * ldb), ldb, c.add(j), s.k, whole);
            }
        }
    }
}

/// Rows and columns of the tile of each instruction set.
fn tile_size(cpu: Cpu) -> (usize, usize) {
    match cpu.level() {
        #[cfg(target_arch = "aarch64")]
        Level::Sme2 => (super::sme::BLOCK, super::sme::BLOCK),
        #[cfg(target_arch = "aarch64")]
        _ => (5, 16),
        #[cfg(target_arch = "x86_64")]
        Level::Sse2 => (4, 8),
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 | Level::AvxVnni => (6, 16),
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => (8, 32),
    }
}

/// How a product is computed.
enum Plan<'a> {
    /// `b` rearranged into panels as wide as the tile.
    Packed(&'a [f32]),
    /// As `Packed`, and for the matrix unit also `a` in blocks of rows.
    #[cfg(target_arch = "aarch64")]
    Outer(&'a [f32], &'a [f32]),
    /// Few rows: `b` is read where it is, `ldb` apart.
    Direct(*const f32, usize),
    /// Few rows against the transpose of `b`.
    Dots(*const f32, usize),
}

/// A matrix product, ready to be computed in parts.
pub struct Product<'a> {
    cpu: Cpu,
    shape: Shape,
    a: *const f32,
    lda: usize,
    plan: Plan<'a>,
}
// SAFETY: the operands are only read.
unsafe impl Sync for Product<'_> {}

/// Rows of `a` up to which rearranging the operands is not worth it.
const FEW: usize = 4;

impl<'a> Product<'a> {
    /// `a` has `m` rows of `k`, `lda` apart. `b` has `k` rows of `n`, or with `transposed`
    /// `n` rows of `k`, `ldb` apart. Both `scratch` vectors are kept between calls.
    pub fn new(
        mut cpu: Cpu,
        a: &'a [f32],
        lda: usize,
        b: &'a [f32],
        ldb: usize,
        transposed: bool,
        shape: Shape,
        scratch: &'a mut [Vec<f32>; 2],
    ) -> Self {
        let Shape { m, n, k } = shape;
        let (rows, len) = if transposed { (n, k) } else { (k, n) };
        assert!(
            m > 0 && n > 0 && k > 0 && holds(a.len(), m, lda, k) && holds(b.len(), rows, ldb, len)
        );
        // A stride of zero holds any number of rows, so the copies are checked too.
        let size = |rows: usize, tile: usize| {
            rows.div_ceil(tile)
                .checked_mul(tile)
                .and_then(|rows| rows.checked_mul(k))
                .expect("too large a product")
        };
        // The matrix unit does not pay for a few rows, and a thread with matrix state to
        // keep, which Rust never leaves behind, takes NEON too.
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the level says that SME2 is present.
        if cpu.level() == Level::Sme2 && (m <= FEW || unsafe { !super::sme::ready() }) {
            cpu = cpu.capped(Level::Dotprod);
        }
        let _ = &mut cpu;
        let (tile_rows, width) = tile_size(cpu);
        let done = |plan| Self {
            cpu,
            shape,
            a: a.as_ptr(),
            lda,
            plan,
        };
        if m <= FEW {
            if transposed {
                return done(Plan::Dots(b.as_ptr(), ldb));
            }
            if n.is_multiple_of(width) {
                return done(Plan::Direct(b.as_ptr(), ldb));
            }
        }
        let [packed, blocks] = scratch;
        packed.clear();
        packed.resize(size(n, width), 0.);
        for (block, panel) in packed.chunks_exact_mut(width * k).enumerate() {
            let col = block * width;
            let cols = width.min(n - col);
            if transposed {
                for (j, source) in (col..col + cols).enumerate() {
                    for (l, &v) in b[source * ldb..][..k].iter().enumerate() {
                        panel[l * width + j] = v;
                    }
                }
            } else {
                for (l, group) in panel.chunks_exact_mut(width).enumerate() {
                    group[..cols].copy_from_slice(&b[l * ldb + col..][..cols]);
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        if cpu.level() == Level::Sme2 {
            blocks.clear();
            blocks.resize(size(m, tile_rows), 0.);
            for (block, panel) in blocks.chunks_exact_mut(tile_rows * k).enumerate() {
                let row = block * tile_rows;
                for (i, source) in (row..m.min(row + tile_rows)).enumerate() {
                    for (l, &v) in a[source * lda..][..k].iter().enumerate() {
                        panel[l * tile_rows + i] = v;
                    }
                }
            }
            return done(Plan::Outer(packed, blocks));
        }
        let _ = (tile_rows, blocks);
        done(Plan::Packed(packed))
    }
    /// Parts should start at multiples of this.
    pub fn row_step(&self) -> usize {
        match self.plan {
            Plan::Dots(..) => 1,
            _ => tile_size(self.cpu).0,
        }
    }
    /// Whether parts may run on several threads. The cores of a cluster share one matrix
    /// unit, so there is nothing to gain for it.
    pub fn divisible(&self) -> bool {
        #[cfg(target_arch = "aarch64")]
        return !matches!(self.plan, Plan::Outer(..));
        #[cfg(not(target_arch = "aarch64"))]
        true
    }
    /// Writes the rows in `rows` of the result, whose rows are `ldc` apart.
    ///
    /// # Safety
    /// `c` has `m` rows of at least `n` floats, and nothing else touches these meanwhile.
    pub unsafe fn rows(&self, c: *mut f32, ldc: usize, rows: Range<usize>) {
        let s = self.shape;
        assert!(rows.end <= s.m && ldc >= s.n && rows.start.is_multiple_of(self.row_step()));
        let (a, lda) = (self.a, self.lda);
        // SAFETY: the shapes were checked, and the level is present.
        unsafe {
            let width = tile_size(self.cpu).1;
            let panels = match self.plan {
                Plan::Packed(b) => Panels {
                    at: b.as_ptr(),
                    stride: width,
                    step: width * s.k,
                },
                Plan::Direct(b, ldb) => Panels {
                    at: b,
                    stride: ldb,
                    step: width,
                },
                #[cfg(target_arch = "aarch64")]
                Plan::Outer(b, blocks) => {
                    use super::sme::{BLOCK, outer};
                    for row in rows.clone().step_by(BLOCK) {
                        outer(
                            blocks.as_ptr().add(row * s.k),
                            b.as_ptr(),
                            c.add(row * ldc),
                            ldc,
                            BLOCK.min(rows.end - row),
                            s.n,
                            s.k,
                        );
                    }
                    return;
                }
                Plan::Dots(b, ldb) => {
                    match self.cpu.level() {
                        #[cfg(target_arch = "aarch64")]
                        _ => dots::<Neon>(a, lda, b, ldb, c, ldc, s, rows),
                        #[cfg(target_arch = "x86_64")]
                        Level::Sse2 => dots::<Sse>(a, lda, b, ldb, c, ldc, s, rows),
                        #[cfg(target_arch = "x86_64")]
                        _ => {
                            #[target_feature(enable = "avx2,fma")]
                            unsafe fn run(
                                a: *const f32,
                                lda: usize,
                                b: *const f32,
                                ldb: usize,
                                c: *mut f32,
                                ldc: usize,
                                s: Shape,
                                rows: Range<usize>,
                            ) {
                                unsafe { dots::<Avx2>(a, lda, b, ldb, c, ldc, s, rows) }
                            }
                            run(a, lda, b, ldb, c, ldc, s, rows)
                        }
                    }
                    return;
                }
            };
            match self.cpu.level() {
                #[cfg(target_arch = "aarch64")]
                _ => tiles::<Neon, 5, 4>(a, lda, panels, c, ldc, s, rows),
                #[cfg(target_arch = "x86_64")]
                Level::Sse2 => tiles::<Sse, 4, 2>(a, lda, panels, c, ldc, s, rows),
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 | Level::AvxVnni => {
                    #[target_feature(enable = "avx2,fma")]
                    unsafe fn run(
                        a: *const f32,
                        lda: usize,
                        b: Panels,
                        c: *mut f32,
                        ldc: usize,
                        s: Shape,
                        rows: Range<usize>,
                    ) {
                        unsafe { tiles::<Avx2, 6, 2>(a, lda, b, c, ldc, s, rows) }
                    }
                    run(a, lda, panels, c, ldc, s, rows)
                }
                #[cfg(target_arch = "x86_64")]
                Level::Avx512 => {
                    #[target_feature(enable = "avx512f")]
                    unsafe fn run(
                        a: *const f32,
                        lda: usize,
                        b: Panels,
                        c: *mut f32,
                        ldc: usize,
                        s: Shape,
                        rows: Range<usize>,
                    ) {
                        unsafe { tiles::<Avx512, 8, 2>(a, lda, b, c, ldc, s, rows) }
                    }
                    run(a, lda, panels, c, ldc, s, rows)
                }
            }
        }
    }
}

const LANES: usize = 16;

/// `e^x` to about one part in ten million, in operations that vectorize.
#[inline(always)]
fn exp1(x: f32) -> f32 {
    // Adding this rounds to an integer and leaves it in the low bits.
    const ROUND: f32 = 12582912.;
    let x = x.clamp(-87.33, 88.37);
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = (x - n * 0.693_359_4) - n * -2.121_944_4e-4;
    let p = 1.987_569_2e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 0.166_666_55;
    let p = p * r + 0.5;
    let p = p * (r * r) + r + 1.;
    let power = shifted.to_bits().wrapping_sub(ROUND.to_bits());
    p * f32::from_bits(power.wrapping_add(127) << 23)
}

/// The error function as a ratio of polynomials, after Eigen.
#[inline(always)]
fn erf1(x: f32) -> f32 {
    let x = x.clamp(-4., 4.);
    let x2 = x * x;
    let p = -2.726_142_3e-10;
    let p = p * x2 + 2.770_681_4e-8;
    let p = p * x2 - 2.101_024e-6;
    let p = p * x2 - 5.692_506e-5;
    let p = p * x2 - 7.349_906e-4;
    let p = p * x2 - 2.954_6e-3;
    let p = p * x2 - 1.609_603_3e-2;
    let q = -1.456_607_2e-5;
    let q = q * x2 - 2.133_740_6e-4;
    let q = q * x2 - 1.682_827e-3;
    let q = q * x2 - 7.373_329e-3;
    let q = q * x2 - 1.426_473_9e-2;
    x * p / q
}

/// GELU with the exact error function, in place.
pub fn gelu(cpu: Cpu, x: &mut [f32]) {
    wide!(cpu, (x: &mut [f32] = x) {
        for v in x {
            *v *= 0.5 * (1. + erf1(*v * std::f32::consts::FRAC_1_SQRT_2));
        }
    })
}

/// `gate / (1 + e^-gate) * up` for one row.
pub fn swiglu(cpu: Cpu, gate: &[f32], up: &[f32], out: &mut Vec<f32>) {
    let at = out.len();
    out.resize(at + gate.len(), 0.);
    wide!(cpu, (gate: &[f32] = gate, up: &[f32] = up, out: &mut [f32] = &mut out[at..]) {
        for ((out, &g), &u) in out.iter_mut().zip(gate).zip(up) {
            *out = g / (1. + exp1(-g)) * u;
        }
    })
}

/// The softmax of `(x - largest) * scale`, in place.
pub fn softmax(cpu: Cpu, x: &mut [f32], scale: f32) {
    wide!(cpu, (x: &mut [f32] = x, scale: f32 = scale) {
        let (chunks, rest) = x.as_chunks::<LANES>();
        let mut peaks = [f32::NEG_INFINITY; LANES];
        for chunk in chunks {
            for (p, &v) in peaks.iter_mut().zip(chunk) {
                *p = if v > *p { v } else { *p };
            }
        }
        let peak = peaks
            .iter()
            .chain(rest)
            .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let (chunks, rest) = x.as_chunks_mut::<LANES>();
        let mut sums = [0f32; LANES];
        for chunk in chunks {
            for (v, sum) in chunk.iter_mut().zip(&mut sums) {
                *v = exp1((*v - peak) * scale);
                *sum += *v;
            }
        }
        let mut total = sums.iter().sum::<f32>();
        for v in rest {
            *v = exp1((*v - peak) * scale);
            total += *v;
        }
        let inverse = total.recip();
        for v in x {
            *v *= inverse;
        }
    })
}

/// The mean, if `center`, and the variance of a row.
pub fn moments(cpu: Cpu, x: &[f32], center: bool) -> (f32, f32) {
    wide!(cpu, (x: &[f32] = x, center: bool = center) -> (f32, f32) {
        #[inline(always)]
        fn sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
            let (chunks, rest) = x.as_chunks::<LANES>();
            let mut sums = [0f32; LANES];
            for chunk in chunks {
                for (sum, &v) in sums.iter_mut().zip(chunk) {
                    *sum += f(v);
                }
            }
            rest.iter().fold(sums.iter().sum(), |a, &v| a + f(v))
        }
        let n = x.len() as f32;
        let mean = if center { sum(x, |v| v) / n } else { 0. };
        (mean, sum(x, |v| (v - mean) * (v - mean)) / n)
    })
}

/// The smallest and largest of the values and zero.
pub fn range(cpu: Cpu, x: &[f32]) -> (f32, f32) {
    wide!(cpu, (x: &[f32] = x) -> (f32, f32) {
        let (chunks, rest) = x.as_chunks::<LANES>();
        let (mut low, mut high) = ([0f32; LANES], [0f32; LANES]);
        for chunk in chunks {
            for ((l, h), &v) in low.iter_mut().zip(&mut high).zip(chunk) {
                *l = if v < *l { v } else { *l };
                *h = if v > *h { v } else { *h };
            }
        }
        let low = low.iter().chain(rest).fold(0f32, |a, &b| a.min(b));
        let high = high.iter().chain(rest).fold(0f32, |a, &b| a.max(b));
        (low, high)
    })
}

/// Rounds to the nearest integer, ties to even.
#[inline(always)]
fn round(v: f32) -> i32 {
    // x86 before SSE4.1 has no rounding instruction. Adding and taking away 1.5 * 2^23
    // rounds the same way for the values met here, which are a few hundred at most.
    #[cfg(target_arch = "x86_64")]
    let v = (v + 12582912.) - 12582912.;
    #[cfg(not(target_arch = "x86_64"))]
    let v = v.round_ties_even();
    v as i32
}

/// Appends `x` in steps of `step` from the zero point `zp`, saturated to a byte.
pub fn quantize(cpu: Cpu, x: &[f32], step: f32, zp: i32, out: &mut Vec<i8>) {
    let at = out.len();
    out.resize(at + x.len(), 0);
    wide!(cpu, (x: &[f32] = x, step: f32 = step, zp: i32 = zp, out: &mut [i8] = &mut out[at..]) {
        for (q, &v) in out.iter_mut().zip(x) {
            *q = round(v / step).saturating_add(zp).clamp(-128, 127) as i8;
        }
    })
}

/// Turns one row of integer products back into floats.
pub fn dequantize(
    cpu: Cpu,
    raw: &[i32],
    scale: &[f32],
    sum: &[i32],
    step: f32,
    zp: i32,
    out: &mut [f32],
) {
    wide!(cpu, (raw: &[i32] = raw, scale: &[f32] = scale, sum: &[i32] = sum, step: f32 = step,
                zp: i32 = zp, out: &mut [f32] = out) {
        for (((v, t), s), sum) in out.iter_mut().zip(raw).zip(scale).zip(sum) {
            *v = (*t - zp * sum) as f32 * (step * s)
        }
    })
}

/// The dot product of `x` with each row of a BF16 table, `x.len()` values apart.
#[cfg(target_arch = "x86_64")]
pub fn project(cpu: Cpu, w: &[u16], x: &[f32], logits: &mut [f32]) {
    assert!(x.len().is_multiple_of(32) && w.len() == x.len() * logits.len());
    wide!(cpu, (w: &[u16] = w, x: &[f32] = x, logits: &mut [f32] = logits) {
        for (logit, row) in logits.iter_mut().zip(w.chunks_exact(x.len())) {
            let mut acc = [0f32; 32];
            for (w, x) in row.as_chunks::<32>().0.iter().zip(x.as_chunks::<32>().0) {
                for ((acc, &w), &x) in acc.iter_mut().zip(w).zip(x) {
                    *acc += f32::from_bits((w as u32) << 16) * x;
                }
            }
            *logit = acc.iter().sum();
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn erf(x: f64) -> f64;
    }

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s % 2001) as f32 / 1000. - 1.
            })
            .collect()
    }

    #[test]
    fn every_level_multiplies_matrices() {
        let cpu = Cpu::detect();
        // Shapes of the decoder, and sizes around every tile edge. (m, k, n, transposed)
        let mut shapes = vec![
            (6, 128, 512, false),
            (24, 256, 768, false),
            (192, 1024, 256, false),
            (192, 256, 1024, false),
            (192, 64, 1795, true),
            (192, 1795, 64, false),
            (2, 64, 1, true),
            (1, 1, 1, false),
            (1, 64, 997, true),
            (4, 96, 18, true),
            (1, 997, 64, false),
            (3, 18, 96, false),
            (4, 1795, 64, false),
        ];
        for m in [1, 5, 7, 9, 31, 33, 63] {
            for n in [1, 3, 15, 17, 33, 63, 65] {
                shapes.push((m, 23, n, n % 2 == 0));
                shapes.push((m, 23, n, n % 2 != 0));
            }
        }
        for (m, k, n, transposed) in shapes {
            // Rows apart by more than their length, as heads of an attention are.
            let (lda, ldc) = (k + 3, n + 5);
            let ldb = if transposed { k + 2 } else { n + 2 };
            let a = noise((m - 1) * lda + k, 1);
            let b = noise(
                if transposed {
                    (n - 1) * ldb + k
                } else {
                    (k - 1) * ldb + n
                },
                2,
            );
            let mut want = vec![0f64; m * n];
            for i in 0..m {
                for l in 0..k {
                    let x = a[i * lda + l] as f64;
                    for j in 0..n {
                        let at = if transposed { j * ldb + l } else { l * ldb + j };
                        want[i * n + j] += x * b[at] as f64;
                    }
                }
            }
            for level in cpu.available() {
                let cpu = cpu.capped(level);
                let mut scratch = Default::default();
                let shape = Shape { m, n, k };
                let product = Product::new(cpu, &a, lda, &b, ldb, transposed, shape, &mut scratch);
                let mut c = vec![7f32; (m - 1) * ldc + n + 1];
                // In two parts.
                let half = m / 2 / product.row_step() * product.row_step();
                for rows in [half..m, 0..half] {
                    if !rows.is_empty() {
                        // SAFETY: c holds m rows.
                        unsafe { product.rows(c.as_mut_ptr(), ldc, rows) };
                    }
                }
                let limit = 1e-6 * k as f64 + 1e-5;
                for i in 0..m {
                    for j in 0..n {
                        let got = c[i * ldc + j] as f64;
                        assert!(
                            (got - want[i * n + j]).abs() < limit,
                            "{} m={m} k={k} n={n} {transposed} at {i},{j}: {got} {}",
                            level.name(),
                            want[i * n + j]
                        );
                    }
                }
                // Nothing outside the columns of the result.
                for (at, &v) in c.iter().enumerate() {
                    assert!(at % ldc < n || v == 7., "{} wrote at {at}", level.name());
                }
            }
        }
    }

    #[test]
    #[should_panic]
    fn a_stride_that_wraps_around_is_refused() {
        let (a, b) = (noise(4, 1), noise(4, 2));
        let shape = Shape { m: 2, n: 2, k: 2 };
        let mut scratch = Default::default();
        Product::new(
            Cpu::detect(),
            &a,
            usize::MAX,
            &b,
            2,
            false,
            shape,
            &mut scratch,
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a_thread_with_other_vectors_multiplies_without_the_matrix_unit() {
        use crate::cpu::sme::PRETEND;
        let cpu = Cpu::detect();
        if !cpu.has(Level::Sme2) {
            return;
        }
        let shape = Shape {
            m: 24,
            n: 96,
            k: 256,
        };
        let Shape { m, n, k } = shape;
        let (a, b) = (noise(m * k, 1), noise(k * n, 2));
        let run = |pretend| {
            PRETEND.set(pretend);
            let mut scratch = Default::default();
            let product = Product::new(cpu, &a, k, &b, n, false, shape, &mut scratch);
            let mut c = vec![0f32; m * n];
            // SAFETY: c holds m rows of n.
            unsafe { product.rows(c.as_mut_ptr(), n, 0..m) };
            PRETEND.set(None);
            // Only the matrix unit keeps a product to one thread.
            (!product.divisible(), c)
        };
        let ((on_it, want), (still_on_it, got)) = (run(None), run(Some(128)));
        assert!(on_it && !still_on_it);
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() < 3e-4, "{got} {want}");
        }
    }

    #[test]
    fn exponential_and_error_functions_are_close() {
        let (mut worst_exp, mut worst_erf) = (0f64, 0f64);
        for i in -2_000_000..=2_000_000 {
            let x = i as f32 * 4e-5;
            let want = (x as f64).exp();
            let exp_error = (exp1(x) as f64 - want).abs() / want;
            // SAFETY: the C library's error function.
            let erf_error = (erf1(x * 0.1) as f64 - unsafe { erf((x * 0.1) as f64) }).abs();
            // `max` would drop a NaN.
            assert!(
                exp_error.is_finite() && erf_error.is_finite(),
                "not a number at {x}"
            );
            worst_exp = worst_exp.max(exp_error);
            worst_erf = worst_erf.max(erf_error);
        }
        eprintln!("exp: {worst_exp:e} relative, erf: {worst_erf:e} absolute");
        // Both are near the last bit of a float, far below what the weights can carry.
        assert!(worst_exp < 2e-7 && worst_erf < 6e-7);
        assert!(exp1(-1000.) < 1.3e-38 && exp1(f32::NEG_INFINITY) < 1.3e-38);
        assert!(exp1(f32::NAN).is_nan());
        assert_eq!(erf1(50.), erf1(4.));
    }

    #[test]
    fn every_level_runs_the_loops_alike() {
        let cpu = Cpu::detect();
        let x: Vec<f32> = noise(1283, 3).iter().map(|v| v * 9.).collect();
        let half = |v: f32| (v * 2.).round() / 2.;
        // Halves, to meet the ties of the rounding.
        let tied: Vec<f32> = x.iter().map(|&v| half(v * 20.)).collect();
        for level in cpu.available() {
            let cpu = cpu.capped(level);
            let (low, high) = range(cpu, &x);
            assert_eq!(low, x.iter().fold(0f32, |a, &b| a.min(b)));
            assert_eq!(high, x.iter().fold(0f32, |a, &b| a.max(b)));
            for (values, step) in [(&x, (high - low) / 255.), (&tied, 1.)] {
                let mut q = vec![];
                quantize(cpu, values, step, -7, &mut q);
                let want: Vec<i8> = values
                    .iter()
                    .map(|&v| ((v / step).round_ties_even() as i32 - 7).clamp(-128, 127) as i8)
                    .collect();
                assert_eq!(q, want, "{}", level.name());
            }
            // Values far outside the range saturate.
            for (zp, value) in [(127, f32::MAX), (-128, -f32::MAX)] {
                let mut q = vec![];
                quantize(cpu, &[value; 19], 1., zp, &mut q);
                assert_eq!(q, [zp as i8; 19], "{}", level.name());
            }
            for center in [false, true] {
                let (mean, variance) = moments(cpu, &x, center);
                let n = x.len() as f64;
                let want = if center {
                    x.iter().map(|&v| v as f64).sum::<f64>() / n
                } else {
                    0.
                };
                let spread = x.iter().map(|&v| (v as f64 - want).powi(2)).sum::<f64>() / n;
                assert!((mean as f64 - want).abs() < 1e-5, "{}", level.name());
                assert!(
                    (variance as f64 - spread).abs() < 1e-5 * spread,
                    "{}",
                    level.name()
                );
            }
            let raw: Vec<i32> = (0..131).map(|i| i * 7919 - 500_000).collect();
            let sum: Vec<i32> = (0..131).map(|i| 3000 - i * 41).collect();
            let scale = &x[..131];
            let mut values = vec![0.; 131];
            dequantize(cpu, &raw, scale, &sum, 0.0123, -7, &mut values);
            for (((&got, &t), &s), &sum) in values.iter().zip(&raw).zip(scale).zip(&sum) {
                let want = (t + 7 * sum) as f32 * (0.0123 * s);
                assert_eq!(got.to_bits(), want.to_bits(), "{}", level.name());
            }
            let mut curve = x.clone();
            gelu(cpu, &mut curve);
            for (&got, &v) in curve.iter().zip(&x) {
                let v = v as f64;
                // SAFETY: the C library's error function.
                let want = v * 0.5 * (1. + unsafe { erf(v * std::f64::consts::FRAC_1_SQRT_2) });
                assert!((got as f64 - want).abs() < 4e-6, "{}", level.name());
            }
            // The table projection: ARM has one loop for all levels.
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            {
                let (table, hidden) = (noise(8 * 768, 5), noise(768, 6));
                let table: Vec<u16> = table.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
                let mut logits = [0f32; 8];
                #[cfg(target_arch = "aarch64")]
                vieneu_sampler::apple::project_rows(&table, &hidden, &mut logits);
                #[cfg(target_arch = "x86_64")]
                project(cpu, &table, &hidden, &mut logits);
                for (got, row) in logits.iter().zip(table.as_chunks::<768>().0) {
                    let want: f64 = row
                        .iter()
                        .zip(&hidden)
                        .map(|(&w, &h)| f32::from_bits((w as u32) << 16) as f64 * h as f64)
                        .sum();
                    assert!((*got as f64 - want).abs() < 1e-3, "{}", level.name());
                }
            }
            let mut s = x[..195].to_vec();
            softmax(cpu, &mut s, 0.125);
            let peak = x[..195].iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let want: Vec<f64> = x[..195]
                .iter()
                .map(|&v| (((v - peak) * 0.125) as f64).exp())
                .collect();
            let total: f64 = want.iter().sum();
            for (got, want) in s.iter().zip(want) {
                assert!((*got as f64 - want / total).abs() < 1e-7);
            }
            let mut out = vec![];
            swiglu(cpu, &x[..96], &x[96..192], &mut out);
            for ((&got, &g), &u) in out.iter().zip(&x[..96]).zip(&x[96..192]) {
                let want = g as f64 / (1. + (-(g as f64)).exp()) * u as f64;
                assert!((got as f64 - want).abs() <= 1e-6 * want.abs() + 1e-6);
            }
        }
    }
}
