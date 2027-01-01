//! Matrix products in FP32 over FP32 or BF16 weights, for the decision head and the image
//! encoder. Nothing is rounded to fewer bits than on a GPU.
//!
//! Sixteen rows of the input are transposed into one vector of lanes, which the weights of a few
//! output rows multiply one value at a time, so weights are read as they are stored. Every output
//! is the same chain of fused multiply-adds on every level with them.

use super::simd::{Kernel, LANES, Simd, dispatch};
use super::{Level, Pool, SharedPtr};

/// Columns of one pass over the weights: their converted rows stay in the first cache.
const BLOCK: usize = 256;

/// The values of a matrix.
#[derive(Clone, Copy)]
pub(crate) enum Values {
    F32(*const f32),
    /// Little endian, at any alignment.
    Bf16(*const u8),
}

/// `rows x cols` values, rows `stride` values apart.
#[derive(Clone, Copy)]
pub(crate) struct Matrix {
    pub values: Values,
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
}

// SAFETY: a `Matrix` is only read, and whoever makes one keeps its values alive and unchanged
// while the product runs.
unsafe impl Send for Matrix {}
unsafe impl Sync for Matrix {}

impl Matrix {
    pub(crate) fn f32(values: &[f32], cols: usize) -> Self {
        assert!(cols > 0 && values.len().is_multiple_of(cols));
        Self {
            values: Values::F32(values.as_ptr()),
            rows: values.len() / cols,
            cols,
            stride: cols,
        }
    }

    pub(crate) fn bf16(bytes: &[u8], cols: usize) -> Self {
        assert!(cols > 0 && bytes.len().is_multiple_of(2 * cols));
        Self {
            values: Values::Bf16(bytes.as_ptr()),
            rows: bytes.len() / 2 / cols,
            cols,
            stride: cols,
        }
    }

    /// # Safety
    /// `row` and `col` are inside the matrix.
    #[inline(always)]
    pub(crate) unsafe fn get(&self, row: usize, col: usize) -> f32 {
        let at = row * self.stride + col;
        // SAFETY: as for the caller.
        unsafe {
            match self.values {
                Values::F32(p) => *p.add(at),
                Values::Bf16(p) => bf16(p.add(2 * at)),
            }
        }
    }
}

/// # Safety
/// `p` points at two bytes.
#[inline(always)]
pub(crate) unsafe fn bf16(p: *const u8) -> f32 {
    // SAFETY: as for the caller.
    let bits = u16::from_le_bytes(unsafe { p.cast::<[u8; 2]>().read_unaligned() });
    f32::from_bits(u32::from(bits) << 16)
}

/// Output rows of a kernel call: enough sums in flight to keep the multipliers busy, few enough
/// for the registers.
fn tile(level: Level) -> usize {
    match level {
        #[cfg(target_arch = "aarch64")]
        Level::Neon | Level::DotProd | Level::I8mm => 6,
        #[cfg(target_arch = "x86_64")]
        Level::Sse2 => 2,
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 | Level::AvxVnni => 6,
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 | Level::Avx512Vnni => 14,
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        Level::Scalar => 4,
    }
}

/// Rows `from .. from + n` of `w`, columns `col .. col + count`, as `f32` rows `BLOCK` apart,
/// zero past the last row.
struct Convert<'a> {
    w: &'a Matrix,
    from: usize,
    n: usize,
    col: usize,
    count: usize,
    to: &'a mut [f32],
}

impl Kernel for Convert<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        for r in 0..self.n {
            let to = &mut self.to[r * BLOCK..][..self.count];
            let row = self.from + r;
            if row >= self.w.rows {
                to.fill(0.0);
                continue;
            }
            let at = row * self.w.stride + self.col;
            // SAFETY: `count` values of this row are in the matrix.
            unsafe {
                match self.w.values {
                    Values::F32(p) => {
                        std::ptr::copy_nonoverlapping(p.add(at), to.as_mut_ptr(), self.count)
                    }
                    Values::Bf16(p) => {
                        let whole = self.count / LANES * LANES;
                        for i in (0..whole).step_by(LANES) {
                            S::store(to.as_mut_ptr().add(i), S::load_bf16(p.add(2 * (at + i))));
                        }
                        for (i, to) in to.iter_mut().enumerate().skip(whole) {
                            *to = bf16(p.add(2 * (at + i)));
                        }
                    }
                }
            }
        }
    }
}

/// `acc[r] += Σ_k x[k] * w[r][k]` in every lane.
struct Tile<const R: usize> {
    /// `[k][lane]`
    x: *const f32,
    /// `[r][k]`, rows `BLOCK` apart.
    w: *const f32,
    count: usize,
    /// `[r][lane]`
    acc: *mut f32,
}

impl<const R: usize> Kernel for Tile<R> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        // SAFETY: the pointers cover `count` columns and `R` rows of sixteen lanes.
        unsafe {
            let mut acc = [S::splat(0.0); R];
            for (r, acc) in acc.iter_mut().enumerate() {
                *acc = S::load(self.acc.add(r * LANES));
            }
            for k in 0..self.count {
                let x = S::load(self.x.add(k * LANES));
                for (r, acc) in acc.iter_mut().enumerate() {
                    *acc = S::fma(x, S::splat(*self.w.add(r * BLOCK + k)), *acc);
                }
            }
            for (r, acc) in acc.into_iter().enumerate() {
                S::store(self.acc.add(r * LANES), acc);
            }
        }
    }
}

/// `out[m][n] = Σ_k x[m][k] * w[n][k] + bias[n]`: the rows of `w` are the outputs.
///
/// # Safety
/// `out` has room for `x.rows` rows of `w.rows` values, `stride` apart, which nothing else uses,
/// and `bias` holds `w.rows` BF16 values.
pub(crate) unsafe fn multiply(
    level: Level,
    pool: &Pool,
    x: Matrix,
    w: Matrix,
    bias: Option<*const u8>,
    out: *mut f32,
    stride: usize,
) {
    assert_eq!(x.cols, w.cols, "matrix product shape");
    let (m, n, k) = (x.rows, w.rows, x.cols);
    if m == 0 || n == 0 {
        return;
    }
    let blocks = m.div_ceil(LANES);
    // The inputs, transposed sixteen rows at a time: `[block][k][lane]`.
    let mut panels = vec![0.0f32; blocks * k * LANES];
    pool.rows(&mut panels, k * LANES, |block, panel| {
        let first = block * LANES;
        for lane in 0..LANES.min(m - first) {
            for (col, to) in panel.iter_mut().skip(lane).step_by(LANES).enumerate() {
                // SAFETY: the row and column are inside `x`.
                *to = unsafe { x.get(first + lane, col) };
            }
        }
    });
    let rows = tile(level);
    let groups = n.div_ceil(rows);
    let per_task = groups.div_ceil(pool.threads() * 8).max(1);
    let out = SharedPtr(out);
    let bias = bias.map(|p| SharedPtr(p.cast_mut()));
    pool.run(groups.div_ceil(per_task), |task| {
        let mut weights = vec![0.0f32; rows * BLOCK];
        let mut sums = vec![0.0f32; rows * LANES * blocks];
        for group in task * per_task..((task + 1) * per_task).min(groups) {
            let from = group * rows;
            sums.fill(0.0);
            for col in (0..k).step_by(BLOCK) {
                let count = BLOCK.min(k - col);
                dispatch(
                    level,
                    Convert {
                        w: &w,
                        from,
                        n: rows,
                        col,
                        count,
                        to: &mut weights,
                    },
                );
                for block in 0..blocks {
                    // SAFETY: inside `panels` and `sums` by their sizes above.
                    let (x, acc) = unsafe {
                        (
                            panels.as_ptr().add((block * k + col) * LANES),
                            sums.as_mut_ptr().add(block * rows * LANES),
                        )
                    };
                    let w = weights.as_ptr();
                    match rows {
                        2 => dispatch(level, Tile::<2> { x, w, count, acc }),
                        4 => dispatch(level, Tile::<4> { x, w, count, acc }),
                        6 => dispatch(level, Tile::<6> { x, w, count, acc }),
                        _ => dispatch(level, Tile::<14> { x, w, count, acc }),
                    }
                }
            }
            for r in 0..rows.min(n - from) {
                // SAFETY: `bias` holds a value for every output row.
                let b = bias.map_or(0.0, |p| unsafe { bf16(p.get().add(2 * (from + r))) });
                for token in 0..m {
                    let sum = sums[((token / LANES) * rows + r) * LANES + token % LANES];
                    // SAFETY: this task alone writes the columns of its rows of `w`.
                    unsafe {
                        *out.get().add(token * stride + from + r) =
                            if bias.is_some() { sum + b } else { sum };
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::int::tests::random;

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut next = random(seed);
        (0..n)
            .map(|_| (next() % 20001) as f32 / 10000.0 - 1.0)
            .collect()
    }

    #[test]
    fn every_level_multiplies_as_a_plain_loop_with_fused_adds() {
        let pool = Pool::new(3);
        for level in Level::runnable() {
            for (m, k, n) in [
                (1, 1, 1),
                (3, 17, 5),
                (16, 300, 14),
                (33, 1152, 31),
                (70, 64, 129),
            ] {
                let x = values(m * k, 1);
                let bytes: Vec<u8> = values(n * k + n, 2)
                    .iter()
                    .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                    .collect();
                // One byte in front, as tensors of a file are not aligned.
                let shifted: Vec<u8> = std::iter::once(0).chain(bytes).collect();
                let (w, bias) = shifted[1..].split_at(2 * n * k);
                let w = Matrix::bf16(w, k);
                for bias in [None, Some(bias.as_ptr())] {
                    let mut out = vec![f32::NAN; m * (n + 2)];
                    // SAFETY: room for `m` rows of `n + 2` values.
                    unsafe {
                        multiply(
                            level,
                            &pool,
                            Matrix::f32(&x, k),
                            w,
                            bias,
                            out.as_mut_ptr(),
                            n + 2,
                        )
                    };
                    for t in 0..m {
                        for r in 0..n {
                            let mut want = (0..k).fold(0.0f32, |sum, i| {
                                // SAFETY: inside the matrix.
                                x[t * k + i].mul_add(unsafe { w.get(r, i) }, sum)
                            });
                            if let Some(bias) = bias {
                                // SAFETY: one value for each output row.
                                want += unsafe { bf16(bias.add(2 * r)) };
                            }
                            let got = out[t * (n + 2) + r];
                            #[cfg(target_arch = "x86_64")]
                            if level == Level::Sse2 {
                                assert!((got - want).abs() <= 1e-4 * want.abs() + 1e-4);
                                continue;
                            }
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "{level:?} {m}x{k}x{n} at {t},{r}: {got} vs {want}"
                            );
                        }
                        assert!(out[t * (n + 2) + n].is_nan(), "wrote past the row");
                    }
                }
            }
        }
    }
}
