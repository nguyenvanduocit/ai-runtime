//! `y[row][out] = sum of x[row][i] * w[out][i]` for dynamically quantized activations and
//! INT8 weights, as exact 32-bit integers. The weights keep the layout of the model file, one
//! output after another, so they are read from the mapped file as it is.
use super::{Cpu, LEVELS, Level};
use std::ops::Range;

/// Inputs per row come in multiples of this, and outputs in multiples of [`OUTPUTS`].
pub const INPUTS: usize = 64;
pub const OUTPUTS: usize = 8;

/// The activations of one call, with whatever copy the kernels of this processor prefer.
pub struct Rows<'a> {
    x: &'a [i8],
    /// Rows interleaved for the kernels that take several at once.
    packed: &'a [i8],
    m: usize,
    k: usize,
}

impl<'a> Rows<'a> {
    /// `x` holds `m` rows of `k` values. `scratch` is kept between calls.
    pub fn new(cpu: Cpu, x: &'a [i8], m: usize, scratch: &'a mut Vec<i8>) -> Self {
        let k = x.len() / m;
        assert!(m > 0 && k > 0 && k.is_multiple_of(INPUTS) && m * k == x.len());
        scratch.clear();
        if cpu.level() != LEVELS[0] && !matrix_unit(cpu, m) {
            interleave(x, m, k, scratch);
        }
        Self {
            x,
            packed: scratch,
            m,
            k,
        }
    }
}

/// Whether a call with `m` rows runs on the matrix unit. From a prompt's worth of rows on,
/// the dot product reads the weights once for four rows and can use several cores, which is
/// faster than the matrix unit that the cores of a cluster share.
pub fn matrix_unit(cpu: Cpu, m: usize) -> bool {
    cfg!(target_arch = "aarch64") && cpu.level().name() == "sme2" && m < 16
}

/// Groups of four rows, four inputs of one row before the next one's.
#[cfg(target_arch = "aarch64")]
fn interleave(x: &[i8], m: usize, k: usize, out: &mut Vec<i8>) {
    out.resize((m - m % 4) * k, 0);
    for (out, x) in out.chunks_exact_mut(4 * k).zip(x.chunks_exact(4 * k)) {
        for (r, row) in x.chunks_exact(k).enumerate() {
            for (i, part) in row.as_chunks::<4>().0.iter().enumerate() {
                out[(i * 4 + r) * 4..][..4].copy_from_slice(part);
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
fn interleave(_: &[i8], _: usize, _: usize, _: &mut Vec<i8>) {}

/// Fills the columns `cols` of `y`, a matrix of `rows.m` rows and `n` columns.
/// `w` holds `n` rows of `rows.k` weights and `sum` their totals.
///
/// # Safety
/// `y` points to `m * n` integers, and nothing else reads or writes these columns meanwhile.
pub unsafe fn columns(
    cpu: Cpu,
    rows: &Rows,
    w: &[i8],
    sum: &[i32],
    y: *mut i32,
    n: usize,
    cols: Range<usize>,
) {
    let (m, k) = (rows.m, rows.k);
    assert!(
        cols.start <= cols.end
            && cols.end <= n
            && cols.start.is_multiple_of(OUTPUTS)
            && cols.len().is_multiple_of(OUTPUTS)
            && w.len() == n * k
            && sum.len() == n
    );
    if cols.is_empty() {
        return;
    }
    let call = Call {
        x: rows.x.as_ptr(),
        packed: rows.packed.as_ptr(),
        w: w.as_ptr(),
        sum: sum.as_ptr(),
        y,
        m,
        n,
        k,
        cols,
    };
    // SAFETY: the shapes are checked above, and a `Cpu` only names levels that are present.
    unsafe {
        match cpu.level() {
            #[cfg(target_arch = "aarch64")]
            Level::Neon => super::arm::neon(&call),
            #[cfg(target_arch = "aarch64")]
            Level::Dotprod => super::arm::dotprod(&call),
            #[cfg(target_arch = "aarch64")]
            Level::Sme2 if matrix_unit(cpu, m) => super::sme::int8(&call),
            #[cfg(target_arch = "aarch64")]
            Level::Sme2 => super::arm::dotprod(&call),
            #[cfg(target_arch = "x86_64")]
            Level::Sse2 => super::x86::sse2(&call),
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => super::x86::avx2(&call),
            #[cfg(target_arch = "x86_64")]
            Level::AvxVnni => super::x86::avx_vnni(&call),
            #[cfg(target_arch = "x86_64")]
            Level::Avx512 => super::x86::avx512(&call),
        }
    }
}

/// The checked arguments of one kernel call.
pub(super) struct Call {
    pub x: *const i8,
    /// Only the kernels for ARM take rows together.
    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    pub packed: *const i8,
    pub w: *const i8,
    /// Only the kernels for x86 need the totals.
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    pub sum: *const i32,
    pub y: *mut i32,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub cols: Range<usize>,
}

#[cfg(test)]
pub fn scalar(x: &[i8], w: &[i8], k: usize) -> Vec<i32> {
    x.chunks_exact(k)
        .flat_map(|a| {
            w.chunks_exact(k)
                .map(|b| a.iter().zip(b).map(|(&a, &b)| a as i32 * b as i32).sum())
        })
        .collect()
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Mixed values plus rows made only of the extremes, for the largest sums and for the
    /// largest sums of two neighbours, which a kernel with 16-bit middle steps would clip.
    pub fn inputs(m: usize, n: usize, k: usize) -> (Vec<i8>, Vec<i8>) {
        let mut x: Vec<i8> = (0..m * k).map(|i| (i * 19 + i / k * 7) as i8).collect();
        let mut w: Vec<i8> = (0..n * k).map(|i| (i * 77 + i / k * 5 + 3) as i8).collect();
        for (row, value) in x.chunks_exact_mut(k).zip([-128, 127, -128]) {
            row.fill(value);
        }
        for (row, value) in w.chunks_exact_mut(k).zip([-128, 127, -128, 127]) {
            row.fill(value);
        }
        for (i, v) in w[(n - 1) * k..].iter_mut().enumerate() {
            *v = if i % 2 == 0 { -128 } else { 127 };
        }
        (x, w)
    }

    /// Every projection of the model as (outputs, inputs).
    pub const SHAPES: [(usize, usize); 8] = [
        (1280, 768),
        (768, 768),
        (6144, 768),
        (768, 3072),
        (2304, 768),
        (4096, 768),
        (768, 2048),
        (16, 64),
    ];

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a_thread_with_other_vectors_gets_the_same_integers() {
        use crate::cpu::sme::PRETEND;
        let cpu = Cpu::detect();
        if !cpu.has(Level::Sme2) {
            return;
        }
        let (n, k) = (64, 768);
        // These row counts go to the matrix unit, which leaves the rows uncopied.
        for m in [1, 3, 8, 15] {
            let (x, w) = inputs(m, n, k);
            let sum = vec![0; n];
            let mut scratch = Vec::new();
            let rows = Rows::new(cpu, &x, m, &mut scratch);
            let mut got = vec![i32::MIN; m * n];
            PRETEND.set(Some(128));
            // SAFETY: `got` has m * n integers.
            unsafe { columns(cpu, &rows, &w, &sum, got.as_mut_ptr(), n, 0..n) };
            PRETEND.set(None);
            assert_eq!(got, scalar(&x, &w, k), "m={m}");
        }
    }

    #[test]
    fn every_level_matches_scalar() {
        let cpu = Cpu::detect();
        for (n, k) in SHAPES {
            // All the row counts of generation and speculation, and some of a prompt.
            for m in [1, 2, 3, 4, 5, 7, 8, 11, 17] {
                if m > 5 && n * k > 768 * 768 {
                    continue;
                }
                let (x, w) = inputs(m, n, k);
                let want = scalar(&x, &w, k);
                let sum: Vec<i32> = w
                    .chunks_exact(k)
                    .map(|r| r.iter().map(|&v| v as i32).sum())
                    .collect();
                for level in cpu.available() {
                    let cpu = cpu.capped(level);
                    let mut scratch = Vec::new();
                    let rows = Rows::new(cpu, &x, m, &mut scratch);
                    let mut got = vec![i32::MIN; m * n];
                    // In two parts, as two threads would do it.
                    let half = n / 2 / OUTPUTS * OUTPUTS;
                    for part in [half..n, 0..half] {
                        // SAFETY: `got` has m * n integers and the parts do not overlap.
                        unsafe { columns(cpu, &rows, &w, &sum, got.as_mut_ptr(), n, part) };
                    }
                    let wrong = got.iter().zip(&want).position(|(a, b)| a != b);
                    assert!(
                        wrong.is_none(),
                        "{} m={m} n={n} k={k}: row {} output {}",
                        level.name(),
                        wrong.unwrap() / n,
                        wrong.unwrap() % n,
                    );
                }
            }
        }
    }
}
