//! Matrix products on the matrix unit of M4 and A18 chips (`sme.c`), equal to the NEON kernels bit for bit.
use super::{Lay, NR, Packed, Quant, neon, pack_rows, pack_rows16};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

unsafe extern "C" {
    fn ta_supported() -> i32;
    fn ta_float(
        a: *const f32,
        w: *const f32,
        bias: *const f32,
        out: *mut f32,
        columns: *mut f32,
        m: usize,
        n: usize,
        k: usize,
    );
    fn ta_quant(
        a: *const i8,
        sa: *const f32,
        w: *const u8,
        sw: *const f32,
        bias: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
        n: usize,
        k: usize,
        group: usize,
        four: i32,
    );
}

/// Whether this chip has the matrix unit that arrived with the M4 and the A18.
pub fn supported() -> bool {
    // SAFETY: only reads two system properties.
    unsafe { ta_supported() != 0 }
}

/// Whether to use it (asked once): `supported`, and TINYASR_SME=0 (for tests of the other kernels) does not say no.
pub(crate) fn available() -> bool {
    static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *A.get_or_init(|| supported() && !std::env::var("TINYASR_SME").is_ok_and(|v| v == "0"))
}

/// out (m x n) = a (m x k) * W + bias on the calling thread. The unit is shared by all
/// performance cores, so splitting the work across threads would not make it faster.
pub(super) fn float(a: &[f32], b: &Packed, bias: Option<&[f32]>, out: &mut [f32]) {
    let (n, k) = (b.n, b.k);
    let m = out.len() / n;
    assert!(a.len() == m * k && out.len() == m * n && b.data.len() == n.div_ceil(NR) * NR * k);
    assert!(bias.is_none_or(|v| v.len() >= n));
    let mut columns = crate::pool::any(k.next_multiple_of(16) * 16);
    // SAFETY: the lengths are asserted above. Only called where `available` said yes.
    unsafe {
        ta_float(
            a.as_ptr(),
            b.data.as_ptr(),
            bias.map_or(std::ptr::null(), <[f32]>::as_ptr),
            out.as_mut_ptr(),
            columns.as_mut_ptr(),
            m,
            n,
            k,
        );
    }
    crate::pool::give(columns);
}

/// Set while a thread multiplies quantized rows on the matrix unit. The unit does the work of
/// about four NEON threads and is shared, so other threads add NEON to it instead of queueing.
static BUSY: AtomicBool = AtomicBool::new(false);

/// Quantized rows, one weight matrix and the output, split into blocks of 32 rows x 64 outputs.
struct Job<'a> {
    w: &'a Quant,
    q: &'a [i8],
    s: &'a [f32],
    bias: &'a [f32],
    out: *mut f32,
    m: usize,
}
// SAFETY: every block writes its own rows and columns of `out`, which outlives the job.
unsafe impl Sync for Job<'_> {}

const ROWS: usize = 32;

impl<'a> Job<'a> {
    fn new(
        w: &'a Quant,
        q: &'a [i8],
        s: &'a [f32],
        bias: &'a [f32],
        out: &'a mut [f32],
        m: usize,
    ) -> Self {
        let (n, k, g) = (w.n, w.k, w.group);
        let weights = n.next_multiple_of(64) * k;
        assert!(w.lay == Lay::Wide && k % g == 0 && g % 16 == 0);
        assert!(w.w.len() == if w.int4 { weights / 2 } else { weights });
        assert!(w.s.len() == weights / g && q.len() >= m * k && s.len() >= m * (k / g));
        assert!(bias.len() >= n && out.len() == m * n);
        let out = out.as_mut_ptr();
        Self {
            w,
            q,
            s,
            bias,
            out,
            m,
        }
    }
    fn blocks(&self) -> usize {
        self.m.div_ceil(ROWS) * self.w.n.div_ceil(64)
    }
    /// Start, length and columns of a block.
    fn block(&self, i: usize) -> (usize, usize, usize) {
        let panels = self.w.n.div_ceil(64);
        let r = i / panels * ROWS;
        (r, ROWS.min(self.m - r), i % panels * 64)
    }
    /// On the matrix unit.
    fn fast(&self, i: usize) {
        let ((r, rows, j), w) = (self.block(i), self.w);
        let (n, k, ng) = (w.n, w.k, w.k / w.group);
        // SAFETY: `new` checks the lengths and `block` stays inside them. `Lay::Wide` is only built where
        // `available` said yes (the tests ask `supported`).
        unsafe {
            ta_quant(
                self.q.as_ptr().add(r * k),
                self.s.as_ptr().add(r * ng),
                w.w.as_ptr().add(if w.int4 { j * k / 2 } else { j * k }),
                w.s.as_ptr().add(j * ng),
                self.bias.as_ptr().add(j),
                self.out.add(r * n + j),
                rows,
                64.min(n - j),
                n,
                k,
                w.group,
                w.int4.into(),
            );
        }
    }
    /// The same block with NEON, eight outputs at a time.
    fn slow(&self, i: usize) {
        let ((r, rows, j), w) = (self.block(i), self.w);
        let (n, k, ng) = (w.n, w.k, w.k / w.group);
        for o in (0..64.min(n - j)).step_by(8) {
            let cols = 8.min(n - j - o);
            let mut bias = [0.; 8];
            bias[..cols].copy_from_slice(&self.bias[j + o..j + o + cols]);
            let mut part = [0.; ROWS * 8];
            // SAFETY: as in `fast`. A strip narrower than eight outputs goes through `part`.
            unsafe {
                let target = self.out.add(r * n + j + o);
                let (dst, stride) = if cols < 8 {
                    (part.as_mut_ptr(), 8)
                } else {
                    (target, n)
                };
                let (q, s) = (self.q.as_ptr().add(r * k), self.s.as_ptr().add(r * ng));
                let codes = w.w.as_ptr();
                let scales = w.s.as_ptr().add(j * ng + o);
                let (g, b) = (w.group, bias.as_ptr());
                if w.int4 {
                    let codes = codes.add(j * k / 2 + o * 4);
                    neon::panel4::<true, true>(q, s, rows, codes, scales, k, ng, g, b, dst, stride);
                } else {
                    let codes = codes.add(j * k + o * 4);
                    neon::panel4::<false, true>(
                        q, s, rows, codes, scales, k, ng, g, b, dst, stride,
                    );
                }
                if cols < 8 {
                    for (row, values) in part.chunks_exact(8).take(rows).enumerate() {
                        std::ptr::copy_nonoverlapping(values.as_ptr(), target.add(row * n), cols);
                    }
                }
            }
        }
    }
    fn run(&self) {
        let blocks = self.blocks();
        let threads = crate::par::threads();
        if threads < 2 || blocks < 6 || self.m * self.w.n * self.w.k < crate::par::MIN_WORK {
            return (0..blocks).for_each(|i| self.fast(i));
        }
        let next = AtomicUsize::new(0);
        let leading = AtomicBool::new(false);
        crate::par::run(threads, &|_| {
            let mut fast = false;
            loop {
                if !fast && !BUSY.load(Relaxed) && !BUSY.swap(true, Relaxed) {
                    fast = true;
                    leading.store(true, Relaxed);
                }
                // The unit finishes the last blocks sooner than a NEON thread finishes one.
                if !fast && leading.load(Relaxed) && next.load(Relaxed) + 4 > blocks {
                    break;
                }
                let i = next.fetch_add(1, Relaxed);
                if i >= blocks {
                    break;
                }
                if fast { self.fast(i) } else { self.slow(i) }
            }
            if fast {
                BUSY.store(false, Relaxed);
            }
        });
    }
}

/// `Quant::gemm_as` for panels of 64 outputs.
pub(super) fn quant(w: &Quant, a: &[f32], m: usize, bias: Option<&[f32]>, wide: bool) -> Vec<f32> {
    let (n, k, g) = (w.n, w.k, w.group);
    let (q, s) = if wide {
        pack_rows16(a, m / 2, k, g)
    } else {
        pack_rows(a, m, k, g)
    };
    let zero = bias.is_none().then(|| crate::pool::zeros(n));
    let mut out = crate::pool::any(m * n); // every value is written
    let bias = bias.or(zero.as_deref()).unwrap_or_default();
    Job::new(w, &q, &s, bias, &mut out, m).run();
    crate::pool::give_i8(q);
    crate::pool::give(s);
    if let Some(v) = zero {
        crate::pool::give(v);
    }
    out
}

#[test]
fn quant_matches_neon() {
    if !supported() {
        return;
    }
    for (m, n, k, g) in [
        (2, 8, 64, 64),
        (2, 400, 384, 64),
        (14, 65, 128, 32),
        (38, 512, 256, 64),
        (8, 72, 48, 48),
        (4, 3, 32, 16),
    ] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7919 % 1000) as f32 - 500.) * 0.0137)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01 - 1.).collect();
        let scale = |r: usize, c: usize| ((r * 31 + c * 17) % 101 + 1) as f32 * 1.3e-4;
        for four in [true, false] {
            let code = |r: usize, c: usize| {
                let v = r * 7 + c * 13 + r * c / 5;
                if four {
                    (v % 16) as i8 - 8
                } else {
                    (v % 255) as u8 as i8
                }
            };
            let new = |lay| Quant::with_layout(n, k, g, four, lay, code, scale);
            for (bias, wide, m) in [
                (None, false, m),
                (Some(&bias[..]), false, m - 1),
                (None, true, m),
            ] {
                let a = &a[..if wide { m / 2 } else { m } * k];
                let got = quant(&new(Lay::Wide), a, m, bias, wide);
                let want = new(Lay::Dot4).gemm4(a, m, bias, wide);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                let what = format!("{m} x {n} x {k}, groups of {g}, {four} {wide}");
                assert_eq!(bits(&got), bits(&want), "{what}");
                // the blocks that other threads take with NEON
                let w = new(Lay::Wide);
                let (q, s) = if wide {
                    pack_rows16(a, m / 2, k, g)
                } else {
                    pack_rows(a, m, k, g)
                };
                let zero = vec![0.; n];
                let mut got = vec![9.; m * n];
                let job = Job::new(&w, &q, &s, bias.unwrap_or(&zero), &mut got, m);
                (0..job.blocks()).for_each(|i| job.slow(i));
                assert_eq!(bits(&got), bits(&want), "NEON, {what}");
            }
        }
    }
}

#[test]
fn float_matches_neon() {
    if !supported() {
        return;
    }
    let mut seed = 1u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608. - 1.
    };
    for (m, n, k) in [
        (1, 16, 1),
        (2, 64, 256),
        (3, 5, 7),
        (16, 128, 128),
        (17, 112, 33),
        (40, 258, 256),
        (127, 253, 4),
        (33, 65, 80),
    ] {
        let a: Vec<f32> = (0..m * k).map(|_| next()).collect();
        let w: Vec<f32> = (0..n * k).map(|_| next()).collect();
        let bias: Vec<f32> = (0..n).map(|_| next()).collect();
        let b = Packed::from_rows(&w, n, k);
        for bias in [None, Some(&bias[..])] {
            let mut got = vec![9.; m * n];
            float(&a, &b, bias, &mut got);
            let mut want = vec![0.; m * n];
            for jp in 0..n.div_ceil(NR) {
                let cols = NR.min(n - jp * NR);
                let mut init = [0.; NR];
                if let Some(v) = bias {
                    init[..cols].copy_from_slice(&v[jp * NR..jp * NR + cols]);
                }
                super::rows(&a, k, b.panel(jp), &init, &mut want[jp * NR..], n, cols);
            }
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "{m} x {n} x {k}");
        }
    }
}
