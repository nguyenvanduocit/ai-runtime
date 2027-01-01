//! `Y = X Wᵀ` for the backbone: `W` as stored (4 bits, one scale and bias for every 64 columns),
//! `X` in integers with one scale for every 64 values of a row. The integers have one signed
//! byte, or two: `v = 256 q₀ + q₁`.
//!
//! The integer dot products are exact, so every level gives the same numbers:
//!
//! ```text
//! m = max |x| of 64 values    v = round(x * (top / m))    sx = m / top    u = sx * Σ v
//! top = 127 in one byte, 127 * 256 in two
//! y = fold over the groups g:  y = fma((Σ n v) as f32 * sx_g, s_g, y);  y = fma(u_g, b_g, y)
//! ```
//!
//! where `n` are the 4-bit weights and `s`, `b` their scale and bias. SSE2 has no fused
//! multiply-add and rounds `y` twice.
//!
//! The weights of a few output rows are unpacked into a small panel that all tokens read, so the
//! model is never held unpacked. Layouts, in chunks of `unit` consecutive values:
//! activations `[tile][group][byte][chunk][lane][unit]`, a panel `[group][chunk][row][unit]`.

use super::{Level, Pool, SharedPtr};

/// Values that share a scale, of the weights and of the activations.
pub(crate) const GROUP: usize = 64;

/// How a level wants its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    /// Consecutive values of one row that one instruction takes.
    pub unit: usize,
    /// Tokens interleaved in the activations.
    pub lanes: usize,
    /// Output rows of a panel.
    pub rows: usize,
    /// Tokens of one call of the kernel, a multiple of `lanes`.
    pub tile: usize,
}

pub(crate) fn shape(level: Level) -> Shape {
    let of = |unit, lanes, rows, tile| Shape {
        unit,
        lanes,
        rows,
        tile,
    };
    match level {
        #[cfg(target_arch = "aarch64")]
        Level::Neon | Level::DotProd => of(4, 4, 8, 4),
        #[cfg(target_arch = "aarch64")]
        Level::I8mm => of(8, 2, 8, 4),
        #[cfg(target_arch = "x86_64")]
        Level::Sse2 | Level::Avx2 => of(4, 1, 8, 4),
        #[cfg(target_arch = "x86_64")]
        Level::AvxVnni => of(4, 1, 8, 6),
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 | Level::Avx512Vnni => of(4, 1, 16, 8),
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        Level::Scalar => of(4, 1, 8, 1),
    }
}

/// A 4-bit matrix as the checkpoint stores it.
#[derive(Clone, Copy)]
pub(crate) struct Weights4<'a> {
    pub rows: usize,
    pub cols: usize,
    /// `rows * cols / 2` bytes, the even column in the low half.
    pub weights: &'a [u8],
    /// `rows * cols / 64` BF16 values each.
    pub scales: &'a [u8],
    pub biases: &'a [u8],
}

impl Weights4<'_> {
    pub(crate) fn is_whole(&self) -> bool {
        self.cols.is_multiple_of(GROUP)
            && self.weights.len() == self.rows * self.cols / 2
            && self.scales.len() == self.rows * self.cols / GROUP * 2
            && self.biases.len() == self.scales.len()
    }
}

/// How finely activations are kept: the bytes of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Width {
    One,
    Two,
}

impl Width {
    fn bytes(self) -> usize {
        match self {
            Self::One => 1,
            Self::Two => 2,
        }
    }

    /// The integer of the largest value of a group.
    fn top(self) -> f32 {
        match self {
            Self::One => 127.0,
            Self::Two => (127 * 256) as f32,
        }
    }
}

/// The bytes of the integers of one group, the high one first.
pub(crate) type Digits = [[i8; GROUP]; 2];

/// The rows of `X` in integers, in the layout of one level.
pub(crate) struct Activations {
    pub tokens: usize,
    pub cols: usize,
    shape: Shape,
    width: Width,
    q: Vec<i8>,
    /// `[tile][group][lane]`
    scale: Vec<f32>,
    /// `scale * Σ v`, laid out as `scale`.
    sum: Vec<f32>,
}

impl Activations {
    /// Quantize the rows of `x`, `cols` values each. `false` if a value is not finite.
    pub(crate) fn new(
        level: Level,
        pool: &Pool,
        x: &[f32],
        cols: usize,
        width: Width,
    ) -> Option<Self> {
        assert!(cols.is_multiple_of(GROUP) && x.len().is_multiple_of(cols));
        let shape = shape(level);
        let tokens = x.len() / cols;
        let groups = cols / GROUP;
        let tiles = tokens.div_ceil(shape.lanes);
        let bytes = width.bytes();
        let tile_values = cols * shape.lanes * bytes;
        let mut q = vec![0i8; tiles * tile_values];
        let mut scale = vec![0f32; tiles * groups * shape.lanes];
        let mut sum = scale.clone();
        let (to_q, to_scale, to_sum) = (
            SharedPtr(q.as_mut_ptr()),
            SharedPtr(scale.as_mut_ptr()),
            SharedPtr(sum.as_mut_ptr()),
        );
        let finite = std::sync::atomic::AtomicBool::new(true);
        let per_task = tiles.div_ceil(pool.threads() * 4).max(1);
        pool.run(tiles.div_ceil(per_task), |task| {
            for tile in task * per_task..((task + 1) * per_task).min(tiles) {
                for lane in 0..shape.lanes {
                    let token = tile * shape.lanes + lane;
                    if token >= tokens {
                        break;
                    }
                    let row = &x[token * cols..(token + 1) * cols];
                    for (g, values) in row.as_chunks::<GROUP>().0.iter().enumerate() {
                        let mut packed = [[0i8; GROUP]; 2];
                        let Some((s, total)) = quantize(level, values, width, &mut packed) else {
                            finite.store(false, std::sync::atomic::Ordering::Relaxed);
                            return;
                        };
                        let at = (tile * groups + g) * shape.lanes + lane;
                        // SAFETY: the values of one token are written by one task, and every
                        // index is inside the buffers sized above.
                        unsafe {
                            *to_scale.get().add(at) = s;
                            *to_sum.get().add(at) = s * total as f32;
                            let group = GROUP * shape.lanes;
                            let base = to_q.get().add(tile * tile_values + g * group * bytes);
                            for (byte, packed) in packed.iter().take(bytes).enumerate() {
                                for (c, unit) in packed.chunks_exact(shape.unit).enumerate() {
                                    let at = byte * group + (c * shape.lanes + lane) * shape.unit;
                                    let to = base.add(at);
                                    std::ptr::copy_nonoverlapping(unit.as_ptr(), to, shape.unit);
                                }
                            }
                        }
                    }
                }
            }
        });
        finite.into_inner().then_some(Self {
            tokens,
            cols,
            shape,
            width,
            q,
            scale,
            sum,
        })
    }
}

/// The bytes of the integers and `(sx, Σ v)` of 64 values, or `None` if one of them is not
/// finite. One byte writes only the first half of `q`, except that a group of zeros clears both.
#[inline]
fn quantize(level: Level, x: &[f32], width: Width, q: &mut Digits) -> Option<(f32, i32)> {
    let x: &[f32; GROUP] = x.try_into().ok()?;
    #[cfg(target_arch = "aarch64")]
    {
        let _ = level;
        // SAFETY: NEON is part of the architecture.
        unsafe { arm::quantize(x, width, q) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: a `Level` is only made for instructions the processor has.
        unsafe {
            match level {
                Level::Sse2 => x86::quantize_sse2(x, width, q),
                _ => x86::quantize_avx2(x, width, q),
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = level;
        quantize_scalar(x, width, q)
    }
}

/// The smallest largest value whose scale is not taken as zero.
const TINY: f32 = 1e-30;

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
fn quantize_scalar(x: &[f32; GROUP], width: Width, q: &mut Digits) -> Option<(f32, i32)> {
    if !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    let m = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let top = width.top();
    if m < TINY {
        *q = [[0; GROUP]; 2];
        return Some((0.0, 0));
    }
    let inverse = top / m;
    let mut total = 0;
    for (i, x) in x.iter().enumerate() {
        let v = (x * inverse).round_ties_even().clamp(-top, top) as i32;
        total += v;
        match width {
            Width::One => q[0][i] = v as i8,
            Width::Two => {
                let high = (v + 128) >> 8;
                q[0][i] = high as i8;
                q[1][i] = (v - (high << 8)) as i8;
            }
        }
    }
    Some((m / top, total))
}

/// One call of a kernel: `rows` output rows of `tile` tokens over `groups` groups.
#[derive(Clone, Copy)]
struct Call {
    /// The panel and, `[group][row]`, the scales and biases of its rows.
    w: *const u8,
    s: *const f32,
    b: *const f32,
    groups: usize,
    /// Bytes of each activation.
    bytes: usize,
    /// For each `lanes` tokens of the tile: their values, scales and sums from the first group.
    x: [*const i8; MAX_TILE],
    scale: [*const f32; MAX_TILE],
    sum: [*const f32; MAX_TILE],
    /// For each token: where its `rows` outputs are added up.
    y: [*mut f32; MAX_TILE],
}

const MAX_TILE: usize = 8;
/// Groups of one panel: the panel stays in the first cache.
const PANEL_GROUPS: usize = 8;

/// The panel of some output rows, reused from one set of rows to the next.
#[derive(Default)]
struct Panel {
    w: Vec<u8>,
    s: Vec<f32>,
    b: Vec<f32>,
}

impl Panel {
    /// Rows `from .. from + rows`, padded with zero rows past the last one, of groups
    /// `g0 .. g0 + groups`.
    fn fill(&mut self, level: Level, w: &Weights4, from: usize, g0: usize, groups: usize) {
        let shape = shape(level);
        let rows = shape.rows;
        // Room to start the panel on a cache line.
        self.w.resize(groups * GROUP * rows + 64, 0);
        self.s.resize(groups * rows, 0.0);
        self.b.resize(groups * rows, 0.0);
        let stride = w.cols / 2;
        let start = self.w.as_ptr().align_offset(64).min(64);
        static ZERO: [u8; 32] = [0; 32];
        for g in 0..groups {
            let mut row_bytes = [ZERO.as_ptr(); 16];
            for (r, bytes) in row_bytes.iter_mut().take(rows).enumerate() {
                let row = from + r;
                let at = g * rows + r;
                if row < w.rows {
                    let offset = row * stride + (g0 + g) * 32;
                    *bytes = w.weights[offset..offset + 32].as_ptr();
                    let p = (row * (w.cols / GROUP) + g0 + g) * 2;
                    let bf16 = |v: &[u8]| {
                        f32::from_bits(u32::from(u16::from_le_bytes([v[p], v[p + 1]])) << 16)
                    };
                    self.s[at] = bf16(w.scales);
                    self.b[at] = bf16(w.biases);
                } else {
                    self.s[at] = 0.0;
                    self.b[at] = 0.0;
                }
            }
            let to = &mut self.w[start + g * GROUP * rows..][..GROUP * rows];
            unpack(level, &row_bytes[..rows], to);
        }
    }

    fn weights(&self) -> *const u8 {
        let start = self.w.as_ptr().align_offset(64).min(64);
        self.w[start..].as_ptr()
    }
}

/// The 64 weights at each of `rows` as `[chunk][row][unit]` bytes.
fn unpack(level: Level, rows: &[*const u8], to: &mut [u8]) {
    let shape = shape(level);
    assert!(rows.len() == shape.rows && to.len() == GROUP * shape.rows);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `rows` point at 32 bytes each and `to` holds 64 for each of them.
    unsafe {
        match shape.unit {
            4 => arm::unpack4(rows, to.as_mut_ptr()),
            _ => arm::unpack8(rows, to.as_mut_ptr()),
        }
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as above, and a `Level` is only made for instructions the processor has.
    unsafe {
        match level {
            Level::Sse2 => x86::unpack_sse2(rows, to.as_mut_ptr()),
            _ => x86::unpack_avx2(rows, to.as_mut_ptr()),
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for (r, &row) in rows.iter().enumerate() {
        for i in 0..GROUP {
            // SAFETY: `row` points at 32 bytes.
            let byte = unsafe { *row.add(i / 2) };
            let value = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
            let (chunk, within) = (i / shape.unit, i % shape.unit);
            to[(chunk * shape.rows + r) * shape.unit + within] = value;
        }
    }
}

/// Run the kernel of `level`.
///
/// # Safety
/// The pointers of `call` cover what the level's shape says, and no other thread uses `y`.
unsafe fn kernel(level: Level, call: &Call) {
    // SAFETY: as for the caller; a `Level` is only made for instructions the processor has.
    unsafe {
        match level {
            #[cfg(target_arch = "aarch64")]
            Level::Neon => arm::neon(call),
            #[cfg(target_arch = "aarch64")]
            Level::DotProd => arm::dotprod(call),
            #[cfg(target_arch = "aarch64")]
            Level::I8mm => arm::i8mm(call),
            #[cfg(target_arch = "x86_64")]
            Level::Sse2 => x86::sse2(call),
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => x86::avx2(call),
            #[cfg(target_arch = "x86_64")]
            Level::AvxVnni => x86::avx_vnni(call),
            #[cfg(target_arch = "x86_64")]
            Level::Avx512 => x86::avx512(call),
            #[cfg(target_arch = "x86_64")]
            Level::Avx512Vnni => x86::avx512_vnni(call),
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            Level::Scalar => scalar(call),
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
unsafe fn scalar(call: &Call) {
    const ROWS: usize = 8;
    // SAFETY: as for `kernel`; one token of four bytes at a time, eight rows.
    unsafe {
        for g in 0..call.groups {
            let w = call.w.add(g * GROUP * ROWS);
            let x = call.x[0].add(g * GROUP * call.bytes);
            let (sx, u) = (*call.scale[0].add(g), *call.sum[0].add(g));
            for r in 0..ROWS {
                let mut dot = 0i32;
                for byte in 0..call.bytes {
                    let mut part = 0i32;
                    for i in 0..GROUP {
                        let at = (i / 4 * ROWS + r) * 4 + i % 4;
                        part += i32::from(*w.add(at)) * i32::from(*x.add(byte * GROUP + i));
                    }
                    dot = (dot << 8) + part;
                }
                let y = call.y[0].add(r);
                *y = (dot as f32 * sx).mul_add(*call.s.add(g * ROWS + r), *y);
                *y = u.mul_add(*call.b.add(g * ROWS + r), *y);
            }
        }
    }
}

/// `out = x Wᵀ`, `out` being `x.tokens * w.rows`.
pub(crate) fn multiply(level: Level, pool: &Pool, x: &Activations, w: Weights4, out: &mut [f32]) {
    let shape = shape(level);
    assert!(x.shape == shape, "activations of another level");
    assert!(w.is_whole() && x.cols == w.cols);
    assert_eq!(out.len(), x.tokens * w.rows);
    out.fill(0.0);
    if x.tokens == 0 {
        return;
    }
    let groups = w.cols / GROUP;
    let blocks = w.rows.div_ceil(shape.rows);
    // Several tasks for each thread, so that slow cores can take fewer.
    let per_task = blocks.div_ceil(pool.threads() * 8).max(1);
    let to = SharedPtr(out.as_mut_ptr());
    pool.run(blocks.div_ceil(per_task), |task| {
        let first = task * per_task;
        let last = (first + per_task).min(blocks);
        let mut panel = Panel::default();
        // Where the outputs of padding tokens and rows go.
        let mut spare = [[0.0f32; 16]; MAX_TILE];
        let mut partial = [[0.0f32; 16]; MAX_TILE];
        for g0 in (0..groups).step_by(PANEL_GROUPS) {
            let count = PANEL_GROUPS.min(groups - g0);
            for block in first..last {
                let row = block * shape.rows;
                let width = shape.rows.min(w.rows - row);
                panel.fill(level, &w, row, g0, count);
                let mut call = Call {
                    w: panel.weights(),
                    s: panel.s.as_ptr(),
                    b: panel.b.as_ptr(),
                    groups: count,
                    bytes: x.width.bytes(),
                    x: [std::ptr::null(); MAX_TILE],
                    scale: [std::ptr::null(); MAX_TILE],
                    sum: [std::ptr::null(); MAX_TILE],
                    y: [std::ptr::null_mut(); MAX_TILE],
                };
                for start in (0..x.tokens).step_by(shape.tile) {
                    for part in 0..shape.tile / shape.lanes {
                        let lane_tile = start / shape.lanes + part;
                        // A tile past the end reads the last one again; its outputs are dropped.
                        let lane_tile = lane_tile.min((x.tokens - 1) / shape.lanes);
                        // SAFETY: inside the buffers of `x`, by its own layout.
                        unsafe {
                            let first = (lane_tile * x.cols + g0 * GROUP) * shape.lanes;
                            call.x[part] = x.q.as_ptr().add(first * x.width.bytes());
                            let at = (lane_tile * groups + g0) * shape.lanes;
                            call.scale[part] = x.scale.as_ptr().add(at);
                            call.sum[part] = x.sum.as_ptr().add(at);
                        }
                    }
                    let outputs = call.y.iter_mut().zip(&mut spare).zip(&mut partial);
                    for (i, ((y, spare), partial)) in outputs.take(shape.tile).enumerate() {
                        let token = start + i;
                        *y = if token >= x.tokens {
                            spare.as_mut_ptr()
                        } else if width < shape.rows {
                            *partial = [0.0; 16];
                            // SAFETY: `width` outputs of this token are in `out`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    to.get().add(token * w.rows + row),
                                    partial.as_mut_ptr(),
                                    width,
                                );
                            }
                            partial.as_mut_ptr()
                        } else {
                            // SAFETY: this task alone writes the rows of its blocks.
                            unsafe { to.get().add(token * w.rows + row) }
                        };
                    }
                    // SAFETY: panel, activations and outputs are sized for this level.
                    unsafe { kernel(level, &call) };
                    if width < shape.rows {
                        for (i, partial) in partial
                            .iter()
                            .enumerate()
                            .take(shape.tile.min(x.tokens - start))
                        {
                            // SAFETY: `width` outputs of this token are in `out`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    partial.as_ptr(),
                                    to.get().add((start + i) * w.rows + row),
                                    width,
                                );
                            }
                        }
                    }
                }
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(test)]
pub(crate) mod tests;
