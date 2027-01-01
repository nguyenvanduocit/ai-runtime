//! The pass of `backbone.metal` on the CPU: each layer reads all tokens of a chunk, and the
//! recurrent states are copied on the way where a snapshot is wanted.

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use crate::cpu::int::{self, Activations, Weights4, Width};
use crate::cpu::simd::{Kernel, LANES, Simd, dispatch, exp, logistic};
use crate::cpu::{Device, SharedPtr, ops};

/// Inputs of a convolution before the current one.
const HISTORY: usize = 3;
/// Keys of one block of the attention, one in each lane.
const KEYS: usize = LANES;
/// Queries attended together.
const QUERIES: usize = 4;
/// Rows of a recurrent state updated by one task.
const ROWS: usize = 16;
/// Channels of the convolution that one task runs.
const CHANNELS: usize = 256;

#[derive(Default)]
pub(super) struct State {
    /// Linear attention: the memory `[head][value][key]`, then `[HISTORY][channel]` inputs of
    /// the convolution.
    recurrent: Vec<f32>,
    /// Full attention, in FP16 as on the GPU, for each key head: keys `[block][dim][KEYS]`,
    /// values `[position][dim]`.
    keys: Vec<Vec<u16>>,
    values: Vec<Vec<u16>>,
}

/// The rotary angles of each token of a chunk, `[token][pair]`, as cosine and sine.
struct Rotary {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rotary {
    fn new(shape: &Shape, count: usize, base: usize, delta: i32, mrope: Option<&[u32]>) -> Self {
        let pairs = shape.rotary as usize / 2;
        let step: Vec<f32> = (0..pairs)
            .map(|i| shape.rope_theta.powf(-(i as f32) / pairs as f32))
            .collect();
        let (cos, sin) = (0..count)
            .flat_map(|t| {
                let time = ((base + t) as i64 + i64::from(delta)) as f32;
                step.iter().enumerate().map(move |(i, step)| {
                    // The three position axes take turns over the pairs.
                    let position = mrope.map_or(time, |p| p[t * 3 + i % 3] as f32);
                    let (sin, cos) = (position * step).sin_cos();
                    (cos, sin)
                })
            })
            .unzip();
        Self { cos, sin }
    }
}

/// A backbone matrix, checked to have the sizes the pass needs.
fn matrix<'a>(
    c: &'a Checkpoint,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<Weights4<'a>, String> {
    let w = c.weights4(name)?;
    if w.cols != cols || w.rows != rows {
        return Err(format!(
            "{name}: expected {rows}x{cols}, found {}x{}",
            w.rows, w.cols
        ));
    }
    Ok(w)
}

/// `out = x Wᵀ` for the matrix `name`.
fn project(
    device: &Device,
    x: &Activations,
    c: &Checkpoint,
    name: &str,
    rows: usize,
    out: &mut Vec<f32>,
) -> Result<(), String> {
    let w = matrix(c, name, x.cols, rows)?;
    out.resize(x.tokens * rows, 0.0);
    int::multiply(device.level, &device.pool, x, w, out);
    Ok(())
}

/// Bytes of the integers that layer `i` of `count` reads. Two in the first half keep the answers
/// within 0.003 of the GPU's; one byte there moves some by 0.015. The later half takes one.
fn width(i: usize, count: usize) -> Width {
    if i < count / 2 {
        Width::Two
    } else {
        Width::One
    }
}

/// The inputs of the projections in integers.
fn quantize(device: &Device, x: &[f32], cols: usize, width: Width) -> Result<Activations, String> {
    Activations::new(device.level, &device.pool, x, cols, width)
        .ok_or_else(|| "non-finite value in the CPU pass".into())
}

/// The working memory of a pass, reused from one layer to the next.
#[derive(Default)]
struct Scratch {
    /// The normalized input of a sublayer.
    h: Vec<f32>,
    /// Projections of the attention.
    qkv: Vec<f32>,
    z: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    /// What the attention or the MLP adds to the residual.
    out: Vec<f32>,
    attended: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

/// Depthwise causal convolution over the tokens of channels `from .. from + CHANNELS`, then
/// SiLU. `taps` are `[tap][channel]`, `history` the last inputs `[HISTORY][channel]`.
struct Convolve<'a> {
    from: usize,
    channels: usize,
    qkv: SharedPtr<f32>,
    taps: &'a [f32],
    history: SharedPtr<f32>,
    /// Token counts and where to copy the history after them.
    cuts: &'a [(usize, SharedPtr<f32>)],
    tokens: usize,
}

impl Kernel for Convolve<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        const WIDE: usize = CHANNELS / LANES;
        let channels = self.channels;
        // SAFETY: this task alone has the channels from `from`, in `qkv`, the history and the
        // copies, all sized for them.
        unsafe {
            let tap = |j: usize, i: usize| S::load(self.taps.as_ptr().add(j * channels + i));
            let history = |j: usize, i: usize| self.history.get().add(j * channels + i);
            let mut last = [[S::splat(0.0); HISTORY]; WIDE];
            for (n, last) in last.iter_mut().enumerate() {
                for (j, last) in last.iter_mut().enumerate() {
                    *last = S::load(history(j, self.from + n * LANES));
                }
            }
            let mut cut = 0;
            for t in 0..self.tokens {
                for (n, last) in last.iter_mut().enumerate() {
                    let i = self.from + n * LANES;
                    let at = self.qkv.get().add(t * channels + i);
                    let x = S::load(at);
                    let mut sum = S::mul(last[0], tap(0, i));
                    sum = S::fma(last[1], tap(1, i), sum);
                    sum = S::fma(last[2], tap(2, i), sum);
                    sum = S::fma(x, tap(3, i), sum);
                    S::store(at, S::mul(sum, logistic::<S>(sum)));
                    *last = [last[1], last[2], x];
                }
                while let Some(&(_, to)) = self.cuts.get(cut).filter(|c| c.0 == t + 1) {
                    for (n, last) in last.iter().enumerate() {
                        for (j, &v) in last.iter().enumerate() {
                            S::store(to.get().add(j * channels + self.from + n * LANES), v);
                        }
                    }
                    cut += 1;
                }
            }
            for (n, last) in last.iter().enumerate() {
                for (j, &v) in last.iter().enumerate() {
                    S::store(history(j, self.from + n * LANES), v);
                }
            }
        }
    }
}

/// Scale each head of `row` to unit length, times `factor`.
struct Normalize<'a> {
    row: &'a mut [f32],
    head: usize,
    factor: f32,
}

impl Kernel for Normalize<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        for head in self.row.chunks_exact_mut(self.head) {
            // SAFETY: the head holds its length.
            unsafe {
                let squares = ops::dot::<S>(head.as_ptr(), head.as_ptr(), head.len());
                let scale = S::splat(self.factor * (1.0 / (squares + 1e-6).sqrt()));
                ops::map!(S, head.as_mut_ptr(), head.len(), |_, v| S::mul(v, scale));
            }
        }
    }
}

/// `Σ a[i] b[i]` over `n` values, a multiple of sixteen, in four chains.
#[inline(always)]
unsafe fn long_dot<S: Simd>(a: *const f32, b: *const f32, n: usize) -> f32 {
    // SAFETY: the caller has `n` values at both.
    unsafe {
        let mut sum = [S::splat(0.0); 4];
        for i in (0..n / LANES).step_by(4) {
            for (j, sum) in sum.iter_mut().enumerate() {
                let at = (i + j) * LANES;
                *sum = S::fma(S::load(a.add(at)), S::load(b.add(at)), *sum);
            }
        }
        S::sum(S::add(S::add(sum[0], sum[1]), S::add(sum[2], sum[3])))
    }
}

/// The DeltaNet update of `ROWS` rows of one head's memory over the tokens `from .. to`:
/// `δ = (v - decay (M k)) β`, `M = decay M + δ kᵀ`, `v = M q`.
struct Recur<'a> {
    memory: SharedPtr<f32>,
    /// `[token][channel]`: the queries, the keys and the values of all heads.
    qkv: SharedPtr<f32>,
    channels: usize,
    /// Where the key, query and value of this head start in a row of `qkv`.
    q: usize,
    k: usize,
    v: usize,
    dim: usize,
    decay: &'a [f32],
    beta: &'a [f32],
    /// Which of the heads this is, out of how many.
    head: usize,
    heads: usize,
    from: usize,
    to: usize,
}

impl Kernel for Recur<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        let dim = self.dim;
        // SAFETY: the rows of the memory and the values are this task's alone; the queries and
        // keys are only read.
        unsafe {
            for t in self.from..self.to {
                let row = self.qkv.get().add(t * self.channels);
                let (q, k) = (row.add(self.q), row.add(self.k));
                let decay = self.decay[t * self.heads + self.head];
                let beta = self.beta[t * self.heads + self.head];
                for r in 0..ROWS {
                    let memory = self.memory.get().add(r * dim);
                    let value = row.add(self.v + r);
                    let delta = (*value - decay * long_dot::<S>(memory, k, dim)) * beta;
                    let (keep, add) = (S::splat(decay), S::splat(delta));
                    for i in (0..dim).step_by(LANES) {
                        let m = S::mul(keep, S::load(memory.add(i)));
                        S::store(memory.add(i), S::fma(S::load(k.add(i)), add, m));
                    }
                    *value = long_dot::<S>(memory, q, dim);
                }
            }
        }
    }
}

/// `out = v * rsqrt(mean(v²) + eps) * weight * silu(gate)` for one head.
struct Gate<'a> {
    v: &'a [f32],
    gate: &'a [f32],
    weight: &'a [f32],
    eps: f32,
    out: &'a mut [f32],
}

impl Kernel for Gate<'_> {
    type Out = bool;
    #[inline(always)]
    unsafe fn run<S: Simd>(self) -> bool {
        let n = self.v.len();
        assert!(self.gate.len() == n && self.weight.len() == n && self.out.len() == n);
        // SAFETY: all hold `n` values.
        unsafe {
            let squares = ops::dot::<S>(self.v.as_ptr(), self.v.as_ptr(), n);
            let scale = S::splat(1.0 / (squares / n as f32 + self.eps).sqrt());
            self.out.copy_from_slice(self.v);
            ops::map!(S, self.out.as_mut_ptr(), n, |i, v| {
                let g = ops::at::<S>(self.gate.as_ptr(), i, n);
                let silu = S::mul(g, logistic::<S>(g));
                let v = S::mul(S::mul(v, scale), ops::at::<S>(self.weight.as_ptr(), i, n));
                S::mul(v, silu)
            });
            squares.is_finite()
        }
    }
}

/// RMS norm and rotary embedding of a query or key head, in place.
struct Turn<'a> {
    head: &'a mut [f32],
    weight: &'a [f32],
    cos: &'a [f32],
    sin: &'a [f32],
    eps: f32,
}

impl Kernel for Turn<'_> {
    type Out = bool;
    #[inline(always)]
    unsafe fn run<S: Simd>(self) -> bool {
        let n = self.head.len();
        let pairs = self.cos.len();
        // SAFETY: the head and its weights hold `n` values.
        let squares = unsafe {
            let squares = ops::dot::<S>(self.head.as_ptr(), self.head.as_ptr(), n);
            let scale = S::splat(1.0 / (squares / n as f32 + self.eps).sqrt());
            ops::map!(S, self.head.as_mut_ptr(), n, |i, v| {
                S::mul(v, S::mul(scale, ops::at::<S>(self.weight.as_ptr(), i, n)))
            });
            squares
        };
        let (first, rest) = self.head.split_at_mut(pairs);
        for ((a, b), (cos, sin)) in first
            .iter_mut()
            .zip(&mut rest[..pairs])
            .zip(self.cos.iter().zip(self.sin))
        {
            let (x, y) = (*a, *b);
            *a = x * cos - y * sin;
            *b = y * cos + x * sin;
        }
        squares.is_finite()
    }
}

/// Attention of `QUERIES` or fewer queries of one head over the keys up to their own position,
/// then the output gate.
struct Attend<'a> {
    keys: &'a [u16],
    values: &'a [u16],
    /// The first query's position.
    position: usize,
    count: usize,
    dim: usize,
    /// For each query: its normalized and turned head, followed by its gate.
    q: [&'a [f32]; QUERIES],
    out: [SharedPtr<f32>; QUERIES],
}

impl Kernel for Attend<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        let dim = self.dim;
        let scale = 1.0 / (dim as f32).sqrt();
        let count = self.count;
        let seen = |n: usize| self.position + n + 1;
        let mut top = [f32::NEG_INFINITY; QUERIES];
        let mut total = [0.0f32; QUERIES];
        // SAFETY: the keys and values reach the last query's position; each output is `dim`
        // values that only this task writes.
        unsafe {
            for out in &self.out[..count] {
                std::ptr::write_bytes(out.get(), 0, dim);
            }
            let length = seen(count - 1);
            for block in 0..length.div_ceil(KEYS) {
                let keys = self.keys.as_ptr().add(block * dim * KEYS);
                let mut sums = [S::splat(0.0); QUERIES];
                for d in 0..dim {
                    let k = S::load_f16(keys.add(d * KEYS));
                    for (sum, q) in sums.iter_mut().zip(&self.q) {
                        *sum = S::fma(k, S::splat(*q.get_unchecked(d)), *sum);
                    }
                }
                let first = block * KEYS;
                // The weight of each key for each query, zero past the query's own position,
                // and what the sums so far are now worth.
                let mut weights = [[0.0f32; KEYS]; QUERIES];
                let mut kept = [1.0f32; QUERIES];
                for (n, sum) in sums.into_iter().enumerate().take(count) {
                    if first >= seen(n) {
                        continue;
                    }
                    let mut scores = S::lanes(S::mul(sum, S::splat(scale)));
                    scores[KEYS.min(seen(n) - first)..].fill(f32::NEG_INFINITY);
                    let new = scores.iter().copied().fold(top[n], f32::max);
                    // The weights so far were relative to the old maximum.
                    let shift = S::sub(S::splat(top[n]), S::splat(new));
                    kept[n] = S::lanes(exp::<S>(shift))[0];
                    top[n] = new;
                    let weight = exp::<S>(S::sub(S::load(scores.as_ptr()), S::splat(new)));
                    total[n] = total[n] * kept[n] + S::sum(weight);
                    weights[n] = S::lanes(weight);
                }
                // Each value is read once for all the queries.
                let held = KEYS.min(length - first);
                for d in (0..dim).step_by(LANES) {
                    let mut sums = [S::splat(0.0); QUERIES];
                    for (n, sum) in sums.iter_mut().enumerate().take(count) {
                        *sum = S::mul(S::load(self.out[n].get().add(d)), S::splat(kept[n]));
                    }
                    for j in 0..held {
                        let v = S::load_f16(self.values.as_ptr().add((first + j) * dim + d));
                        for (sum, weights) in sums.iter_mut().zip(&weights) {
                            *sum = S::fma(v, S::splat(weights[j]), *sum);
                        }
                    }
                    for (n, sum) in sums.into_iter().enumerate().take(count) {
                        S::store(self.out[n].get().add(d), sum);
                    }
                }
            }
            for n in 0..count {
                let inverse = S::splat(1.0 / total[n]);
                let gate = self.q[n].as_ptr().add(dim);
                ops::map!(S, self.out[n].get(), dim, |d, v| {
                    let g = logistic::<S>(S::load(gate.add(d)));
                    S::mul(S::mul(v, inverse), g)
                });
            }
        }
    }
}

/// Add the keys and values of new tokens to the cache of one head, rounded to FP16.
struct Remember<'a> {
    /// `count` heads, `stride` values apart.
    k: *const f32,
    v: *const f32,
    stride: usize,
    count: usize,
    position: usize,
    dim: usize,
    keys: &'a mut Vec<u16>,
    values: &'a mut Vec<u16>,
}

// SAFETY: `k` and `v` are only read.
unsafe impl Send for Remember<'_> {}

impl Kernel for Remember<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        let (dim, end) = (self.dim, self.position + self.count);
        self.values.resize(self.position * dim, 0);
        self.values.resize(end * dim, 0);
        self.keys.resize(end.div_ceil(KEYS) * dim * KEYS, 0);
        let mut row = vec![0u16; dim];
        for t in 0..self.count {
            let at = self.position + t;
            // SAFETY: `dim` values at both, inside the projections.
            unsafe {
                for d in (0..dim).step_by(LANES) {
                    let k = S::load(self.k.add(t * self.stride + d));
                    S::store_f16(row.as_mut_ptr().add(d), k);
                    let v = S::load(self.v.add(t * self.stride + d));
                    S::store_f16(self.values.as_mut_ptr().add(at * dim + d), v);
                }
            }
            let block = &mut self.keys[at / KEYS * dim * KEYS..][..dim * KEYS];
            for (to, &from) in block.iter_mut().skip(at % KEYS).step_by(KEYS).zip(&row) {
                *to = from;
            }
        }
    }
}

struct Pass<'a> {
    device: Device,
    checkpoint: &'a Checkpoint,
    shape: Shape,
    count: usize,
    position: usize,
    rotary: Rotary,
    /// Token counts within the chunk after which the recurrent states are copied.
    cuts: Vec<usize>,
}

impl Pass<'_> {
    fn linear(
        &self,
        layer: &mut Layer,
        activations: &Activations,
        width: Width,
        scratch: &mut Scratch,
        copies: &mut [Snapshot],
    ) -> Result<(), String> {
        let s = self.shape;
        let (nk, nv) = (s.linear_nk as usize, s.linear_nv as usize);
        let (dk, dv) = (s.linear_dk as usize, s.linear_dv as usize);
        let hidden = s.hidden as usize;
        let channels = 2 * nk * dk + nv * dv;
        let count = self.count;
        let (device, c) = (&self.device, self.checkpoint);
        let [qkv_name, z_name, b_name, a_name, out_name] = &layer.attention;
        project(device, activations, c, qkv_name, channels, &mut scratch.qkv)?;
        project(device, activations, c, z_name, nv * dv, &mut scratch.z)?;
        project(device, activations, c, b_name, nv, &mut scratch.b)?;
        project(device, activations, c, a_name, nv, &mut scratch.a)?;

        let aux = &layer.aux.0[layer.attn_off as usize..];
        let (conv, rest) = aux.split_at(channels * (HISTORY + 1));
        let (dt_bias, rest) = rest.split_at(nv);
        let (a_log, norm) = rest.split_at(nv);
        let taps: Vec<f32> = (0..HISTORY + 1)
            .flat_map(|j| (0..channels).map(move |i| conv[i * (HISTORY + 1) + j]))
            .collect();

        let memory = nv * dv * dk;
        let state = &mut layer.state.recurrent;
        if state.len() != memory + HISTORY * channels {
            state.clear();
            state.resize(memory + HISTORY * channels, 0.0);
        }
        for copy in copies.iter_mut() {
            copy.push(vec![0.0; state.len()].into_boxed_slice());
        }
        let mut copies: Vec<_> = copies
            .iter_mut()
            .zip(&self.cuts)
            .filter_map(|(copy, &at)| Some((at, copy.last_mut()?)))
            .collect();

        // The convolution of every channel, keeping its last inputs at each cut.
        let histories: Vec<_> = copies
            .iter_mut()
            .map(|(at, copy)| (*at, SharedPtr(copy[memory..].as_mut_ptr())))
            .collect();
        let qkv = SharedPtr(scratch.qkv.as_mut_ptr());
        let history = SharedPtr(state[memory..].as_mut_ptr());
        device.pool.run(channels / CHANNELS, |task| {
            dispatch(
                device.level,
                Convolve {
                    from: task * CHANNELS,
                    channels,
                    qkv,
                    taps: &taps,
                    history,
                    cuts: &histories,
                    tokens: count,
                },
            );
        });

        device.pool.rows(&mut scratch.qkv, channels, |_, row| {
            let (q, rest) = row.split_at_mut(nk * dk);
            let (k, _) = rest.split_at_mut(nk * dk);
            let factor = 1.0 / (dk as f32).sqrt();
            dispatch(
                device.level,
                Normalize {
                    row: q,
                    head: dk,
                    factor,
                },
            );
            dispatch(
                device.level,
                Normalize {
                    row: k,
                    head: dk,
                    factor: 1.0,
                },
            );
        });
        // Decay and step size of every head at every token.
        let mut decay = vec![0.0f32; count * nv];
        let mut beta = vec![0.0f32; count * nv];
        let mut finite = true;
        for (i, (decay, beta)) in decay.iter_mut().zip(&mut beta).enumerate() {
            let (a, b) = (scratch.a[i], scratch.b[i]);
            finite &= a.is_finite() && b.is_finite();
            let x = a + dt_bias[i % nv];
            let softplus = x.max(0.0) + (-x.abs()).exp().ln_1p();
            *decay = (-a_log[i % nv].exp() * softplus).exp();
            *beta = 1.0 / (1.0 + (-b).exp());
        }
        if !finite {
            return Err("non-finite value in the CPU pass".into());
        }

        // The recurrence, stopping at each cut to copy the memory.
        let ratio = nv / nk;
        let memory_at = SharedPtr(state.as_mut_ptr());
        let mut from = 0;
        for part in 0..=copies.len() {
            let to = copies.get(part).map_or(count, |c| c.0);
            if to > from {
                device.pool.run(nv * dv / ROWS, |task| {
                    let row = task * ROWS;
                    let head = row / dv;
                    let key = head / ratio;
                    // SAFETY: the rows of this task are inside the memory.
                    let memory = SharedPtr(unsafe { memory_at.get().add(row * dk) });
                    dispatch(
                        device.level,
                        Recur {
                            memory,
                            qkv,
                            channels,
                            q: key * dk,
                            k: (nk + key) * dk,
                            v: 2 * nk * dk + row,
                            dim: dk,
                            decay: &decay,
                            beta: &beta,
                            head,
                            heads: nv,
                            from,
                            to,
                        },
                    );
                });
            }
            if let Some((_, copy)) = copies.get_mut(part) {
                let out = SharedPtr(copy.as_mut_ptr());
                let state = &state[..memory];
                device.pool.split(memory, |range| {
                    // SAFETY: each task copies its own part of the memory.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            state[range.clone()].as_ptr(),
                            out.get().add(range.start),
                            range.len(),
                        )
                    }
                });
            }
            from = to;
        }

        scratch.attended.resize(count * nv * dv, 0.0);
        let finite = AtomicBool::new(true);
        let (qkv, z, eps) = (&scratch.qkv, &scratch.z, s.eps);
        device.pool.rows(&mut scratch.attended, dv, |i, out| {
            let (t, head) = (i / nv, i % nv);
            let v = &qkv[t * channels + 2 * nk * dk + head * dv..][..dv];
            let gate = &z[i * dv..][..dv];
            let kernel = Gate {
                v,
                gate,
                weight: &norm[..dv],
                eps,
                out,
            };
            if !dispatch(device.level, kernel) {
                finite.store(false, Ordering::Relaxed);
            }
        });
        if !finite.into_inner() {
            return Err("non-finite value in the CPU pass".into());
        }
        let attended = quantize(device, &scratch.attended, nv * dv, width)?;
        project(device, &attended, c, out_name, hidden, &mut scratch.out)
    }

    fn full(
        &self,
        layer: &mut Layer,
        activations: &Activations,
        width: Width,
        scratch: &mut Scratch,
    ) -> Result<(), String> {
        let s = self.shape;
        let (nq, nk, dim) = (s.nq as usize, s.nk as usize, s.head_dim as usize);
        let hidden = s.hidden as usize;
        let (count, position) = (self.count, self.position);
        let (device, c) = (&self.device, self.checkpoint);
        let [q_name, k_name, v_name, out_name, _] = &layer.attention;
        // Each query head comes with its gate.
        project(
            device,
            activations,
            c,
            q_name,
            2 * nq * dim,
            &mut scratch.qkv,
        )?;
        project(device, activations, c, k_name, nk * dim, &mut scratch.k)?;
        project(device, activations, c, v_name, nk * dim, &mut scratch.v)?;

        let aux = &layer.aux.0[layer.attn_off as usize..];
        let (q_norm, rest) = aux.split_at(dim);
        let k_norm = &rest[..dim];
        let pairs = self.rotary.cos.len() / count;
        let finite = AtomicBool::new(true);
        let Rotary { cos, sin } = &self.rotary;
        let turn = |head: &mut [f32], weight, t: usize| {
            let kernel = Turn {
                head,
                weight,
                cos: &cos[t * pairs..][..pairs],
                sin: &sin[t * pairs..][..pairs],
                eps: s.eps,
            };
            if !dispatch(device.level, kernel) {
                finite.store(false, Ordering::Relaxed);
            }
        };
        device.pool.rows(&mut scratch.qkv, 2 * dim, |i, head| {
            turn(&mut head[..dim], q_norm, i / nq);
        });
        device.pool.rows(&mut scratch.k, dim, |i, head| {
            turn(head, k_norm, i / nk);
        });
        if !finite.into_inner() {
            return Err("non-finite value in the CPU pass".into());
        }

        let state = &mut layer.state;
        state.keys.resize_with(nk, Vec::new);
        state.values.resize_with(nk, Vec::new);
        {
            let (k, v) = (&scratch.k, &scratch.v);
            let keys = SharedPtr(state.keys.as_mut_ptr());
            let values = SharedPtr(state.values.as_mut_ptr());
            device.pool.run(nk, |head| {
                // SAFETY: one task for each of the `nk` caches.
                let (keys, values) =
                    unsafe { (&mut *keys.get().add(head), &mut *values.get().add(head)) };
                dispatch(
                    device.level,
                    Remember {
                        // SAFETY: the head's column of the projections.
                        k: unsafe { k.as_ptr().add(head * dim) },
                        v: unsafe { v.as_ptr().add(head * dim) },
                        stride: nk * dim,
                        count,
                        position,
                        dim,
                        keys,
                        values,
                    },
                );
            });
        }

        scratch.attended.resize(count * nq * dim, 0.0);
        let out = SharedPtr(scratch.attended.as_mut_ptr());
        let q = &scratch.qkv;
        let ratio = nq / nk;
        let blocks = count.div_ceil(QUERIES);
        device.pool.run(blocks * nq, |task| {
            let (block, head) = (task / nq, task % nq);
            let first = block * QUERIES;
            let queries = QUERIES.min(count - first);
            // Past the last query the first one stands in; its results are not kept.
            let token = |n: usize| first + if n < queries { n } else { 0 };
            dispatch(
                device.level,
                Attend {
                    keys: &state.keys[head / ratio],
                    values: &state.values[head / ratio],
                    position: position + first,
                    count: queries,
                    dim,
                    q: std::array::from_fn(|n| &q[(token(n) * nq + head) * 2 * dim..][..2 * dim]),
                    out: std::array::from_fn(|n| {
                        // SAFETY: the output of this query and head, inside `attended`.
                        SharedPtr(unsafe { out.get().add((token(n) * nq + head) * dim) })
                    }),
                },
            );
        });
        let attended = quantize(device, &scratch.attended, nq * dim, width)?;
        project(device, &attended, c, out_name, hidden, &mut scratch.out)
    }

    /// Turn the embeddings in `x` into the final states, in `x` too.
    fn run(
        &self,
        layers: &mut [Layer],
        final_norm: &[f32],
        x: &mut [f32],
        scratch: &mut Scratch,
        copies: &mut [Snapshot],
    ) -> Result<(), String> {
        let s = self.shape;
        let (hidden, inter) = (s.hidden as usize, s.inter as usize);
        let (level, pool) = (self.device.level, &self.device.pool);
        let norm = |x: &[f32], weight: &[f32], out: &mut Vec<f32>| {
            out.resize(x.len(), 0.0);
            ops::rms_norm(level, pool, x, weight, s.eps, out)
                .then_some(())
                .ok_or("non-finite value in the CPU pass")
        };
        let count = layers.len();
        for (i, layer) in layers.iter_mut().enumerate() {
            let width = width(i, count);
            if i > 0 {
                ops::add(level, pool, x, &scratch.out, hidden);
            }
            let aux = layer.aux.clone();
            norm(
                x,
                &aux.0[layer.input_norm_off as usize..][..hidden],
                &mut scratch.h,
            )?;
            let activations = quantize(&self.device, &scratch.h, hidden, width)?;
            if layer.is_linear {
                self.linear(layer, &activations, width, scratch, copies)?;
            } else {
                self.full(layer, &activations, width, scratch)?;
            }
            ops::add(level, pool, x, &scratch.out, hidden);
            norm(
                x,
                &aux.0[layer.post_norm_off as usize..][..hidden],
                &mut scratch.h,
            )?;
            let activations = quantize(&self.device, &scratch.h, hidden, width)?;
            let (device, c) = (&self.device, self.checkpoint);
            project(
                device,
                &activations,
                c,
                &layer.gate,
                inter,
                &mut scratch.gate,
            )?;
            project(device, &activations, c, &layer.up, inter, &mut scratch.up)?;
            ops::swiglu(level, pool, &mut scratch.gate, &scratch.up, inter);
            let activations = quantize(&self.device, &scratch.gate, inter, width)?;
            project(
                device,
                &activations,
                c,
                &layer.down,
                hidden,
                &mut scratch.out,
            )?;
        }
        ops::add(level, pool, x, &scratch.out, hidden);
        norm(x, final_norm, &mut scratch.h)?;
        x.copy_from_slice(&scratch.h);
        Ok(())
    }
}

impl Qwen35 {
    pub(crate) fn restore_prompt_snapshot(
        &mut self,
        _: &Checkpoint,
        snap: &Qwen35PromptSnap,
    ) -> bool {
        let mut states = snap.states.iter();
        for layer in &mut self.layers {
            if layer.is_linear {
                let Some(state) = states.next() else {
                    return false;
                };
                layer.state.recurrent.clear();
                layer.state.recurrent.extend_from_slice(state);
            }
            // The next pass drops the keys and values past its start.
        }
        self.rope_delta = snap.rope_delta;
        states.next().is_none()
    }

    /// Final normalized state of every token of a chunk that starts at `start_pos`,
    /// `tokens.len() * hidden` values, for heads that read the sequence. The pass also
    /// takes a snapshot at each of the ascending positions `cuts` it goes through.
    pub(crate) fn hidden_states(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        mm: Option<&PromptMultimodal>,
        cuts: &[usize],
        snapshots: &mut Vec<Qwen35PromptSnap>,
    ) -> Result<Vec<f32>, String> {
        let device = c.gpu()?.clone();
        let hidden = self.shape.hidden as usize;
        let mut rows = vec![0.0; tokens.len() * hidden];
        let mut scratch = Scratch::default();
        let mut embedding = Vec::new();
        for (n, (chunk, x)) in tokens
            .chunks(CHUNK)
            .zip(rows.chunks_mut(CHUNK * hidden))
            .enumerate()
        {
            let start = start_pos + n * CHUNK;
            for (j, (&token, x)) in chunk.iter().zip(x.chunks_exact_mut(hidden)).enumerate() {
                embedding.clear();
                let row = match mm.and_then(|m| m.embed_at(start + j)) {
                    Some(image) => image,
                    None => {
                        c.row_into(EMBEDDINGS, token as usize, &mut embedding)?;
                        &embedding
                    }
                };
                if row.len() != hidden {
                    return Err("token embeddings have the wrong width".into());
                }
                x.copy_from_slice(row);
            }
            let mrope = mm
                .filter(|m| m.chunk_needs_mrope(start, chunk.len(), self.rope_delta))
                .map(|m| m.chunk_mrope_flat(start, chunk.len()));
            let end = start + chunk.len();
            let here: Vec<_> = cuts
                .iter()
                .copied()
                .filter(|&at| at > start && at <= end)
                .collect();
            let pass = Pass {
                device: device.clone(),
                checkpoint: c,
                shape: self.shape,
                count: chunk.len(),
                position: start,
                rotary: Rotary::new(
                    &self.shape,
                    chunk.len(),
                    start,
                    self.rope_delta,
                    mrope.as_deref(),
                ),
                cuts: here.iter().map(|&at| at - start).collect(),
            };
            let mut copies: Vec<Snapshot> = here.iter().map(|_| Vec::new()).collect();
            pass.run(
                &mut self.layers,
                &self.final_norm.0,
                x,
                &mut scratch,
                &mut copies,
            )?;
            for (pos, states) in here.into_iter().zip(copies) {
                snapshots.push(Qwen35PromptSnap {
                    pos,
                    rope_delta: mm.map_or(self.rope_delta, |m| m.rope_delta_at(pos)),
                    states,
                });
            }
        }
        if let Some(m) = mm {
            self.rope_delta = m.rope_delta_at(start_pos + tokens.len());
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;

    use super::*;
    use crate::qwen35::synthetic::{checkpoint, config, noise, tensors};
    use crate::vision::tests::filled_image;

    const HIDDEN: usize = 4096;

    fn model() -> Checkpoint {
        checkpoint(config(), tensors(&config()))
    }

    /// The tokens of the text at `range`; another `seed` gives another text.
    fn text(range: Range<usize>, seed: usize) -> Vec<u32> {
        range.map(|i| noise(i + seed) % 64).collect()
    }

    struct Reading<'a> {
        checkpoint: &'a Checkpoint,
        model: Qwen35,
        rows: Vec<u32>,
        snapshots: Vec<Qwen35PromptSnap>,
    }

    impl<'a> Reading<'a> {
        fn new(checkpoint: &'a Checkpoint) -> Self {
            Self {
                checkpoint,
                model: Qwen35::new(checkpoint).unwrap(),
                rows: Vec::new(),
                snapshots: Vec::new(),
            }
        }

        fn read(
            &mut self,
            start: usize,
            tokens: &[u32],
            mm: Option<&PromptMultimodal>,
            cuts: &[usize],
        ) -> Vec<u32> {
            let rows = self
                .model
                .hidden_states(
                    self.checkpoint,
                    tokens,
                    start,
                    mm,
                    cuts,
                    &mut self.snapshots,
                )
                .unwrap();
            let rows = bits(&rows);
            self.rows.extend_from_slice(&rows);
            rows
        }

        fn rewind(&mut self, to: usize) {
            let at = self.snapshots.iter().position(|s| s.pos == to).unwrap();
            let snapshot = &self.snapshots[at];
            assert!(
                self.model
                    .restore_prompt_snapshot(self.checkpoint, snapshot)
            );
            self.rows.truncate(to * HIDDEN);
        }
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn same(a: &[u32], b: &[u32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        if let Some(at) = a.iter().zip(b).position(|(a, b)| a != b) {
            panic!(
                "{what}: token {} value {}: {} vs {}",
                at / HIDDEN,
                at % HIDDEN,
                f32::from_bits(a[at]),
                f32::from_bits(b[at])
            );
        }
    }

    fn same_snapshots(a: &[Qwen35PromptSnap], b: &[Qwen35PromptSnap], what: &str) {
        let places = |s: &[Qwen35PromptSnap]| s.iter().map(|s| s.pos).collect::<Vec<_>>();
        assert_eq!(places(a), places(b), "{what}");
        for (a, b) in a.iter().zip(b) {
            assert_eq!(a.rope_delta, b.rope_delta, "{what}: at {}", a.pos);
            // The two recurrent layers.
            assert_eq!((a.states.len(), b.states.len()), (2, 2), "{what}");
            for (a, b) in a.states.iter().zip(&b.states) {
                same(&bits(a), &bits(b), &format!("{what}: snapshot"));
            }
        }
    }

    /// One pass with places on the way leaves what one pass for each piece leaves, also at the
    /// end of a chunk and one token to either side of it.
    #[test]
    fn cuts_and_chunk_ends_change_no_bit() {
        let c = model();
        let cases: [(usize, usize, &[usize]); 5] = [
            (0, 600, &[511]),
            (0, 600, &[512]),
            (0, 600, &[513]),
            (30, 330, &[30, 31, 329, 330]),
            // Read on from a state that ends inside a block of keys.
            (45, 700, &[100, 557, 558]),
        ];
        for (start, end, cuts) in cases {
            let what = format!("{start}..{end} cut at {cuts:?}");
            let (mut joined, mut split) = (Reading::new(&c), Reading::new(&c));
            for reading in [&mut joined, &mut split] {
                if start > 0 {
                    reading.read(0, &text(0..start, 0), None, &[]);
                }
            }
            joined.read(start, &text(start..end, 0), None, cuts);
            let mut from = start;
            for &to in cuts.iter().chain([&end]) {
                if to > from {
                    split.read(from, &text(from..to, 0), None, cuts);
                    from = to;
                }
            }
            same(&joined.rows, &split.rows, &what);
            same_snapshots(&joined.snapshots, &split.snapshots, &what);
        }
    }

    #[test]
    fn a_rewind_and_an_edited_end_read_as_a_fresh_start() {
        let c = model();
        let mut kept = Reading::new(&c);
        kept.read(0, &text(0..600, 0), None, &[100, 300, 512]);
        let first = kept.rows.clone();

        // The same text again from a shorter prefix.
        kept.rewind(300);
        kept.read(300, &text(300..600, 0), None, &[]);
        same(&kept.rows, &first, "read again");

        // Another end from a still shorter one: what was read past it must not be seen.
        kept.rewind(100);
        kept.read(100, &text(100..400, 7000), None, &[]);
        let mut fresh = Reading::new(&c);
        let edited = [text(0..100, 0), text(100..400, 7000)].concat();
        fresh.read(0, &edited, None, &[]);
        same(&kept.rows, &fresh.rows, "edited end");
        assert_ne!(kept.rows[100 * HIDDEN..], first[100 * HIDDEN..400 * HIDDEN]);
    }

    /// The tokens of an image and those after it take positions in three axes, also after a
    /// rewind to before, into and past the image.
    #[test]
    fn images_keep_their_positions() {
        let c = model();
        let image = filled_image(40, |i| (i % 97) as f32 / 97.0 - 0.5);
        let mm = PromptMultimodal::build(120, vec![image]);
        let tokens = text(0..120, 0);
        let cuts = [30, 41, 48, 57, 90];
        let (mut joined, mut split) = (Reading::new(&c), Reading::new(&c));
        joined.read(0, &tokens, Some(&mm), &cuts);
        let mut from = 0;
        for to in cuts.into_iter().chain([120]) {
            split.read(from, &tokens[from..to], Some(&mm), &cuts);
            from = to;
        }
        same(&joined.rows, &split.rows, "split");
        same_snapshots(&joined.snapshots, &split.snapshots, "split");
        let whole = joined.rows.clone();
        for to in [90, 57, 48, 41, 30] {
            joined.rewind(to);
            joined.read(to, &tokens[to..], Some(&mm), &[]);
            same(&joined.rows, &whole, &format!("again from {to}"));
        }
        // A rewind to before the image also forgets how far it moved the positions back, which
        // text read without the image's map would show.
        joined.rewind(30);
        let again = joined.read(30, &tokens[30..40], None, &[]);
        let mut fresh = Reading::new(&c);
        let plain = fresh.read(0, &tokens[..40], None, &[]);
        same(&again, &plain[30 * HIDDEN..], "before the image");
        // The image changed what follows it.
        let mut without = Reading::new(&c);
        without.read(0, &tokens, None, &[]);
        assert_ne!(without.rows[100 * HIDDEN..], whole[100 * HIDDEN..]);
    }

    /// The last product of the last layer only meets the final norm, which must refuse it.
    #[test]
    fn a_last_layer_that_overflows_is_an_error() {
        let mut made = tensors(&config());
        let huge = half::bf16::from_f32(3e38).to_le_bytes();
        for tensor in &mut made {
            if tensor.name.ends_with("layers.2.mlp.down_proj.scales") {
                tensor.bytes = huge.repeat(tensor.bytes.len() / 2);
            }
        }
        let c = checkpoint(config(), made);
        let mut model = Qwen35::new(&c).unwrap();
        let failed = model.hidden_states(&c, &text(0..3, 0), 0, None, &[], &mut Vec::new());
        assert!(failed.err().unwrap().contains("non-finite"));
    }

    /// A pass that fails after its first chunk leaves the decoder refusing more tokens until it
    /// goes back to a state it kept.
    #[test]
    fn a_failed_append_is_undone_by_a_rewind() {
        let c = model();
        let mut decoder = c.decoder().unwrap();
        let (_, snapshots) = decoder.hidden_states(&text(0..200, 0), &[100]).unwrap();
        // Refused before anything is read.
        assert!(decoder.hidden_states(&[64], &[]).is_err());
        decoder.hidden_states(&text(200..201, 0), &[]).unwrap();
        // A broken image in the second chunk of the next pass.
        let broken = PromptMultimodal::build(900, vec![filled_image(750, |_| f32::NAN)]);
        decoder.set_multimodal(Some(Arc::new(broken)));
        let failed = decoder
            .hidden_states(&text(201..900, 0), &[])
            .err()
            .unwrap();
        assert!(failed.contains("non-finite"), "{failed}");
        decoder.set_multimodal(None);
        let refused = decoder.hidden_states(&[1], &[]).err().unwrap();
        assert!(refused.contains("invalid"), "{refused}");
        assert!(decoder.restore_prompt_snapshot(&snapshots[0]));
        let (rows, _) = decoder.hidden_states(&text(100..900, 0), &[]).unwrap();
        let mut fresh = Reading::new(&c);
        let whole = fresh.read(0, &text(0..900, 0), None, &[]);
        same(&bits(&rows), &whole[100 * HIDDEN..], "after the failure");
    }
}
