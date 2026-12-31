//! The beam search and the greedy search over the encoder output, queued behind the encoder. The reference engine
//! wants the greedy tokens to tell whether the speaker has finished and the beam's tokens as the transcript.
use crate::{
    Run,
    gpu::{Buffer, Gpu, Graph, Result, Shared, launch},
    weights::Weights,
};
use bytemuck::{Pod, Zeroable};
use tinyasr::Codes;

const DIM: usize = 512;
const TOKENS: usize = 2080;
/// Rows scored in a round: four paths and the greedy search.
const LINES: usize = 5;
/// Reports per row in `vote`.
const WARPS: usize = TOKENS / 32;
/// Rounds in a graph.
const ROUNDS: usize = 32;
const FOUND: usize = 4096;
/// Bytes of `Search` and `Votes` in kernels.cu, with room to spare.
const STATE: usize = 65536 * 16 + 7 * 128 * 48 + 4096;
const VOTES: usize = 36;
/// Sizes of `decoder_weights`: embedding, grouped and depthwise convolution with bias, language, gate, then weight
/// and bias of the gated block's two layers, the context, the encoder, the token and the duration projections.
const SIZES: [usize; 18] = [
    TOKENS * DIM,
    6144,
    2048,
    DIM,
    DIM,
    1,
    DIM * DIM,
    DIM,
    DIM * DIM / 2,
    DIM,
    DIM * DIM,
    DIM,
    DIM * DIM,
    DIM,
    TOKENS * DIM,
    TOKENS,
    5 * DIM,
    5,
];

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Token {
    id: u32,
    frame: u32,
    logp: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Found {
    state: i32,
    count: i32,
    greedy: i32,
    beam: [Token; FOUND],
    first: [Token; FOUND],
}

pub type Tokens = Vec<(u32, u32, f32)>;

/// Offsets of a matrix: codes, scales, bias.
#[derive(Clone, Copy)]
struct Matrix(u64, u64, u64);

pub struct Search {
    // Dropped before the memory they use.
    /// The first rows, then `ROUNDS` rounds.
    begin: Option<Graph>,
    rounds: Option<Graph>,
    found: Shared<Found>,
    memory: Vec<Buffer>,
    weights: Offsets,
}

struct Offsets {
    embed: u64,
    conv: u64,
    dw: u64,
    dw_bias: u64,
    lang: u64,
    gate: f32,
    enter: Matrix,
    leave: Matrix,
    context: Matrix,
    /// Floats and bias.
    encoder: (u64, u64),
    tokens: Matrix,
    durations: (u64, u64),
}

impl Search {
    /// `run.rows[steps]` will count the encoder rows, at most `frames`.
    pub fn open(
        gpu: &Gpu,
        w: &[Vec<f32>],
        codes: &Codes<'_>,
        run: &Shared<Run>,
        steps: usize,
        frames: usize,
    ) -> Result<Self> {
        if w.iter().map(Vec::len).ne(SIZES) {
            return Err("Unsupported decoder weights".into());
        }
        let mut weights = Weights::default();
        let [embed, conv, dw, dw_bias, lang] = [0, 1, 2, 3, 4].map(|i| weights.add(&w[i]));
        let mut layer = |i: usize| {
            let (codes, scales) = codes.layers[i].wide();
            Matrix(
                weights.add(&codes),
                weights.add(&scales),
                weights.add(&w[7 + 2 * i]),
            )
        };
        let [enter, leave, context] = [0, 1, 2].map(&mut layer);
        let encoder = (
            weights.dense(DIM, DIM, |j, i| w[12][j * DIM + i]),
            weights.add(&w[13]),
        );
        // INT8 in panels of 64 outputs, words of 4 inputs, from panels of 16.
        let (tokens, scales) = codes.tokens;
        let mut panels = vec![0u8; TOKENS.next_multiple_of(64) * DIM];
        for j in 0..TOKENS {
            for i in 0..DIM {
                panels[(j / 64 * DIM / 4 + i / 4) * 256 + j % 64 * 4 + i % 4] =
                    tokens[(j / 16 * DIM + i) * 16 + j % 16] as u8;
            }
        }
        let tokens = Matrix(
            weights.add(&panels),
            weights.add(&scales[..TOKENS]),
            weights.add(&w[15]),
        );
        let weights_at = Offsets {
            embed,
            conv,
            dw,
            dw_bias,
            lang,
            gate: w[5][0],
            enter,
            leave,
            context,
            encoder,
            tokens,
            durations: (weights.add(&w[16]), weights.add(&w[17])),
        };
        let memory = vec![
            weights.upload(gpu)?,
            gpu.alloc(STATE)?,
            gpu.alloc(frames * DIM * 4)?,
            gpu.alloc(LINES * DIM * 4)?,
            gpu.alloc(LINES * WARPS * VOTES)?,
            gpu.alloc(LINES * 5 * 4)?,
        ];
        let mut search = Self {
            begin: None,
            rounds: None,
            found: gpu.shared(1)?,
            memory,
            weights: weights_at,
        };
        let (state, sizes, found) = (search.memory[1].ptr(), run.ptr(), search.found.ptr());
        let steps = steps as i32;
        // SAFETY: as in `round`.
        search.begin =
            Some(gpu.record(|| unsafe {
                launch!(gpu, "begin", [1, 1], 32, state, sizes, steps, found)
            })?);
        search.rounds = Some(gpu.record(|| (0..ROUNDS).try_for_each(|_| search.round(gpu)))?);
        Ok(search)
    }

    fn round(&self, gpu: &Gpu) -> Result<()> {
        self.launch(gpu, 7)
    }

    /// `which`: a bit for each of the three kernels.
    fn launch(&self, gpu: &Gpu, which: u32) -> Result<()> {
        let [w, state, ep, h, votes, durations] = [0, 1, 2, 3, 4, 5].map(|i| self.memory[i].ptr());
        let o = &self.weights;
        let at = |m: Matrix| [w + m.0, w + m.1, w + m.2];
        let ([a0, a1, a2], [b0, b1, b2], [c0, c1, c2]) = (at(o.enter), at(o.leave), at(o.context));
        let [t0, t1, t2] = at(o.tokens);
        let found = self.found.ptr();
        // SAFETY: the arguments match kernels.cu and the buffers hold all rows.
        unsafe {
            if which & 1 != 0 {
                launch!(
                    gpu,
                    "advance",
                    [LINES, 1],
                    512,
                    state,
                    ep,
                    w + o.embed,
                    w + o.conv,
                    w + o.dw,
                    w + o.dw_bias,
                    a0,
                    a1,
                    a2,
                    b0,
                    b1,
                    b2,
                    c0,
                    c1,
                    c2,
                    w + o.lang,
                    o.gate,
                    h
                )?;
            }
            if which & 2 != 0 {
                let (dur, bias) = (w + o.durations.0, w + o.durations.1);
                launch!(
                    gpu,
                    "vote",
                    [WARPS.div_ceil(2), 1],
                    256,
                    state,
                    h,
                    t0,
                    t1,
                    t2,
                    dur,
                    bias,
                    votes,
                    durations
                )?;
            }
            if which & 4 != 0 {
                launch!(gpu, "decide", [1, 1], 160, state, votes, durations, found)?;
            }
            Ok(())
        }
    }

    /// The projection of the encoder output, as a product for the encoder's own graph: weights, bias, target.
    pub fn projection(&self) -> [u64; 3] {
        let (w, m) = (self.memory[0].ptr(), self.weights.encoder);
        [w + m.0, w + m.1, self.memory[2].ptr()]
    }

    /// Queues the search over the projected rows.
    pub fn queue(&self, gpu: &Gpu, frames: usize) -> Result<()> {
        gpu.replay(self.begin.as_ref().ok_or("no search graph")?)?;
        self.more(gpu, frames + frames / 2 + 8)
    }

    fn more(&self, gpu: &Gpu, rounds: usize) -> Result<()> {
        let graph = self.rounds.as_ref().ok_or("no search graph")?;
        (0..rounds.div_ceil(ROUNDS)).try_for_each(|_| gpu.replay(graph))
    }

    /// The tokens of the beam and of the greedy search. The queue must be empty; this queues more while paths are open.
    pub fn finish(&self, gpu: &Gpu, frames: usize) -> Result<(Tokens, Tokens)> {
        // Six rounds a frame at most, for either search.
        for _ in 0..=6 * frames / ROUNDS + 1 {
            if self.found[0].state != 0 {
                break;
            }
            self.more(gpu, ROUNDS)?;
            gpu.wait()?;
        }
        let found = &self.found[0];
        if found.state != 1 {
            return Err(format!("the search ended in state {}", found.state));
        }
        let list = |tokens: &[Token], count: i32| {
            let tokens = tokens[..count as usize].iter();
            tokens.map(|t| (t.id, t.frame, t.logp)).collect()
        };
        Ok((
            list(&found.beam, found.count),
            list(&found.first, found.greedy),
        ))
    }
}

#[cfg(test)]
impl Search {
    /// Microseconds per launch of the two products, and per round of the latest window's search in graphs, each the
    /// least of `count` runs.
    pub fn profile(&self, gpu: &Gpu, count: usize) -> [f64; 3] {
        let least = |graphs: &[&Graph]| {
            let run = |_| {
                gpu.replay(self.begin.as_ref().unwrap()).unwrap();
                let from = gpu.mark();
                graphs.iter().for_each(|g| gpu.replay(g).unwrap());
                gpu.between(from, gpu.mark())
            };
            (0..count).map(run).fold(f64::MAX, f64::min)
        };
        let only = |i: usize| gpu.record(|| (0..100).try_for_each(|_| self.launch(gpu, 1 << i)));
        let (advance, vote) = (only(0).unwrap(), only(1).unwrap());
        let rounds = self.rounds.as_ref().unwrap();
        [
            least(&[&advance]) / 100.,
            least(&[&vote]) / 100.,
            least(&[rounds; 2]) / (2 * ROUNDS) as f64,
        ]
    }
}
