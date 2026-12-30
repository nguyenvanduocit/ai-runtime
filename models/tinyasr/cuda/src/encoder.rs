//! From mel features to the encoder output in one recorded graph per size.
use crate::{
    ADD, BIAS, CLAMP, INIT, Run, SCALE, SILU, SWASH, Step, TRIPLE,
    gpu::{Buffer as Memory, Gpu, Graph, Result, Shared},
    product,
    search::{Search, Tokens},
    weights::Weights,
};
use std::collections::HashMap;
use tinyasr::Codes;
use tinyasr::graph::{Buffer, Graph as Program, Grid, MAX_ROWS};

const MELS: usize = 80;
const DIM: usize = 256;
const OUT: usize = 512;
/// Features of the longest window: (t - 7) / 2 embedding rows, padded to four.
pub const MAX_FRAMES: usize = 2 * MAX_ROWS + 7;
/// Embedding rows a graph can hold. Most windows end well before 20 s.
const SIZES: [usize; 11] = [32, 64, 96, 128, 192, 256, 384, 512, 640, 1024, MAX_ROWS];

// Indices into Run::rows and Run::chunk.
const FULL: usize = 0; // then halves and quarters
const CONV: usize = 3; // then the second and the third convolution, times their bins
const STEPS: usize = 6; // output rows
const INPUT: usize = 7; // feature frames

/// A launch whose grid depends on the size.
struct Launch {
    name: &'static str,
    step: Step,
    args: Vec<u64>,
    /// Added after the pointers.
    last: Option<f32>,
}

/// Work memory for windows of up to `rows`, and the graphs that use it.
struct Arena {
    rows: usize,
    launches: Vec<Launch>,
    graphs: Vec<(usize, Graph)>,
    _memory: Vec<Memory>,
    // Mapped host memory
    input: Shared<f32>,
    output: Shared<f32>,
}

/// Where a program buffer lives.
#[derive(Clone, Copy)]
enum Place {
    Work(usize),
    Weight(u64),
    /// Offsets of the codes and of the scales.
    Int4(u64, u64),
}

struct Front {
    /// Weight and bias offsets: three convolutions, depthwise, two pointwise and the projection.
    layers: [(u64, u64); 7],
    hidden: usize,
}

/// The latest output and its tokens.
struct Last {
    output: Vec<f32>,
    beam: Tokens,
    greedy: Tokens,
}

pub struct Encoder {
    // Dropped before the memory they use.
    arenas: Vec<Arena>,
    run: Shared<Run>,
    lang: Shared<f32>,
    weights: Memory,
    front: Front,
    work: Vec<usize>,
    places: Vec<Place>,
    steps: Vec<tinyasr::graph::Step>,
    search: Search,
    /// False once a search failed. Its buffers stay, the graphs refer to them.
    searching: bool,
    last: Option<Last>,
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    marks: std::cell::RefCell<Option<Vec<(&'static str, cuda_core::sys::CUevent)>>>,
    gpu: Gpu,
}

impl Encoder {
    /// `front`: weight and bias of every front end layer in the layout of the checkpoint.
    /// `decoder`: the matrices of the search as floats, and as codes.
    pub fn open(
        program: Program<'_>,
        front: &[Vec<f32>],
        decoder: (&[Vec<f32>], &Codes<'_>),
    ) -> Result<Self> {
        let gpu = Gpu::new()?;
        let mut weights = Weights::default();
        let front = Front::pack(&mut weights, front)?;
        // Repacking the INT4 matrices takes most of the load time.
        let int4: Vec<_> = program
            .buffers
            .iter()
            .enumerate()
            .filter_map(|(i, b)| match b {
                Buffer::Int4(w) => Some((i, w)),
                _ => None,
            })
            .collect();
        let mut packed: Vec<Option<(Vec<u8>, Vec<f32>)>> = Vec::new();
        packed.resize_with(program.buffers.len(), || None);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..8)
                .map(|first| {
                    let int4 = &int4;
                    scope.spawn(move || {
                        let own = int4.iter().skip(first).step_by(8);
                        own.map(|(i, w)| (*i, w.wide())).collect::<Vec<_>>()
                    })
                })
                .collect();
            for job in jobs {
                for (i, w) in job.join().map_err(|_| "packing the weights failed")? {
                    packed[i] = Some(w);
                }
            }
            Ok::<_, String>(())
        })?;
        let mut work = Vec::new();
        let mut places = Vec::new();
        let dense: HashMap<_, _> = program
            .steps
            .iter()
            .filter(|s| s.name == "zap_dense")
            .map(|s| (s.buffers[1], (s.dims[0] as usize, s.dims[1] as usize)))
            .collect();
        for (i, (buffer, packed)) in program.buffers.iter().zip(&packed).enumerate() {
            places.push(match (buffer, packed) {
                (Buffer::Temp(n), _) => {
                    work.push(*n);
                    Place::Work(work.len() - 1)
                }
                (Buffer::Values(v), _) => Place::Weight(match dense.get(&i) {
                    // from the CPU's panels of 16 outputs
                    Some(&(n, k)) => weights.dense(n, k, |j, l| v[(j / 16 * k + l) * 16 + j % 16]),
                    None => weights.add(v),
                }),
                (Buffer::Relative(v), _) => Place::Weight(weights.add(v)),
                (_, Some((codes, scales))) => Place::Int4(weights.add(codes), weights.add(scales)),
                _ => return Err("Unsupported weight layout".into()),
            });
        }
        let weights = weights.upload(&gpu)?;
        let run = gpu.shared(1)?;
        let search = Search::open(&gpu, decoder.0, decoder.1, &run, STEPS, MAX_ROWS / 2)?;
        let mut encoder = Self {
            arenas: Vec::new(),
            run,
            lang: gpu.shared(DIM)?,
            weights,
            front,
            work,
            places,
            steps: program.steps,
            search,
            searching: true,
            last: None,
            #[cfg(test)]
            marks: Default::default(),
            gpu,
        };
        for rows in [64, 96, 128, 192, 256, 384, 640] {
            encoder.prepare(rows)?;
        }
        Ok(encoder)
    }

    /// Records the graph for windows of up to `rows` unless it exists. Returns its arena and its place in it.
    fn prepare(&mut self, rows: usize) -> Result<(usize, usize)> {
        let size = *SIZES
            .iter()
            .find(|&&s| s >= rows)
            .ok_or("window too long")?;
        let most = if size <= 640 { 640 } else { MAX_ROWS };
        let arena = match self.arenas.iter().position(|a| a.rows == most) {
            Some(i) => i,
            None => {
                let arena = self.arena(most)?;
                self.arenas.push(arena);
                self.arenas.len() - 1
            }
        };
        let found = self.arenas[arena].graphs.iter().position(|g| g.0 == size);
        let graph = match found {
            Some(i) => i,
            None => {
                let recorded = self.gpu.record(|| self.launch(&self.arenas[arena], size))?;
                self.arenas[arena].graphs.push((size, recorded));
                self.arenas[arena].graphs.len() - 1
            }
        };
        Ok((arena, graph))
    }

    fn arena(&self, rows: usize) -> Result<Arena> {
        let gpu = &self.gpu;
        let mut memory = Vec::new();
        let mut alloc = |floats: usize| {
            memory.push(gpu.alloc(floats * 4)?);
            Ok::<_, String>(memory[memory.len() - 1].ptr())
        };
        let work = self
            .work
            .iter()
            .map(|n| alloc(n * rows))
            .collect::<Result<Vec<_>>>()?;
        let frames = 2 * rows + 7;
        let input = gpu.shared::<f32>(frames * MELS)?;
        let output = gpu.shared::<f32>(rows / 2 * OUT)?;
        let w = self.weights.ptr();
        let mut launches = Vec::new();
        let mut push = |name, step, args: &[u64], last| {
            launches.push(Launch {
                name,
                step,
                args: args.to_vec(),
                last,
            })
        };

        // Three convolutions, a ConvNeXt block and the projection.
        let features = alloc(frames * MELS)?;
        let rows_of = |m: usize, n: usize| Step {
            m: m as i32,
            n: n as i32,
            ..Default::default()
        };
        push("copy", rows_of(INPUT, MELS), &[input.ptr(), features], None);
        let mut x = features;
        let shapes = [
            // inputs, outputs, input bins, output bins, time stride, bin stride, bin padding
            (1, 16, 80, 80, 1, 1, 1),
            (16, 64, 80, 39, 2, 2, 0),
            (64, 128, 39, 19, 1, 2, 0),
        ];
        for (i, (cin, n, width, fo, st, sf, pf)) in shapes.into_iter().enumerate() {
            let y = alloc(frames.div_ceil(if i == 0 { 1 } else { 2 }) * fo * n)?;
            let step = Step {
                m: (CONV + i) as i32,
                n: n as i32,
                k: 9 * cin,
                flags: BIAS | SWASH,
                width,
                fo: fo as i32,
                cin,
                st,
                sf,
                pf,
                ..Default::default()
            };
            let (weight, bias) = self.front.layers[i];
            push("conv3", step, &[x, w + weight, w + bias, y], None);
            x = y;
        }
        let bins = CONV + 2;
        let layer = |i: usize| (w + self.front.layers[i].0, w + self.front.layers[i].1);
        let y = alloc(rows * 19 * 128)?;
        let (weight, bias) = layer(3);
        let step = Step {
            fo: 19,
            ..rows_of(bins, 128)
        };
        push("depthwise", step, &[x, weight, bias, y], None);
        let hidden = alloc(rows * 19 * self.front.hidden)?;
        let linear = |m: usize, n: usize, k: usize, flags| Step {
            k: k as i32,
            flags,
            ..rows_of(m, n)
        };
        let (weight, bias) = layer(4);
        let step = linear(bins, self.front.hidden, 128, BIAS | SWASH);
        push("linear_float", step, &[y, weight, bias, 0, hidden, 0], None);
        let (weight, bias) = layer(5);
        let step = linear(bins, 128, self.front.hidden, BIAS | ADD);
        push("linear_float", step, &[hidden, weight, bias, x, y, 0], None);
        let (weight, bias) = layer(6);
        let step = Step {
            a: 0.15,
            ..linear(FULL, DIM, 19 * 128, BIAS | SCALE | CLAMP)
        };
        let args = [y, weight, bias, self.lang.ptr(), work[0], 0];
        push("linear_float", step, &args, None);

        // The Zapformer layers.
        let at = |b: usize| match self.places[b] {
            Place::Work(i) => work[i],
            Place::Weight(offset) | Place::Int4(offset, _) => w + offset,
        };
        let mut steps = self.steps.iter().peekable();
        while let Some(op) = steps.next() {
            let ds = op.ds.ilog2() as usize;
            let b = &op.buffers;
            let d = op.dims[0] as usize;
            let [fa, fb, fc, fe] = op.factors;
            let step = Step {
                a: fa,
                b: fb,
                c: fc,
                e: fe,
                ..rows_of(ds, d)
            };
            match op.name {
                "zap_int4" | "zap_dense" => {
                    let mut step = Step {
                        k: op.dims[1] as i32,
                        ..step
                    };
                    for (bit, flag) in [ADD, SILU, TRIPLE, BIAS].into_iter().enumerate() {
                        if op.dims[2] >> bit & 1 == 1 {
                            step.flags |= flag;
                        }
                    }
                    let (mut out, mut second) = (at(b[5]), 0);
                    // The scaled copies that follow a product need no pass of their own.
                    if let Some(next) =
                        steps.next_if(|s| s.buffers[0] == b[5] && s.name == "zap_init")
                    {
                        (step.a, step.b) = (next.factors[0], next.factors[1]);
                        step.flags |= INIT;
                        second = at(next.buffers[1]);
                    } else if let Some(next) =
                        steps.next_if(|s| s.buffers[0] == b[5] && s.name == "zap_copy")
                    {
                        out = at(next.buffers[1]);
                    }
                    let (x, bias, skip) = (at(b[0]), at(b[3]), at(b[4]));
                    if let Place::Int4(codes, scales) = self.places[b[1]] {
                        let args = [x, w + codes, w + scales, bias, skip, out, second];
                        push("linear_int4", step, &args, None);
                    } else {
                        let args = [x, at(b[1]), bias, skip, out, second];
                        push("linear_float", step, &args, None);
                    }
                }
                _ => {
                    let name = match op.name {
                        "zap_rms" => "rms",
                        "zap_gates" => "gates",
                        "zap_attention" => "attention",
                        "zap_mean" => "means",
                        "zap_depth" => "depth",
                        "zap_mix" => "mix",
                        "zap_seq" => "sequence",
                        other => return Err(format!("Unknown operation {other}")),
                    };
                    let args: Vec<u64> = b.iter().map(|&b| at(b)).collect();
                    let last = (name == "sequence").then(|| f32::from_bits(op.dims[3]));
                    push(name, step, &args, last);
                    debug_assert!(!matches!(op.grid, Grid::Matmul));
                }
            }
        }
        push("copy", rows_of(1, OUT), &[work[0], output.ptr()], None);
        let [weight, bias, target] = self.search.projection();
        let args = [work[0], weight, bias, 0, target, 0];
        push("linear_float", linear(1, OUT, OUT, BIAS), &args, None);
        Ok(Arena {
            rows,
            launches,
            graphs: Vec::new(),
            _memory: memory,
            input,
            output,
        })
    }

    /// Queues every launch with grids for `size` embedding rows.
    fn launch(&self, arena: &Arena, size: usize) -> Result<()> {
        let limit = |m: i32| match m as usize {
            m @ 0..3 => size >> m,
            CONV => (2 * size + 7) * 80,
            4 => (size + 3) * 39,
            5 => size * 19,
            STEPS => size / 2,
            _ => 2 * size + 7,
        };
        for l in &arena.launches {
            let (rows, n) = (limit(l.step.m), l.step.n as usize);
            let (grid, threads) = match l.name {
                "linear_int4" | "linear_float" => product(l.name, rows, n, l.step.k as usize),
                "conv3" => ([n.div_ceil(64), rows.div_ceil(8)], 64),
                "copy" => ([(rows * n).div_ceil(256), 1], 256),
                "depthwise" => ([rows, 1], 128),
                "rms" => ([rows, 1], 64),
                "gates" | "means" => ([n / 32, 1], 256),
                "attention" => ([4, rows], 128),
                "depth" => ([n / 128, rows], 128),
                _ => ([rows, 1], 32),
            };
            let run = self.run.ptr();
            let mut args = vec![
                std::ptr::from_ref(&run).cast_mut().cast(),
                std::ptr::from_ref(&l.step).cast_mut().cast(),
            ];
            args.extend(
                l.args
                    .iter()
                    .map(|a| std::ptr::from_ref(a).cast_mut().cast()),
            );
            if let Some(last) = &l.last {
                args.push(std::ptr::from_ref(last).cast_mut().cast());
            }
            #[cfg(test)]
            if let Some(marks) = self.marks.borrow_mut().as_mut() {
                marks.push((l.name, self.gpu.mark()));
            }
            // SAFETY: the pointers match kernels.cu and each buffer holds the arena's largest window.
            unsafe { self.gpu.launch(l.name, grid, threads, &mut args) }?;
        }
        Ok(())
    }

    /// The reference encoder's output for features of 80 mels, 512 values a row.
    pub fn run(
        &mut self,
        features: &[f32],
        lang: &[f32],
        chunk: usize,
        left: usize,
    ) -> Result<Vec<f32>> {
        let frames = features.len() / MELS;
        let embed = frames.saturating_sub(7) / 2;
        if embed == 0 {
            return Ok(Vec::new());
        }
        let rows = embed.next_multiple_of(4);
        let (arena, graph) = self.prepare(rows)?;
        let mut run = Run {
            left: left.checked_div(chunk).unwrap_or(0) as i32,
            last: embed as i32 - 1,
            ..Default::default()
        };
        for ds in 0..3 {
            run.rows[FULL + ds] = (rows >> ds) as i32;
            run.chunk[FULL + ds] = (chunk >> ds) as i32;
        }
        run.rows[CONV] = ((frames - 2) * 80) as i32;
        run.rows[CONV + 1] = ((embed + 2) * 39) as i32;
        run.rows[CONV + 2] = (embed * 19) as i32;
        let steps = embed.div_ceil(2);
        run.rows[STEPS] = steps as i32;
        run.rows[INPUT] = frames as i32;
        self.run[0] = run;
        self.lang.copy_from_slice(lang);
        let arena = &mut self.arenas[arena];
        arena.input[..features.len()].copy_from_slice(features);
        self.last = None;
        self.gpu.replay(&arena.graphs[graph].1)?;
        // A streaming window goes on from the tokens before it, which only the CPU knows.
        let search = self.searching && chunk == 0;
        if search {
            self.search.queue(&self.gpu, steps)?;
        }
        self.gpu.wait()?;
        let out = arena.output[..steps * OUT].to_vec();
        if out.iter().any(|v| !v.is_finite()) {
            return Err("the encoder output is not finite".into());
        }
        if search {
            match self.search.finish(&self.gpu, steps) {
                Ok((beam, greedy)) => {
                    let output = out.clone();
                    self.last = Some(Last {
                        output,
                        beam,
                        greedy,
                    });
                }
                Err(e) => {
                    eprintln!("CUDA search failed, switching to CPU: {e}");
                    self.searching = false;
                }
            }
        }
        Ok(out)
    }
}

impl Encoder {
    /// The tokens of the latest output, for the two searches that ran along.
    pub fn tokens(&self, output: &[f32], beam: usize) -> Option<Tokens> {
        let last = self.last.as_ref().filter(|l| l.output == output)?;
        match beam {
            1 => Some(last.greedy.clone()),
            4 => Some(last.beam.clone()),
            _ => None,
        }
    }
}

#[cfg(test)]
impl Encoder {
    /// Milliseconds on the GPU for the encoder's graph, the least of `count` runs.
    pub fn graph_time(&mut self, frames: usize, count: usize) -> f64 {
        let rows = ((frames - 7) / 2).next_multiple_of(4);
        let (arena, graph) = self.prepare(rows).unwrap();
        let run = |_| {
            let from = self.gpu.mark();
            self.gpu
                .replay(&self.arenas[arena].graphs[graph].1)
                .unwrap();
            self.gpu.between(from, self.gpu.mark()) / 1e3
        };
        (0..count).map(run).fold(f64::MAX, f64::min)
    }

    pub fn profile_search(&self) -> [f64; 3] {
        self.search.profile(&self.gpu, 40)
    }

    /// Rows, outputs and inputs of every launch.
    pub fn steps(&self, frames: usize) -> Vec<(usize, usize, usize)> {
        let rows = ((frames - 7) / 2).next_multiple_of(4);
        let run = &self.run[0];
        assert_eq!(run.rows[0] as usize, rows);
        self.arenas[0]
            .launches
            .iter()
            .map(|l| {
                (
                    run.rows[l.step.m as usize] as usize,
                    l.step.n as usize,
                    l.step.k as usize,
                )
            })
            .collect()
    }

    /// The least time of every launch over `count` passes, in microseconds.
    pub fn profile(&mut self, frames: usize, count: usize) -> Vec<(&'static str, f64)> {
        let rows = ((frames - 7) / 2).next_multiple_of(4);
        let (arena, _) = self.prepare(rows).unwrap();
        let size = *SIZES.iter().find(|&&s| s >= rows).unwrap();
        let mut least = Vec::new();
        for _ in 0..count {
            *self.marks.borrow_mut() = Some(Vec::new());
            self.launch(&self.arenas[arena], size).unwrap();
            let mut marks = self.marks.borrow_mut().take().unwrap();
            marks.push(("end", self.gpu.mark()));
            for (i, pair) in marks.windows(2).enumerate() {
                let us = self.gpu.between(pair[0].1, pair[1].1);
                if i == least.len() {
                    least.push((pair[0].0, us));
                } else {
                    least[i].1 = us.min(least[i].1);
                }
            }
        }
        least
    }

    /// A work buffer after `run`.
    pub fn work(&self, buffer: usize, len: usize) -> Vec<f32> {
        let mut data = vec![0.; len];
        self.gpu
            .read(&self.arenas[0]._memory[buffer], &mut data)
            .unwrap();
        data
    }
}

impl Front {
    fn pack(weights: &mut Weights, front: &[Vec<f32>]) -> Result<Self> {
        let [c0, b0, c1, b1, c2, b2, dw, db, p1, pb1, p2, pb2, out, ob] = front else {
            return Err("Unsupported front end".into());
        };
        let hidden = pb1.len();
        let sizes = [
            144,
            9216,
            73728,
            6272,
            128 * hidden,
            128 * hidden,
            256 * 2432,
        ];
        if [c0, c1, c2, dw, p1, p2, out].map(Vec::len) != sizes
            || [b0, b1, b2, db, pb2, ob].map(Vec::len) != [16, 64, 128, 128, 128, 256]
        {
            return Err("Unsupported front end".into());
        }
        // The checkpoint orders inputs by channel, then tap or bin. The kernels read channels last.
        let mut swap = |w: &[f32], n: usize, channels: usize, places: usize| {
            weights.dense(n, channels * places, |j, i| {
                w[(j * channels + i % channels) * places + i / channels]
            })
        };
        let matrices = [
            swap(c0, 16, 1, 9),
            swap(c1, 64, 16, 9),
            swap(c2, 128, 64, 9),
            swap(p1, hidden, 128, 1),
            swap(p2, 128, hidden, 1),
            swap(out, 256, 128, 19),
        ];
        let taps: Vec<f32> = (0..49 * 128).map(|i| dw[i % 128 * 49 + i / 128]).collect();
        let taps = weights.add(&taps);
        let [m0, m1, m2, m4, m5, m6] = matrices;
        let layers = [
            (m0, b0),
            (m1, b1),
            (m2, b2),
            (taps, db),
            (m4, pb1),
            (m5, pb2),
            (m6, ob),
        ]
        .map(|(w, b)| (w, weights.add(b)));
        Ok(Self { layers, hidden })
    }
}
