//! The three networks on the GPU: the backbone, the acoustic layer with its sampler, and the
//! MOSS decoder.
//!
//! Every call only queues work. The codes of a frame stay on the GPU, where both the next frame
//! and the decoder read them, so the CPU waits once per block of frames, in [`Model::read`].
//! Kernels also find their place in the sentence on the GPU, in `cursor`. The launches of a frame
//! are therefore always the same, and one recorded graph replaces about two hundred of them.
use crate::{
    gpu::{Buffer, Gpu, Graph, Result, launch},
    weights::Weights,
};
#[cfg(test)]
use std::ops::Range;

pub const H: usize = 768;
pub const CHANNELS: usize = 16;
/// Prompt and speech rows of one sentence.
pub const POSITIONS: usize = 1024;
/// Speech frames of one sentence.
pub const FRAMES: usize = 300;
/// Most frames the decoder takes at once.
pub const BLOCK: usize = 6;
/// Audio samples of a frame, 80 ms at 48 kHz.
pub const SAMPLES: usize = 3840;

const TEXT: usize = 419;
/// Frames of the first block, for an early start.
pub const FIRST: usize = 2;
const SPEECH_TOKEN: i32 = 5;
const END_TOKEN: i32 = 6;
const MID: usize = 3072;
const ACOUSTIC_MID: usize = 2048;
const STAGES: [(usize, usize); 4] = [(4, 500), (2, 800), (2, 1200), (4, 1600)];
/// Decoder rows of a full block in the last stage.
const ROWS: usize = BLOCK * 32;
/// Every position of the longest sentence in the last decoder stage.
const ROPE: usize = FRAMES * 32;

/// The words of the cursor: the next frame, its place in the backbone cache, the next frame of
/// the decoder, and a zero for the prompt.
const FRAME: usize = 0;
const PLACE: usize = 1;
const DECODED: usize = 2;
const START: usize = 3;

/// A cursor word and the rows per step.
#[derive(Clone, Copy)]
struct At(u64, i32);

/// How a matrix is stored. INT8 has one scale per output.
#[derive(Clone, Copy)]
enum Kind {
    Float,
    Half,
    Byte(u64),
}

struct Matrix {
    ptr: u64,
    cols: usize,
    outs: usize,
    kind: Kind,
}

#[derive(Clone, Copy)]
enum Input {
    Plain,
    Rms(u64),
    Layer(u64, u64),
}

#[derive(Clone, Copy)]
enum Output {
    Set,
    Bias(u64),
    Add,
    Scaled(u64),
    Gelu,
    Swiglu,
}

/// What the layers of one transformer share.
#[derive(Clone, Copy)]
struct Shape {
    width: usize,
    kv: usize,
    split: &'static str,
    attend: &'static str,
    rope: i32,
    window: usize,
    /// Rows in the ring of keys and values.
    capacity: usize,
}

struct Layer {
    qkv: Matrix,
    out: Matrix,
    ff: Matrix,
    down: Matrix,
    norms: [Input; 2],
    /// Scales of q and k, or zero.
    qk: [u64; 2],
    activation: Output,
    residual: [Output; 2],
    keys: Buffer,
    values: Buffer,
}

struct Stage {
    shape: Shape,
    enter: Matrix,
    layers: Vec<Layer>,
    leave: Matrix,
}

struct Graphs {
    /// The codes of a frame whose backbone state is ready, for the first frame.
    first: Graph,
    /// A complete frame.
    next: Graph,
    /// The decoder for the usual block sizes.
    decode: Vec<(usize, Graph)>,
}

pub struct Model {
    graphs: Option<Graphs>,
    gpu: Gpu,
    /// Keeps the memory of every matrix below alive.
    _weights: Buffer,
    backbone: (Shape, Vec<Layer>),
    acoustic: (Shape, Layer),
    decoder: Vec<Stage>,
    text: Matrix,
    audio: u64,
    b_final: u64,
    a_final: u64,
    slot: u64,
    codes_table: u64,
    proj: (Matrix, u64),
    expand: (Matrix, u64),
    rope: Buffer,

    // One sentence.
    tokens: Buffer,
    prompt_codes: Buffer,
    speech: Buffer,
    anchor: Buffer,
    draws: Buffer,
    codes: Buffer,
    status: Buffer,
    cursor: Buffer,
    /// The place of each acoustic pass: 0 for the first two rows, then 2 to 16.
    passes: Buffer,
    /// Rows of the prompt, and the frames queued since.
    prompt: usize,
    spoken: usize,
    decoded: usize,

    // Scratch, sized for the longest prompt.
    x: Buffer,
    qkv: Buffer,
    q: Buffer,
    mixed: Buffer,
    hidden: Buffer,
    local: Buffer,
    logits: Buffer,
    /// The two decoder states: the input and the output of a stage.
    wave: [Buffer; 2],
    audio_out: Buffer,
}

/// Finds the weights in the file and gives their place on the GPU.
struct Loader<'a> {
    file: &'a Weights,
    base: u64,
}

impl Loader<'_> {
    fn floats(&self, name: &str, len: usize) -> Result<u64> {
        Ok(self.base + self.file.offset(name, len * 4)? as u64)
    }

    fn matrix(&self, name: &str, cols: usize, outs: usize, kind: Kind) -> Result<Matrix> {
        let (size, kind) = match kind {
            Kind::Float => (4, kind),
            Kind::Half => (2, kind),
            Kind::Byte(_) => (1, Kind::Byte(self.floats(&format!("{name}_unit"), outs)?)),
        };
        let bytes = cols * outs.next_multiple_of(32) * size;
        let ptr = self.base + self.file.offset(name, bytes)? as u64;
        Ok(Matrix {
            ptr,
            cols,
            outs,
            kind,
        })
    }

    fn gated(&self, gpu: &Gpu, prefix: &str, shape: Shape, d: usize, mid: usize) -> Result<Layer> {
        let kind = if mid == MID {
            Kind::Half
        } else {
            Kind::Byte(0)
        };
        let matrix =
            |name: &str, cols, outs| self.matrix(&format!("{prefix}.{name}"), cols, outs, kind);
        let floats = |name: &str, len| self.floats(&format!("{prefix}.{name}"), len);
        Ok(Layer {
            qkv: matrix("qkv", H, H + 2 * shape.kv)?,
            out: matrix("out", H, H)?,
            ff: matrix("ff", H, 2 * mid)?,
            down: matrix("down", mid, H)?,
            norms: [
                Input::Rms(floats("norm1", H)?),
                Input::Rms(floats("norm2", H)?),
            ],
            qk: [floats("qn", d)?, floats("kn", d)?],
            activation: Output::Swiglu,
            residual: [Output::Add; 2],
            keys: gpu.alloc(shape.capacity * shape.kv * 4)?,
            values: gpu.alloc(shape.capacity * shape.kv * 4)?,
        })
    }

    fn decoder(&self, gpu: &Gpu, prefix: &str, shape: Shape) -> Result<Layer> {
        let matrix = |name: &str, cols, outs| {
            self.matrix(&format!("{prefix}.{name}"), cols, outs, Kind::Float)
        };
        let floats = |name: &str| self.floats(&format!("{prefix}.{name}"), 256);
        Ok(Layer {
            qkv: matrix("qkv", 256, 768)?,
            out: matrix("out", 256, 256)?,
            ff: matrix("ff", 256, 1024)?,
            down: matrix("down", 1024, 256)?,
            norms: [
                Input::Layer(floats("norm1")?, floats("shift1")?),
                Input::Layer(floats("norm2")?, floats("shift2")?),
            ],
            qk: [0; 2],
            activation: Output::Gelu,
            residual: [
                Output::Scaled(floats("gain1")?),
                Output::Scaled(floats("gain2")?),
            ],
            keys: gpu.alloc(shape.capacity * shape.kv * 4)?,
            values: gpu.alloc(shape.capacity * shape.kv * 4)?,
        })
    }
}

impl Model {
    pub fn new(file: &Weights) -> Result<Self> {
        let gpu = Gpu::new()?;
        let weights = gpu.alloc(file.bytes().len())?;
        gpu.write(&weights, 0, file.bytes())?;
        let load = Loader {
            file,
            base: weights.ptr(),
        };
        let shape = Shape {
            width: H,
            kv: 256,
            split: "split_64",
            attend: "attend_64",
            rope: 1,
            window: POSITIONS,
            capacity: POSITIONS,
        };
        let layers = (0..12).map(|i| load.gated(&gpu, &format!("b{i}"), shape, 64, MID));
        let backbone = (shape, layers.collect::<Result<_>>()?);
        let shape = Shape {
            kv: H,
            split: "split_96",
            attend: "attend_96",
            rope: 0,
            window: CHANNELS + 1,
            capacity: CHANNELS + 1,
            ..shape
        };
        let acoustic = (shape, load.gated(&gpu, "a", shape, 96, ACOUSTIC_MID)?);
        let mut decoder = Vec::new();
        for (stage, (count, window)) in STAGES.into_iter().enumerate() {
            let shape = Shape {
                width: 256,
                kv: 256,
                split: "split_64",
                attend: "attend_64",
                rope: 2,
                window,
                // The rows of one block are written before the first of them looks back.
                capacity: window + ((BLOCK * 4) << stage),
            };
            let layers = (0..count).map(|i| load.decoder(&gpu, &format!("c{stage}.{i}"), shape));
            decoder.push(Stage {
                shape,
                enter: load.matrix(&format!("c{stage}.in"), H / factor(stage), 256, Kind::Float)?,
                layers: layers.collect::<Result<_>>()?,
                leave: load.matrix(
                    &format!("c{stage}.last"),
                    256,
                    if stage == 3 { 240 } else { H },
                    Kind::Float,
                )?,
            });
        }
        let rope = gpu.alloc(ROPE * 64 * 4)?;
        let table: Vec<[f32; 2]> = (0..ROPE * 32)
            .map(|i| {
                let angle = (i / 32) as f64 * 10000f64.powf(-((i % 32) as f64) / 32.);
                [angle.sin() as f32, angle.cos() as f32]
            })
            .collect();
        gpu.write(&rope, 0, &table)?;
        let speech = gpu.alloc(4)?;
        gpu.write(&speech, 0, &[SPEECH_TOKEN])?;
        let passes = gpu.alloc(CHANNELS * 4)?;
        gpu.write(
            &passes,
            0,
            &std::array::from_fn::<i32, CHANNELS, _>(|i| if i == 0 { 0 } else { i as i32 + 1 }),
        )?;
        let floats = |n: usize| gpu.alloc(n * 4);
        let mut model = Self {
            graphs: None,
            backbone,
            acoustic,
            decoder,
            text: load.matrix("text", H, TEXT, Kind::Half)?,
            audio: weights.ptr() + file.offset("audio", CHANNELS * 1024 * H * 2)? as u64,
            b_final: load.floats("b.final", H)?,
            a_final: load.floats("a.final", H)?,
            slot: load.floats("a.slot", (CHANNELS + 1) * H)?,
            codes_table: load.floats("c.codes", CHANNELS * 1024 * 8)?,
            proj: (
                load.matrix("c.proj", 128, 512, Kind::Float)?,
                load.floats("c.proj_bias", 512)?,
            ),
            expand: (
                load.matrix("c.expand", 512, H, Kind::Float)?,
                load.floats("c.expand_bias", H)?,
            ),
            rope,
            tokens: floats(POSITIONS)?,
            prompt_codes: floats(POSITIONS * CHANNELS)?,
            speech,
            anchor: floats(H)?,
            draws: gpu.alloc(FRAMES * CHANNELS * 8)?,
            codes: floats(FRAMES * CHANNELS)?,
            status: floats(FRAMES)?,
            cursor: floats(4)?,
            passes,
            prompt: 0,
            spoken: 0,
            decoded: 0,
            x: floats(POSITIONS * H)?,
            qkv: floats(POSITIONS * (H + 2 * 256))?,
            q: floats(POSITIONS * H)?,
            mixed: floats(POSITIONS * H)?,
            hidden: floats(POSITIONS * MID)?,
            local: floats(2 * H)?,
            logits: floats(1024)?,
            wave: [floats(ROWS * H)?, floats(ROWS * H)?],
            audio_out: floats(BLOCK * SAMPLES)?,
            _weights: weights,
            gpu,
        };
        model.graphs = Some(Graphs {
            first: model.gpu.record(|| model.sample())?,
            next: model
                .gpu
                .record(|| model.step().and_then(|()| model.sample()))?,
            decode: [FIRST, BLOCK]
                .into_iter()
                .map(|n| Ok((n, model.gpu.record(|| model.block(n))?)))
                .collect::<Result<_>>()?,
        });
        Ok(model)
    }

    fn project(
        &self,
        m: &Matrix,
        x: u64,
        y: u64,
        rows: usize,
        input: Input,
        output: Output,
    ) -> Result<()> {
        // From four rows on, eight of them share one pass over four panels.
        let (name, group, panels) = match (m.kind, rows >= 4) {
            (Kind::Half, false) => ("project_half_1", 1, 1),
            (Kind::Half, true) => ("project_half_8", 8, 4),
            (Kind::Float, false) => ("project_float_1", 1, 1),
            (Kind::Float, true) => ("project_float_8", 8, 4),
            // The acoustic layer takes at most two rows.
            (Kind::Byte(_), _) => ("project_byte_1", 1, 1),
        };
        let unit = if let Kind::Byte(unit) = m.kind {
            unit
        } else {
            0
        };
        let (input, scale, shift) = match input {
            Input::Plain => (0i32, 0, 0),
            Input::Rms(scale) => (1, scale, 0),
            Input::Layer(scale, shift) => (2, scale, shift),
        };
        let (output, gain) = match output {
            Output::Set => (0i32, 0),
            Output::Bias(bias) => (0, bias),
            Output::Add => (1, 0),
            Output::Scaled(gain) => (1, gain),
            Output::Gelu => (2, 0),
            Output::Swiglu => (3, 0),
        };
        let grid = (m.outs.div_ceil(32 * panels), rows.div_ceil(group));
        // SAFETY: the matrix has the size checked by the loader, the callers size x and y.
        unsafe {
            launch!(
                self.gpu,
                name,
                grid,
                256,
                x,
                m.ptr,
                y,
                rows as i32,
                m.cols as i32,
                m.outs as i32,
                input,
                scale,
                shift,
                output,
                gain,
                unit
            )
        }
    }

    fn at(&self, word: usize, step: usize) -> At {
        At(self.cursor.ptr() + (word * 4) as u64, step as i32)
    }

    /// Runs `rows` rows of x in place. They follow the rows before `at` in the cache.
    fn layer(&self, s: &Shape, l: &Layer, x: u64, at: At, rows: usize) -> Result<()> {
        assert!(rows > 0 && rows <= s.capacity);
        let (width, kv, capacity) = (s.width as i32, s.kv as i32, s.capacity as i32);
        self.project(&l.qkv, x, self.qkv.ptr(), rows, l.norms[0], Output::Set)?;
        let (keys, values) = (l.keys.ptr(), l.values.ptr());
        // One warp per head of q, then one per head of k.
        let d = if s.split == "split_96" { 96 } else { 64 };
        let warps = (s.width + s.kv) / d;
        // SAFETY: scratch and caches hold `rows` rows of this shape, and the rope table covers them.
        unsafe {
            launch!(
                self.gpu,
                s.split,
                (rows, 1),
                32 * warps as u32,
                self.qkv.ptr(),
                self.q.ptr(),
                keys,
                values,
                l.qk[0],
                l.qk[1],
                self.rope.ptr(),
                at.0,
                at.1,
                width,
                kv,
                capacity,
                s.rope
            )?;
            launch!(
                self.gpu,
                s.attend,
                (s.width / d, rows),
                256,
                self.q.ptr(),
                keys,
                values,
                self.mixed.ptr(),
                at.0,
                at.1,
                width,
                kv,
                s.window as i32,
                capacity
            )?;
        }
        self.project(
            &l.out,
            self.mixed.ptr(),
            x,
            rows,
            Input::Plain,
            l.residual[0],
        )?;
        self.project(&l.ff, x, self.hidden.ptr(), rows, l.norms[1], l.activation)?;
        self.project(
            &l.down,
            self.hidden.ptr(),
            x,
            rows,
            Input::Plain,
            l.residual[1],
        )
    }

    fn embed(&self, tokens: u64, codes: u64, at: At, rows: usize) -> Result<()> {
        // SAFETY: tokens and codes hold `rows` rows and x holds POSITIONS of them.
        unsafe {
            launch!(
                self.gpu,
                "embed",
                (rows, 1),
                256,
                tokens,
                codes,
                at.0,
                self.text.ptr,
                self.audio,
                self.anchor.ptr(),
                self.x.ptr()
            )
        }
    }

    /// Starts a sentence: one token and sixteen codes per prompt row (-1 for text), the voice,
    /// and sixteen draws for each speech frame.
    pub fn begin(
        &mut self,
        tokens: &[i32],
        codes: &[[i32; CHANNELS]],
        anchor: &[f32],
        draws: &[f64],
    ) -> Result<()> {
        let rows = tokens.len();
        if rows == 0 || rows >= POSITIONS || codes.len() != rows || anchor.len() != H {
            return Err(format!("the prompt has {rows} rows"));
        }
        let known = |id: &i32, n: usize| (*id as usize) < n;
        if !tokens.iter().all(|t| known(t, TEXT))
            || !codes
                .iter()
                .all(|f| f[0] == -1 || f.iter().all(|c| known(c, 1024)))
        {
            return Err("the prompt has an unknown token".into());
        }
        assert!(draws.len() <= FRAMES * CHANNELS);
        self.gpu.write(&self.tokens, 0, tokens)?;
        self.gpu.write(&self.prompt_codes, 0, codes)?;
        self.gpu.write(&self.anchor, 0, anchor)?;
        self.gpu.write(&self.draws, 0, draws)?;
        self.gpu
            .write(&self.cursor, 0, &[0, rows as i32 - 1, 0, 0])?;
        (self.prompt, self.spoken, self.decoded) = (rows, 0, 0);
        let start = self.at(START, 1);
        self.embed(self.tokens.ptr(), self.prompt_codes.ptr(), start, rows)?;
        for l in &self.backbone.1 {
            self.layer(&self.backbone.0, l, self.x.ptr(), start, rows)?;
        }
        // Every frame finds its backbone state in the first row.
        // SAFETY: x holds `rows` rows.
        unsafe { launch!(self.gpu, "take", (1, 1), 256, self.x.ptr(), rows as i32 - 1) }
    }

    /// The backbone for the next frame, from the codes of the frame before it.
    fn step(&self) -> Result<()> {
        let before = self.codes.ptr() - (CHANNELS * 4) as u64;
        self.embed(self.speech.ptr(), before, self.at(FRAME, 1), 1)?;
        for l in &self.backbone.1 {
            self.layer(&self.backbone.0, l, self.x.ptr(), self.at(PLACE, 1), 1)?;
        }
        Ok(())
    }

    /// Queues the next `count` speech frames. Frames after the end of the speech are garbage.
    pub fn speak(&mut self, count: usize) -> Result<()> {
        let end = self.spoken + count;
        assert!(end <= FRAMES && self.prompt + end <= POSITIONS + 1);
        let graphs = self.graphs.as_ref().ok_or("the graphs are missing")?;
        for frame in self.spoken..end {
            self.gpu.replay(if frame == 0 {
                &graphs.first
            } else {
                &graphs.next
            })?;
        }
        self.spoken = end;
        Ok(())
    }

    /// The sixteen codes of the next frame.
    fn sample(&self) -> Result<()> {
        self.channels(false, |_| Ok(()))?;
        // SAFETY: the cursor has more than two words, and FRAME and PLACE come first.
        unsafe {
            launch!(
                self.gpu,
                "advance",
                (1, 1),
                32,
                self.cursor.ptr(),
                2i32,
                1i32
            )
        }
    }

    /// `forced` keeps the codes that are in the buffer. `look` runs after each pass of the layer.
    fn channels(&self, forced: bool, mut look: impl FnMut(usize) -> Result<()>) -> Result<()> {
        let (shape, layer) = &self.acoustic;
        let local = self.local.ptr();
        let frame = self.at(FRAME, 1).0;
        // SAFETY: local has two rows.
        unsafe {
            launch!(
                self.gpu,
                "acoustic_begin",
                (1, 1),
                256,
                self.x.ptr(),
                self.b_final,
                self.text.ptr,
                self.slot,
                local,
                SPEECH_TOKEN
            )?;
        }
        for channel in 0..CHANNELS {
            // The first pass has the backbone state in row 0 and the speech token in row 1.
            let rows = if channel == 0 { 2 } else { 1 };
            let at = At(self.passes.ptr() + (channel * 4) as u64, 1);
            self.layer(shape, layer, local, at, rows)?;
            look(channel)?;
            let mut last = local;
            if channel == 0 {
                self.project(
                    &self.text,
                    local,
                    self.logits.ptr(),
                    1,
                    Input::Rms(self.a_final),
                    Output::Set,
                )?;
                // SAFETY: logits holds one score per text token and status one word per frame.
                unsafe {
                    launch!(
                        self.gpu,
                        "find_end",
                        (1, 1),
                        256,
                        self.logits.ptr(),
                        self.status.ptr(),
                        frame,
                        TEXT as i32,
                        END_TOKEN
                    )?;
                }
                last += (H * 4) as u64;
            }
            let head = Matrix {
                ptr: self.audio + (channel * 1024 * H * 2) as u64,
                cols: H,
                outs: 1024,
                kind: Kind::Half,
            };
            self.project(
                &head,
                last,
                self.logits.ptr(),
                1,
                Input::Rms(self.a_final),
                Output::Set,
            )?;
            // SAFETY: codes and draws hold all frames, slot has a row for every channel but the last.
            unsafe {
                launch!(
                    self.gpu,
                    "sample",
                    (1, 1),
                    256,
                    self.logits.ptr(),
                    self.codes.ptr(),
                    self.draws.ptr(),
                    self.status.ptr(),
                    self.audio,
                    self.slot,
                    local,
                    frame,
                    channel as i32,
                    i32::from(forced)
                )?;
            }
        }
        Ok(())
    }

    /// Queues the decoder for the next `count` frames.
    pub fn decode(&mut self, count: usize) -> Result<()> {
        assert!((1..=BLOCK).contains(&count) && self.decoded + count <= FRAMES);
        let graphs = self.graphs.as_ref().ok_or("the graphs are missing")?;
        match graphs.decode.iter().find(|(n, _)| *n == count) {
            Some((_, graph)) => self.gpu.replay(graph)?,
            None => self.block(count)?,
        }
        self.decoded += count;
        Ok(())
    }

    fn block(&self, count: usize) -> Result<()> {
        let (mut x, mut y) = (self.wave[0].ptr(), self.wave[1].ptr());
        let first = self.at(DECODED, 1);
        // SAFETY: both states hold ROWS rows of 768 values, more than any step below writes.
        unsafe {
            launch!(
                self.gpu,
                "lookup",
                (count, 1),
                128,
                self.codes.ptr(),
                first.0,
                self.codes_table,
                x
            )?;
        }
        for (m, bias) in [&self.proj, &self.expand] {
            self.project(m, x, y, count, Input::Plain, Output::Bias(*bias))?;
            (x, y) = (y, x);
        }
        let mut step = 1;
        for (i, stage) in self.decoder.iter().enumerate() {
            // SAFETY: as above.
            unsafe {
                launch!(
                    self.gpu,
                    "unfold",
                    (count * step, 1),
                    256,
                    x,
                    y,
                    factor(i) as i32
                )?;
            }
            step *= factor(i);
            let rows = count * step;
            self.project(&stage.enter, y, x, rows, Input::Plain, Output::Set)?;
            for l in &stage.layers {
                self.layer(&stage.shape, l, x, self.at(DECODED, step), rows)?;
            }
            self.project(&stage.leave, x, y, rows, Input::Plain, Output::Set)?;
            (x, y) = (y, x);
        }
        let n = count * SAMPLES;
        // SAFETY: x holds two values for each of the n samples.
        unsafe {
            launch!(
                self.gpu,
                "mono",
                (n.div_ceil(256), 1),
                256,
                x,
                self.audio_out.ptr(),
                n as i32
            )?;
            launch!(
                self.gpu,
                "advance",
                (1, 1),
                32,
                self.at(DECODED, 1).0,
                1i32,
                count as i32
            )
        }
    }

    /// Waits for the last `count` decoded frames and their audio. Returns how many of them belong
    /// to the speech and whether it ends with them.
    pub fn read(&self, count: usize, audio: &mut Vec<f32>) -> Result<(usize, bool)> {
        assert!((1..=BLOCK).contains(&count) && count <= self.decoded);
        let mut status = [0i32; BLOCK];
        let status = &mut status[..count];
        self.gpu
            .read(&self.status, (self.decoded - count) * 4, status)?;
        let end = status.iter().position(|s| s & 1 != 0);
        let spoken = end.map_or(count, |i| i + 1);
        if status[..spoken].iter().any(|s| s & 2 != 0) {
            return Err("a score was not finite".into());
        }
        audio.resize(spoken * SAMPLES, 0.);
        self.gpu.read(&self.audio_out, 0, audio)?;
        if !audio.iter().all(|v| v.is_finite()) {
            return Err("the decoder returned a value that is not finite".into());
        }
        Ok((spoken, end.is_some()))
    }
}

fn factor(stage: usize) -> usize {
    if stage == 0 { 4 } else { 2 }
}

#[cfg(test)]
impl Model {
    pub fn codes(&self, frames: Range<usize>) -> Result<Vec<[i32; CHANNELS]>> {
        let mut codes = vec![[0; CHANNELS]; frames.len()];
        self.gpu
            .read(&self.codes, frames.start * CHANNELS * 4, &mut codes)?;
        Ok(codes)
    }

    pub fn set_codes(&self, codes: &[[i32; CHANNELS]]) -> Result<()> {
        self.gpu.write(&self.codes, 0, codes)
    }

    pub fn status(&self, frame: usize) -> Result<i32> {
        let mut status = [0];
        self.gpu.read(&self.status, frame * 4, &mut status)?;
        Ok(status[0])
    }

    fn weight(&self, ptr: u64, len: usize) -> Result<Vec<f32>> {
        let mut data = vec![0f32; len];
        self.gpu.read(
            &self._weights,
            (ptr - self._weights.ptr()) as usize,
            &mut data,
        )?;
        Ok(data)
    }

    /// The next frame, without a graph and with the codes from the buffer. Returns the normalized
    /// backbone state and the seventeen normalized rows of the acoustic layer.
    pub fn probe(&mut self) -> Result<(Vec<f32>, Vec<f32>)> {
        let norm = |x: &mut [f32], scale: &[f32]| {
            for row in x.as_chunks_mut::<H>().0 {
                let inv = 1. / (row.iter().map(|v| v * v).sum::<f32>() / H as f32 + 1e-6).sqrt();
                row.iter_mut().zip(scale).for_each(|(v, s)| *v *= inv * s);
            }
        };
        if self.spoken > 0 {
            self.step()?;
        }
        let mut state = vec![0f32; H];
        self.gpu.read(&self.x, 0, &mut state)?;
        norm(&mut state, &self.weight(self.b_final, H)?);
        let mut rows = Vec::new();
        self.channels(true, |channel| {
            let mut row = vec![0f32; if channel == 0 { 2 * H } else { H }];
            self.gpu.read(&self.local, 0, &mut row)?;
            rows.extend_from_slice(&row);
            Ok(())
        })?;
        norm(&mut rows, &self.weight(self.a_final, H)?);
        self.spoken += 1;
        let next = [self.spoken as i32, (self.prompt + self.spoken - 1) as i32];
        self.gpu.write(&self.cursor, 0, &next)?;
        Ok((state, rows))
    }

    /// The audio of the last decoded block, whatever the status of its frames.
    pub fn read_audio(&self, count: usize, audio: &mut Vec<f32>) -> Result<()> {
        audio.resize(count * SAMPLES, 0.);
        self.gpu.read(&self.audio_out, 0, audio)
    }

    /// Runs only the sampler, for channel `channel` of frame `frame`.
    pub fn draw(
        &self,
        logits: &[f32],
        frame: usize,
        channel: usize,
        draws: &[f64],
    ) -> Result<Option<i32>> {
        assert_eq!(logits.len(), 1024);
        self.gpu.write(&self.logits, 0, logits)?;
        self.gpu.write(&self.draws, 0, draws)?;
        self.gpu.write(&self.status, frame * 4, &[0i32])?;
        self.gpu.write(&self.cursor, 0, &[frame as i32])?;
        // SAFETY: as in `channels`.
        unsafe {
            launch!(
                self.gpu,
                "sample",
                (1, 1),
                256,
                self.logits.ptr(),
                self.codes.ptr(),
                self.draws.ptr(),
                self.status.ptr(),
                self.audio,
                self.slot,
                self.local.ptr(),
                self.at(FRAME, 1).0,
                channel as i32,
                0i32
            )?;
        }
        Ok((self.status(frame)? == 0).then_some(self.codes(frame..frame + 1)?[0][channel]))
    }
}
