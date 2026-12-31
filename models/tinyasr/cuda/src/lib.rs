//! TinyASR's Vietnamese encoder and token search on NVIDIA CUDA. The voice detector and the mel features stay on the
//! CPU.
mod encoder;
mod gpu;
mod search;
mod weights;

use bytemuck::{Pod, Zeroable};
use encoder::Encoder;
use std::{
    fs::File,
    path::Path,
    sync::{Arc, Mutex, Once},
};
use tinyasr::Models;

/// Sizes of the current pass, `Run` in kernels.cu.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Run {
    rows: [i32; 8],
    chunk: [i32; 8],
    left: i32,
    last: i32,
}

/// `Step` in kernels.cu.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Step {
    m: i32,
    n: i32,
    k: i32,
    flags: i32,
    a: f32,
    b: f32,
    c: f32,
    e: f32,
    width: i32,
    fo: i32,
    cin: i32,
    st: i32,
    sf: i32,
    pf: i32,
}

const ADD: i32 = 1;
const SILU: i32 = 2;
const TRIPLE: i32 = 4;
const BIAS: i32 = 8;
const SWASH: i32 = 16;
const INIT: i32 = 32;
const SCALE: i32 = 64;
const CLAMP: i32 = 128;

/// Blocks and threads of a matrix product. The warps of a block share out the inputs, about 192 each.
fn product(name: &str, rows: usize, n: usize, k: usize) -> ([usize; 2], u32) {
    let deep = if name == "linear_int4" { 8 } else { 16 };
    let parts = k.div_ceil(192).min(8);
    ([n.div_ceil(64), rows.div_ceil(deep)], 64 * parts as u32)
}

// The mutex serializes the stream and the work buffers. Every pass waits for the GPU before it returns.
struct Engine(Mutex<Option<Encoder>>, Once);
// SAFETY: CUDA handles may move between threads. Each call binds the context to its thread.
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

impl Engine {
    /// None after a failure, from then on the CPU does the work.
    fn encode(
        &self,
        features: &[f32],
        lang: &[f32],
        chunk: usize,
        left: usize,
    ) -> Option<Vec<f32>> {
        if features.len() / 80 > encoder::MAX_FRAMES {
            return None;
        }
        let mut engine = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match engine.as_mut()?.run(features, lang, chunk, left) {
            Ok(output) => {
                self.1.call_once(|| eprintln!("CUDA encoder active"));
                Some(output)
            }
            Err(e) => {
                eprintln!("CUDA encoder failed, switching to CPU: {e}");
                *engine = None;
                None
            }
        }
    }

    fn search(&self, output: &[f32], beam: usize) -> Option<Vec<(u32, u32, f32)>> {
        let engine = self.0.lock().unwrap_or_else(|e| e.into_inner());
        engine.as_ref()?.tokens(output, beam)
    }
}

/// Copies the weights of `models` to GPU 0. `checkpoint` is the file they came from.
fn open(models: &Models, checkpoint: &Path) -> gpu::Result<Encoder> {
    let file = File::open(checkpoint).map_err(|e| format!("{}: {e}", checkpoint.display()))?;
    Encoder::open(
        models.encoder_graph()?,
        &tinyasr::frontend_weights(file)?,
        (&models.decoder_weights()?, &models.decoder_codes()?),
    )
}

/// Moves the encoder and the searches of whole recordings to GPU 0.
pub fn install(models: &mut Models, checkpoint: &Path) -> gpu::Result<()> {
    let engine = Arc::new(Engine(
        Mutex::new(Some(open(models, checkpoint)?)),
        Once::new(),
    ));
    let encoder = engine.clone();
    models.set_encoder(Box::new(move |features, lang, chunk, left| {
        encoder.encode(features, lang, chunk, left)
    }))?;
    models.set_search(Box::new(move |output, beam| engine.search(output, beam)));
    Ok(())
}

#[cfg(test)]
mod tests;
