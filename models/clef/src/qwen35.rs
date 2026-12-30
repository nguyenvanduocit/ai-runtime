//! The Qwen3.5 hybrid backbone: every chunk runs as one GPU pass.

#[cfg(windows)]
mod cuda;

#[cfg(not(windows))]
use std::ffi::{c_char, c_void};
#[cfg(not(windows))]
use std::ptr;
use std::rc::Rc;

use serde_json::Value;

use crate::Checkpoint;
#[cfg(not(windows))]
use crate::gpu::Projection;
use crate::gpu::{Packed, Snapshot};
#[cfg(not(windows))]
use crate::metal_error;
use crate::vision::PromptMultimodal;

/// Tokens in one command chain.
const CHUNK: usize = 512;
const EMBEDDINGS: &str = "language_model.model.embed_tokens";
/// The output embeddings, whose rows the decision head reads.
pub(crate) const OUTPUT_EMBEDDINGS: &str = "language_model.lm_head";

#[cfg(not(windows))]
#[repr(C)]
struct LayerDesc {
    is_linear: u32,
    attn_off: u32,
    input_norm_off: u32,
    post_norm_off: u32,
    /// Norms and filters of the layer.
    aux: *mut c_void,
    /// The recurrent state (linear attention) or KV cache (full attention).
    state: *mut *mut c_void,
    qk_slot: *mut u32,
    /// Linear: qkv, z, b, a, out. Full: q, k, v, o.
    attention: [Projection; 5],
    gate: Projection,
    up: Projection,
    down: Projection,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Shape {
    hidden: u32,
    inter: u32,
    nq: u32,
    nk: u32,
    head_dim: u32,
    rotary: u32,
    linear_nk: u32,
    linear_nv: u32,
    linear_dk: u32,
    linear_dv: u32,
    conv_kernel: u32,
    eps: f32,
    rope_theta: f32,
}

#[cfg(not(windows))]
#[repr(C)]
struct Run {
    shape: Shape,
    base_pos: u32,
    rope_delta: i32,
    final_norm: *mut c_void,
    /// Three positions per token when the chunk has an image, else null.
    mrope_pos: *const u32,
}

#[cfg(not(windows))]
unsafe extern "C" {
    fn clef_recycle_state(state: *mut c_void);
    fn clef_forward(
        metal: *mut c_void,
        run: *const Run,
        layers: *const LayerDesc,
        layer_count: usize,
        x: *const f32,
        count: usize,
        out: *mut f32,
        cuts: *const u32,
        cut_count: usize,
        snapshots: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

/// Which half of its Q/K history each layer uses.
#[cfg(not(windows))]
fn qk_slots(layers: &[LayerDesc]) -> Vec<u32> {
    // SAFETY: the descriptors point into the layers of the model that is running them.
    layers.iter().map(|l| unsafe { *l.qk_slot }).collect()
}

struct Layer {
    is_linear: bool,
    aux: Rc<Packed>,
    attn_off: u32,
    input_norm_off: u32,
    post_norm_off: u32,
    attention: [String; 5],
    gate: String,
    up: String,
    down: String,
    #[cfg(not(windows))]
    state: *mut c_void,
    #[cfg(windows)]
    state: Option<Packed>,
    #[cfg(not(windows))]
    qk_slot: u32,
}

pub(crate) struct Qwen35PromptSnap {
    pub(crate) pos: usize,
    rope_delta: i32,
    states: Snapshot,
    #[cfg(not(windows))]
    qk_slots: Vec<u32>,
}

pub(crate) struct Qwen35 {
    layers: Vec<Layer>,
    shape: Shape,
    final_norm: Rc<Packed>,
    rope_delta: i32,
}

#[cfg(not(windows))]
impl Drop for Qwen35 {
    fn drop(&mut self) {
        for layer in &mut self.layers {
            if !layer.state.is_null() {
                // SAFETY: the state is retained once, by this layer.
                unsafe { clef_recycle_state(layer.state) };
                layer.state = ptr::null_mut();
            }
        }
    }
}

fn dim(cfg: &Value, name: &str) -> Result<usize, String> {
    cfg[name]
        .as_u64()
        .filter(|&n| n > 0 && n <= 1 << 24)
        .map(|n| n as usize)
        .ok_or_else(|| format!("invalid {name}"))
}

/// Append a tensor of a known size and return where it starts.
fn push(aux: &mut Vec<f32>, c: &Checkpoint, name: &str, expected: usize) -> Result<u32, String> {
    let values = c.cached_values(name)?;
    if values.len() != expected {
        return Err(format!(
            "{name}: expected {expected} values, got {}",
            values.len()
        ));
    }
    let offset = aux.len() as u32;
    aux.extend_from_slice(values);
    Ok(offset)
}

impl Qwen35 {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let cfg = c.text();
        let model = "language_model.model";
        let hidden = dim(cfg, "hidden_size")?;
        let head_dim = dim(cfg, "head_dim")?;
        let nq = dim(cfg, "num_attention_heads")?;
        let nk = dim(cfg, "num_key_value_heads")?;
        let linear_nk = dim(cfg, "linear_num_key_heads")?;
        let linear_nv = dim(cfg, "linear_num_value_heads")?;
        let linear_dk = dim(cfg, "linear_key_head_dim")?;
        let linear_dv = dim(cfg, "linear_value_head_dim")?;
        let conv_kernel = dim(cfg, "linear_conv_kernel_dim")?;
        let inter = dim(cfg, "intermediate_size")?;
        // The sizes the GPU kernels are written for.
        if nq * head_dim != linear_nv * linear_dv
            || !nq.is_multiple_of(nk)
            || !linear_nv.is_multiple_of(linear_nk)
            || !hidden.is_multiple_of(256)
            || !inter.is_multiple_of(256)
            || conv_kernel != 4
            || linear_dk != 128
            || linear_dv != 128
            || !head_dim.is_multiple_of(64)
            || head_dim > 256
            || nq > 64
        {
            return Err("this is not the Clef backbone".into());
        }
        let rope = &cfg["rope_parameters"];
        let rope_theta = rope["rope_theta"].as_f64().ok_or("missing rope_theta")? as f32;
        let partial = rope["partial_rotary_factor"]
            .as_f64()
            .ok_or("missing partial_rotary_factor")?;
        let rotary = (partial * head_dim as f64) as usize;

        let count = dim(cfg, "num_hidden_layers")?;
        let kinds = cfg["layer_types"]
            .as_array()
            .filter(|a| a.len() == count && count <= 128)
            .ok_or("layer_types must list every layer")?;
        let channels = 2 * linear_nk * linear_dk + linear_nv * linear_dv;
        let mut layers = Vec::with_capacity(count);
        for (i, kind) in kinds.iter().enumerate() {
            let base = format!("{model}.layers.{i}");
            let is_linear = match kind.as_str() {
                Some("linear_attention") => true,
                Some("full_attention") => false,
                _ => return Err(format!("unsupported attention type {kind}")),
            };
            let mut aux = Vec::new();
            let input_norm_off = push(
                &mut aux,
                c,
                &format!("{base}.input_layernorm.weight"),
                hidden,
            )?;
            let post_norm_off = push(
                &mut aux,
                c,
                &format!("{base}.post_attention_layernorm.weight"),
                hidden,
            )?;
            let attn_off = aux.len() as u32;
            let attention = if is_linear {
                let a = format!("{base}.linear_attn");
                push(
                    &mut aux,
                    c,
                    &format!("{a}.conv1d.weight"),
                    channels * conv_kernel,
                )?;
                push(&mut aux, c, &format!("{a}.dt_bias"), linear_nv)?;
                push(&mut aux, c, &format!("{a}.A_log"), linear_nv)?;
                push(&mut aux, c, &format!("{a}.norm.weight"), linear_dv)?;
                [
                    "in_proj_qkv",
                    "in_proj_z",
                    "in_proj_b",
                    "in_proj_a",
                    "out_proj",
                ]
                .map(|name| format!("{a}.{name}"))
            } else {
                let a = format!("{base}.self_attn");
                push(&mut aux, c, &format!("{a}.q_norm.weight"), head_dim)?;
                push(&mut aux, c, &format!("{a}.k_norm.weight"), head_dim)?;
                // A full layer has four projections; the fifth slot repeats the last.
                ["q_proj", "k_proj", "v_proj", "o_proj", "o_proj"].map(|name| format!("{a}.{name}"))
            };
            layers.push(Layer {
                is_linear,
                aux: c.cached_aux_f32_buffer(&format!("layer.{i}"), &aux)?,
                attn_off,
                input_norm_off,
                post_norm_off,
                attention,
                gate: format!("{base}.mlp.gate_proj"),
                up: format!("{base}.mlp.up_proj"),
                down: format!("{base}.mlp.down_proj"),
                #[cfg(not(windows))]
                state: ptr::null_mut(),
                #[cfg(windows)]
                state: None,
                #[cfg(not(windows))]
                qk_slot: 0,
            });
        }
        let norm = c.cached_values(&format!("{model}.norm.weight"))?;
        if norm.len() != hidden {
            return Err("final norm has the wrong size".into());
        }
        let shape = Shape {
            hidden: hidden as u32,
            inter: inter as u32,
            nq: nq as u32,
            nk: nk as u32,
            head_dim: head_dim as u32,
            rotary: rotary as u32,
            linear_nk: linear_nk as u32,
            linear_nv: linear_nv as u32,
            linear_dk: linear_dk as u32,
            linear_dv: linear_dv as u32,
            conv_kernel: conv_kernel as u32,
            eps: cfg["rms_norm_eps"]
                .as_f64()
                .filter(|e| *e > 0.0)
                .ok_or("missing rms_norm_eps")? as f32,
            rope_theta,
        };
        Ok(Self {
            layers,
            shape,
            final_norm: c.cached_aux_f32_buffer("final_norm", norm)?,
            rope_delta: 0,
        })
    }

    #[cfg(not(windows))]
    pub(crate) fn restore_prompt_snapshot(
        &mut self,
        c: &Checkpoint,
        snap: &Qwen35PromptSnap,
    ) -> bool {
        if snap.qk_slots.len() != self.layers.len() {
            return false;
        }
        let states: Vec<_> = self
            .layers
            .iter()
            .filter(|l| l.is_linear)
            .map(|l| l.state)
            .collect();
        let Ok(gpu) = c.gpu() else { return false };
        if !gpu.restore_states(&snap.states, &states) {
            return false;
        }
        for (layer, &slot) in self.layers.iter_mut().zip(&snap.qk_slots) {
            layer.qk_slot = slot;
        }
        self.rope_delta = snap.rope_delta;
        true
    }

    /// Final normalized state of every token of a chunk that starts at `start_pos`,
    /// `tokens.len() * hidden` values, for heads that read the sequence. On a Mac the pass also
    /// takes a snapshot at each of the ascending positions `cuts` it goes through.
    pub(crate) fn hidden_states(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        mm: Option<&PromptMultimodal>,
        #[cfg(not(windows))] cuts: &[usize],
        #[cfg(not(windows))] snapshots: &mut Vec<Qwen35PromptSnap>,
    ) -> Result<Vec<f32>, String> {
        let hidden = self.shape.hidden as usize;
        let mut rows = vec![0.0; tokens.len() * hidden];
        let gpu = c.gpu()?;
        #[cfg(not(windows))]
        let mut descs = Vec::with_capacity(self.layers.len());
        #[cfg(not(windows))]
        for l in &mut self.layers {
            let [a, b, d, e, f] = &l.attention;
            descs.push(LayerDesc {
                is_linear: u32::from(l.is_linear),
                attn_off: l.attn_off,
                input_norm_off: l.input_norm_off,
                post_norm_off: l.post_norm_off,
                aux: l.aux.handle.as_ptr(),
                state: &mut l.state,
                qk_slot: &mut l.qk_slot,
                attention: [
                    c.projection(a)?,
                    c.projection(b)?,
                    c.projection(d)?,
                    c.projection(e)?,
                    c.projection(f)?,
                ],
                gate: c.projection(&l.gate)?,
                up: c.projection(&l.up)?,
                down: c.projection(&l.down)?,
            });
        }
        let mut x = Vec::new();
        for (n, (chunk, out)) in tokens
            .chunks(CHUNK)
            .zip(rows.chunks_mut(CHUNK * hidden))
            .enumerate()
        {
            let start = start_pos + n * CHUNK;
            x.clear();
            for (j, &token) in chunk.iter().enumerate() {
                match mm.and_then(|m| m.embed_at(start + j)) {
                    Some(image) => x.extend_from_slice(image),
                    None => c.row_into(EMBEDDINGS, token as usize, &mut x)?,
                }
            }
            if x.len() != chunk.len() * hidden {
                return Err("token embeddings have the wrong width".into());
            }
            let mrope = mm
                .filter(|m| m.chunk_needs_mrope(start, chunk.len(), self.rope_delta))
                .map(|m| m.chunk_mrope_flat(start, chunk.len()));
            #[cfg(windows)]
            self.forward_cuda(c, gpu, start, &x, mrope.as_deref(), out)?;
            #[cfg(not(windows))]
            {
                let run = Run {
                    shape: self.shape,
                    base_pos: start as u32,
                    rope_delta: self.rope_delta,
                    final_norm: self.final_norm.handle.as_ptr(),
                    mrope_pos: mrope
                        .as_ref()
                        .map_or(ptr::null(), |positions| positions.as_ptr()),
                };
                let end = start + chunk.len();
                let here: Vec<_> = cuts
                    .iter()
                    .copied()
                    .filter(|&at| at > start && at <= end)
                    .collect();
                let places: Vec<_> = here.iter().map(|&at| (at - start) as u32).collect();
                let mut copies = vec![ptr::null_mut(); here.len()];
                let mut error = [0u8; 4096];
                // SAFETY: the descriptors point into `self.layers`, which outlives the call;
                // `x` holds `chunk.len()` rows and `out` has room for as many;
                // `copies` has a place for each cut.
                let ok = unsafe {
                    clef_forward(
                        gpu.handle(),
                        &run,
                        descs.as_ptr(),
                        descs.len(),
                        x.as_ptr(),
                        chunk.len(),
                        out.as_mut_ptr(),
                        places.as_ptr(),
                        places.len(),
                        copies.as_mut_ptr(),
                        error.as_mut_ptr().cast(),
                        error.len(),
                    )
                };
                if !ok {
                    return Err(metal_error(&error));
                }
                for (pos, copy) in here.into_iter().zip(copies) {
                    // SAFETY: the pass handed over the snapshots it took.
                    let states = unsafe { Snapshot::new(copy) }.ok_or("missing snapshot")?;
                    snapshots.push(Qwen35PromptSnap {
                        pos,
                        rope_delta: mm.map_or(self.rope_delta, |m| m.rope_delta_at(pos)),
                        states,
                        qk_slots: qk_slots(&descs),
                    });
                }
            }
        }
        if let Some(m) = mm {
            self.rope_delta = m.rope_delta_at(start_pos + tokens.len());
        }
        Ok(rows)
    }
}
