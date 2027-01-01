//! The Qwen3.5 hybrid backbone: every chunk runs as one pass.

#[cfg(backend = "cpu")]
mod cpu;
#[cfg(backend = "cuda")]
mod cuda;

#[cfg(backend = "metal")]
use std::ffi::{c_char, c_void};
#[cfg(backend = "metal")]
use std::ptr;
use std::rc::Rc;

use serde_json::Value;

use crate::Checkpoint;
#[cfg(backend = "metal")]
use crate::gpu::Projection;
use crate::gpu::{Packed, Snapshot};
#[cfg(backend = "metal")]
use crate::metal_error;
use crate::vision::PromptMultimodal;

/// Tokens in one command chain.
const CHUNK: usize = 512;
const EMBEDDINGS: &str = "language_model.model.embed_tokens";
/// The output embeddings, whose rows the decision head reads.
pub(crate) const OUTPUT_EMBEDDINGS: &str = "language_model.lm_head";

#[cfg(backend = "metal")]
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

#[cfg(backend = "metal")]
#[repr(C)]
struct Run {
    shape: Shape,
    base_pos: u32,
    rope_delta: i32,
    final_norm: *mut c_void,
    /// Three positions per token when the chunk has an image, else null.
    mrope_pos: *const u32,
}

#[cfg(backend = "metal")]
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
#[cfg(backend = "metal")]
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
    #[cfg(backend = "metal")]
    state: *mut c_void,
    #[cfg(backend = "cuda")]
    state: Option<Packed>,
    #[cfg(backend = "cpu")]
    state: cpu::State,
    #[cfg(backend = "metal")]
    qk_slot: u32,
}

pub(crate) struct Qwen35PromptSnap {
    pub(crate) pos: usize,
    rope_delta: i32,
    states: Snapshot,
    #[cfg(backend = "metal")]
    qk_slots: Vec<u32>,
}

pub(crate) struct Qwen35 {
    layers: Vec<Layer>,
    shape: Shape,
    final_norm: Rc<Packed>,
    rope_delta: i32,
}

#[cfg(backend = "metal")]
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

/// A tensor the backbone reads.
pub(crate) enum Tensor {
    /// `NAME.weight`, `.scales` and `.biases` of a 4-bit matrix.
    Matrix {
        name: String,
        rows: usize,
        cols: usize,
    },
    /// `len` BF16 values.
    Values { name: String, len: usize },
}

/// The checked sizes of the backbone.
pub(crate) struct Plan {
    shape: Shape,
    vocab: usize,
    /// For each layer, whether its attention is the linear one.
    linear: Vec<bool>,
}

const MODEL: &str = "language_model.model";

/// The matrices of one attention. A full layer has four; the fifth slot repeats the last.
fn attention_names(layer: usize, is_linear: bool) -> [String; 5] {
    let base = format!("{MODEL}.layers.{layer}");
    if is_linear {
        [
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
        ]
        .map(|name| format!("{base}.linear_attn.{name}"))
    } else {
        ["q_proj", "k_proj", "v_proj", "o_proj", "o_proj"]
            .map(|name| format!("{base}.self_attn.{name}"))
    }
}

impl Plan {
    /// From the text part of `config.json`.
    pub(crate) fn new(cfg: &Value) -> Result<Self, String> {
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
        // The sizes the GPU kernels are written for. The CPU runs the convolution in tasks of
        // 256 channels.
        let channels = 2 * linear_nk * linear_dk + linear_nv * linear_dv;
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
            || !channels.is_multiple_of(256)
        {
            return Err("this is not the Clef backbone".into());
        }
        let rope = &cfg["rope_parameters"];
        let rope_theta = rope["rope_theta"].as_f64().ok_or("missing rope_theta")? as f32;
        let partial = rope["partial_rotary_factor"]
            .as_f64()
            .ok_or("missing partial_rotary_factor")?;
        // The values of a head that the angles turn, in pairs.
        let rotary = partial * head_dim as f64;
        if !(2.0..=head_dim as f64).contains(&rotary) || !(rotary as usize).is_multiple_of(2) {
            return Err(format!("unsupported partial_rotary_factor {partial}"));
        }
        let rotary = rotary as usize;
        if !(rope_theta.is_finite() && rope_theta > 0.0) {
            return Err("rope_theta must be a positive number".into());
        }
        let eps = cfg["rms_norm_eps"]
            .as_f64()
            .filter(|e| *e > 0.0)
            .ok_or("missing rms_norm_eps")? as f32;

        let count = dim(cfg, "num_hidden_layers")?;
        let linear = cfg["layer_types"]
            .as_array()
            .filter(|a| a.len() == count && count <= 128)
            .ok_or("layer_types must list every layer")?
            .iter()
            .map(|kind| match kind.as_str() {
                Some("linear_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                _ => Err(format!("unsupported attention type {kind}")),
            })
            .collect::<Result<_, _>>()?;
        let vocab = cfg["vocab_size"]
            .as_u64()
            .filter(|n| (1..=4_194_304).contains(n))
            .ok_or("invalid vocab_size")? as usize;
        Ok(Self {
            shape: Shape {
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
                eps,
                rope_theta,
            },
            vocab,
            linear,
        })
    }

    /// Every tensor of the backbone with its size.
    pub(crate) fn tensors(&self) -> Vec<Tensor> {
        let s = self.shape;
        let [hidden, inter, nq, nk, dim] =
            [s.hidden, s.inter, s.nq, s.nk, s.head_dim].map(|n| n as usize);
        let [linear_nk, nv, dk, dv, kernel] = [
            s.linear_nk,
            s.linear_nv,
            s.linear_dk,
            s.linear_dv,
            s.conv_kernel,
        ]
        .map(|n| n as usize);
        let channels = 2 * linear_nk * dk + nv * dv;
        let matrix = |name: String, rows, cols| Tensor::Matrix { name, rows, cols };
        let values = |name: String, len| Tensor::Values { name, len };
        let mut all = vec![
            matrix(EMBEDDINGS.into(), self.vocab, hidden),
            matrix(OUTPUT_EMBEDDINGS.into(), self.vocab, hidden),
            values(format!("{MODEL}.norm.weight"), hidden),
        ];
        for (i, &is_linear) in self.linear.iter().enumerate() {
            let base = format!("{MODEL}.layers.{i}");
            for name in ["input_layernorm", "post_attention_layernorm"] {
                all.push(values(format!("{base}.{name}.weight"), hidden));
            }
            let sizes: &[(usize, usize)] = if is_linear {
                let a = format!("{base}.linear_attn");
                all.extend([
                    values(format!("{a}.conv1d.weight"), channels * kernel),
                    values(format!("{a}.dt_bias"), nv),
                    values(format!("{a}.A_log"), nv),
                    values(format!("{a}.norm.weight"), dv),
                ]);
                &[
                    (channels, hidden),
                    (nv * dv, hidden),
                    (nv, hidden),
                    (nv, hidden),
                    (hidden, nv * dv),
                ]
            } else {
                for name in ["q_norm", "k_norm"] {
                    all.push(values(format!("{base}.self_attn.{name}.weight"), dim));
                }
                &[
                    (2 * nq * dim, hidden),
                    (nk * dim, hidden),
                    (nk * dim, hidden),
                    (hidden, nq * dim),
                ]
            };
            for (name, &(rows, cols)) in attention_names(i, is_linear).into_iter().zip(sizes) {
                all.push(matrix(name, rows, cols));
            }
            for (name, rows, cols) in [
                ("gate_proj", inter, hidden),
                ("up_proj", inter, hidden),
                ("down_proj", hidden, inter),
            ] {
                all.push(matrix(format!("{base}.mlp.{name}"), rows, cols));
            }
        }
        all
    }
}

impl Qwen35 {
    /// Fail if a tensor of the backbone is missing or does not fit, or if the decision head was
    /// made for states of another width. Only names, types and shapes are looked at.
    pub(crate) fn check(c: &Checkpoint, head_hidden: usize) -> Result<(), String> {
        let plan = Plan::new(c.text())?;
        let hidden = plan.shape.hidden;
        if head_hidden != hidden as usize {
            return Err(format!(
                "the decision head reads states of {head_hidden} values, the backbone has {hidden}"
            ));
        }
        for tensor in plan.tensors() {
            match tensor {
                Tensor::Matrix { name, rows, cols } => c.check_matrix(&name, rows, cols)?,
                Tensor::Values { name, len } => c.check_values(&name, len)?,
            }
        }
        Ok(())
    }

    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let plan = Plan::new(c.text())?;
        let shape = plan.shape;
        let [
            hidden,
            head_dim,
            linear_nk,
            linear_nv,
            linear_dk,
            linear_dv,
            conv_kernel,
        ] = [
            shape.hidden,
            shape.head_dim,
            shape.linear_nk,
            shape.linear_nv,
            shape.linear_dk,
            shape.linear_dv,
            shape.conv_kernel,
        ]
        .map(|n| n as usize);
        let channels = 2 * linear_nk * linear_dk + linear_nv * linear_dv;
        let mut layers = Vec::with_capacity(plan.linear.len());
        for (i, &is_linear) in plan.linear.iter().enumerate() {
            let base = format!("{MODEL}.layers.{i}");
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
            if is_linear {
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
            } else {
                let a = format!("{base}.self_attn");
                push(&mut aux, c, &format!("{a}.q_norm.weight"), head_dim)?;
                push(&mut aux, c, &format!("{a}.k_norm.weight"), head_dim)?;
            }
            let attention = attention_names(i, is_linear);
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
                #[cfg(backend = "metal")]
                state: ptr::null_mut(),
                #[cfg(backend = "cuda")]
                state: None,
                #[cfg(backend = "cpu")]
                state: Default::default(),
                #[cfg(backend = "metal")]
                qk_slot: 0,
            });
        }
        let norm = c.cached_values(&format!("{MODEL}.norm.weight"))?;
        if norm.len() != hidden {
            return Err("final norm has the wrong size".into());
        }
        Ok(Self {
            layers,
            shape,
            final_norm: c.cached_aux_f32_buffer("final_norm", norm)?,
            rope_delta: 0,
        })
    }

    #[cfg(backend = "metal")]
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
    /// `tokens.len() * hidden` values, for heads that read the sequence. The pass also
    /// takes a snapshot at each of the ascending positions `cuts` it goes through.
    #[cfg(backend = "metal")]
    pub(crate) fn hidden_states(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        mm: Option<&PromptMultimodal>,
        cuts: &[usize],
        snapshots: &mut Vec<Qwen35PromptSnap>,
    ) -> Result<Vec<f32>, String> {
        let hidden = self.shape.hidden as usize;
        let mut rows = vec![0.0; tokens.len() * hidden];
        let gpu = c.gpu()?;
        let mut descs = Vec::with_capacity(self.layers.len());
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
        if let Some(m) = mm {
            self.rope_delta = m.rope_delta_at(start_pos + tokens.len());
        }
        Ok(rows)
    }
}

/// A made-up backbone with the model's state width and everything else small.
#[cfg(test)]
pub(crate) mod synthetic {
    use std::ops::Range;

    use safetensors::Dtype;
    use serde_json::{Value, json};

    use super::{Plan, Tensor};
    use crate::Checkpoint;

    /// Recurrent, attention and recurrent, as the CPU and the shapes' checks need them.
    pub(crate) fn config() -> Value {
        json!({"text_config": {
            "hidden_size": 4096, "head_dim": 128, "num_attention_heads": 2,
            "num_key_value_heads": 1, "linear_num_key_heads": 1, "linear_num_value_heads": 2,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "intermediate_size": 256, "num_hidden_layers": 3,
            "layer_types": ["linear_attention", "full_attention", "linear_attention"],
            "rms_norm_eps": 1e-6, "vocab_size": 64,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
        }})
    }

    pub(crate) struct Made {
        pub name: String,
        pub dtype: Dtype,
        pub shape: Vec<usize>,
        pub bytes: Vec<u8>,
    }

    pub(crate) fn noise(i: usize) -> u32 {
        let x = (i as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((x ^ (x >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 32) as u32
    }

    /// The tensors `config` asks for, with made-up values.
    pub(crate) fn tensors(config: &Value) -> Vec<Made> {
        let plan = Plan::new(&config["text_config"]).expect("a config of the backbone");
        let mut at = 0usize;
        // In -1..1.
        let mut spread = move || {
            at += 1;
            (noise(at) % 20001) as f32 / 10000.0 - 1.0
        };
        let bf16 = |v: f32| half::bf16::from_f32(v).to_le_bytes();
        let mut all = Vec::new();
        for tensor in plan.tensors() {
            match tensor {
                Tensor::Matrix { name, rows, cols } => {
                    let weights = (0..rows * cols / 8)
                        .flat_map(|i| noise(i + name.len()).to_le_bytes())
                        .collect();
                    let scales: Vec<f32> = (0..rows * cols / 64)
                        .map(|_| 0.0034 + 0.001 * spread())
                        .collect();
                    // Around zero: the 4-bit values are 7.5 on average.
                    let biases = scales.iter().flat_map(|s| bf16(-7.4 * s)).collect();
                    let groups = vec![rows, cols / 64];
                    let matrix = |part: &str, dtype, shape, bytes| Made {
                        name: format!("{name}.{part}"),
                        dtype,
                        shape,
                        bytes,
                    };
                    all.push(matrix("weight", Dtype::U32, vec![rows, cols / 8], weights));
                    let scales = scales.iter().flat_map(|&s| bf16(s)).collect();
                    all.push(matrix("scales", Dtype::BF16, groups.clone(), scales));
                    all.push(matrix("biases", Dtype::BF16, groups, biases));
                }
                Tensor::Values { name, len } => {
                    let (centre, width) = match name.rsplit('.').next() {
                        Some("dt_bias") => (-2.0, 2.0),
                        Some("A_log") => (1.0, 2.0),
                        _ if name.ends_with("conv1d.weight") => (0.2, 0.6),
                        _ => (1.0, 0.5),
                    };
                    all.push(Made {
                        name,
                        dtype: Dtype::BF16,
                        shape: vec![len],
                        bytes: (0..len)
                            .flat_map(|_| bf16(centre + width * spread()))
                            .collect(),
                    });
                }
            }
        }
        all
    }

    pub(crate) fn checkpoint(config: Value, tensors: Vec<Made>) -> Checkpoint {
        let size = tensors
            .iter()
            .map(|t| t.bytes.len().next_multiple_of(8))
            .sum();
        let mut bytes = memmap2::MmapMut::map_anon(size).expect("memory");
        let mut at = 0;
        let list = tensors
            .into_iter()
            .map(|t| {
                let range: Range<usize> = at..at + t.bytes.len();
                bytes[range.clone()].copy_from_slice(&t.bytes);
                at = range.end.next_multiple_of(8);
                (t.name, range, t.dtype, t.shape)
            })
            .collect();
        Checkpoint::synthetic(config, bytes.make_read_only().expect("read only"), list)
    }
}

#[cfg(test)]
mod tests {
    use safetensors::Dtype;
    use serde_json::json;

    use super::synthetic::{Made, checkpoint, config, tensors};
    use super::{Plan, Qwen35};

    fn check(change: impl FnOnce(&mut Vec<Made>), head: usize) -> Result<(), String> {
        let mut made = tensors(&config());
        change(&mut made);
        Qwen35::check(&checkpoint(config(), made), head)
    }

    fn at(made: &[Made], name: &str) -> usize {
        made.iter()
            .position(|t| t.name.ends_with(name))
            .unwrap_or_else(|| panic!("no {name}"))
    }

    #[test]
    fn a_checkpoint_with_a_tensor_missing_or_wrong_does_not_open() {
        check(|_| {}, 4096).unwrap();
        let failed = check(|_| {}, 512).unwrap_err();
        assert!(failed.contains("512"), "{failed}");
        for name in [
            "embed_tokens.weight",
            "lm_head.biases",
            "model.norm.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.linear_attn.dt_bias",
            "layers.0.linear_attn.out_proj.weight",
            "layers.1.self_attn.v_proj.scales",
            "layers.2.mlp.down_proj.scales",
        ] {
            let failed = check(
                |made| {
                    made.remove(at(made, name));
                },
                4096,
            )
            .expect_err(name);
            let tensor = name.trim_end_matches(".scales").trim_end_matches(".weight");
            let tensor = tensor.trim_end_matches(".biases");
            assert!(failed.contains(tensor), "{name}: {failed}");
        }
        // Another type, then another shape with the same tensor.
        for name in ["linear_attn.A_log", "mlp.gate_proj.scales"] {
            let typed = |made: &mut Vec<Made>| {
                let i = at(made, name);
                made[i].dtype = Dtype::I16;
            };
            check(typed, 4096).expect_err(name);
        }
        for name in ["self_attn.q_norm.weight", "linear_attn.in_proj_z.weight"] {
            let shorter = |made: &mut Vec<Made>| {
                let i = at(made, name);
                made[i].shape[0] -= 1;
                let row = made[i].bytes.len() / (made[i].shape[0] + 1);
                let len = made[i].bytes.len() - row;
                made[i].bytes.truncate(len);
            };
            check(shorter, 4096).expect_err(name);
        }
    }

    #[test]
    fn rotary_sizes_the_kernels_cannot_take_are_refused() {
        let plan = |factor: f64, theta: f64| {
            let mut config = config();
            config["text_config"]["rope_parameters"] =
                json!({"rope_theta": theta, "partial_rotary_factor": factor});
            Plan::new(&config["text_config"]).map(|_| ())
        };
        plan(0.25, 1e7).unwrap();
        plan(1.0, 1e7).unwrap();
        // Wider than the head, none, odd, negative.
        for factor in [2.0, 0.0, 5.0 / 128.0, -0.25, 1e12] {
            plan(factor, 1e7).expect_err(&factor.to_string());
        }
        for theta in [0.0, -1.0, 1e39] {
            plan(0.25, theta).expect_err(&theta.to_string());
        }
    }

    #[test]
    fn channel_counts_that_no_task_covers_are_refused() {
        let mut config = config();
        let text = &mut config["text_config"];
        // One key head and one value head of 128: 384 channels.
        text["num_attention_heads"] = json!(1);
        text["linear_num_value_heads"] = json!(1);
        assert!(Plan::new(text).is_err());
    }
}
