//! The model's vision tower (patch embedding, ViT blocks with 2D RoPE, patch merger),
//! image decoding and resizing through the platform decoder, and the positions images take in a prompt.

use crate::Checkpoint;
#[cfg(backend = "cpu")]
mod cpu;
#[cfg(backend = "cuda")]
mod cuda;
#[cfg(backend = "metal")]
use crate::metal_error;
use half::bf16;
use std::collections::VecDeque;
#[cfg(backend = "metal")]
use std::ffi::c_char;
use std::sync::Arc;

#[cfg(backend = "metal")]
const VISION_SHADER: &str = concat!(include_str!("../native/metal/vision.metal"), "\0");

// `vision_config` in the model's config.json, and its processor_config.json.
const DEPTH: usize = 27;
const HIDDEN: usize = 1152;
const INTERMEDIATE: usize = 4304;
const HEADS: usize = 16;
const HEAD_DIM: usize = HIDDEN / HEADS;
const OUT_HIDDEN: usize = 4096;
const CHANNELS: usize = 3;
const FRAMES: usize = 2;
const PATCH: usize = 16;
/// Patches along each side of the square that becomes one token.
const MERGE: usize = 2;
/// The position table is `GRID x GRID`.
const GRID: usize = 48;
/// Values of one patch: channel, frame, row, column.
const PATCH_DIM: usize = CHANNELS * FRAMES * PATCH * PATCH;
/// Image sides are resized to multiples of this.
const FACTOR: u32 = (PATCH * MERGE) as u32;
const MIN_PIXELS: usize = 65_536;
/// 2048 x 2048, 4096 tokens. Below the processor's own limit, to bound the memory an image takes.
const MAX_PIXELS: usize = 4_194_304;
/// Encoded images kept for the next requests.
const CACHE_CAP: usize = 16;

pub const VISION_START_TOKEN: u32 = 248_053;
pub const VISION_END_TOKEN: u32 = 248_054;
pub const IMAGE_TOKEN: u32 = 248_056;

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionTensor {
    ptr: *const u8,
    bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionBlockDesc {
    norm1_w: VisionTensor,
    norm1_b: VisionTensor,
    qkv_w: VisionTensor,
    qkv_b: VisionTensor,
    proj_w: VisionTensor,
    proj_b: VisionTensor,
    norm2_w: VisionTensor,
    norm2_b: VisionTensor,
    fc1_w: VisionTensor,
    fc1_b: VisionTensor,
    fc2_w: VisionTensor,
    fc2_b: VisionTensor,
}

#[repr(C)]
struct VisionEncodeDesc {
    seq_len: u32,
    patch_dim: u32,
    hidden: u32,
    intermediate: u32,
    heads: u32,
    head_dim: u32,
    out_hidden: u32,
    depth: u32,
    patches: *const f32,
    pos_embeds: *const f32,
    freqs: *const f32,
    patch_w: VisionTensor,
    patch_b: VisionTensor,
    blocks: *const VisionBlockDesc,
    merger_norm_w: VisionTensor,
    merger_norm_b: VisionTensor,
    merger_fc1_w: VisionTensor,
    merger_fc1_b: VisionTensor,
    merger_fc2_w: VisionTensor,
    merger_fc2_b: VisionTensor,
}

#[cfg(backend = "metal")]
unsafe extern "C" {
    fn clef_decode_image(
        bytes: *const u8,
        len: usize,
        target_w: u32,
        target_h: u32,
        out_rgb: *mut u8,
        out_src_w: *mut u32,
        out_src_h: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn clef_vision_encode(
        shader_src: *const c_char,
        desc: *const VisionEncodeDesc,
        out_embeddings: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

/// FNV-1a 64-bit content hash, naming an image in the caches.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Zero-dependency RFC 4648 base64 decoder (ignores ASCII whitespace and optional `=` padding).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte: 0x{b:02x}")),
        };
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    if out.is_empty() {
        return Err("empty base64 image payload".into());
    }
    Ok(out)
}

/// The size an image is resized to, as Hugging Face `Qwen2VLImageProcessorFast.smart_resize`.
fn smart_resize(height: u32, width: u32) -> Result<(u32, u32), String> {
    let hi = height.max(width) as f64;
    let lo = height.min(width) as f64;
    if hi / lo > 200.0 {
        return Err(format!(
            "image aspect ratio {:.1} exceeds 200:1 limit",
            hi / lo
        ));
    }
    let f = FACTOR as f64;
    let h_f = height as f64;
    let w_f = width as f64;
    let mut h_bar = ((h_f / f).round().max(1.0) as usize) * (FACTOR as usize);
    let mut w_bar = ((w_f / f).round().max(1.0) as usize) * (FACTOR as usize);
    if h_bar * w_bar > MAX_PIXELS {
        let beta = ((h_f * w_f) / (MAX_PIXELS as f64)).sqrt();
        h_bar = ((h_f / beta / f).floor().max(1.0) as usize) * (FACTOR as usize);
        w_bar = ((w_f / beta / f).floor().max(1.0) as usize) * (FACTOR as usize);
    } else if h_bar * w_bar < MIN_PIXELS {
        let beta = ((MIN_PIXELS as f64) / (h_f * w_f)).sqrt();
        h_bar = ((h_f / f * beta).ceil().max(1.0) as usize) * (FACTOR as usize);
        w_bar = ((w_f / f * beta).ceil().max(1.0) as usize) * (FACTOR as usize);
    }
    Ok((h_bar as u32, w_bar as u32))
}

/// Tokens an image file will take, from its header.
pub(crate) fn tokens(bytes: &[u8]) -> Result<usize, String> {
    let (_, width, height) = decode_and_resize_rgb(bytes, 0, 0)?;
    let (height, width) = smart_resize(height, width)?;
    Ok((height / FACTOR) as usize * (width / FACTOR) as usize)
}

/// The source size of an encoded image and, unless the target is `0 x 0`, its RGB8 pixels at
/// that size.
#[cfg(backend = "metal")]
fn decode_and_resize_rgb(
    bytes: &[u8],
    target_w: u32,
    target_h: u32,
) -> Result<(Vec<u8>, u32, u32), String> {
    let mut src_w = 0u32;
    let mut src_h = 0u32;
    let mut err = [0u8; 1024];
    let mut out = vec![0u8; target_w as usize * target_h as usize * 3];
    let ok = unsafe {
        clef_decode_image(
            bytes.as_ptr(),
            bytes.len(),
            target_w,
            target_h,
            if out.is_empty() {
                std::ptr::null_mut()
            } else {
                out.as_mut_ptr()
            },
            &mut src_w,
            &mut src_h,
            err.as_mut_ptr().cast(),
            err.len(),
        )
    };
    if !ok {
        return Err(metal_error(&err));
    }
    Ok((out, src_w, src_h))
}

/// One image in a prompt: its features, and where its placeholder tokens are.
#[derive(Clone)]
pub struct ImageSpan {
    /// Index of the first `<|image_pad|>` token.
    pub start: usize,
    /// The image in tokens: rows, columns.
    pub grid: [u32; 2],
    pub hash: u64,
    /// `n_tokens x OUT_HIDDEN`.
    embeds: Arc<Vec<f32>>,
}

impl ImageSpan {
    pub fn n_tokens(&self) -> usize {
        self.grid[0] as usize * self.grid[1] as usize
    }

    pub fn key(&self) -> ImageSpanKey {
        ImageSpanKey {
            start: self.start,
            n_tokens: self.n_tokens(),
            hash: self.hash,
        }
    }
}

/// Lightweight prefix-cache key for an image span (does not retain feature buffers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpanKey {
    pub start: usize,
    pub n_tokens: usize,
    pub hash: u64,
}

/// The images of a prompt, and the `[time, height, width]` rotary position of each token.
pub struct PromptMultimodal {
    spans: Vec<ImageSpan>,
    mrope_positions: Vec<[u32; 3]>,
    /// Scalar delta after the prompt: `rope_pos = seq_pos + rope_delta`.
    rope_delta: i32,
}

impl PromptMultimodal {
    /// Positions as `mlx_vlm`'s `get_rope_index` gives them. `spans` are in prompt order.
    pub fn build(prompt_len: usize, spans: Vec<ImageSpan>) -> Self {
        let mut mrope_positions = Vec::with_capacity(prompt_len);
        let mut st = 0usize;
        let mut cur_pos = 0u32;
        for sp in &spans {
            for _ in st..sp.start {
                mrope_positions.push([cur_pos, cur_pos, cur_pos]);
                cur_pos += 1;
            }
            let [rows, cols] = sp.grid;
            for hi in 0..rows {
                for wi in 0..cols {
                    mrope_positions.push([cur_pos, cur_pos + hi, cur_pos + wi]);
                }
            }
            cur_pos += rows.max(cols);
            st = sp.start + sp.n_tokens();
        }
        for _ in st..prompt_len {
            mrope_positions.push([cur_pos, cur_pos, cur_pos]);
            cur_pos += 1;
        }
        let rope_delta = (cur_pos as i64 - prompt_len as i64) as i32;
        Self {
            spans,
            mrope_positions,
            rope_delta,
        }
    }

    /// The vision feature of the token at `pos`, if it is an image token.
    pub fn embed_at(&self, pos: usize) -> Option<&[f32]> {
        let sp = self
            .spans
            .iter()
            .find(|sp| pos >= sp.start && pos < sp.start + sp.n_tokens())?;
        sp.embeds
            .get((pos - sp.start) * OUT_HIDDEN..)?
            .get(..OUT_HIDDEN)
    }

    /// Return the 3D `[t, h, w]` MRoPE position at sequence index `pos`.
    pub fn mrope_at(&self, pos: usize) -> [u32; 3] {
        if let Some(&p) = self.mrope_positions.get(pos) {
            p
        } else {
            let p = ((pos as i64) + (self.rope_delta as i64)).max(0) as u32;
            [p, p, p]
        }
    }

    /// How far the rotary position is from the sequence position at `pos`.
    pub fn rope_delta_at(&self, pos: usize) -> i32 {
        (self.mrope_at(pos)[0] as i64 - pos as i64) as i32
    }

    /// True if any token in `[start .. start + len)` has non-uniform `[t, h, w]` or differs
    /// from the model's current scalar RoPE position `pos + current_rope_delta`.
    pub fn chunk_needs_mrope(&self, start: usize, len: usize, current_rope_delta: i32) -> bool {
        (start..start + len).any(|pos| {
            let scalar = ((pos as i64) + (current_rope_delta as i64)).max(0) as u32;
            self.mrope_at(pos) != [scalar; 3]
        })
    }

    /// Flat `[len * 3]` u32 array of `[t, h, w]` positions for `[start .. start + len)`.
    pub fn chunk_mrope_flat(&self, start: usize, len: usize) -> Vec<u32> {
        (start..start + len)
            .flat_map(|pos| self.mrope_at(pos))
            .collect()
    }

    /// Collect keys for prefix-cache matching.
    pub fn keys(&self) -> Vec<ImageSpanKey> {
        self.spans.iter().map(ImageSpan::key).collect()
    }
}

/// The patch filter laid out as the shader reads it, and the position table.
struct Prepared {
    patch_w: Vec<u8>,
    pos_table: Vec<f32>,
}

impl Prepared {
    fn load(c: &Checkpoint) -> Result<Self, String> {
        let spatial = FRAMES * PATCH * PATCH;
        let raw = c.bf16(
            "vision_tower.patch_embed.proj.weight",
            &[HIDDEN, FRAMES, PATCH, PATCH, CHANNELS],
        )?;
        // MLX stores the filter channels last, [O, T, pH, pW, C]; patches are [C, T, pH, pW].
        let mut patch_w = vec![0u8; raw.len()];
        for o in 0..HIDDEN {
            for s in 0..spatial {
                for ch in 0..CHANNELS {
                    let src = (o * spatial + s) * CHANNELS + ch;
                    let dst = (o * CHANNELS + ch) * spatial + s;
                    patch_w[dst * 2..(dst + 1) * 2].copy_from_slice(&raw[src * 2..(src + 1) * 2]);
                }
            }
        }
        let pos_table = c
            .bf16("vision_tower.pos_embed.weight", &[GRID * GRID, HIDDEN])?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        Ok(Self { patch_w, pos_table })
    }
}

#[derive(Default)]
pub struct VisionEncoder {
    /// Made on the first image.
    prepared: Option<Prepared>,
    /// Encoded images, least recently used first.
    cache: VecDeque<ImageSpan>,
}

impl VisionEncoder {
    /// Drop the encoded images.
    pub fn forget(&mut self) {
        self.cache.clear();
    }

    /// Encode an image file (PNG/JPEG/WebP/HEIC/etc.); `start` of the result is left at 0.
    /// An image seen recently is not encoded again.
    pub fn encode(&mut self, c: &Checkpoint, raw_bytes: &[u8]) -> Result<ImageSpan, String> {
        let hash = fnv1a_64(raw_bytes);
        if let Some(seen) = self
            .cache
            .iter()
            .position(|i| i.hash == hash)
            .and_then(|at| self.cache.remove(at))
        {
            self.cache.push_back(seen.clone());
            return Ok(seen);
        }

        // 1. Query source dimensions and compute Qwen smart_resize target size
        let (_, src_w, src_h) = decode_and_resize_rgb(raw_bytes, 0, 0)?;
        let (target_h, target_w) = smart_resize(src_h, src_w)?;
        let (rgb, _, _) = decode_and_resize_rgb(raw_bytes, target_w, target_h)?;
        let image = self.encode_rgb(c, &rgb, target_w, target_h, hash)?;

        if self.cache.len() >= CACHE_CAP {
            self.cache.pop_front();
        }
        self.cache.push_back(image.clone());
        Ok(image)
    }

    /// Run the tower over an RGB8 image whose sides are multiples of `FACTOR`.
    fn encode_rgb(
        &mut self,
        c: &Checkpoint,
        rgb: &[u8],
        width: u32,
        height: u32,
        hash: u64,
    ) -> Result<ImageSpan, String> {
        let prepared = match &mut self.prepared {
            Some(prepared) => prepared,
            empty => empty.insert(Prepared::load(c)?),
        };
        let grid_h = (height as usize) / PATCH;
        let grid_w = (width as usize) / PATCH;
        let merged_h = grid_h / MERGE;
        let merged_w = grid_w / MERGE;
        let seq_len = grid_h * grid_w;
        let w_usize = width as usize;
        // The patches in the order of the sequence, merge square by merge square.
        let order: Vec<(usize, usize)> = (0..merged_h)
            .flat_map(|mh| (0..merged_w).map(move |mw| (mh, mw)))
            .flat_map(|(mh, mw)| {
                (0..MERGE * MERGE).map(move |i| (mh * MERGE + i / MERGE, mw * MERGE + i % MERGE))
            })
            .collect();

        // 2. Patchify, each patch [C=3, T=2, pH, pW], scaled from 0..255 to -1..1 (mean and std 0.5)
        let mut patches = vec![0.0f32; seq_len * PATCH_DIM];
        for (&(ph, pw), dst) in order.iter().zip(patches.as_chunks_mut::<PATCH_DIM>().0) {
            let mut off = 0usize;
            for ch in 0..CHANNELS {
                for _t in 0..FRAMES {
                    for py in 0..PATCH {
                        let row_base = ((ph * PATCH + py) * w_usize + pw * PATCH) * 3 + ch;
                        for px in 0..PATCH {
                            dst[off] = (rgb[row_base + px * 3] as f32) * (1.0 / 127.5) - 1.0;
                            off += 1;
                        }
                    }
                }
            }
        }

        // 3. Bilinear positional embedding interpolation (exact match to fast_pos_embed_interpolate)
        let (g, hidden, pos_table) = (GRID, HIDDEN, &prepared.pos_table);
        let mut pos_embeds = vec![0.0f32; seq_len * hidden];
        let h_step = (g - 1) as f32 / (grid_h - 1) as f32;
        let w_step = (g - 1) as f32 / (grid_w - 1) as f32;
        for (&(r, col), dst) in order.iter().zip(pos_embeds.chunks_exact_mut(hidden)) {
            let hi = (r as f32) * h_step;
            let wi = (col as f32) * w_step;
            let hf = (hi.floor() as usize).min(g - 1);
            let wf = (wi.floor() as usize).min(g - 1);
            let hc = (hf + 1).min(g - 1);
            let wc = (wf + 1).min(g - 1);
            let dh = hi - hf as f32;
            let dw = wi - wf as f32;
            let w00 = (1.0 - dh) * (1.0 - dw);
            let w01 = (1.0 - dh) * dw;
            let w10 = dh * (1.0 - dw);
            let w11 = dh * dw;
            let r00 = &pos_table[(hf * g + wf) * hidden..][..hidden];
            let r01 = &pos_table[(hf * g + wc) * hidden..][..hidden];
            let r10 = &pos_table[(hc * g + wf) * hidden..][..hidden];
            let r11 = &pos_table[(hc * g + wc) * hidden..][..hidden];
            for d in 0..hidden {
                dst[d] = r00[d] * w00 + r01[d] * w01 + r10[d] * w10 + r11[d] * w11;
            }
        }

        // 4. 2D vision rotary frequencies [seq_len, head_dim / 2]
        let half_d = HEAD_DIM / 2;
        let qtr_d = half_d / 2;
        let inv_freq: Vec<f32> = (0..qtr_d)
            .map(|k| 1.0 / 10000.0_f32.powf((2 * k) as f32 / half_d as f32))
            .collect();
        let mut freqs = vec![0.0f32; seq_len * half_d];
        for (&(r, col), dst) in order.iter().zip(freqs.chunks_exact_mut(half_d)) {
            for (k, &inv) in inv_freq.iter().enumerate() {
                dst[k] = r as f32 * inv;
                dst[qtr_d + k] = col as f32 * inv;
            }
        }

        // 5. Bind the checkpoint weights (mmap pointers) and run the tower in one command buffer
        let tensor = |name: &str, shape: &[usize]| -> Result<VisionTensor, String> {
            let data = c.bf16(&format!("vision_tower.{name}"), shape)?;
            Ok(VisionTensor {
                ptr: data.as_ptr(),
                bytes: data.len(),
            })
        };
        let patch_w = VisionTensor {
            ptr: prepared.patch_w.as_ptr(),
            bytes: prepared.patch_w.len(),
        };
        let (inter, out_h, merge_dim) = (INTERMEDIATE, OUT_HIDDEN, HIDDEN * MERGE * MERGE);
        let patch_b = tensor("patch_embed.proj.bias", &[hidden])?;
        let mut blocks = Vec::with_capacity(DEPTH);
        for l in 0..DEPTH {
            let tensor = |name: &str, shape: &[usize]| tensor(&format!("blocks.{l}.{name}"), shape);
            blocks.push(VisionBlockDesc {
                norm1_w: tensor("norm1.weight", &[hidden])?,
                norm1_b: tensor("norm1.bias", &[hidden])?,
                qkv_w: tensor("attn.qkv.weight", &[3 * hidden, hidden])?,
                qkv_b: tensor("attn.qkv.bias", &[3 * hidden])?,
                proj_w: tensor("attn.proj.weight", &[hidden, hidden])?,
                proj_b: tensor("attn.proj.bias", &[hidden])?,
                norm2_w: tensor("norm2.weight", &[hidden])?,
                norm2_b: tensor("norm2.bias", &[hidden])?,
                fc1_w: tensor("mlp.linear_fc1.weight", &[inter, hidden])?,
                fc1_b: tensor("mlp.linear_fc1.bias", &[inter])?,
                fc2_w: tensor("mlp.linear_fc2.weight", &[hidden, inter])?,
                fc2_b: tensor("mlp.linear_fc2.bias", &[hidden])?,
            });
        }

        let desc = VisionEncodeDesc {
            seq_len: seq_len as u32,
            patch_dim: PATCH_DIM as u32,
            hidden: HIDDEN as u32,
            intermediate: INTERMEDIATE as u32,
            heads: HEADS as u32,
            head_dim: HEAD_DIM as u32,
            out_hidden: OUT_HIDDEN as u32,
            depth: DEPTH as u32,
            patches: patches.as_ptr(),
            pos_embeds: pos_embeds.as_ptr(),
            freqs: freqs.as_ptr(),
            patch_w,
            patch_b,
            blocks: blocks.as_ptr(),
            merger_norm_w: tensor("merger.norm.weight", &[hidden])?,
            merger_norm_b: tensor("merger.norm.bias", &[hidden])?,
            merger_fc1_w: tensor("merger.linear_fc1.weight", &[merge_dim, merge_dim])?,
            merger_fc1_b: tensor("merger.linear_fc1.bias", &[merge_dim])?,
            merger_fc2_w: tensor("merger.linear_fc2.weight", &[out_h, merge_dim])?,
            merger_fc2_b: tensor("merger.linear_fc2.bias", &[out_h])?,
        };

        let mut out_embeds = vec![0.0f32; merged_h * merged_w * OUT_HIDDEN];
        // SAFETY: the descriptor borrows the mapped weights and local inputs for this call.
        #[cfg(backend = "cpu")]
        unsafe {
            cpu::encode_gpu(c.gpu()?, &desc, &mut out_embeds)?
        };
        #[cfg(backend = "cuda")]
        unsafe {
            cuda::encode_gpu(c.gpu()?, &desc, &mut out_embeds)?
        };
        #[cfg(backend = "metal")]
        unsafe {
            encode_gpu(&desc, &mut out_embeds)?
        };
        if !crate::all_finite(&out_embeds) {
            return Err("non-finite vision encoder output".into());
        }
        Ok(ImageSpan {
            start: 0,
            grid: [merged_h as u32, merged_w as u32],
            hash,
            embeds: Arc::new(out_embeds),
        })
    }
}

#[cfg(backend = "metal")]
unsafe fn encode_gpu(desc: &VisionEncodeDesc, out_embeds: &mut [f32]) -> Result<(), String> {
    let mut err = [0u8; 4096];
    // SAFETY: the descriptor points at buffers and mapped weights that outlive the call,
    // and `out_embeds` has one row per token.
    let ok = unsafe {
        clef_vision_encode(
            VISION_SHADER.as_ptr().cast(),
            desc,
            out_embeds.as_mut_ptr(),
            err.as_mut_ptr().cast(),
            err.len(),
        )
    };
    if !ok {
        return Err(metal_error(&err));
    }
    Ok(())
}

/// The most that one buffer of a decoded picture may take, which is the limit `image` sets when
/// it decodes by itself.
#[cfg(not(backend = "metal"))]
const MAX_DECODED: u64 = 512 << 20;

/// The source size of an encoded image and, unless the target is `0 x 0`, its RGB8 pixels at
/// that size. Colors are sRGB and transparency is laid over white, as on a Mac.
#[cfg(not(backend = "metal"))]
fn decode_and_resize_rgb(
    bytes: &[u8],
    target_w: u32,
    target_h: u32,
) -> Result<(Vec<u8>, u32, u32), String> {
    use image::ImageDecoder;
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    let (width, height) = decoder.dimensions();
    if width == 0 || height == 0 {
        return Err("invalid image dimensions".into());
    }
    // `from_decoder` takes what the header asks for, and the pictures are made RGBA below.
    let rgba = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(4));
    if decoder.total_bytes() > MAX_DECODED || rgba.is_none_or(|bytes| bytes > MAX_DECODED) {
        return Err(format!("image of {width}x{height} is too large to decode"));
    }
    if target_w == 0 || target_h == 0 {
        return Ok((Vec::new(), width, height));
    }
    // A picture whose profile cannot be read is taken as sRGB.
    let profile = decoder.icc_profile().ok().flatten();
    let mut pixels = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| e.to_string())?
        .into_rgba8();
    if let Some(converted) = profile.and_then(|profile| to_srgb(&profile, &pixels)) {
        pixels.copy_from_slice(&converted);
    }
    let rgb: Vec<u8> = pixels
        .pixels()
        .flat_map(|p| {
            let [r, g, b, a] = p.0.map(u32::from);
            [r, g, b].map(|c| ((c * a + 255 * (255 - a) + 127) / 255) as u8)
        })
        .collect();
    let rgb = image::RgbImage::from_raw(width, height, rgb).ok_or("image of the wrong size")?;
    let resized = if (width, height) == (target_w, target_h) {
        rgb
    } else {
        // The bicubic filter of the model's own image processor.
        image::imageops::resize(
            &rgb,
            target_w,
            target_h,
            image::imageops::FilterType::CatmullRom,
        )
    };
    Ok((resized.into_raw(), width, height))
}

/// RGBA pixels of the color space `profile` in sRGB, if it is one of red, green and blue.
/// Profiles of other color spaces, grayscale ones included, are read as sRGB.
#[cfg(not(backend = "metal"))]
fn to_srgb(profile: &[u8], pixels: &[u8]) -> Option<Vec<u8>> {
    use moxcms::{ColorProfile, DataColorSpace, Layout, TransformOptions};
    let profile = ColorProfile::new_from_slice(profile).ok()?;
    if profile.color_space != DataColorSpace::Rgb {
        return None;
    }
    let transform = profile
        .create_transform_8bit(
            Layout::Rgba,
            &ColorProfile::new_srgb(),
            Layout::Rgba,
            TransformOptions::default(),
        )
        .ok()?;
    let mut converted = vec![0; pixels.len()];
    transform.transform(pixels, &mut converted).ok()?;
    Some(converted)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn base64_and_smart_resize_work() {
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(
            decode_base64("SGVs\nbG8sIHdvcmxkIQ==").unwrap(),
            b"Hello, world!"
        );
        assert_eq!(smart_resize(512, 512).unwrap(), (512, 512));
        assert_eq!(smart_resize(100, 100).unwrap(), (256, 256));
        let (h, w) = smart_resize(4000, 3000).unwrap();
        assert!(h % 32 == 0 && w % 32 == 0 && (h as usize) * (w as usize) <= MAX_PIXELS);
        assert!(smart_resize(32, 8000).is_err());
    }

    /// An image of 4 x 4 tokens with made-up states.
    #[cfg(backend = "cpu")]
    pub(crate) fn filled_image(start: usize, state: impl Fn(usize) -> f32) -> ImageSpan {
        ImageSpan {
            embeds: Arc::new((0..16 * OUT_HIDDEN).map(state).collect()),
            ..image(start)
        }
    }

    /// A PNG file that says it is `width` x `height` pixels of RGBA and holds next to nothing.
    #[cfg(not(backend = "metal"))]
    pub(crate) fn png_claiming(width: u32, height: u32) -> Vec<u8> {
        fn crc(bytes: &[u8]) -> u32 {
            !bytes.iter().fold(!0u32, |crc, &b| {
                (0..8).fold(crc ^ u32::from(b), |c, _| {
                    (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg())
                })
            })
        }
        fn chunk(file: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
            file.extend((data.len() as u32).to_be_bytes());
            let body = [kind.as_slice(), data].concat();
            file.extend_from_slice(&body);
            file.extend(crc(&body).to_be_bytes());
        }
        let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut header = [width.to_be_bytes(), height.to_be_bytes()].concat();
        header.extend([8, 6, 0, 0, 0]);
        chunk(&mut file, b"IHDR", &header);
        chunk(
            &mut file,
            b"IDAT",
            &[0x78, 1, 1, 0, 0, 0xff, 0xff, 0, 0, 0, 1],
        );
        chunk(&mut file, b"IEND", &[]);
        file
    }

    /// The size is read from the header and refused before memory for the pixels is taken.
    #[cfg(not(backend = "metal"))]
    #[test]
    fn a_picture_too_large_to_decode_is_refused() {
        for (width, height) in [(20_000, 20_000), (12_000, 12_000), (1 << 20, 1 << 20)] {
            let file = png_claiming(width, height);
            for target in [0, 32] {
                let refused = decode_and_resize_rgb(&file, target, target)
                    .expect_err(&format!("{width}x{height}"));
                assert!(refused.contains("too large"), "{refused}");
            }
        }
        // The same file at a size that fits is read up to its missing pixels.
        let sized = decode_and_resize_rgb(&png_claiming(64, 32), 0, 0).unwrap();
        assert_eq!((sized.1, sized.2), (64, 32));
    }

    #[test]
    fn forgetting_drops_the_encoded_pictures() {
        let mut vision = VisionEncoder::default();
        vision.cache.push_back(image(0));
        vision.forget();
        assert!(vision.cache.is_empty());
    }

    /// A 4 x 4 token image at `start`; the features are not looked at.
    pub(crate) fn image(start: usize) -> ImageSpan {
        ImageSpan {
            start,
            grid: [4, 4],
            hash: 42,
            embeds: Arc::default(),
        }
    }

    #[test]
    fn mrope_positions_match_the_reference() {
        let mm = PromptMultimodal::build(24, vec![image(5)]);
        assert_eq!(mm.mrope_positions.len(), 24);
        assert_eq!(mm.mrope_positions[0], [0, 0, 0]);
        assert_eq!(mm.mrope_positions[4], [4, 4, 4]);
        // Image grid starts at pos 5: (t=5, h=5..9, w=5..9)
        assert_eq!(mm.mrope_positions[5], [5, 5, 5]);
        assert_eq!(mm.mrope_positions[6], [5, 5, 6]);
        assert_eq!(mm.mrope_positions[9], [5, 6, 5]);
        assert_eq!(mm.mrope_positions[20], [5, 8, 8]);
        // Text resumes at 5 + max(1, 4, 4) = 9
        assert_eq!(mm.mrope_positions[21], [9, 9, 9]);
        assert_eq!(mm.mrope_positions[23], [11, 11, 11]);
        assert_eq!(mm.rope_delta, 12 - 24);
        assert_eq!(mm.mrope_at(24), [12, 12, 12]);
    }

    #[cfg(not(backend = "metal"))]
    #[test]
    fn decoder_converts_profiles_and_lays_transparency_over_white() {
        use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
        let png = |pixel: [u8; 4], profile: Option<Vec<u8>>| {
            let mut file = Vec::new();
            let mut encoder = PngEncoder::new(&mut file);
            if let Some(profile) = profile {
                encoder.set_icc_profile(profile).unwrap();
            }
            encoder
                .write_image(&pixel, 1, 1, ExtendedColorType::Rgba8)
                .unwrap();
            decode_and_resize_rgb(&file, 1, 1).unwrap().0
        };
        assert_eq!(png([0, 0, 0, 0], None), [255, 255, 255]);
        assert_eq!(png([200, 100, 0, 255], None), [200, 100, 0]);
        // A muted red of Display P3 is a stronger one in sRGB.
        let p3 = moxcms::ColorProfile::new_display_p3().encode().unwrap();
        let [r, g, b] = png([200, 100, 100, 255], Some(p3)).try_into().unwrap();
        assert!(r > 210 && g < 97 && b < 100, "{r} {g} {b}");
    }

    #[test]
    fn decoder_decodes_minimal_png() {
        // Minimal valid 1x1 red RGB PNG
        const PNG_1X1: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08,
            0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D,
            0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let (empty, sw, sh) = decode_and_resize_rgb(PNG_1X1, 0, 0).unwrap();
        assert!(empty.is_empty());
        assert_eq!((sw, sh), (1, 1));
        let (rgb, _, _) = decode_and_resize_rgb(PNG_1X1, 32, 32).unwrap();
        assert_eq!(rgb.len(), 32 * 32 * 3);
        // Red pixel (255, 0, 0)
        assert!(rgb[0] > 240 && rgb[1] < 15 && rgb[2] < 15);
    }

    /// One block with the model's head width and both matrix kernels, against a plain f32 loop:
    /// BF16 weights that start 14 bytes into their alignment as in the checkpoint, widths that are
    /// and are not multiples of 64, and a token count that does not fill the attention tiles.
    #[test]
    fn gpu_vit_matches_cpu_reference() {
        let (seq_len, heads, head_dim) = (100, 8, HEAD_DIM);
        let hidden = heads * head_dim; // 576
        let (patch_dim, inter, out_hidden) = (64, 200, 128);
        let out_toks = seq_len / (MERGE * MERGE);
        let merge_dim = hidden * MERGE * MERGE;

        // A fixed uneven pattern, so that a wrong index shows.
        let floats = |n: usize, seed: u32, scale: f32| -> Vec<f32> {
            (0..n as u32)
                .map(|i| {
                    let x = i.wrapping_mul(1664525).wrapping_add(seed) >> 16;
                    ((x & 0xff) as f32 / 127.5 - 1.0) * scale
                })
                .collect()
        };
        // BF16 bits after `lead` unused values, and the same values as f32 for the reference.
        let weights =
            |lead: usize, n: usize, seed: u32, centre: f32, scale: f32| -> (Vec<u16>, Vec<f32>) {
                let mut bits = vec![0u16; lead];
                bits.extend(
                    floats(n, seed, scale)
                        .iter()
                        .map(|v| ((centre + v).to_bits() >> 16) as u16),
                );
                let values = bits[lead..]
                    .iter()
                    .map(|&b| f32::from_bits(u32::from(b) << 16))
                    .collect();
                (bits, values)
            };
        let plain = |n, seed, scale| weights(7, n, seed, 0.0, scale);

        let patches = floats(seq_len * patch_dim, 3, 0.5);
        let pos_embeds = floats(seq_len * hidden, 7, 0.2);
        let freqs = floats(seq_len * (head_dim / 2), 11, 0.3);
        // The patch filter is the one weight the host lays out itself, aligned.
        let patch_w = weights(0, hidden * patch_dim, 17, 0.0, 0.1);
        let patch_b = plain(hidden, 19, 0.05);
        let n1w = weights(7, hidden, 21, 1.0, 0.1);
        let n1b = plain(hidden, 23, 0.05);
        let qkvw = plain(3 * hidden * hidden, 29, 0.04);
        let qkvb = plain(3 * hidden, 31, 0.05);
        let prw = plain(hidden * hidden, 37, 0.04);
        let prb = plain(hidden, 41, 0.05);
        let n2w = weights(7, hidden, 43, 1.0, 0.1);
        let n2b = plain(hidden, 47, 0.05);
        let f1w = plain(inter * hidden, 53, 0.04);
        let f1b = plain(inter, 59, 0.05);
        let f2w = plain(hidden * inter, 61, 0.04);
        let f2b = plain(hidden, 67, 0.05);
        let mnw = weights(7, hidden, 71, 1.0, 0.1);
        let mnb = plain(hidden, 73, 0.05);
        let m1w = plain(merge_dim * merge_dim, 79, 0.02);
        let m1b = plain(merge_dim, 83, 0.05);
        let m2w = plain(out_hidden * merge_dim, 89, 0.02);
        let m2b = plain(out_hidden, 97, 0.05);

        fn vt(w: &(Vec<u16>, Vec<f32>)) -> VisionTensor {
            let used = &w.0[w.0.len() - w.1.len()..];
            VisionTensor {
                ptr: used.as_ptr().cast(),
                bytes: std::mem::size_of_val(used),
            }
        }
        let blk = VisionBlockDesc {
            norm1_w: vt(&n1w),
            norm1_b: vt(&n1b),
            qkv_w: vt(&qkvw),
            qkv_b: vt(&qkvb),
            proj_w: vt(&prw),
            proj_b: vt(&prb),
            norm2_w: vt(&n2w),
            norm2_b: vt(&n2b),
            fc1_w: vt(&f1w),
            fc1_b: vt(&f1b),
            fc2_w: vt(&f2w),
            fc2_b: vt(&f2b),
        };
        let desc = VisionEncodeDesc {
            seq_len: seq_len as u32,
            patch_dim: patch_dim as u32,
            hidden: hidden as u32,
            intermediate: inter as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            out_hidden: out_hidden as u32,
            depth: 1,
            patches: patches.as_ptr(),
            pos_embeds: pos_embeds.as_ptr(),
            freqs: freqs.as_ptr(),
            patch_w: vt(&patch_w),
            patch_b: vt(&patch_b),
            blocks: &blk,
            merger_norm_w: vt(&mnw),
            merger_norm_b: vt(&mnb),
            merger_fc1_w: vt(&m1w),
            merger_fc1_b: vt(&m1b),
            merger_fc2_w: vt(&m2w),
            merger_fc2_b: vt(&m2b),
        };
        let mut gpu_out = vec![0.0f32; out_toks * out_hidden];
        #[cfg(backend = "cpu")]
        unsafe {
            cpu::encode_gpu(&crate::gpu::Device::new().unwrap(), &desc, &mut gpu_out).unwrap()
        };
        #[cfg(backend = "cuda")]
        unsafe {
            cuda::encode_gpu(&crate::gpu::Device::new().unwrap(), &desc, &mut gpu_out).unwrap()
        };
        #[cfg(backend = "metal")]
        unsafe {
            encode_gpu(&desc, &mut gpu_out).unwrap()
        };

        // Plain f32 reference
        let ln = |x: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
            let mut y = Vec::with_capacity(x.len());
            for row in x.chunks(hidden) {
                let mean = row.iter().sum::<f32>() / hidden as f32;
                let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hidden as f32;
                let inv = 1.0 / (var + 1e-6).sqrt();
                y.extend(
                    row.iter()
                        .enumerate()
                        .map(|(c, v)| (v - mean) * inv * w[c] + b[c]),
                );
            }
            y
        };
        // y[m, n] = x[m, k] . w[n, k]^T + b[n]
        let mm = |x: &[f32], k: usize, w: &[f32], b: &[f32]| -> Vec<f32> {
            let mut y = Vec::new();
            for row in x.chunks(k) {
                for (w, b) in w.chunks(k).zip(b) {
                    y.push(b + row.iter().zip(w).map(|(x, w)| x * w).sum::<f32>());
                }
            }
            y
        };
        let add = |y: &mut [f32], x: &[f32]| y.iter_mut().zip(x).for_each(|(y, x)| *y += *x);
        let mut h = mm(&patches, patch_dim, &patch_w.1, &patch_b.1);
        add(&mut h, &pos_embeds);
        let mut qkv = mm(&ln(&h, &n1w.1, &n1b.1), hidden, &qkvw.1, &qkvb.1);
        let half_d = head_dim / 2;
        for t in 0..seq_len {
            // Q and K of each head, turned by the same angles.
            for at in (0..2 * heads).map(|i| t * 3 * hidden + i * head_dim) {
                for d in 0..half_d {
                    let (sn, cs) = freqs[t * half_d + d].sin_cos();
                    let (a, b) = (qkv[at + d], qkv[at + d + half_d]);
                    qkv[at + d] = a * cs - b * sn;
                    qkv[at + d + half_d] = b * cs + a * sn;
                }
            }
        }
        let mut attn = vec![0.0f32; seq_len * hidden];
        let scale = (head_dim as f32).sqrt().recip();
        let part = |t: usize, which: usize, head: usize| (t * 3 + which) * hidden + head * head_dim;
        for t in 0..seq_len {
            for head in 0..heads {
                let q = &qkv[part(t, 0, head)..][..head_dim];
                let mut scores: Vec<f32> = (0..seq_len)
                    .map(|s| {
                        q.iter()
                            .zip(&qkv[part(s, 1, head)..])
                            .map(|(q, k)| q * k)
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                scores.iter_mut().for_each(|s| *s = (*s - max).exp());
                let total: f32 = scores.iter().sum();
                let out = &mut attn[t * hidden + head * head_dim..][..head_dim];
                for (s, score) in scores.iter().enumerate() {
                    for (o, v) in out.iter_mut().zip(&qkv[part(s, 2, head)..]) {
                        *o += score / total * v;
                    }
                }
            }
        }
        add(&mut h, &mm(&attn, hidden, &prw.1, &prb.1));
        let mut mlp = mm(&ln(&h, &n2w.1, &n2b.1), hidden, &f1w.1, &f1b.1);
        for v in &mut mlp {
            // gelu, tanh approximation
            let inner = 0.797_884_6 * (*v + 0.044715 * (*v) * (*v) * (*v));
            *v = 0.5 * (*v) * (1.0 + inner.tanh());
        }
        add(&mut h, &mm(&mlp, inter, &f2w.1, &f2b.1));
        let mut m1 = mm(&ln(&h, &mnw.1, &mnb.1), merge_dim, &m1w.1, &m1b.1);
        for v in &mut m1 {
            // gelu, exact: erf by Abramowitz and Stegun 7.1.26
            let x = *v * std::f32::consts::FRAC_1_SQRT_2;
            let ax = x.abs();
            let t = 1.0 / (1.0 + 0.327_591_1 * ax);
            let poly = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_75) * t
                + 0.254_829_6)
                * t;
            *v = 0.5 * (*v) * (1.0 + (1.0 - poly * (-ax * ax).exp()).copysign(x));
        }
        let cpu_out = mm(&m1, merge_dim, &m2w.1, &m2b.1);

        assert_eq!(cpu_out.len(), gpu_out.len());
        // `f32::max` below would pass over a NaN.
        assert!(gpu_out.iter().chain(&cpu_out).all(|v| v.is_finite()));
        let max_err = gpu_out
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let size = cpu_out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            max_err < 1e-2,
            "GPU ViT max_err={max_err} of values up to {size}"
        );
    }

    #[test]
    fn chunk_needs_mrope_tracks_active_model_rope_delta() {
        // 2 prefix text + 16 image tokens (4x4, advances cur_pos by 4) + 6 trailing text = 24
        let mm = PromptMultimodal::build(24, vec![image(2)]);
        assert_eq!(mm.rope_delta, -12);
        // Trailing text [18..24) in a later prefill slab while model rope_delta is still 0
        // MUST use MRoPE so tokens get positions 6..12 instead of 18..24.
        assert!(mm.chunk_needs_mrope(18, 6, 0));
        // Once model rope_delta is updated to mm.rope_delta (-12), trailing text matches scalar RoPE.
        assert!(!mm.chunk_needs_mrope(18, 6, mm.rope_delta));
        // Prefix text before the image matches scalar RoPE at delta 0, not at delta -12.
        assert!(!mm.chunk_needs_mrope(0, 2, 0));
        assert!(mm.chunk_needs_mrope(0, 2, mm.rope_delta));
        // Image span itself always needs 3D MRoPE regardless of scalar delta.
        assert!(mm.chunk_needs_mrope(2, 16, 0));
        assert!(mm.chunk_needs_mrope(2, 16, mm.rope_delta));
    }
}
