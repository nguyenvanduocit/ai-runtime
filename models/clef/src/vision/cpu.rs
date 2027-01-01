//! The vision tower on the CPU, in FP32 over the BF16 weights.

use super::*;
use crate::cpu::dense::{self, Matrix};
use crate::cpu::simd::dispatch;
use crate::cpu::{Device, SharedPtr, ops};

/// Queries attended together. Their scores against every token of the largest image stay
/// within the second cache.
const QUERIES: usize = 16;

/// The weights of a layer: BF16 `w` of `outputs x inputs`, and a BF16 bias.
#[derive(Clone, Copy)]
struct Linear<'a> {
    w: &'a [u8],
    b: &'a [u8],
}

/// # Safety
/// `t` points at `t.bytes` bytes that outlive `'a`.
unsafe fn bytes<'a>(t: VisionTensor, values: usize) -> Result<&'a [u8], String> {
    if t.bytes != values * 2 {
        return Err("invalid vision tensor".into());
    }
    // SAFETY: as for the caller.
    Ok(unsafe { std::slice::from_raw_parts(t.ptr, t.bytes) })
}

impl<'a> Linear<'a> {
    /// # Safety
    /// As for `bytes`.
    unsafe fn new(
        w: VisionTensor,
        b: VisionTensor,
        outputs: usize,
        inputs: usize,
    ) -> Result<Self, String> {
        // SAFETY: as for the caller.
        unsafe {
            Ok(Self {
                w: bytes(w, outputs * inputs)?,
                b: bytes(b, outputs)?,
            })
        }
    }

    fn apply(&self, device: &Device, x: &[f32], inputs: usize, out: &mut Vec<f32>) {
        let outputs = self.b.len() / 2;
        let rows = x.len() / inputs;
        out.resize(rows * outputs, 0.0);
        // SAFETY: `out` holds a row of outputs for each row of `x`, and the bias one value each.
        unsafe {
            dense::multiply(
                device.level,
                &device.pool,
                Matrix::f32(x, inputs),
                Matrix::bf16(self.w, inputs),
                Some(self.b.as_ptr()),
                out.as_mut_ptr(),
                outputs,
            )
        }
    }
}

fn decoded(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect()
}

/// # Safety
/// As for `bytes`.
unsafe fn layer_norm(
    device: &Device,
    w: VisionTensor,
    b: VisionTensor,
    x: &[f32],
    width: usize,
    out: &mut Vec<f32>,
) -> Result<(), String> {
    // SAFETY: as for the caller.
    let (weight, bias) = unsafe { (decoded(bytes(w, width)?), decoded(bytes(b, width)?)) };
    out.resize(x.len(), 0.0);
    device.pool.rows(out, width, |row, out| {
        let kernel = ops::LayerNorm {
            x: &x[row * width..][..width],
            weight: &weight,
            bias: &bias,
            eps: 1e-6,
            out,
        };
        dispatch(device.level, kernel);
    });
    Ok(())
}

/// Self-attention of every token over all of them. `qkv` rows hold Q, K and V of each head.
fn attend(device: &Device, qkv: &[f32], hidden: usize, head_dim: usize, out: &mut Vec<f32>) {
    let tokens = qkv.len() / (3 * hidden);
    let heads = hidden / head_dim;
    // Keys as `[head][token][dim]`, values as `[head][dim][token]`.
    let mut keys = vec![0.0f32; heads * tokens * head_dim];
    device.pool.rows(&mut keys, head_dim, |i, key| {
        let (head, token) = (i / tokens, i % tokens);
        key.copy_from_slice(&qkv[(token * 3 + 1) * hidden + head * head_dim..][..head_dim]);
    });
    let mut values = vec![0.0f32; heads * head_dim * tokens];
    device.pool.rows(&mut values, tokens, |i, column| {
        let (head, d) = (i / head_dim, i % head_dim);
        for (token, v) in column.iter_mut().enumerate() {
            *v = qkv[(token * 3 + 2) * hidden + head * head_dim + d];
        }
    });
    out.resize(tokens * hidden, 0.0);
    let to = SharedPtr(out.as_mut_ptr());
    let batches = tokens.div_ceil(QUERIES);
    let scale = (head_dim as f32).sqrt().recip();
    device.pool.run(batches * heads, |task| {
        let (batch, head) = (task / heads, task % heads);
        let first = batch * QUERIES;
        let count = QUERIES.min(tokens - first);
        let queries: Vec<f32> = (first..first + count)
            .flat_map(|t| &qkv[t * 3 * hidden + head * head_dim..][..head_dim])
            .copied()
            .collect();
        let keys = &keys[head * tokens * head_dim..][..tokens * head_dim];
        let values = &values[head * head_dim * tokens..][..head_dim * tokens];
        let mut scores = vec![0.0f32; count * tokens];
        // SAFETY: a row of `tokens` scores for each query. The pool is busy with these tasks, so
        // the product runs on this thread.
        unsafe {
            dense::multiply(
                device.level,
                &device.pool,
                Matrix::f32(&queries, head_dim),
                Matrix::f32(keys, head_dim),
                None,
                scores.as_mut_ptr(),
                tokens,
            )
        }
        for row in scores.chunks_exact_mut(tokens) {
            dispatch(device.level, ops::Softmax { row, scale });
        }
        // SAFETY: the rows of this batch and the columns of this head are this task's alone,
        // inside `out`.
        unsafe {
            dense::multiply(
                device.level,
                &device.pool,
                Matrix::f32(&scores, tokens),
                Matrix::f32(values, tokens),
                None,
                to.get().add(first * hidden + head * head_dim),
                hidden,
            )
        }
    });
}

/// # Safety
/// The pointers of the descriptor are valid for the sizes it states.
pub(super) unsafe fn encode_gpu(
    device: &Device,
    d: &VisionEncodeDesc,
    out: &mut [f32],
) -> Result<(), String> {
    let (tokens, hidden) = (d.seq_len as usize, d.hidden as usize);
    let (inter, outputs) = (d.intermediate as usize, d.out_hidden as usize);
    let (patch_dim, head_dim) = (d.patch_dim as usize, d.head_dim as usize);
    let merged = hidden * MERGE * MERGE;
    if head_dim == 0
        || !hidden.is_multiple_of(head_dim)
        || !tokens.is_multiple_of(MERGE * MERGE)
        || out.len() != tokens / (MERGE * MERGE) * outputs
    {
        return Err("unsupported vision shape".into());
    }
    let half = head_dim / 2;
    // SAFETY: as for the caller.
    let (patches, pos_embeds, freqs, blocks) = unsafe {
        (
            std::slice::from_raw_parts(d.patches, tokens * patch_dim),
            std::slice::from_raw_parts(d.pos_embeds, tokens * hidden),
            std::slice::from_raw_parts(d.freqs, tokens * half),
            std::slice::from_raw_parts(d.blocks, d.depth as usize),
        )
    };
    let (sin, cos): (Vec<f32>, Vec<f32>) = freqs.iter().map(|f| f.sin_cos()).unzip();
    let (level, pool) = (device.level, &device.pool);
    let (mut x, mut normed, mut wide, mut attended) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut added = Vec::new();
    // SAFETY: as for the caller.
    unsafe { Linear::new(d.patch_w, d.patch_b, hidden, patch_dim)? }
        .apply(device, patches, patch_dim, &mut x);
    ops::add(level, pool, &mut x, pos_embeds, hidden);
    for block in blocks {
        // SAFETY: as for the caller.
        unsafe {
            layer_norm(
                device,
                block.norm1_w,
                block.norm1_b,
                &x,
                hidden,
                &mut normed,
            )?;
            Linear::new(block.qkv_w, block.qkv_b, 3 * hidden, hidden)?
                .apply(device, &normed, hidden, &mut wide);
        }
        // Turn Q and K of each head by the angles of the token's row and column.
        pool.rows(&mut wide, 3 * hidden, |t, row| {
            let (cos, sin) = (&cos[t * half..][..half], &sin[t * half..][..half]);
            for head in row[..2 * hidden].chunks_exact_mut(head_dim) {
                let (first, rest) = head.split_at_mut(half);
                for ((a, b), (cos, sin)) in first.iter_mut().zip(rest).zip(cos.iter().zip(sin)) {
                    let (x, y) = (*a, *b);
                    *a = x * cos - y * sin;
                    *b = y * cos + x * sin;
                }
            }
        });
        attend(device, &wide, hidden, head_dim, &mut attended);
        // SAFETY: as for the caller.
        unsafe {
            Linear::new(block.proj_w, block.proj_b, hidden, hidden)?
                .apply(device, &attended, hidden, &mut added);
            ops::add(level, pool, &mut x, &added, hidden);
            layer_norm(
                device,
                block.norm2_w,
                block.norm2_b,
                &x,
                hidden,
                &mut normed,
            )?;
            Linear::new(block.fc1_w, block.fc1_b, inter, hidden)?
                .apply(device, &normed, hidden, &mut wide);
            pool.rows(&mut wide, inter, |_, row| {
                dispatch(level, ops::GeluTanh(row))
            });
            Linear::new(block.fc2_w, block.fc2_b, hidden, inter)?
                .apply(device, &wide, inter, &mut added);
        }
        ops::add(level, pool, &mut x, &added, hidden);
    }
    // SAFETY: as for the caller.
    unsafe {
        layer_norm(
            device,
            d.merger_norm_w,
            d.merger_norm_b,
            &x,
            hidden,
            &mut normed,
        )?;
        Linear::new(d.merger_fc1_w, d.merger_fc1_b, merged, merged)?
            .apply(device, &normed, merged, &mut wide);
        pool.rows(&mut wide, merged, |_, row| dispatch(level, ops::Gelu(row)));
        Linear::new(d.merger_fc2_w, d.merger_fc2_b, outputs, merged)?.apply(
            device,
            &wide,
            merged,
            &mut attended,
        );
    }
    out.copy_from_slice(&attended);
    Ok(())
}
