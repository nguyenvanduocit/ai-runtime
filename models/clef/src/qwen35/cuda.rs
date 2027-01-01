use super::*;
use crate::gpu::{Device, Hidden, MatrixType, Projection, launch};
use cuda_core::bytemuck::cast_slice;
use std::{ops::Range, sync::Arc};

// At most two 64-token tiles re-decode a group. For longer sequences
// unpack once and let cuBLAS reuse the expanded weights across all tokens.
const FUSED_LIMIT: usize = 128;
const NARROW_WEIGHTS: usize = 32 * 4096;
const MAX_WEIGHTS: usize = 12288 * 4096;
/// Tokens of one pass. Its chunks share the unpacked weights, and each token takes 144 KB of
/// working memory.
const PASS: usize = 2 * CHUNK;
/// The linear attention state: the memory, then the last three rows of the convolution.
const MEMORY_BYTES: usize = 4096 * 128 * 4;
const STATE_BYTES: usize = MEMORY_BYTES + 8192 * 3 * 4;

/// The pieces `range` is read in: at most [`CHUNK`] tokens each, with a new one after every cut.
fn pieces(range: Range<usize>, cuts: &[usize]) -> Vec<Range<usize>> {
    let mut all = Vec::new();
    let mut from = range.start;
    let inside = cuts.iter().copied().filter(|cut| range.contains(cut));
    for to in inside.chain([range.end]) {
        while from < to {
            let end = to.min(from + CHUNK);
            all.push(from..end);
            from = end;
        }
    }
    all
}

/// Consecutive pieces that one pass reads together, at most [`PASS`] tokens.
fn passes(pieces: &[Range<usize>]) -> Vec<&[Range<usize>]> {
    let mut all = Vec::new();
    let mut rest = pieces;
    while let Some(first) = rest.first() {
        let fits = rest
            .iter()
            .take_while(|p| p.end - first.start <= PASS)
            .count();
        let (pass, later) = rest.split_at(fits);
        all.push(pass);
        rest = later;
    }
    all
}

impl Projection {
    /// Multiply the rows of a pass, which `pieces` divides from row 0 on. The length of a piece
    /// selects the kernel, and cuBLAS may round a product of another length differently, so each
    /// piece gets the kernel and the cuBLAS call it would get alone. The rows of `u4_gemm` do not
    /// depend on each other, so neighbours that use it share one launch.
    ///
    /// The packed checkpoint allocation outlives this call. The preceding
    /// norm, attention or SwiGLU kernel produced the rows of FP16 input.
    unsafe fn multiply(
        &self,
        gpu: &Device,
        pieces: &[Range<usize>],
        input: &Packed,
        output: &Packed,
        work: &Packed,
    ) -> Result<(), String> {
        let (k, n) = (self.cols as u32, self.rows as u32);
        let size = self.cols * self.rows;
        let count = pieces.last().map_or(0, |p| p.end);
        if !k.is_multiple_of(64)
            || input.bytes() < count * self.cols * 2
            || output.bytes() < count * self.rows * 4
        {
            return Err("invalid CUDA projection".into());
        }
        let fused = |p: &Range<usize>| p.len() <= FUSED_LIMIT && n.is_multiple_of(64);
        let mut unpacked = false;
        let mut rest = pieces;
        while let Some(first) = rest.first() {
            let run = rest.iter().take_while(|p| fused(p)).count();
            let (now, later) = rest.split_at(run.max(1));
            rest = later;
            let m = (now[now.len() - 1].end - first.start) as u32;
            let x = input.ptr() + (first.start * self.cols * 2) as u64;
            let y = output.ptr() + (first.start * self.rows * 4) as u64;
            if run > 0 {
                let grid = (n / 64, m.div_ceil(64));
                unsafe { launch!(gpu, "u4_gemm", grid, 128, x, self.ptr, y, m, n, k)? };
                continue;
            }
            if work.bytes() < size * 2 {
                return Err("insufficient CUDA projection workspace".into());
            }
            if !unpacked {
                let words = (size / 8) as u32;
                let grid = (words.div_ceil(256), 1);
                unsafe { launch!(gpu, "unpack", grid, 256, self.ptr, work.ptr(), words)? };
                unpacked = true;
            }
            unsafe { gpu.project(x, work.ptr(), y, (m, n, k), MatrixType::F16)? };
        }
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
        for l in self.layers.iter().filter(|l| l.is_linear) {
            let (Some(dst), Some(src)) = (&l.state, states.next()) else {
                return false;
            };
            if dst.bytes() != src.bytes() || dst.copy(0, src, 0, src.bytes()).is_err() {
                return false;
            }
        }
        self.rope_delta = snap.rope_delta;
        states.next().is_none()
    }

    /// Final normalized state of every token of a chunk that starts at `start_pos`,
    /// `tokens.len() * hidden` values, for heads that read the sequence. The passes also take a
    /// snapshot at each of the ascending positions `cuts` they go through.
    pub(crate) fn hidden_states(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        mm: Option<&PromptMultimodal>,
        cuts: &[usize],
        snapshots: &mut Vec<Qwen35PromptSnap>,
    ) -> Result<Hidden, String> {
        let gpu = c.gpu()?;
        let hidden = self.shape.hidden as usize;
        let end_pos = start_pos + tokens.len();
        // SAFETY: each pass writes the embeddings of its rows, then turns them into the states.
        let rows = unsafe { gpu.scratch(tokens.len() * hidden * 4)? };
        let mut x = Vec::new();
        for pass in passes(&pieces(start_pos..end_pos, cuts)) {
            let (start, end) = (pass[0].start, pass[pass.len() - 1].end);
            x.clear();
            for pos in start..end {
                match mm.and_then(|m| m.embed_at(pos)) {
                    Some(image) => x.extend_from_slice(image),
                    None => c.row_into(EMBEDDINGS, tokens[pos - start_pos] as usize, &mut x)?,
                }
            }
            if x.len() != (end - start) * hidden {
                return Err("token embeddings have the wrong width".into());
            }
            let mrope = mm
                .filter(|m| m.chunk_needs_mrope(start, end - start, self.rope_delta))
                .map(|m| m.chunk_mrope_flat(start, end - start));
            let places: Vec<_> = pass
                .iter()
                .map(|p| p.end)
                .filter(|end| cuts.contains(end))
                .collect();
            let offset = (start - start_pos) * hidden * 4;
            rows.write(offset, cast_slice(&x))?;
            let x = rows.ptr() + offset as u64;
            let copies = self.forward_cuda(c, pass, end_pos, &places, x, mrope.as_deref())?;
            for (pos, states) in places.into_iter().zip(copies) {
                // A place without memory for its copy is not kept.
                snapshots.extend(states.map(|states| Qwen35PromptSnap {
                    pos,
                    rope_delta: mm.map_or(self.rope_delta, |m| m.rope_delta_at(pos)),
                    states,
                }));
            }
        }
        if let Some(m) = mm {
            self.rope_delta = m.rope_delta_at(end_pos);
        }
        if !gpu.all_finite(&rows, tokens.len() * hidden)? {
            return Err("non-finite CUDA hidden states".into());
        }
        Ok(Hidden(Arc::new(rows)))
    }

    /// Read the tokens at `pieces` in one pass through the layers, which turns their embeddings at
    /// the address `x` into their final states. Returns the recurrent states after each of the
    /// positions `cuts`, which are ends of pieces. The attention caches get room for the tokens
    /// before `limit`, where the last pass will end.
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda(
        &mut self,
        c: &Checkpoint,
        pieces: &[Range<usize>],
        limit: usize,
        cuts: &[usize],
        x: u64,
        positions: Option<&[u32]>,
    ) -> Result<Vec<Option<Snapshot>>, String> {
        let gpu = c.gpu()?;
        let s = self.shape;
        if [
            s.hidden,
            s.inter,
            s.nq,
            s.nk,
            s.head_dim,
            s.rotary,
            s.linear_nk,
            s.linear_nv,
            s.linear_dk,
            s.linear_dv,
            s.conv_kernel,
        ] != [4096, 12288, 16, 4, 256, 64, 16, 32, 128, 128, 4]
            || pieces.last().is_none_or(|p| p.end > 262144)
        {
            return Err("unsupported Clef CUDA shape or context length".into());
        }
        let start = pieces[0].start;
        // Rows of this pass from here on.
        let pieces: Vec<_> = pieces
            .iter()
            .map(|p| p.start - start..p.end - start)
            .collect();
        let count = pieces[pieces.len() - 1].end;
        // The recurrent kernels run from one cut to the next.
        let mut spans: Vec<Range<usize>> = Vec::with_capacity(cuts.len() + 1);
        for to in cuts.iter().map(|cut| cut - start).chain([count]) {
            let from = spans.last().map_or(0, |s| s.end);
            if from < to {
                spans.push(from..to);
            }
        }
        let m = count as u32;
        let base = start as u32;
        let positions = positions
            .map(|p| gpu.pack_plain(cast_slice(p)))
            .transpose()?;
        let pos = positions.as_ref().map_or(0, Packed::ptr);
        // SAFETY: each scratch range is produced by a full matrix operation or
        // elementwise kernel before its first use. Recurrent states are separate.
        let alloc = |cols| unsafe { gpu.scratch(count * cols * 4) };
        let res = alloc(4096)?;
        let b = alloc(1024)?;
        let a = alloc(1024)?;
        let gate = alloc(12288)?;
        let up = alloc(12288)?;
        // Both attention outputs are consumed before the MLP writes its inputs.
        let (qkv, z) = (&gate, &up);
        // Only the two 32-output projections still need cuBLAS for short inputs.
        let work_elements = if pieces.iter().all(|p| p.len() <= FUSED_LIMIT) {
            NARROW_WEIGHTS
        } else {
            MAX_WEIGHTS
        };
        let weights = unsafe { gpu.scratch(work_elements * 2)? };
        let input = unsafe { gpu.scratch(count * 12288 * 2)? };
        let project = |name: &str, dst: &Packed, k: usize, n: usize| -> Result<(), String> {
            let p = c.projection(name)?;
            if (p.cols, p.rows) != (k, n) {
                return Err(format!("invalid projection shape: {name}"));
            }
            // SAFETY: c owns the projection and the caller prepares input on this stream.
            unsafe { p.multiply(gpu, &pieces, &input, dst, &weights) }
        };
        let linear = self.layers.iter().filter(|l| l.is_linear).count();
        // SAFETY: the pass copies both parts of each state into every buffer.
        let copy = |_| unsafe { gpu.scratch(STATE_BYTES) }.ok();
        let copies: Vec<Option<Snapshot>> = cuts
            .iter()
            .map(|_| (0..linear).map(copy).collect())
            .collect();
        let mut slot = 0;
        let mut residual = 0u64;
        for l in &mut self.layers {
            let bytes = if l.is_linear {
                STATE_BYTES
            } else {
                limit.next_multiple_of(CHUNK) * 2048 * 2
            };
            if l.state.as_ref().is_none_or(|v| v.bytes() < bytes) {
                l.state = Some(if l.is_linear {
                    gpu.alloc(bytes)?
                } else {
                    // SAFETY: attention reads only the rows copied here and those `rope` writes.
                    let next = unsafe { gpu.scratch(bytes)? };
                    if let Some(old) = &l.state {
                        next.copy(0, old, 0, start * 2048 * 2)?;
                    }
                    next
                });
            }
            let memory = l.state.as_ref().unwrap();
            let state = memory.ptr();
            // Copy a part of the state as it is after a span, if that ends at a cut.
            let keep = |span: usize, part: Range<usize>| match copies.get(span) {
                Some(Some(copy)) => copy[slot].copy(part.start, memory, part.start, part.len()),
                _ => Ok(()),
            };
            let aux = |offset: u32| l.aux.ptr() + u64::from(offset) * 4;
            let w = aux(l.attn_off);
            let att = &l.attention;
            // SAFETY: kernels use the fixed layout validated above. Each layer owns
            // its cache, and the stream orders writes before consuming projections.
            unsafe {
                launch!(
                    gpu,
                    "rms",
                    (m, 1),
                    32,
                    x,
                    residual,
                    aux(l.input_norm_off),
                    input.ptr(),
                    s.eps
                )?;
                project(&att[0], qkv, 4096, 8192)?;
                if l.is_linear {
                    project(&att[1], z, 4096, 4096)?;
                    project(&att[2], &b, 4096, 32)?;
                    project(&att[3], &a, 4096, 32)?;
                    for (i, span) in spans.iter().enumerate() {
                        let x = qkv.ptr() + (span.start * 8192 * 4) as u64;
                        let rows = span.len() as u32;
                        launch!(gpu, "conv", (32, 1), 256, x, state, w, rows)?;
                        keep(i, MEMORY_BYTES..STATE_BYTES)?;
                    }
                    launch!(gpu, "prepare", (32, m), 32, qkv.ptr(), b.ptr(), a.ptr(), w)?;
                    for (i, span) in spans.iter().enumerate() {
                        let x = qkv.ptr() + (span.start * 8192 * 4) as u64;
                        let heads = (span.start * 32 * 4) as u64;
                        let (b, a) = (b.ptr() + heads, a.ptr() + heads);
                        let rows = span.len() as u32;
                        launch!(gpu, "delta", (4096, 1), 32, x, state, b, a, rows)?;
                        keep(i, 0..MEMORY_BYTES)?;
                    }
                    slot += 1;
                    launch!(
                        gpu,
                        "gate_delta",
                        (32, m),
                        32,
                        qkv.ptr(),
                        z.ptr(),
                        w,
                        input.ptr(),
                        s.eps
                    )?;
                    project(&att[4], &res, 4096, 4096)?;
                } else {
                    project(&att[1], &b, 4096, 1024)?;
                    project(&att[2], &a, 4096, 1024)?;
                    launch!(
                        gpu,
                        "rope",
                        (20, m),
                        32,
                        qkv.ptr(),
                        b.ptr(),
                        a.ptr(),
                        state,
                        w,
                        base,
                        self.rope_delta,
                        pos,
                        s.rope_theta,
                        s.eps
                    )?;
                    launch!(
                        gpu,
                        "attend",
                        (16, m),
                        32,
                        qkv.ptr(),
                        state,
                        input.ptr(),
                        base
                    )?;
                    project(&att[3], &res, 4096, 4096)?;
                }
                residual = res.ptr();
                launch!(
                    gpu,
                    "rms",
                    (m, 1),
                    32,
                    x,
                    residual,
                    aux(l.post_norm_off),
                    input.ptr(),
                    s.eps
                )?;
                project(&l.gate, &gate, 4096, 12288)?;
                project(&l.up, &up, 4096, 12288)?;
                launch!(
                    gpu,
                    "swiglu",
                    (48 * m, 1),
                    256,
                    gate.ptr(),
                    up.ptr(),
                    input.ptr()
                )?;
                project(&l.down, &res, 12288, 4096)?;
            }
        }
        // SAFETY: the final norm has 4096 elements and x has m rows.
        unsafe {
            launch!(
                gpu,
                "rms",
                (m, 1),
                32,
                x,
                residual,
                self.final_norm.ptr(),
                0u64,
                s.eps
            )?;
        }
        Ok(copies)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    #[test]
    fn mlx_projections_match_cpu_at_tile_and_dispatch_boundaries() {
        let gpu = Device::new().unwrap();
        // Dyadic values keep the reference dot products exact in FP32.
        const K: usize = 256;
        for n in [32, 128] {
            let w: Vec<u8> = (0..n * K / 2)
                .map(|i| ((i * 73 + i / 37 + 15) % 256) as u8)
                .collect();
            let scales: Vec<_> = (0..n * K / 64)
                .map(|i| bf16::from_f32((i % 7 + 1) as f32 / 128.))
                .collect();
            let biases: Vec<_> = (0..n * K / 64)
                .map(|i| bf16::from_f32(-((i % 13) as f32) / 32.))
                .collect();
            let buf = gpu
                .pack_4bit(&w, cast_slice(&scales), cast_slice(&biases))
                .unwrap();
            let p = Projection::new(K, n, &buf);
            let weights: Vec<_> = (0..n * K)
                .map(|i| {
                    let q = (w[i / 2] >> (4 * (i % 2))) & 15;
                    q as f32 * scales[i / 64].to_f32() + biases[i / 64].to_f32()
                })
                .collect();
            let work = gpu.alloc(n * K * 2).unwrap();
            for m in [1, 15, 16, 17, 48, 63, 64, 65, 109, 128, 129] {
                let x: Vec<_> = (0..m * K)
                    .map(|i| f16::from_f32(((i * 17 + i / 13) % 31) as f32 / 16. - 1.))
                    .collect();
                let input = gpu.pack_plain(cast_slice(&x)).unwrap();
                // Leave a zero guard row after the output to catch a full-fragment tail store.
                let out = gpu.alloc((m + 16) * n * 4).unwrap();
                unsafe {
                    p.multiply(&gpu, std::slice::from_ref(&(0..m)), &input, &out, &work)
                        .unwrap();
                }
                let mut result = vec![0.; (m + 16) * n];
                out.read(0, &mut result).unwrap();
                assert!(result[m * n..].iter().all(|v| *v == 0.));
                for (i, row) in x.as_chunks::<K>().0.iter().enumerate() {
                    for (j, weights) in weights.as_chunks::<K>().0.iter().enumerate() {
                        let expected: f32 =
                            row.iter().zip(weights).map(|(a, w)| a.to_f32() * w).sum();
                        assert_eq!(result[i * n + j], expected, "{m}x{n} at {i},{j}");
                    }
                }
            }
        }
    }

    /// Repeatable values that no short sum rounds exactly.
    fn noise(i: usize) -> u32 {
        let x = (i as u32 ^ 0x9e37_79b9).wrapping_mul(0x85eb_ca6b);
        let x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
        x ^ (x >> 16)
    }

    fn spread(i: usize) -> f32 {
        noise(i) as f32 / u32::MAX as f32 - 0.5
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// Not `assert_eq`, which would print millions of numbers.
    fn same(a: &[u32], b: &[u32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        let differ = a.iter().zip(b).filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "{what}: values that differ of {}", a.len());
    }

    #[test]
    fn a_pass_joins_pieces_up_to_two_chunks() {
        // The ends of the pieces of each pass.
        let ends = |range, cuts: &[usize]| -> Vec<Vec<usize>> {
            passes(&pieces(range, cuts))
                .into_iter()
                .map(|pass| pass.iter().map(|p| p.end).collect())
                .collect()
        };
        assert_eq!(ends(0..300, &[0, 40, 300]), [vec![40, 300]]);
        assert_eq!(ends(7..1100, &[1031]), [vec![519, 1031], vec![1100]]);
        assert_eq!(ends(0..1025, &[40]), [vec![40, 552], vec![1025]]);
        assert_eq!(ends(0..1025, &[1024]), [vec![512, 1024], vec![1025]]);
        assert!(ends(5..5, &[5]).is_empty());
    }

    #[test]
    fn joined_pieces_multiply_as_they_do_alone() {
        let gpu = Device::new().unwrap();
        const K: usize = 256;
        let lengths = [1, 128, 63, 129, 2, 127, 130, 200, 16, 512, 5];
        let count: usize = lengths.iter().sum();
        let x: Vec<_> = (0..count * K)
            .map(|i| f16::from_f32(spread(i) * 3.))
            .collect();
        let input = gpu.pack_plain(cast_slice(&x)).unwrap();
        let mut at = 0;
        let joined = lengths.map(|m| {
            at += m;
            at - m..at
        });
        for n in [32, 128] {
            let w: Vec<u8> = (0..n * K / 2).map(|i| noise(i) as u8).collect();
            let scales: Vec<_> = (0..n * K / 64)
                .map(|i| bf16::from_f32(0.01 + 0.004 * spread(i)))
                .collect();
            let biases: Vec<_> = scales
                .iter()
                .map(|s| bf16::from_f32(s.to_f32() * -7.3))
                .collect();
            let buf = gpu
                .pack_4bit(&w, cast_slice(&scales), cast_slice(&biases))
                .unwrap();
            let p = Projection::new(K, n, &buf);
            let work = gpu.alloc(n * K * 2).unwrap();
            let out = gpu.alloc(count * n * 4).unwrap();
            gpu.launches.borrow_mut().clear();
            unsafe { p.multiply(&gpu, &joined, &input, &out, &work).unwrap() };
            assert_eq!(gpu.launches.borrow()["unpack"], 1);
            let mut together = vec![0.; count * n];
            out.read(0, &mut together).unwrap();
            for piece in &joined {
                let rows = &x[piece.start * K..piece.end * K];
                let input = gpu.pack_plain(cast_slice(rows)).unwrap();
                let out = gpu.alloc(piece.len() * n * 4).unwrap();
                let mut alone = vec![0.; piece.len() * n];
                unsafe {
                    p.multiply(
                        &gpu,
                        std::slice::from_ref(&(0..piece.len())),
                        &input,
                        &out,
                        &work,
                    )
                    .unwrap();
                }
                out.read(0, &mut alone).unwrap();
                let part = &together[piece.start * n..piece.end * n];
                same(&bits(part), &bits(&alone), &format!("{piece:?} x {n}"));
            }
        }
    }

    /// Three layers of the model's sizes, recurrent, attention and recurrent, with made-up weights.
    fn small_model() -> Checkpoint {
        use safetensors::Dtype;
        const VOCAB: usize = 64;
        let kinds = ["linear_attention", "full_attention", "linear_attention"];
        // Every 4-bit matrix is a window into the same noise.
        let codes = MAX_WEIGHTS / 2 + 64 * 4096;
        let groups = (MAX_WEIGHTS / 64 + 64 * 64) * 2;
        let mut bytes = memmap2::MmapMut::map_anon(codes + 2 * groups + (1 << 20)).unwrap();
        for (i, word) in bytes[..codes].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            word.copy_from_slice(&noise(i).to_le_bytes());
        }
        for i in 0..groups / 2 {
            let scale = bf16::from_f32(0.0034 + 0.001 * spread(i));
            let bias = bf16::from_f32(-7.4 * scale.to_f32());
            bytes[codes + 2 * i..][..2].copy_from_slice(&scale.to_le_bytes());
            bytes[codes + groups + 2 * i..][..2].copy_from_slice(&bias.to_le_bytes());
        }
        let mut tensors = Vec::new();
        let mut matrix = |name: String, rows: usize, cols: usize| {
            let skip = tensors.len() / 3;
            let (code, group) = (skip * 4096, codes + skip * 128);
            let params = rows * cols / 64;
            tensors.extend([
                (
                    format!("{name}.weight"),
                    code..code + rows * cols / 2,
                    Dtype::U32,
                    vec![rows, cols / 8],
                ),
                (
                    format!("{name}.scales"),
                    group..group + params * 2,
                    Dtype::BF16,
                    vec![rows, cols / 64],
                ),
                (
                    format!("{name}.biases"),
                    group + groups..group + groups + params * 2,
                    Dtype::BF16,
                    vec![rows, cols / 64],
                ),
            ]);
        };
        let mut plain = Vec::new();
        matrix(EMBEDDINGS.into(), VOCAB, 4096);
        for (i, kind) in kinds.iter().enumerate() {
            let base = format!("language_model.model.layers.{i}");
            let small = |name: &str, len: usize, centre: f32, width: f32| {
                (
                    format!("{base}.{name}.weight").replace(".raw.weight", ""),
                    len,
                    centre,
                    width,
                )
            };
            plain.push(small("input_layernorm", 4096, 1., 0.5));
            plain.push(small("post_attention_layernorm", 4096, 1., 0.5));
            for (name, rows, cols) in [
                ("gate_proj", 12288, 4096),
                ("up_proj", 12288, 4096),
                ("down_proj", 4096, 12288),
            ] {
                matrix(format!("{base}.mlp.{name}"), rows, cols);
            }
            if *kind == "linear_attention" {
                plain.push(small("linear_attn.conv1d", 8192 * 4, 0.2, 0.6));
                plain.push(small("linear_attn.dt_bias.raw", 32, -2., 2.));
                plain.push(small("linear_attn.A_log.raw", 32, 1., 2.));
                plain.push(small("linear_attn.norm", 128, 1., 0.5));
                for (name, rows) in [
                    ("in_proj_qkv", 8192),
                    ("in_proj_z", 4096),
                    ("in_proj_b", 32),
                    ("in_proj_a", 32),
                    ("out_proj", 4096),
                ] {
                    matrix(format!("{base}.linear_attn.{name}"), rows, 4096);
                }
            } else {
                plain.push(small("self_attn.q_norm", 256, 1., 0.5));
                plain.push(small("self_attn.k_norm", 256, 1., 0.5));
                for (name, rows) in [
                    ("q_proj", 8192),
                    ("k_proj", 1024),
                    ("v_proj", 1024),
                    ("o_proj", 4096),
                ] {
                    matrix(format!("{base}.self_attn.{name}"), rows, 4096);
                }
            }
        }
        plain.push(("language_model.model.norm.weight".into(), 4096, 1., 0.5));
        let mut at = codes + 2 * groups;
        for (name, len, centre, width) in plain {
            for i in 0..len {
                let value = bf16::from_f32(centre + width * spread(at + i));
                bytes[at + 2 * i..][..2].copy_from_slice(&value.to_le_bytes());
            }
            tensors.push((name, at..at + 2 * len, Dtype::BF16, vec![len]));
            at += 2 * len;
        }
        let config = serde_json::json!({"text_config": {
            "hidden_size": 4096, "head_dim": 256, "num_attention_heads": 16,
            "num_key_value_heads": 4, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "intermediate_size": 12288, "num_hidden_layers": kinds.len(), "layer_types": kinds,
            "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
        }});
        Checkpoint::synthetic(config, bytes.make_read_only().unwrap(), tensors)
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

        fn read(&mut self, range: Range<usize>, mm: Option<&PromptMultimodal>, cuts: &[usize]) {
            let tokens: Vec<_> = range.clone().map(|i| noise(i) % 64).collect();
            let rows = self
                .model
                .hidden_states(
                    self.checkpoint,
                    &tokens,
                    range.start,
                    mm,
                    cuts,
                    &mut self.snapshots,
                )
                .unwrap();
            self.rows.extend(contents(&rows.0, rows.0.bytes()));
        }

        /// The memory of every layer after `end` tokens.
        fn states(&self, end: usize) -> Vec<Vec<u32>> {
            let read = |l: &Layer| {
                let len = if l.is_linear { STATE_BYTES } else { end * 4096 };
                contents(l.state.as_ref().unwrap(), len)
            };
            self.model.layers.iter().map(read).collect()
        }
    }

    fn contents(buffer: &Packed, len: usize) -> Vec<u32> {
        let mut values = vec![0.; len / 4];
        buffer.read(0, &mut values).unwrap();
        bits(&values)
    }

    fn same_reading(a: &Reading, b: &Reading, end: usize, what: &str) {
        same(&a.rows, &b.rows, &format!("{what}: hidden states"));
        for (i, (a, b)) in a.states(end).iter().zip(b.states(end)).enumerate() {
            same(a, &b, &format!("{what}: layer {i}"));
        }
    }

    /// Reading with cuts inside a pass must leave the bits of one pass per piece, which is how the
    /// prompt was read when every cut ended a pass.
    #[test]
    fn cuts_inside_a_pass_change_no_bit() {
        let c = small_model();
        let image = PromptMultimodal::build(420, vec![crate::vision::tests::image(60)]);
        let cases: [(usize, usize, &[usize], Option<&PromptMultimodal>); 11] = [
            // 40, 128, 129 and 103 rows: both sides of the kernel switch in one pass.
            (0, 400, &[40, 168, 297], None),
            // Two pieces that both unpack the weights.
            (0, 500, &[200], None),
            // Around the end of a chunk.
            (0, 700, &[511], None),
            (0, 700, &[512], None),
            (0, 700, &[513], None),
            // Around the end of a pass.
            (0, 1200, &[1023], None),
            (0, 1200, &[1025], None),
            // At the start and the end of a pass, one token in, and one before the end.
            (30, 330, &[30, 31, 329, 330], None),
            // A long state read on from a cached start.
            (48, 1300, &[512, 1024, 1100], None),
            // Before, inside and after an image.
            (0, 420, &[58, 70, 78, 250], Some(&image)),
            (50, 420, &[58, 300], Some(&image)),
        ];
        for (start, end, cuts, mm) in cases {
            let what = format!("{start}..{end} cut at {cuts:?}");
            let (mut joined, mut split) = (Reading::new(&c), Reading::new(&c));
            for reading in [&mut joined, &mut split] {
                if start > 0 {
                    reading.read(0..start, mm, &[]);
                }
            }
            joined.read(start..end, mm, cuts);
            for piece in pieces(start..end, cuts) {
                split.read(piece, mm, cuts);
            }
            same_reading(&joined, &split, end, &what);

            let places: Vec<_> = cuts.iter().copied().filter(|&cut| cut > start).collect();
            for reading in [&joined, &split] {
                let taken: Vec<_> = reading.snapshots.iter().map(|s| s.pos).collect();
                assert_eq!(taken, places, "{what}");
            }
            for (a, b) in joined.snapshots.iter().zip(&split.snapshots) {
                assert_eq!((a.rope_delta, a.states.len()), (b.rope_delta, 2), "{what}");
                for (a, b) in a.states.iter().zip(&b.states) {
                    let (a, b) = (contents(a, STATE_BYTES), contents(b, STATE_BYTES));
                    same(&a, &b, &format!("{what}: snapshot"));
                }
            }

            // Reading on from any snapshot, the last one first, gives the rest again.
            let (rows, states) = (std::mem::take(&mut joined.rows), joined.states(end));
            for snapshot in std::mem::take(&mut joined.snapshots).iter().rev() {
                assert!(joined.model.restore_prompt_snapshot(&c, snapshot));
                if snapshot.pos == end {
                    continue;
                }
                joined.rows.clear();
                joined.read(snapshot.pos..end, mm, cuts);
                let again = format!("{what}: read again from {}", snapshot.pos);
                same(&joined.rows, &rows[snapshot.pos * 4096..], &again);
                for (a, b) in joined.states(end).iter().zip(&states) {
                    same(a, b, &again);
                }
            }
        }
    }

    #[test]
    fn the_attention_cache_grows_once_per_call() {
        let c = small_model();
        let mut reading = Reading::new(&c);
        let room = |reading: &Reading| {
            let cache = reading.model.layers[1].state.as_ref().unwrap();
            (cache.bytes() / 4096, cache.ptr())
        };
        reading.read(0..600, None, &[]);
        assert_eq!(room(&reading).0, 1024);
        let before = contents(reading.model.layers[1].state.as_ref().unwrap(), 600 * 4096);
        // The first of two passes already makes room for both, and keeps what was there.
        c.gpu().unwrap().launches.borrow_mut().clear();
        reading.read(600..1700, None, &[]);
        assert_eq!(room(&reading).0, 2048);
        // The states, seven buffers for each pass, the cache and the result of the check.
        assert_eq!(
            c.gpu().unwrap().launches.borrow()["scratch"],
            1 + 2 * 7 + 1 + 1
        );
        same(&reading.states(600)[1], &before, "grown cache");
        let kept = room(&reading);
        reading.read(1700..1800, None, &[]);
        assert_eq!(room(&reading), kept);
    }

    #[test]
    fn a_pass_unpacks_each_matrix_once() {
        let c = small_model();
        let mut reading = Reading::new(&c);
        reading.read(0..1, None, &[]);
        let count = |reading: &mut Reading, range, cuts: &[usize]| {
            let launches = &c.gpu().unwrap().launches;
            launches.borrow_mut().clear();
            reading.read(range, None, cuts);
            let launches = launches.borrow();
            let of = |name| launches.get(name).copied().unwrap_or(0);
            (of("unpack"), of("rope"))
        };
        // Two recurrent layers of 8 matrices and an attention layer of 7.
        assert_eq!(count(&mut reading, 1..400, &[200]), (23, 1));
        assert_eq!(count(&mut reading, 400..1400, &[]), (23, 1));
    }

    #[test]
    fn the_head_reads_the_states_in_place() {
        let c = small_model();
        let mut model = Qwen35::new(&c).unwrap();
        let mut read = |start| {
            let tokens = [1, 2, 3];
            model.hidden_states(&c, &tokens, start, None, &[], &mut Vec::new())
        };
        let hidden = read(0).unwrap();
        let view = crate::clef_gpu::Tensor::of_states(&hidden, 4096);
        assert_eq!((view.rows, view.cols, hidden.len()), (3, 4096, 3 * 4096));
        same(
            &bits(&view.read().unwrap()),
            &contents(&hidden.0, 3 * 4096 * 4),
            "view",
        );
        // A state that went bad is reported and not handed to the head.
        let state = model.layers[0].state.as_ref().unwrap();
        state.write(0, &f32::NAN.to_le_bytes()).unwrap();
        let tokens = [4];
        let failed = model.hidden_states(&c, &tokens, 3, None, &[], &mut Vec::new());
        assert!(failed.err().unwrap().contains("non-finite"));
    }
}
