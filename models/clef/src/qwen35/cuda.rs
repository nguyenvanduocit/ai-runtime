use super::*;
use crate::gpu::{Device, MatrixType, Projection, launch};
use cuda_core::bytemuck::cast_slice;

// At most two 64-token tiles re-decode a group. For longer sequences
// unpack once and let cuBLAS reuse the expanded weights across all tokens.
const FUSED_LIMIT: u32 = 128;
const NARROW_WEIGHTS: usize = 32 * 4096;
const MAX_WEIGHTS: usize = 12288 * 4096;

impl Projection {
    /// The packed checkpoint allocation outlives this call. The preceding
    /// norm, attention or SwiGLU kernel produced m rows of FP16 input.
    unsafe fn multiply(
        &self,
        gpu: &Device,
        m: u32,
        input: &Packed,
        output: &Packed,
        work: &Packed,
    ) -> Result<(), String> {
        let (k, n) = (self.cols as u32, self.rows as u32);
        let size = self.cols * self.rows;
        if !k.is_multiple_of(64)
            || input.bytes() < m as usize * self.cols * 2
            || output.bytes() < m as usize * self.rows * 4
        {
            return Err("invalid CUDA projection".into());
        }
        if m <= FUSED_LIMIT && n.is_multiple_of(64) {
            unsafe {
                launch!(
                    gpu,
                    "u4_gemm",
                    (n / 64, m.div_ceil(64)),
                    128,
                    input.ptr(),
                    self.ptr,
                    output.ptr(),
                    m,
                    n,
                    k
                )
            }
        } else {
            if work.bytes() < size * 2 {
                return Err("insufficient CUDA projection workspace".into());
            }
            let words = (size / 8) as u32;
            unsafe {
                launch!(
                    gpu,
                    "unpack",
                    (words.div_ceil(256), 1),
                    256,
                    self.ptr,
                    work.ptr(),
                    words
                )?;
                gpu.project(
                    input.ptr(),
                    work.ptr(),
                    output.ptr(),
                    (m, n, k),
                    MatrixType::F16,
                )
            }
        }
    }
}

impl Qwen35 {
    pub(crate) fn snapshot_prompt(&self, c: &Checkpoint, pos: usize) -> Option<Qwen35PromptSnap> {
        let gpu = c.gpu().ok()?;
        let mut states = Vec::new();
        for l in &self.layers {
            let state = l.state.as_ref()?;
            if l.is_linear {
                // SAFETY: the complete snapshot is written by the copy below.
                let copy = unsafe { gpu.scratch(state.bytes()).ok()? };
                copy.copy(0, state, 0, state.bytes()).ok()?;
                states.push(copy);
            }
        }
        Some(Qwen35PromptSnap {
            pos,
            rope_delta: self.rope_delta,
            states,
        })
    }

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

    pub(super) fn forward_cuda(
        &mut self,
        c: &Checkpoint,
        gpu: &Device,
        start: usize,
        x: &[f32],
        positions: Option<&[u32]>,
        out: &mut [f32],
    ) -> Result<(), String> {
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
            || start + x.len() / 4096 > 262144
        {
            return Err("unsupported Clef CUDA shape or context length".into());
        }
        let count = x.len() / 4096;
        let m = count as u32;
        let base = start as u32;
        let positions = positions
            .map(|p| gpu.pack_plain(cast_slice(p)))
            .transpose()?;
        let pos = positions.as_ref().map_or(0, Packed::ptr);
        let x = gpu.pack_plain(cast_slice(x))?;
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
        let work_elements = if m <= FUSED_LIMIT {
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
            unsafe { p.multiply(gpu, m, &input, dst, &weights) }
        };
        let mut residual = 0u64;
        for l in &mut self.layers {
            let bytes = if l.is_linear {
                (4096 * 128 + 8192 * 3) * 4
            } else {
                (start + count).next_multiple_of(CHUNK) * 2048 * 2
            };
            if l.state.as_ref().is_none_or(|v| v.bytes() < bytes) {
                let next = gpu.alloc(bytes)?;
                if let Some(old) = &l.state {
                    next.copy(0, old, 0, old.bytes())?;
                }
                l.state = Some(next);
            }
            let state = l.state.as_ref().unwrap().ptr();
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
                    x.ptr(),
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
                    launch!(gpu, "conv", (32, 1), 256, qkv.ptr(), state, w, m)?;
                    launch!(gpu, "prepare", (32, m), 32, qkv.ptr(), b.ptr(), a.ptr(), w)?;
                    launch!(
                        gpu,
                        "delta",
                        (4096, 1),
                        32,
                        qkv.ptr(),
                        state,
                        b.ptr(),
                        a.ptr(),
                        m
                    )?;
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
                    x.ptr(),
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
                x.ptr(),
                residual,
                self.final_norm.ptr(),
                0u64,
                s.eps
            )?;
        }
        x.read(0, out)?;
        if !crate::all_finite(out) {
            return Err("non-finite CUDA hidden states".into());
        }
        Ok(())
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
                    p.multiply(&gpu, m as u32, &input, &out, &work).unwrap();
                }
                let mut result = vec![0.; (m + 16) * n];
                out.read(0, &mut result).unwrap();
                assert!(result[m * n..].iter().all(|v| *v == 0.));
                for (i, row) in x.chunks_exact(K).enumerate() {
                    for (j, weights) in weights.chunks_exact(K).enumerate() {
                        let expected: f32 =
                            row.iter().zip(weights).map(|(a, w)| a.to_f32() * w).sum();
                        assert_eq!(result[i * n + j], expected, "{m}x{n} at {i},{j}");
                    }
                }
            }
        }
    }
}
