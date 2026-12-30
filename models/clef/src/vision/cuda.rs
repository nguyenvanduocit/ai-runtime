use super::*;
use crate::gpu::{Device, MatrixType, Packed, launch};
use cuda_core::bytemuck::cast_slice;

// Applied with the BF16 bias after the FP32 GEMM, in the same order as the model.
enum Post<'a> {
    Bias,
    Add(&'a Packed),
    GeluTanh,
    Gelu,
}

// The descriptor's host slices stay live throughout this call. Stream weights
// one matrix at a time to bound peak VRAM when the text model is already loaded.
pub(super) unsafe fn encode_gpu(
    gpu: &Device,
    d: &VisionEncodeDesc,
    out: &mut [f32],
) -> Result<(), String> {
    let (m, h, k, n) = (d.seq_len, d.hidden, d.intermediate, d.out_hidden);
    if d.head_dim != 72
        || h != d.heads * 72
        || !m.is_multiple_of(4)
        || out.len() != (m / 4 * n) as usize
    {
        return Err("unsupported CUDA vision shape".into());
    }
    // SAFETY: each activation is fully produced before use. The projection
    // workspace is shared by all 27 blocks on the same CUDA stream.
    let alloc = |rows: u32, cols: u32| unsafe { gpu.scratch(rows as usize * cols as usize * 4) };
    let data = |ptr: *const f32, cols: u32| {
        gpu.pack_plain(cast_slice(unsafe {
            std::slice::from_raw_parts(ptr, (m * cols) as usize)
        }))
    };
    let x = alloc(m, h)?;
    let tmp = alloc(m, h)?;
    // QKV and the feed-forward expansion never overlap. Reuse tmp for
    // the projection back to the hidden width after the second norm.
    let mlp = alloc(m, k.max(3 * h))?;
    let qkv = &mlp;
    let y = alloc(m / 4, n)?;
    let freq = data(d.freqs, 36)?;
    let max_cols = k.max(n).max(4 * h);
    let max_elements = (h * d.patch_dim)
        .max(k * h)
        .max(4 * h * 4 * h)
        .max(4 * h * n);
    let packed = unsafe { gpu.scratch(max_elements as usize * 2)? };
    let bias = unsafe { gpu.scratch(max_cols as usize * 2)? };
    let matrix = alloc(1, max_elements)?;
    let upload = |buf: &Packed, v: VisionTensor, len: u32| {
        if v.bytes != len as usize * 2 || v.bytes > buf.bytes() {
            return Err("invalid CUDA vision tensor".to_string());
        }
        buf.write(0, unsafe { std::slice::from_raw_parts(v.ptr, v.bytes) })
    };
    let norm = |w, b| {
        upload(&packed, w, h)?;
        upload(&bias, b, h)?;
        unsafe {
            launch!(
                gpu,
                "vision_norm",
                (m, 1),
                32,
                x.ptr(),
                packed.ptr(),
                bias.ptr(),
                tmp.ptr(),
                h
            )
        }
    };
    let linear = |input: &Packed,
                  output: &Packed,
                  w: VisionTensor,
                  b: VisionTensor,
                  (rows, cols, width): (u32, u32, u32),
                  post: Post| {
        let len = rows * cols;
        if input.bytes() < (rows * width * 4) as usize || output.bytes() < (len * 4) as usize {
            return Err("invalid vision matrix".into());
        }
        let (mode, add) = match post {
            Post::Bias => (0u32, 0u64),
            Post::Add(v) if v.bytes() >= (len * 4) as usize => (1, v.ptr()),
            Post::Add(_) => return Err("invalid vision residual".into()),
            Post::GeluTanh => (2, 0),
            Post::Gelu => (3, 0),
        };
        upload(&packed, w, cols * width)?;
        upload(&bias, b, cols)?;
        // SAFETY: each transfer is bounded above. The W workspace has one
        // FP32 element per BF16 value, with no reduction in activation precision.
        unsafe {
            launch!(
                gpu,
                "vision_expand",
                ((cols * width).div_ceil(256), 1),
                256,
                packed.ptr(),
                matrix.ptr(),
                cols * width
            )?;
            gpu.project(
                input.ptr(),
                matrix.ptr(),
                output.ptr(),
                (rows, cols, width),
                MatrixType::F32,
            )?;
            launch!(
                gpu,
                "vision_post",
                (len.div_ceil(256), 1),
                256,
                output.ptr(),
                bias.ptr(),
                add,
                len,
                cols,
                mode
            )
        }
    };
    // Add writes to the residual buffer. Start it with the position table.
    x.write(
        0,
        cast_slice(unsafe { std::slice::from_raw_parts(d.pos_embeds, (m * h) as usize) }),
    )?;
    linear(
        &data(d.patches, d.patch_dim)?,
        &tmp,
        d.patch_w,
        d.patch_b,
        (m, h, d.patch_dim),
        Post::Add(&x),
    )?;
    for l in unsafe { std::slice::from_raw_parts(d.blocks, d.depth as usize) } {
        norm(l.norm1_w, l.norm1_b)?;
        linear(&tmp, qkv, l.qkv_w, l.qkv_b, (m, 3 * h, h), Post::Bias)?;
        unsafe {
            launch!(
                gpu,
                "vision_rope",
                (2 * d.heads, m),
                64,
                qkv.ptr(),
                freq.ptr(),
                h
            )?;
            launch!(
                gpu,
                "vision_attend",
                (d.heads, m),
                32,
                qkv.ptr(),
                tmp.ptr(),
                m,
                h
            )?;
        }
        linear(&tmp, qkv, l.proj_w, l.proj_b, (m, h, h), Post::Add(&x))?;
        norm(l.norm2_w, l.norm2_b)?;
        linear(&tmp, &mlp, l.fc1_w, l.fc1_b, (m, k, h), Post::GeluTanh)?;
        linear(&mlp, &tmp, l.fc2_w, l.fc2_b, (m, h, k), Post::Add(&x))?;
    }
    norm(d.merger_norm_w, d.merger_norm_b)?;
    linear(
        &tmp,
        &x,
        d.merger_fc1_w,
        d.merger_fc1_b,
        (m / 4, 4 * h, 4 * h),
        Post::Gelu,
    )?;
    linear(
        &x,
        &y,
        d.merger_fc2_w,
        d.merger_fc2_b,
        (m / 4, n, 4 * h),
        Post::Bias,
    )?;
    y.read(0, out)
}

pub(super) fn decode_and_resize_rgb(
    bytes: &[u8],
    target_w: u32,
    target_h: u32,
) -> Result<(Vec<u8>, u32, u32), String> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    if target_w == 0 || target_h == 0 {
        let (w, h) = reader.into_dimensions().map_err(|e| e.to_string())?;
        if w == 0 || h == 0 {
            return Err("invalid image dimensions".into());
        }
        return Ok((Vec::new(), w, h));
    }
    let src = reader.decode().map_err(|e| e.to_string())?;
    let rgb = src
        .resize_exact(target_w, target_h, image::imageops::FilterType::CatmullRom)
        .into_rgb8();
    Ok((rgb.into_raw(), src.width(), src.height()))
}
