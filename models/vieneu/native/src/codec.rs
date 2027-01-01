// Streaming MOSS Nano decoder. Resolve all parameter names once at load time.
use crate::math::{Attention, Cache, Compute, GemmScratch, Weights, add, mm, norm, rotate};
use std::time::Duration;
#[cfg(vn_metal)]
use std::{
    ffi::{CString, c_char},
    os::unix::ffi::OsStrExt,
    path::Path,
    time::Instant,
};
#[cfg(vn_metal)]
unsafe extern "C" {
    fn vn_ane(models: *const c_char, compile: i32) -> i32;
    fn vn_ff(layer: i32, x: *const f32, y: *mut f32) -> i32;
    fn vn_ane_clear();
}
/// Core ML is one per process. This drops the networks that an earlier model loaded.
#[cfg(vn_metal)]
pub fn forget_coreml() {
    // SAFETY: no model runs while another one loads.
    unsafe { vn_ane_clear() }
}
/// Loads the Core ML networks in the folder `models`, after compiling them if asked to.
#[cfg(vn_metal)]
pub fn coreml(models: &Path, compile: bool) -> bool {
    let Ok(models) = CString::new(models.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: the path is a C string that outlives the call.
    unsafe { vn_ane(models.as_ptr(), i32::from(compile)) != 0 }
}
pub const FRAMES: usize = 6;
pub const SAMPLES: usize = 3840 * FRAMES;
const ROWS: usize = FRAMES * 32;
pub const LAYERS: [usize; 4] = [4, 2, 2, 4];
const WINDOW: [usize; 4] = [500, 800, 1200, 1600];
struct Layer<'a> {
    norm1: &'a [f32],
    bias1: &'a [f32],
    norm2: &'a [f32],
    bias2: &'a [f32],
    s1: &'a [f32],
    s2: &'a [f32],
    cache: Cache,
}
struct Scratch {
    h: Vec<f32>,
    temp: Vec<f32>,
    attn: Attention,
    gemm: GemmScratch,
    coreml: Duration,
    #[cfg(all(test, vn_metal))]
    accelerated: usize,
}
fn skip(x: &mut [f32], y: &[f32], scale: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (x, y) in x.chunks_mut(scale.len()).zip(y.chunks(scale.len())) {
        for ((t, v), s) in x.iter_mut().zip(y).zip(scale) {
            *t += v * s;
        }
    }
}
impl Layer<'_> {
    fn block(
        &mut self,
        cx: &Compute,
        stage: usize,
        layer: usize,
        x: &mut [f32],
        proj: &[&[f32]],
        s: &mut Scratch,
    ) {
        let (h, temp, attn) = (&mut s.h, &mut s.temp, &mut s.attn);
        h.clear();
        h.extend_from_slice(x);
        norm(cx, h, self.norm1, Some(self.bias1));
        mm(cx, h, proj[0], 256, temp, &mut s.gemm);
        attn.split(temp, 256, 256);
        rotate(&mut attn.q, self.cache.pos, 256, true);
        rotate(&mut attn.k, self.cache.pos, 256, true);
        self.cache.attend(cx, attn, [256, 64, WINDOW[stage]], false);
        mm(cx, &attn.result, proj[1], 256, h, &mut s.gemm);
        skip(x, h, self.s1);
        h.copy_from_slice(x);
        norm(cx, h, self.norm2, Some(self.bias2));
        #[cfg(not(vn_metal))]
        let _ = layer;
        #[cfg(vn_metal)]
        if stage == 3 && h.len() == 192 * 256 {
            temp.resize(h.len(), 0.);
            // SAFETY: the fixed Core ML shape is exactly 192 rows of 256 floats.
            let begin = Instant::now();
            let done = unsafe { vn_ff(layer as i32, h.as_ptr(), temp.as_mut_ptr()) } != 0;
            s.coreml += begin.elapsed();
            if done && temp.iter().all(|s| s.is_finite()) {
                #[cfg(test)]
                {
                    s.accelerated += 1;
                }
                skip(x, temp, self.s2);
                return;
            }
        }
        mm(cx, h, proj[2], 256, temp, &mut s.gemm);
        cx.gelu(temp);
        mm(cx, temp, proj[3], 1024, h, &mut s.gemm);
        skip(x, h, self.s2);
    }
}
pub struct Codec<'a> {
    w: &'a Weights,
    layers: Vec<Layer<'a>>,
    mats: [&'a [f32]; 56],
    work: Scratch,
    x: Vec<f32>,
    other: Vec<f32>,
    cx: &'a Compute,
}
impl<'a> Codec<'a> {
    pub fn new(w: &'a Weights, cx: &'a Compute) -> Self {
        // Also initialize when MOSS runs standalone or Metal is disabled.
        crate::math::rope_table();
        let mut layers = Vec::with_capacity(12);
        for (stage, count) in LAYERS.into_iter().enumerate() {
            for layer in 0..count {
                let param = |key: &str| {
                    w.f(&format!(
                        "model.decoder.{}.transformer.layers.{layer}.{key}",
                        2 * stage + 1
                    ))
                };
                let mut cache = Cache::default();
                cache.prepare((WINDOW[stage] + ((FRAMES * 4) << stage)) * 256);
                layers.push(Layer {
                    norm1: param("norm1.weight"),
                    bias1: param("norm1.bias"),
                    norm2: param("norm2.weight"),
                    bias2: param("norm2.bias"),
                    s1: param("layer_scale_1.scale"),
                    s2: param("layer_scale_2.scale"),
                    cache,
                });
            }
        }
        // The largest product packs 1024 by 256 values, or the history of one head.
        const PRODUCT: usize = 1024 * 512;
        let mut attn = Attention::default();
        attn.reserve(
            ROWS * 256,
            ROWS * (WINDOW[3] + ROWS),
            (ROWS + 32) * (WINDOW[3] + ROWS),
        );
        let mut gemm = GemmScratch::default();
        gemm.reserve(PRODUCT);
        Self {
            w,
            layers,
            mats: std::array::from_fn(|i| w.f(&format!("m{i}"))),
            work: Scratch {
                h: Vec::with_capacity(ROWS * 256),
                temp: Vec::with_capacity(ROWS * 1024),
                attn,
                gemm,
                coreml: Duration::ZERO,
                #[cfg(all(test, vn_metal))]
                accelerated: 0,
            },
            x: Vec::with_capacity(ROWS * 384),
            other: Vec::with_capacity(ROWS * 384),
            cx,
        }
    }
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.cache.truncate(0, 1);
        }
    }
    /// Time spent in Core ML since the last call. Four short calls per full
    /// block, so the clock always runs.
    pub fn take_coreml(&mut self) -> Duration {
        std::mem::take(&mut self.work.coreml)
    }
    #[cfg(all(test, vn_metal))]
    pub fn accelerated(&self) -> usize {
        self.work.accelerated
    }
    pub fn decode(&mut self, frames: &[[usize; 16]]) -> &[f32] {
        assert!((1..=FRAMES).contains(&frames.len()));
        let table = self.w.f("codes");
        let (x, other, cx) = (&mut self.x, &mut self.other, self.cx);
        x.clear();
        for frame in frames {
            for (ch, &code) in frame.iter().enumerate() {
                assert!(code < 1024);
                let i = (ch * 1024 + code) * 8;
                x.extend_from_slice(&table[i..i + 8]);
            }
        }
        mm(cx, x, self.w.f("proj"), 128, other, &mut self.work.gemm);
        for row in other.as_chunks_mut::<512>().0 {
            add(row, self.w.f("bias"));
        }
        mm(cx, other, self.w.f("expand"), 512, x, &mut self.work.gemm);
        for row in x.as_chunks_mut::<768>().0 {
            add(row, self.w.f("expand_b"));
        }
        let (mut mat, mut id) = (0, 0);
        for (stage, count) in LAYERS.into_iter().enumerate() {
            let factor = if stage == 0 { 4 } else { 2 };
            other.resize(x.len(), 0.);
            for (src, dst) in x
                .as_chunks::<768>()
                .0
                .iter()
                .zip(other.as_chunks_mut::<768>().0)
            {
                for (i, &v) in src.iter().enumerate() {
                    dst[(i % factor) * (768 / factor) + i / factor] = v;
                }
            }
            mm(
                cx,
                other,
                self.mats[mat],
                768 / factor,
                x,
                &mut self.work.gemm,
            );
            mat += 1;
            for l in 0..count {
                self.layers[id].block(cx, stage, l, x, &self.mats[mat..mat + 4], &mut self.work);
                id += 1;
                mat += 4;
            }
            mm(cx, x, self.mats[mat], 256, other, &mut self.work.gemm);
            std::mem::swap(x, other);
            mat += 1;
        }
        let n = x.len() / 2;
        for i in 0..n {
            x[i] = 0.5 * (x[2 * i] + x[2 * i + 1]);
        }
        &x[..n]
    }
}
