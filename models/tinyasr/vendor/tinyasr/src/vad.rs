//! Silero VAD v5 / v6 (16 kHz branch of silero_vad.onnx): speech probability per 512-sample chunk.
//!
//! STFT as a convolution (256-sample window, hop 128) -> magnitude -> 4 convolutions (k=3) with ReLU -> LSTM cell
//! (128) -> ReLU -> linear -> sigmoid. The model sees 64 samples of the previous chunk before each chunk.

use alloc::vec;
use alloc::vec::Vec;

use crate::kernels::{Packed, gemm_into, sigmoid, tanh};

#[cfg(not(feature = "std"))]
use crate::compat::F32Ext;
use crate::onnx::Graph;

pub const CHUNK: usize = 512;
const CTX: usize = 64;
const H: usize = 128;

struct Conv {
    w: Packed, // out x (in * 3), [in channel][tap]
    b: Vec<f32>,
    stride: usize,
}

#[cfg(feature = "accelerate")]
pub type Detector = alloc::boxed::Box<dyn Fn(&[f32], &[f32], &mut [f32], &mut [f32], &mut [f32]) -> bool + Send + Sync>;

pub struct Vad {
    #[cfg(feature = "accelerate")]
    pub(crate) detector: Option<Detector>,
    #[cfg(all(feature = "accelerate", target_os = "macos", target_arch = "aarch64"))]
    fft_window: Option<[f32; 256]>,
    basis: Packed, // 258 x 256: rows 0..129 real, 129..258 imaginary
    convs: Vec<Conv>,
    w_ih: Packed,
    w_hh: Packed,
    b: Vec<f32>, // b_ih + b_hh
    out_w: Vec<f32>,
    out_b: f32,
}

/// The running state of one audio stream.
#[derive(Clone)]
pub struct VadState {
    h: Vec<f32>,
    c: Vec<f32>,
    ctx: Vec<f32>,
}

impl VadState {
    pub fn new() -> VadState {
        VadState { h: vec![0.0; H], c: vec![0.0; H], ctx: vec![0.0; CTX] }
    }
}

impl Default for VadState {
    fn default() -> VadState {
        VadState::new()
    }
}

impl Vad {
    #[cold]
    pub fn from_onnx(b: &[u8]) -> Result<Vad, &'static str> {
        let g = Graph::parse(b)?;
        // weights of the 16 kHz branch: v6 prefixes them with "16k/", v5 with "If_0_then_branch__Inline_0__"
        let pfx = if g.tensor("16k/stft.forward_basis_buffer").is_ok() {
            "16k/"
        } else {
            "If_0_then_branch__Inline_0__"
        };
        let w = |name: &str| -> Result<Vec<f32>, &'static str> {
            let mut key = alloc::string::String::from(pfx);
            key.push_str(name);
            Ok(g.tensor(&key).map_err(|_| "silero_vad.onnx: weights not found (Silero VAD v5 or v6 expected)")?.f32s())
        };
        // a weight of exactly n values
        let wn = |name: &str, n: usize| -> Result<Vec<f32>, &'static str> {
            let v = w(name)?;
            if v.len() == n { Ok(v) } else { Err("silero_vad.onnx: a weight has an unexpected size (Silero VAD v5 or v6 expected)") }
        };
        let basis = wn("stft.forward_basis_buffer", 258 * 256)?;
        let mut convs = Vec::new();
        for (i, (cin, cout, stride)) in [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)].into_iter().enumerate() {
            let wt = wn(&crate::compat::cat_idx("encoder.", i, ".reparam_conv.weight"), cout * cin * 3)?;
            convs.push(Conv { w: Packed::from_rows(&wt, cout, cin * 3), b: wn(&crate::compat::cat_idx("encoder.", i, ".reparam_conv.bias"), cout)?, stride });
        }
        let (bi, bh) = (wn("decoder.rnn.bias_ih", 4 * H)?, wn("decoder.rnn.bias_hh", 4 * H)?);
        Ok(Vad {
            #[cfg(feature = "accelerate")]
            detector: None,
            #[cfg(all(feature = "accelerate", target_os = "macos", target_arch = "aarch64"))]
            fft_window: crate::fbank::apple::vad_window(&basis),
            basis: Packed::from_rows(&basis, 258, 256),
            convs,
            w_ih: Packed::from_rows(&wn("decoder.rnn.weight_ih", 4 * H * H)?, 4 * H, H),
            w_hh: Packed::from_rows(&wn("decoder.rnn.weight_hh", 4 * H * H)?, 4 * H, H),
            b: bi.iter().zip(&bh).map(|(a, b)| a + b).collect(),
            out_w: wn("decoder.decoder.2.weight", H)?,
            out_b: wn("decoder.decoder.2.bias", 1)?[0],
        })
    }

    fn spectrum(&self, a: &[f32]) -> [f32; 4 * 129] {
        #[cfg(all(feature = "accelerate", target_os = "macos", target_arch = "aarch64"))]
        if let Some(w) = &self.fft_window {
            if let Some(h) = crate::fbank::apple::vad_spectrum(a, w) {
                return h;
            }
        }
        let mut frames = [0.; 4 * 256];
        for (i, f) in frames.chunks_exact_mut(256).enumerate() {
            f.copy_from_slice(&a[i * 128..i * 128 + 256]);
        }
        let mut spec = [0.; 4 * 258];
        gemm_into(&frames, 4, &self.basis, None, &mut spec);
        let mut out = [0.; 4 * 129];
        for (row, dst) in spec.chunks_exact(258).zip(out.chunks_exact_mut(129)) {
            for k in 0..129 {
                dst[k] = (row[k] * row[k] + row[129 + k] * row[129 + k]).sqrt();
            }
        }
        out
    }

    #[cfg(feature = "accelerate")]
    pub(crate) fn weights(&self) -> Vec<&[f32]> {
        let mut w = vec![self.basis.vad_data()];
        for c in &self.convs { w.extend([c.w.vad_data(), &c.b]); }
        w.extend([self.w_ih.vad_data(), self.w_hh.vad_data(), &self.b, &self.out_w,
                  core::slice::from_ref(&self.out_b)]);
        w
    }

    #[cfg(feature = "accelerate")]
    pub(crate) fn detect(&self, st:&mut VadState, x:&[f32], out:&mut [f32]) -> bool {
        if let Some(run) = &self.detector
            && !out.is_empty() && x.len() == out.len()*CHUNK
            && run(&st.ctx, x, &mut st.h, &mut st.c, out) {
            st.ctx.copy_from_slice(&x[x.len()-CTX..]);
            return true;
        }
        false
    }

    /// Speech probability of the next 512 samples.
    pub fn chunk(&self, st: &mut VadState, x: &[f32]) -> f32 {
        assert_eq!(x.len(), CHUNK);
        #[cfg(feature = "accelerate")]
        if self.detector.is_some() {
            let mut p = [0.];
            if self.detect(st, x, &mut p) { return p[0]; }
        }
        // context + chunk, reflect-padded by 64 on the right
        let n = CTX + CHUNK;
        let mut a = [0.0; CTX + CHUNK + 64];
        a[..CTX].copy_from_slice(&st.ctx);
        a[CTX..n].copy_from_slice(x);
        for i in 0..64 {
            a[n + i] = a[n - 2 - i];
        }
        st.ctx.copy_from_slice(&x[CHUNK - CTX..]);
        // STFT magnitudes: 4 frames x 129 bins (time-major)
        let mut h = self.spectrum(&a);
        let mut columns = [0.; 4 * 129 * 3];
        let (mut frames, mut ch) = (4, 129);
        for c in &self.convs {
            let out_t = (frames - 1) / c.stride + 1;
            // The columns own all inputs once packed. All four convolution
            // outputs fit in the original 4 x 129 spectrum buffer.
            let col = &mut columns[..out_t * ch * 3];
            im2col(&h, frames, ch, c.stride, col);
            let out = &mut h[..out_t * c.w.n];
            gemm_into(col, out_t, &c.w, Some(&c.b), out);
            out.iter_mut().for_each(|v| *v = v.max(0.0));
            (frames, ch) = (out_t, c.w.n);
        }
        // One frame of 128 left. Reuse the convolution scratch for both LSTM projections.
        let (gi, gh) = columns[..8 * H].split_at_mut(4 * H);
        gemm_into(&h[..H], 1, &self.w_ih, Some(&self.b), gi);
        gemm_into(&st.h, 1, &self.w_hh, None, gh);
        for j in 0..H {
            let g = |k: usize| gi[k * H + j] + gh[k * H + j];
            let (i, f, c, o) = (sigmoid(g(0)), sigmoid(g(1)), tanh(g(2)), sigmoid(g(3)));
            st.c[j] = f * st.c[j] + i * c;
            st.h[j] = o * tanh(st.c[j]);
        }
        let z: f32 = st.h.iter().zip(&self.out_w).map(|(h, w)| h.max(0.0) * w).sum::<f32>() + self.out_b;
        sigmoid(z)
    }
}

/// Rows of [channel][tap] for a k=3, pad=1 convolution over time-major input (frames x ch).
fn im2col(x: &[f32], frames: usize, ch: usize, stride: usize, col: &mut [f32]) {
    for (t, row) in col.chunks_exact_mut(ch * 3).enumerate() {
        for j in 0..3 {
            let src = (t * stride + j) as isize - 1;
            if src < 0 || src as usize >= frames {
                for triplet in row.chunks_exact_mut(3) {
                    triplet[j] = 0.;
                }
                continue;
            }
            let s = &x[src as usize * ch..(src as usize + 1) * ch];
            for (i, v) in s.iter().enumerate() {
                row[i * 3 + j] = *v;
            }
        }
    }
}

#[cfg(all(test, feature = "accelerate", target_os = "macos", target_arch = "aarch64"))]
include!("../../../check_apple.rs");
