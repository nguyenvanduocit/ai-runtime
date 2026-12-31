//! Metal inference for the Vietnamese TDT head and Silero VAD.
use crate::Offload;
use std::{
    ffi::{CString, c_char, c_void},
    ptr::NonNull,
    sync::Mutex,
};
use tinyasr::{Models, Score};

unsafe extern "C" {
    fn speech_open(
        source: *const c_char,
        vad: i32,
        weights: *const *const f32,
        sizes: *const usize,
    ) -> *mut c_void;
    fn speech_close(handle: *mut c_void);
    fn speech_vad(
        handle: *mut c_void,
        ctx: *const f32,
        pcm: *const f32,
        h: *mut f32,
        c: *mut f32,
        prob: *mut f32,
        n: u32,
    ) -> i32;
    fn speech_tdt(
        handle: *mut c_void,
        enc: *const f32,
        contexts: *const [u32; 6],
        t: u32,
        m: u32,
        scores: *mut Score,
    ) -> i32;
}
const _: () = assert!(size_of::<Score>() == 52);
const VAD: &[usize] = &[
    272 * 256,
    128 * 129 * 3,
    128,
    64 * 128 * 3,
    64,
    64 * 64 * 3,
    64,
    128 * 64 * 3,
    128,
    512 * 128,
    512 * 128,
    512,
    128,
    1,
];
const TDT: &[usize] = &[
    2080 * 512,
    6144,
    2048,
    512,
    512,
    1,
    512 * 512,
    512,
    512 * 256,
    512,
    512 * 512,
    512,
    512 * 512,
    512,
    2080 * 512,
    2080,
    5 * 512,
    5,
];

struct Engine {
    ptr: NonNull<c_void>,
    name: &'static str,
    started: bool,
    failed: bool,
}
// The mutex serializes reuse of the command queue and shared work buffers.
// Each native call waits for completion before returning.
unsafe impl Send for Engine {}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { speech_close(self.ptr.as_ptr()) }
    }
}
impl Engine {
    fn open(vad: bool, weights: &[&[f32]]) -> Result<Mutex<Self>, String> {
        let (name, sizes) = if vad { ("VAD", VAD) } else { ("decoder", TDT) };
        let actual: Vec<_> = weights.iter().map(|w| w.len()).collect();
        if actual != sizes {
            return Err(format!("Unsupported {name} weight sizes {actual:?}"));
        }
        let pointers: Vec<_> = weights.iter().map(|w| w.as_ptr()).collect();
        let source = CString::new(include_str!("../native/metal/speech.metal")).unwrap();
        let ptr = NonNull::new(unsafe {
            speech_open(
                source.as_ptr(),
                vad.into(),
                pointers.as_ptr(),
                sizes.as_ptr(),
            )
        })
        .ok_or_else(|| format!("Cannot initialize Metal {name}"))?;
        Ok(Mutex::new(Self {
            ptr,
            name,
            started: false,
            failed: false,
        }))
    }
    fn run(&mut self, compute: impl FnOnce(*mut c_void) -> bool) -> bool {
        if self.failed {
            return false;
        }
        if !compute(self.ptr.as_ptr()) {
            eprintln!("Metal {} failed, switching to CPU", self.name);
            self.failed = true;
            return false;
        }
        if !self.started {
            crate::note(&format!("Metal {} active", self.name));
            self.started = true
        }
        true
    }
}

fn detector(models: &Models) -> Result<tinyasr::Detector, String> {
    // Pack the four gate weights together, with four consecutive input
    // channels per hidden unit for the Metal SIMD reduction.
    let mut weights = models.vad_weights();
    let pack = |w: &[f32]| -> Result<Vec<f32>, String> {
        if w.len() != 512 * 128 {
            return Err("Unsupported Silero LSTM shape".into());
        }
        let mut packed = vec![0.; w.len()];
        for j in 0..128 {
            for k in 0..128 {
                for gate in 0..4 {
                    let o = gate * 128 + j;
                    packed[((k / 4 * 128 + j) * 4 + k % 4) * 4 + gate] =
                        w[((o / 16) * 128 + k) * 16 + o % 16];
                }
            }
        }
        Ok(packed)
    };
    let wi = pack(weights[9])?;
    let wh = pack(weights[10])?;
    weights[9] = &wi;
    weights[10] = &wh;
    let gpu = Engine::open(true, &weights)?;
    Ok(Box::new(move |ctx, pcm, h, c, prob| {
        if ctx.len() != 64
            || h.len() != 128
            || c.len() != 128
            || prob.is_empty()
            || pcm.len() != 512 * prob.len()
        {
            return false;
        }
        // Commit recurrent state only once all windows succeed.
        let mut hidden = [0.; 128];
        let mut cell = [0.; 128];
        hidden.copy_from_slice(h);
        cell.copy_from_slice(c);
        let mut gpu = gpu.lock().unwrap();
        if !gpu.run(|ptr| {
            for (i, out) in prob.chunks_mut(256).enumerate() {
                let start = i * 256 * 512;
                let prev = if i == 0 { ctx } else { &pcm[start - 64..start] };
                if unsafe {
                    speech_vad(
                        ptr,
                        prev.as_ptr(),
                        pcm[start..].as_ptr(),
                        hidden.as_mut_ptr(),
                        cell.as_mut_ptr(),
                        out.as_mut_ptr(),
                        out.len() as u32,
                    )
                } == 0
                {
                    return false;
                }
            }
            true
        }) {
            return false;
        }
        h.copy_from_slice(&hidden);
        c.copy_from_slice(&cell);
        true
    }))
}
fn predictor(models: &Models) -> Result<tinyasr::Predictor, String> {
    let weights = models.decoder_weights()?;
    let gpu = Engine::open(
        false,
        &weights.iter().map(Vec::as_slice).collect::<Vec<_>>(),
    )?;
    Ok(Box::new(move |enc, ctx, out| {
        let t = enc.len() / 512;
        let m = ctx.len();
        if !(1..=8).contains(&t)
            || enc.len() != t * 512
            || !(1..=4).contains(&m)
            || out.len() != m * t
            || ctx.iter().flatten().any(|&i| i >= 2080)
        {
            return false;
        }
        gpu.lock().unwrap().run(|ptr| {
            (unsafe {
                speech_tdt(
                    ptr,
                    enc.as_ptr(),
                    ctx.as_ptr(),
                    t as u32,
                    m as u32,
                    out.as_mut_ptr(),
                ) != 0
            }) && out.iter().all(|s| {
                s.ids.iter().all(|&i| i < 2080)
                    && s.tokens.iter().chain(&s.duration).all(|v| v.is_finite())
            })
        })
    }))
}
pub fn install(models: &mut Models, mode: Offload) -> Result<(), String> {
    if matches!(mode, Offload::Both | Offload::Vad) {
        models.set_detector(detector(models)?);
    }
    if matches!(mode, Offload::Both | Offload::Decoder) {
        models.set_predictor(predictor(models)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tinyasr::{Vad, VadState};

    #[test]
    #[ignore = "requires Apple GPU and downloaded models"]
    fn silero_survives_a_minute_of_silence() {
        let models = Models::load_file("models/vi.tzf", "models/silero_vad.onnx").unwrap();
        let run = detector(&models).unwrap();
        let (mut h, mut c) = ([0.; 128], [0.; 128]);
        let mut p = vec![0.; 1875];
        let x = vec![0.; 512 * p.len()];
        assert!(run(&[0.; 64], &x, &mut h, &mut c, &mut p));
        assert!(p.iter().all(|&v| (0.0..0.5).contains(&v)));
    }

    #[test]
    #[ignore = "requires Apple GPU and downloaded models"]
    fn metal_silero_matches_cpu_across_batches() {
        let models = Models::load_file("models/vi.tzf", "models/silero_vad.onnx").unwrap();
        let cpu = Vad::from_onnx(&std::fs::read("models/silero_vad.onnx").unwrap()).unwrap();
        let run = detector(&models).unwrap();
        let mut x = vec![0.; 512 * 12];
        for path in ["examples/mai-anh.wav", "examples/hai-dang.wav"] {
            let mut reader = hound::WavReader::open(path).unwrap();
            let audio: Vec<_> = reader
                .samples::<i16>()
                .map(|s| s.unwrap() as f32 / 32768.)
                .collect();
            let mut d = crate::decimate::Decimator::new();
            d.push(&audio, |s| x.extend_from_slice(s));
            d.finish(|s| x.extend_from_slice(s));
            x.resize(x.len() + 512 * 40, 0.);
        }
        x.truncate(x.len() / 512 * 512);
        let mut state = VadState::new();
        let reference: Vec<_> = x
            .as_chunks::<512>()
            .0
            .iter()
            .map(|s| cpu.chunk(&mut state, s))
            .collect();
        for n in [1, 65, reference.len()] {
            let (mut h, mut c, mut ctx) = ([0.; 128], [0.; 128], [0.; 64]);
            let mut actual = vec![0.; reference.len()];
            for (pcm, p) in x.chunks(512 * n).zip(actual.chunks_mut(n)) {
                assert!(run(&ctx, pcm, &mut h, &mut c, p));
                ctx.copy_from_slice(&pcm[pcm.len() - 64..]);
            }
            let (i, diff) = actual
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            eprintln!(
                "batch {n} max probability error {diff} at {i} reference {} GPU {}",
                reference[i], actual[i]
            );
            assert!(diff < 0.001);
        }
    }

    #[test]
    #[ignore = "requires Apple GPU and downloaded models"]
    fn interrupted_metal_pass_replays_on_cpu() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let mut models = Models::load_file("models/vi.tzf", "models/silero_vad.onnx").unwrap();
        let read = |m: &Models, beam| {
            crate::audio::transcribe(
                |emit| {
                    let wav = std::fs::File::open("examples/mai-anh.wav").unwrap();
                    crate::audio::decode(wav, emit)
                },
                m,
                beam,
                true,
            )
            .unwrap()
            .words
        };
        let refs = [read(&models, 1), read(&models, 4)];
        for (beam, expected) in [1, 4].into_iter().zip(refs) {
            let calls = Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]);
            let v = calls.clone();
            let vad = detector(&models).unwrap();
            models.set_detector(Box::new(move |ctx, x, h, c, p| {
                if v[0].fetch_add(1, Ordering::Relaxed) != 0 {
                    return false;
                }
                assert!(vad(ctx, x, h, c, p));
                true
            }));
            let d = calls.clone();
            let pred = predictor(&models).unwrap();
            models.set_predictor(Box::new(move |enc, ctx, out| {
                if d[1].fetch_add(1, Ordering::Relaxed) != 0 {
                    return false;
                }
                assert!(pred(enc, ctx, out));
                true
            }));
            assert_eq!(read(&models, beam), expected);
            assert!(calls.iter().all(|n| n.load(Ordering::Relaxed) >= 2));
        }
    }
}
