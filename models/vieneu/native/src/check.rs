use super::{codec::*, math::*, transformer::*};
/// Sets up what the engine would use besides the CPU.
pub fn devices() {
    #[cfg(vn_metal)]
    {
        assert!(metal());
        assert!(coreml(models(), false));
    }
}
pub fn models() -> &'static std::path::Path {
    concat!(env!("CARGO_MANIFEST_DIR"), "/../models").as_ref()
}
/// A folder with links to the files that every system needs, and no `ane/`.
#[cfg(unix)]
fn linked(name: &str) -> std::path::PathBuf {
    let folder = std::env::temp_dir().join(format!("vieneu-{name}-{}", std::process::id()));
    std::fs::create_dir_all(folder.join("int8")).unwrap();
    for file in ["native.bin", "sea_g2p.bin", "int8/tokenizer.json"] {
        std::os::unix::fs::symlink(models().join(file), folder.join(file)).unwrap();
    }
    folder
}
#[cfg(vn_metal)]
#[test]
#[ignore = "requires packed weights, voice assets and Core ML networks"]
fn a_model_without_core_ml_files_uses_none_of_an_earlier_one() {
    let _device = DEVICE_TEST.lock().unwrap();
    let bare = linked("bare");
    // How often a decoder uses Core ML after the model in `folder` was open.
    let used_after = |folder: &std::path::Path| {
        drop(crate::VieNeu::open(folder).unwrap());
        let w = Weights::open(folder).unwrap();
        let cx = Compute::new(0);
        let mut c = Codec::new(&w, &cx);
        c.decode(&[[0; 16]; FRAMES]);
        c.accelerated()
    };
    assert_eq!(used_after(models()), 4);
    assert_eq!(used_after(&bare), 0);
    std::fs::remove_dir_all(bare).unwrap();
}
#[cfg(unix)]
#[test]
#[ignore = "requires packed weights and voice assets"]
fn a_tokenizer_of_another_model_is_an_error() {
    let _device = DEVICE_TEST.lock().unwrap();
    let folder = linked("tokenizer");
    let file = folder.join("int8/tokenizer.json");
    std::fs::remove_file(&file).unwrap();
    // Every text is one token, the first that the text table does not have.
    let tokenizer = r#"{"version":"1.0","added_tokens":[],"model":
        {"type":"WordLevel","vocab":{"[UNK]":419},"unk_token":"[UNK]"}}"#;
    std::fs::write(file, tokenizer).unwrap();
    let tts = crate::VieNeu::open(&folder).unwrap();
    let options = crate::Options::default();
    let error = tts.speak("Xin chào.", &options, |_| Ok(())).unwrap_err();
    assert!(error.to_string().contains("tokenizer.json"), "{error}");
    drop(tts);
    std::fs::remove_dir_all(folder).unwrap();
}
fn get<T: bytemuck::Pod>(file: &str) -> Vec<T> {
    let b = std::fs::read(models().join("check").join(file)).unwrap();
    bytemuck::cast_slice(&b).to_vec()
}
fn compare(label: &str, x: &[f32], y: &[f32]) -> f64 {
    assert_eq!(x.len(), y.len());
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum::<f64>()
    };
    let corr = dot(x, y) / (dot(x, x) * dot(y, y)).sqrt();
    eprintln!(
        "{label}: cos={corr:.8} first {:?} vs {:?}",
        &x[..3],
        &y[..3]
    );
    corr
}
#[test]
#[ignore = "requires tools/reference.py"]
fn native_matches_onnx() {
    let w = Weights::open(models()).unwrap();
    let _device = DEVICE_TEST.lock().unwrap();
    #[cfg(vn_metal)]
    assert!(metal());
    let cx = Compute::new(0);
    let mut c = Codec::new(&w, &cx);
    let codes: Vec<[i32; 16]> = get("codes");
    let codes: Vec<_> = codes.iter().map(|r| r.map(|v| v as usize)).collect();
    let mut audio = vec![];
    for f in codes.chunks(4) {
        audio.extend_from_slice(c.decode(f))
    }
    let mut checks = vec![compare("codec", &audio, &get("mono"))];
    #[cfg(vn_metal)]
    assert!(coreml(models(), false));
    let mut c = Codec::new(&w, &cx);
    let mut wave = c.decode(&codes[..2]).to_vec();
    for f in codes[2..].chunks(6) {
        wave.extend_from_slice(c.decode(f));
    }
    #[cfg(vn_metal)]
    assert_eq!(c.accelerated(), 4 * ((codes.len() - 2) / 6));
    let correlation = compare("streaming", &wave, &get("mono"));
    assert!(correlation > 0.999);
    let mut b = Transformer::new(&w, &cx, false);
    let mut a = Transformer::new(&w, &cx, true);
    for name in ["sess_pre", "sess_dec", "sess_ac"] {
        let mut x = get(&format!("{name}.in"));
        if name == "sess_ac" {
            a.run(&mut x)
        } else {
            b.run(&mut x)
        }
        checks.push(compare(name, &x, &get(&format!("{name}.out"))));
    }
    assert!(checks[0] > 0.999 && checks[1..].iter().all(|&v| v > 0.98));
}

// Count heap requests only on the executing thread in test builds. This
// deliberately excludes allocations internal to Apple frameworks and libc.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};
struct Audit;
#[global_allocator]
static AUDIT: Audit = Audit;
thread_local! { static COUNT:Cell<Option<usize>>=const{Cell::new(None)}; }
unsafe impl GlobalAlloc for Audit {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNT.try_with(|c| {
            if let Some(n) = c.get() {
                c.set(Some(n + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
pub fn begin() {
    COUNT.set(Some(0));
}
#[track_caller]
pub fn end() {
    assert_eq!(
        COUNT.replace(None),
        Some(0),
        "unexpected Rust heap allocation"
    );
}

#[test]
#[ignore = "requires packed weights"]
fn decoder_handles_backpressure_and_disconnect() {
    use crate::pipeline;
    let _device = DEVICE_TEST.lock().unwrap();
    let w = Weights::open(models()).unwrap();
    let cx = Compute::new(0);
    let mut c = Codec::new(&w, &cx);
    let (ready, wait) = std::sync::mpsc::sync_channel(0);
    let mut sizes = Vec::new();
    let blocks = &mut sizes;
    let profile = crate::profile::Profile::new(true);
    pipeline::stream(
        &mut c,
        &profile,
        |q| {
            for i in 0..10 {
                q.push([i; 16], i == 9)?;
                // Producer must advance while sink holds the first borrowed block.
                if i == 7 {
                    ready.send(()).unwrap();
                }
            }
            q.push([3; 16], true)
        },
        move |wav| {
            if blocks.is_empty() {
                wait.recv_timeout(std::time::Duration::from_secs(10))
                    .unwrap();
            }
            blocks.push(wav.len());
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(sizes, [7680, 23040, 7680, 7200, 3840]);
    let report = profile.report().unwrap();
    assert_eq!(report["frames"], 11);
    assert!(report["emit_ms"].as_f64() <= report["total_ms"].as_f64());
    let err = pipeline::stream(
        &mut c,
        &profile,
        |q| {
            for i in 0..60 {
                q.push([i; 16], i == 59)?;
            }
            Ok(())
        },
        |_| Err(std::io::Error::other("playback interrupted")),
    )
    .unwrap_err();
    assert_eq!(err.to_string(), "playback interrupted");
}

#[test]
fn pcm_reuses_packet_storage() {
    let mut buf = Vec::with_capacity(1 + 2 * SAMPLES);
    let samples = [-2., -1., -0.00001, 0., 0.5, 1., 2.];
    begin();
    crate::pcm16(&samples, &mut buf);
    end();
    assert_eq!(
        buf,
        [-32768i16, -32768, -1, 0, 16384, 32767, 32767]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect::<Vec<_>>()
    );
}
