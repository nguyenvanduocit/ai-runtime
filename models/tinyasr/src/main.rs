mod audio;
mod decimate;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
mod device;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
mod encoder;
mod hints;
mod live;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
mod speech;
mod wav_queue;

use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
    process::ExitCode,
};
use tinyasr::{Models, Word};

const HELP: &str = "clef-asr [--device cpu|metal|ane|gpu|hybrid|cuda] [--offload none|vad|decoder|both] [--threads N] [--fast | --hints FILE] [--no-retry] [--text] [--models DIR] [--batch | [--final-only] --stream 16000|48000 | FILE.wav ...]";

fn text(words: &[Word]) -> String {
    let mut text = String::new();
    for w in words {
        if !text.is_empty() && !w.join {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
    text
}

fn transcript(words: &[Word]) -> Value {
    let seconds = |v: f32| (v as f64 * 1000.).round() / 1000.;
    let timed: Vec<_> = words
        .iter()
        .map(|w| json!({"word":w.text, "start":seconds(w.start), "end":seconds(w.end)}))
        .collect();
    json!({"text":text(words),"words":timed,"language":"vi"})
}

fn default_threads() -> usize {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                value: *mut u32,
                size: *mut usize,
                new: *mut std::ffi::c_void,
                len: usize,
            ) -> i32;
        }
        let mut cores = 0u32;
        let mut size = size_of::<u32>();
        // SAFETY: read a single 32-bit count into a live buffer of the declared size.
        let status = unsafe {
            sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                &mut cores,
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if status == 0 && size == size_of::<u32>() && cores > 0 {
            return (cores as usize).min(available);
        }
    }
    available.min(4)
}

fn run() -> Result<(), String> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
    if !tinyasr::supported() {
        return Err("TinyASR needs a Mac with an M4 chip or later".into());
    }
    let mut device = String::from("cpu");
    let mut speech_mode = String::from("none");
    let mut threads = None;
    let mut fast = false;
    let mut retry = true;
    let mut plain = false;
    let mut final_only = false;
    let mut hints = None;
    let mut dir = None;
    let mut args = env::args().skip(1).peekable();
    while let Some(arg) = args.peek() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--device" => {
                args.next();
                device = args.next().ok_or(HELP)?;
                if !matches!(
                    device.as_str(),
                    "cpu" | "metal" | "ane" | "hybrid" | "gpu" | "cuda"
                ) {
                    return Err(HELP.into());
                }
            }
            "--offload" => {
                args.next();
                speech_mode = args.next().ok_or(HELP)?;
                if !matches!(speech_mode.as_str(), "none" | "vad" | "decoder" | "both") {
                    return Err(HELP.into());
                }
            }
            "--threads" => {
                args.next();
                threads = Some(
                    args.next()
                        .and_then(|n| n.parse().ok())
                        .filter(|n| (1..=32).contains(n))
                        .ok_or("--threads 1..32")?,
                );
            }
            "--models" => {
                args.next();
                dir = Some(PathBuf::from(args.next().ok_or(HELP)?));
            }
            "--hints" => {
                args.next();
                hints = Some(PathBuf::from(args.next().ok_or(HELP)?));
            }
            "--text" => {
                plain = true;
                args.next();
            }
            "--fast" => {
                fast = true;
                args.next();
            }
            "--no-retry" => {
                retry = false;
                args.next();
            }
            "--final-only" => {
                args.next();
                final_only = true;
            }
            "--stream" | "--batch" => break,
            _ if arg.starts_with('-') => return Err(HELP.into()),
            _ => break,
        }
    }
    let files = args.collect::<Vec<_>>();
    if files.is_empty()
        || (files[0] == "--stream" && (plain || files.len() != 2))
        || (final_only && files[0] != "--stream")
        || (files[0] == "--batch" && (plain || files.len() != 1))
    {
        return Err(HELP.into());
    }
    let hints = match hints {
        // Greedy decoding would ignore them.
        Some(_) if fast => return Err("--hints does not work with --fast".into()),
        Some(path) => hints::Hints::read(&path)?,
        None => hints::Hints::default(),
    };
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let dir = dir.unwrap_or_else(|| {
        let beside = exe.with_file_name("models");
        if beside.is_dir() {
            beside
        } else {
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            root.join(if cfg!(feature = "cuda") {
                "../models"
            } else {
                "models"
            })
        }
    });
    let load = || {
        Models::load_file(dir.join("vi.tzf"), dir.join("silero_vad.onnx")).map_err(|e| {
            format!(
                "{}: {e}. Run python3 setup.py or use --models DIR.",
                dir.display()
            )
        })
    };
    let offload = matches!(device.as_str(), "gpu" | "hybrid" | "cuda");
    let multi_wav = offload && speech_mode == "none" && files.len() > 1 && files[0] != "--stream";
    let threads = threads.unwrap_or_else(|| {
        let available = default_threads();
        if multi_wav {
            available.min(3)
        } else if offload {
            available.min(2)
        } else {
            available
        }
    });
    let mut models = if device == "cpu" {
        load()?
    } else if device == "cuda" {
        #[cfg(feature = "cuda")]
        {
            let mut models = load()?;
            if speech_mode != "none" {
                return Err("--device cuda takes no --offload".into());
            }
            tinyasr_cuda::install(&mut models, &dir.join("vi.tzf"))?;
            models
        }
        #[cfg(not(feature = "cuda"))]
        return Err("CUDA needs the Windows build in cuda/".into());
    } else {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
        {
            // Core ML validation and TinyASR packing read the same immutable
            // checkpoint independently. Keep Core ML on the caller's thread.
            std::thread::scope(|scope| -> Result<Models, String> {
                let worker = scope.spawn(|| -> Result<Models, String> {
                    let mut models = load()?;
                    if offload {
                        encoder::install(&mut models)?;
                    }
                    Ok(models)
                });
                let frontend =
                    device::Frontend::open(&dir, matches!(device.as_str(), "ane" | "hybrid"))?;
                let mut models = worker.join().map_err(|_| "model loader panicked")??;
                device::install(&mut models, frontend)?;
                Ok(models)
            })?
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate")))]
        return Err("Metal and ANE require Apple Silicon and the accelerate feature".into());
    };
    if speech_mode != "none" {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
        speech::install(&mut models, &speech_mode)?;
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate")))]
        return Err("--offload requires Apple Silicon and the accelerate feature".into());
    }
    // The TinyASR pool counts its caller and shares its helpers across sessions.
    let jobs = if multi_wav {
        threads.min(3).min(files.len())
    } else {
        1
    };
    models.set_threads(threads - (jobs - 1));
    let beam = if fast { 1 } else { tinyasr::DEFAULT_BEAM };
    if files[0] == "--stream" {
        let rate = files[1].parse().map_err(|_| HELP)?;
        return live::stream(
            std::io::stdin().lock(),
            &models,
            rate,
            fast,
            final_only,
            &hints,
        );
    }
    let recognize = |path: &str| {
        let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        audio::transcribe(BufReader::new(file), &models, beam, retry, &hints)
    };
    let result = |path: &str, found: &audio::Transcript| {
        let mut value = transcript(&found.words);
        value["file"] = json!(path);
        if found.uncertain {
            value["uncertain"] = json!(true);
        }
        value
    };
    if files[0] == "--batch" {
        for line in std::io::stdin().lock().lines() {
            let path = line.map_err(|e| e.to_string())?;
            let response = match recognize(&path) {
                Ok(found) => result(&path, &found),
                Err(e) => json!({"file":path, "error":e}),
            };
            println!("{response}");
        }
    } else {
        wav_queue::run(&files, jobs, recognize, |path, found| {
            if plain {
                if found.uncertain {
                    eprintln!("{path}: uncertain transcript from a second try");
                }
                println!("{}", text(&found.words));
            } else {
                println!("{}", result(path, &found));
            }
        })?;
    }
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
