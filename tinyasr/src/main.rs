mod audio;
mod decimate;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
mod device;
mod live;

use serde_json::{Value, json};
use std::{env, fs::File, io::BufReader, path::PathBuf, process::ExitCode};
use tinyasr::{Models, Word};

const HELP: &str = "clef-asr [--device cpu|metal|ane] [--threads N] [--fast] [--text] [--models DIR] [--stream 16000|48000 | FILE.wav ...]";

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
    let mut device = String::from("cpu");
    let mut threads = default_threads();
    let mut fast = false;
    let mut plain = false;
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
                if !matches!(device.as_str(), "cpu" | "metal" | "ane") {
                    return Err(HELP.into());
                }
            }
            "--threads" => {
                args.next();
                threads = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .filter(|n| (1..=32).contains(n))
                    .ok_or("--threads 1..32")?;
            }
            "--models" => {
                args.next();
                dir = Some(PathBuf::from(args.next().ok_or(HELP)?));
            }
            "--text" => {
                plain = true;
                args.next();
            }
            "--fast" => {
                fast = true;
                args.next();
            }
            "--stream" => break,
            _ if arg.starts_with('-') => return Err(HELP.into()),
            _ => break,
        }
    }
    let files = args.collect::<Vec<_>>();
    if files.is_empty() || (files[0] == "--stream" && (plain || files.len() != 2)) {
        return Err(HELP.into());
    }
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let dir = dir.unwrap_or_else(|| {
        let beside = exe.with_file_name("models");
        if beside.is_dir() {
            beside
        } else {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models")
        }
    });
    let mut models =
        Models::load_file(dir.join("vi.tzf"), dir.join("silero_vad.onnx")).map_err(|e| {
            format!(
                "{}: {e}. Run python3 setup.py or use --models DIR.",
                dir.display()
            )
        })?;
    if device != "cpu" {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
        device::install(&mut models, &dir, device == "ane")?;
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate")))]
        return Err("Metal and ANE require Apple Silicon and the accelerate feature".into());
    }
    models.set_threads(threads);
    let beam = if fast { 1 } else { tinyasr::DEFAULT_BEAM };
    if files[0] == "--stream" {
        let rate = files[1].parse().map_err(|_| HELP)?;
        return live::stream(std::io::stdin().lock(), &models, rate, fast);
    }
    for path in files {
        let file = File::open(&path).map_err(|e| format!("{path}: {e}"))?;
        let words = audio::transcribe(BufReader::new(file), &models, beam)?;
        if plain {
            println!("{}", text(&words));
            continue;
        }
        let mut result = transcript(&words);
        result["file"] = json!(path);
        println!("{result}");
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
