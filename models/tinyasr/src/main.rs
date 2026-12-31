mod stream;
mod wav_queue;

use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
    process::ExitCode,
};
use tinyasr_vi::{Device, Offload, Options, TinyAsr, Transcript, Word, text};

const HELP: &str = "clef-asr [--device cpu|metal|ane|gpu|hybrid|cuda] [--offload none|vad|decoder|both] [--threads N] [--fast] [--no-retry] [--text] [--models DIR] [--batch | [--final-only] --stream 16000|48000 | FILE.wav ...]";

fn transcript(words: &[Word]) -> Value {
    let seconds = |v: f32| (v as f64 * 1000.).round() / 1000.;
    let timed: Vec<_> = words
        .iter()
        .map(|w| json!({"word":w.text, "start":seconds(w.start), "end":seconds(w.end)}))
        .collect();
    json!({"text":text(words),"words":timed,"language":"vi"})
}

fn run() -> Result<(), String> {
    if !tinyasr_vi::supported() {
        return Err("TinyASR needs a Mac with an M4 chip or later".into());
    }
    tinyasr_vi::verbose();
    let mut device = String::from("cpu");
    let mut speech_mode = String::from("none");
    let mut threads = None;
    let mut fast = false;
    let mut retry = true;
    let mut plain = false;
    let mut final_only = false;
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
    let offload = matches!(device.as_str(), "gpu" | "hybrid" | "cuda");
    let multi_wav = offload && speech_mode == "none" && files.len() > 1 && files[0] != "--stream";
    let threads = threads.unwrap_or_else(|| {
        let available = tinyasr_vi::default_threads();
        if multi_wav {
            available.min(3)
        } else if offload {
            available.min(2)
        } else {
            available
        }
    });
    // The TinyASR pool counts its caller and shares its helpers across sessions.
    let jobs = if multi_wav {
        threads.min(3).min(files.len())
    } else {
        1
    };
    let options = Options {
        device: match device.as_str() {
            "metal" => Device::Metal,
            "ane" => Device::NeuralEngine,
            "gpu" => Device::Gpu,
            "hybrid" => Device::Hybrid,
            // CUDA replaces stages of the CPU engine below.
            _ => Device::Cpu,
        },
        offload: match speech_mode.as_str() {
            "vad" => Offload::Vad,
            "decoder" => Offload::Decoder,
            "both" => Offload::Both,
            _ => Offload::None,
        },
        threads: Some(threads - (jobs - 1)),
        fast,
        retry,
    };
    if device == "cuda" && options.offload != Offload::None {
        return Err("--device cuda takes no --offload".into());
    }
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut asr = TinyAsr::open_with(&dir, &options)
        .map_err(|e| format!("{e}. Run python3 setup.py or use --models DIR."))?;
    if device == "cuda" {
        #[cfg(feature = "cuda")]
        tinyasr_cuda::install(asr.models_mut(), &dir.join("vi.tzf"))?;
        #[cfg(not(feature = "cuda"))]
        return Err("CUDA needs the Windows build in cuda/".into());
    }
    if files[0] == "--stream" {
        let rate = files[1].parse().map_err(|_| HELP)?;
        return stream::stream(std::io::stdin().lock(), &asr, rate, final_only);
    }
    let recognize = |path: &str| {
        let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        asr.transcribe_wav(BufReader::new(file))
            .map_err(|e| e.to_string())
    };
    let result = |path: &str, found: &Transcript| {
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
