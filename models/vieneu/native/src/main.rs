mod output;
#[cfg(unix)]
mod resident;
#[cfg(not(unix))]
#[path = "no_resident.rs"]
mod resident;
use output::Air;
use serde_json::{Value, json};
use std::{
    env,
    io::{self, BufRead, Write},
    path::PathBuf,
};
use vieneu::{Config, Options, VieNeu, pcm16};

/// Relative to the VieNeu folder, where `run` starts.
const MODELS: &str = "models";
/// The PCM of the longest block.
const BLOCK: usize = 2 * vieneu::MAX_BLOCK;
const HELP: &str =
    "Usage: ./speak [-v VOICE] [--seed N] [--air | --stdout-f32 | -o FILE.wav] [TEXT]
  ./speak --stdout-f32 TEXT   Stream mono 48 kHz little-endian float32 to stdout
  ./speak --air -v 'Hải Đăng'   Read one line at a time until EOF
  ./speak --start | --status | --stop | --voices
  ./speak --no-speculate TEXT   Disable verified draft tokens
  ./speak --profile TEXT        Print the time spent in each stage to stderr
  ./speak --reference TEXT      Original Python/ONNX path
  ./speak --portable TEXT       Portable Python/Rust path
  ./speak --models FOLDER TEXT  Use this folder instead of models/ here
  ./speak --threads N TEXT      Threads for the arithmetic when it runs on the CPU alone";
/// Returns the stage times if the options ask for them.
fn speak(
    engine: &VieNeu,
    text: &str,
    options: &Options,
    mut emit: impl FnMut(&[f32]) -> io::Result<()>,
) -> io::Result<Option<Value>> {
    let mut speech = engine.stream(text, options).map_err(io::Error::other)?;
    for block in speech.by_ref() {
        emit(&block.map_err(io::Error::other)?)?;
    }
    Ok(speech.report().cloned())
}
fn arg(it: &mut impl Iterator<Item = String>) -> io::Result<String> {
    it.next().ok_or_else(|| io::Error::other(HELP))
}
/// The VieNeu folder, three levels above the executable's.
fn home() -> Option<PathBuf> {
    let home = env::current_exe()
        .ok()?
        .parent()?
        .ancestors()
        .nth(3)?
        .to_owned();
    home.join(MODELS).is_dir().then_some(home)
}
/// What the command asks for besides speaking.
enum Action {
    Speak,
    Voices,
    CompileAne,
    Serve,
    Start,
    Status,
    Stop,
}
fn run() -> io::Result<()> {
    let cwd = env::current_dir()?;
    if let Some(home) = home() {
        env::set_current_dir(home)?;
    }
    let mut args = env::args().skip(1);
    let mut action = Action::Speak;
    let mut models = None::<PathBuf>;
    let mut threads = None::<usize>;
    let mut text = None;
    let mut voice = String::from("Mai Anh");
    let mut seed = 42u32;
    let mut air = false;
    let mut stdout_f32 = false;
    let mut speculate = true;
    let mut profiled = false;
    let mut path = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--voices" => action = Action::Voices,
            "--compile-ane" => action = Action::CompileAne,
            "--serve" => action = Action::Serve,
            "--start" => action = Action::Start,
            "--status" => action = Action::Status,
            "--stop" => action = Action::Stop,
            "--models" => models = Some(cwd.join(arg(&mut args)?)),
            "--threads" => threads = Some(arg(&mut args)?.parse().map_err(io::Error::other)?),
            "--air" => air = true,
            "--stdout-f32" => stdout_f32 = true,
            "--" if text.is_none() => {
                text = Some(arg(&mut args)?);
                if args.next().is_some() {
                    return Err(io::Error::other(HELP));
                }
                break;
            }
            "--no-speculate" => speculate = false,
            "--profile" => profiled = true,
            "-o" | "--output" => path = Some(PathBuf::from(arg(&mut args)?)),
            "-v" | "--voice" => voice = arg(&mut args)?,
            "--seed" => seed = arg(&mut args)?.parse().map_err(io::Error::other)?,
            _ if text.is_none() && !a.starts_with('-') => text = Some(a),
            _ => return Err(io::Error::other(HELP)),
        }
    }
    // A folder or a number of threads given by name asks for an engine of its own, not the one
    // the resident process holds.
    let asked = models.is_some() || threads.is_some();
    let threads = threads.unwrap_or(0);
    let models = models.unwrap_or_else(|| PathBuf::from(MODELS));
    // The rest only read a file or talk to the socket. These compile and run code for an M4.
    if !matches!(action, Action::Voices | Action::Status | Action::Stop) && !vieneu::supported() {
        return Err(io::Error::other(
            "VieNeu needs a Mac with an M4 chip or later",
        ));
    }
    match action {
        Action::Speak => {}
        Action::Voices => {
            for v in vieneu::voices(&models).map_err(io::Error::other)? {
                println!("{v}")
            }
            return Ok(());
        }
        Action::CompileAne => {
            return if vieneu::compile_core_ml(&models) {
                Ok(())
            } else {
                Err(io::Error::other("Core ML compilation failed"))
            };
        }
        Action::Serve => return resident::serve(&models, threads),
        Action::Start => return resident::start(&models, threads, asked),
        Action::Status => {
            println!(
                "{}",
                if resident::running() {
                    "running"
                } else {
                    "stopped"
                }
            );
            return Ok(());
        }
        Action::Stop => {
            if resident::running() {
                resident::request(&json!({"command":"stop"}), |_| Ok(()))?;
            }
            println!("stopped");
            return Ok(());
        }
    }
    if (air || stdout_f32) && path.is_some()
        || air && stdout_f32
        || !air && text.is_none()
        || text.as_ref().is_some_and(|t| t.trim().is_empty())
    {
        return Err(io::Error::other(HELP));
    }
    let engine = if !asked && resident::running() {
        None
    } else {
        Some(VieNeu::open_with(&models, Config { threads }).map_err(io::Error::other)?)
    };
    let options = Options {
        voice,
        seed,
        speculate,
        profile: profiled,
    };
    let mut samples = Vec::with_capacity(BLOCK);
    let mut say = |line: &str,
                   emit: &mut (dyn FnMut(&[u8]) -> io::Result<()> + Send)|
     -> io::Result<()> {
        if let Some(e) = &engine {
            let report = speak(e, line, &options, |x| {
                samples.clear();
                pcm16(x, &mut samples);
                emit(&samples)
            })?;
            if let Some(report) = report {
                eprintln!("{report}");
            }
            Ok(())
        } else {
            resident::request(
                &json!({"command":"speak","voice":options.voice,"seed":seed,"text":line,"speculate":speculate,"profile":profiled}),
                emit,
            )
        }
    };
    if stdout_f32 {
        // Both resident and single-shot synthesis deliver the same PCM16.
        // Convert one packet at a time to the TinyASR streaming format.
        let mut block = Vec::with_capacity(BLOCK * 2);
        say(text.as_ref().unwrap(), &mut |b| {
            if !b.len().is_multiple_of(2) {
                return Err(io::Error::other("Incomplete PCM sample"));
            }
            block.clear();
            block.extend(
                b.as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|p| (i16::from_le_bytes(*p) as f32 / 32768.).to_le_bytes()),
            );
            let mut out = io::stdout().lock();
            out.write_all(&block)?;
            out.flush()
        })?;
    } else if air {
        if let Some(t) = text {
            let mut player = Air::new()?;
            say(&t, &mut |b| player.send(b))?;
            player.finish()?;
        } else {
            // Keep one tunnel and one SoX process until EOF. Only open it for
            // nonempty input and flush the tail of each line with 120 ms of silence.
            let mut player = None;
            for line in io::stdin().lock().lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                if player.is_none() {
                    player = Some(Air::new()?);
                }
                let a = player.as_mut().unwrap();
                say(&line, &mut |b| a.send(b))?;
                a.send(&[0; 11520])?;
            }
            if let Some(a) = player {
                a.finish()?;
            }
        }
    } else {
        let path = cwd.join(path.unwrap_or_else(|| PathBuf::from("sample.wav")));
        if path
            .extension()
            .is_none_or(|s| !s.eq_ignore_ascii_case("wav"))
        {
            return Err(io::Error::other("Expected a .wav path"));
        }
        output::wav(&path, |out| {
            say(text.as_ref().unwrap(), &mut |b| out.write_all(b))
        })?;
        println!("{}", path.display());
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
