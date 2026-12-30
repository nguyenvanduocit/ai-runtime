#[cfg(test)]
mod check;
mod codec;
mod draft;
mod engine;
mod math;
mod output;
mod pipeline;
mod profile;
mod transformer;
use engine::Engine;
use output::{Air, pcm};
use profile::Profile;
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{self, BufRead, Read, Write},
    os::unix::{
        fs::{DirBuilderExt, PermissionsExt},
        net::{UnixListener, UnixStream},
        process::CommandExt,
    },
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const DIR: &str = ".runtime";
const SOCKET: &str = ".runtime/voice.sock";
const HELP: &str =
    "Usage: ./speak [-v VOICE] [--seed N] [--air | --stdout-f32 | -o FILE.wav] [TEXT]
  ./speak --stdout-f32 TEXT   Stream mono 48 kHz little-endian float32 to stdout
  ./speak --air -v 'Hải Đăng'   Read one line at a time until EOF
  ./speak --start | --status | --stop | --voices
  ./speak --no-speculate TEXT   Disable verified draft tokens
  ./speak --profile TEXT        Print the time spent in each stage to stderr
  ./speak --reference TEXT      Original Python/ONNX path
  ./speak --portable TEXT       Portable Python/Rust path";

fn packet(w: &mut UnixStream, data: &[u8]) -> io::Result<()> {
    w.write_all(&(data.len() as u32).to_le_bytes())?;
    w.write_all(data)
}
fn receive(r: &mut UnixStream, buf: &mut Vec<u8>) -> io::Result<()> {
    let mut n = [0u8; 4];
    r.read_exact(&mut n)?;
    let len = u32::from_le_bytes(n) as usize;
    if len > 2_000_000 {
        return Err(io::Error::other("Packet too large"));
    }
    buf.resize(len, 0);
    r.read_exact(buf)
}
fn request(msg: &Value, mut emit: impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
    let mut s = UnixStream::connect(SOCKET)?;
    packet(&mut s, &serde_json::to_vec(msg)?)?;
    let mut data = Vec::with_capacity(1 + 2 * codec::SAMPLES);
    loop {
        receive(&mut s, &mut data)?;
        if data.is_empty() {
            return Ok(());
        }
        if data[0] == 1 {
            return Err(io::Error::other(
                String::from_utf8_lossy(&data[1..]).to_string(),
            ));
        }
        // Stage times follow the audio, and only when the request asks for them.
        if data[0] == 2 {
            eprintln!("{}", String::from_utf8_lossy(&data[1..]));
            continue;
        }
        emit(&data[1..])?;
    }
}
fn resident() -> bool {
    UnixStream::connect(SOCKET).is_ok()
}
fn load(w: &math::Weights) -> Engine<'_> {
    thread::scope(|scope| {
        scope.spawn(|| {
            if !math::metal() {
                eprintln!("Metal unavailable, using NEON");
            }
        });
        scope.spawn(|| {
            if env::var_os("VIENEU_NO_ANE").is_none() && !codec::coreml(false) {
                eprintln!("Core ML unavailable, using Accelerate for MOSS");
            }
        });
        // Scoped threads join before the engine can submit any inference work.
        Engine::new(w)
    })
}
fn serve() -> io::Result<()> {
    if !Path::new(DIR).exists() {
        fs::DirBuilder::new().mode(0o700).create(DIR)?;
    }
    let meta = fs::symlink_metadata(DIR)?;
    if !meta.is_dir() || meta.permissions().mode() & 0o077 != 0 {
        return Err(io::Error::other("Expected a private .runtime directory"));
    }
    let lock = fs::File::create(format!("{DIR}/voice.lock"))?;
    lock.try_lock().map_err(io::Error::other)?;
    if Path::new(SOCKET).exists() {
        fs::remove_file(SOCKET)?;
    }
    let w = math::Weights::open();
    let engine = load(&w);
    let listener = UnixListener::bind(SOCKET)?;
    let mut buf = Vec::with_capacity(1 + 2 * codec::SAMPLES);
    let mut data = Vec::new();
    for connection in listener.incoming() {
        // macOS can return EINVAL when a readiness probe disconnects before
        // accept or setsockopt. A broken client must not stop the resident process.
        let mut s = match connection {
            Ok(s) => s,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::Interrupted
                        | io::ErrorKind::InvalidInput
                ) =>
            {
                continue;
            }
            Err(e) => return Err(e),
        };
        if s.set_read_timeout(Some(Duration::from_secs(10))).is_err()
            || s.set_write_timeout(Some(Duration::from_secs(30))).is_err()
        {
            continue;
        }
        if receive(&mut s, &mut data).is_err() {
            continue;
        }
        let Ok(msg) = serde_json::from_slice::<Value>(&data) else {
            continue;
        };
        match msg["command"].as_str() {
            Some("stop") => {
                fs::remove_file(SOCKET)?;
                let _ = packet(&mut s, &[]);
                break;
            }
            Some("speak") => {
                let profile = Profile::new(msg["profile"].as_bool().unwrap_or(false));
                let result = engine.speak(
                    msg["text"].as_str().unwrap_or_default(),
                    msg["voice"].as_str().unwrap_or_default(),
                    msg["seed"].as_u64().unwrap_or(42) as u32,
                    msg["speculate"].as_bool().unwrap_or(true),
                    &profile,
                    |x| {
                        buf.clear();
                        buf.push(0);
                        pcm(x, &mut buf);
                        packet(&mut s, &buf)
                    },
                );
                if let Err(e) = result {
                    let _ = packet(&mut s, &[&[1u8][..], e.to_string().as_bytes()].concat());
                } else {
                    if let Some(report) = profile.report() {
                        let _ = packet(
                            &mut s,
                            &[&[2u8][..], report.to_string().as_bytes()].concat(),
                        );
                    }
                    let _ = packet(&mut s, &[]);
                }
            }
            _ => {
                let _ = packet(&mut s, &[]);
            }
        }
    }
    Ok(())
}
fn start() -> io::Result<()> {
    if !resident() {
        let mut p = Command::new(env::current_exe()?)
            .arg("--serve")
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let end = Instant::now() + Duration::from_secs(60);
        while !resident() {
            if p.try_wait()?.is_some() {
                return Err(io::Error::other(
                    "Startup failed. Run ./speak --serve for details",
                ));
            }
            if Instant::now() > end {
                let _ = p.kill();
                let _ = p.wait();
                return Err(io::Error::other("Startup timeout"));
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
    println!("VieNeu ready");
    Ok(())
}
fn arg(it: &mut impl Iterator<Item = String>) -> io::Result<String> {
    it.next().ok_or_else(|| io::Error::other(HELP))
}
fn run() -> io::Result<()> {
    let cwd = env::current_dir()?;
    let root = env::current_exe()?
        .parent()
        .unwrap()
        .ancestors()
        .nth(3)
        .unwrap()
        .to_owned();
    env::set_current_dir(root)?;
    if !math::supported() {
        return Err(io::Error::other(
            "VieNeu needs a Mac with an M4 chip or later",
        ));
    }
    let mut args = env::args().skip(1);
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
            "--voices" => {
                let w = math::Weights::open();
                let j: Value = serde_json::from_slice(w.get("voices"))?;
                for v in j.as_object().unwrap().keys() {
                    println!("{v}")
                }
                return Ok(());
            }
            "--compile-ane" => {
                return if codec::coreml(true) {
                    Ok(())
                } else {
                    Err(io::Error::other("Core ML compilation failed"))
                };
            }
            "--serve" => return serve(),
            "--start" => return start(),
            "--status" => {
                println!("{}", if resident() { "running" } else { "stopped" });
                return Ok(());
            }
            "--stop" => {
                if resident() {
                    request(&json!({"command":"stop"}), |_| Ok(()))?;
                }
                println!("stopped");
                return Ok(());
            }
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
    if (air || stdout_f32) && path.is_some()
        || air && stdout_f32
        || !air && text.is_none()
        || text.as_ref().is_some_and(|t| t.trim().is_empty())
    {
        return Err(io::Error::other(HELP));
    }
    let w = if resident() {
        None
    } else {
        Some(math::Weights::open())
    };
    let engine = w.as_ref().map(load);
    let mut samples = Vec::with_capacity(2 * codec::SAMPLES);
    let mut say = |line: &str,
                   emit: &mut (dyn FnMut(&[u8]) -> io::Result<()> + Send)|
     -> io::Result<()> {
        if let Some(e) = &engine {
            let profile = Profile::new(profiled);
            e.speak(line, &voice, seed, speculate, &profile, |x| {
                samples.clear();
                pcm(x, &mut samples);
                emit(&samples)
            })?;
            if let Some(report) = profile.report() {
                eprintln!("{report}");
            }
            Ok(())
        } else {
            request(
                &json!({"command":"speak","voice":voice,"seed":seed,"text":line,"speculate":speculate,"profile":profiled}),
                emit,
            )
        }
    };
    if stdout_f32 {
        // Both resident and single-shot synthesis deliver the same PCM16.
        // Convert one packet at a time to the TinyASR streaming format.
        let mut block = Vec::with_capacity(codec::SAMPLES * 4);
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
