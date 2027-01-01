//! The resident process, which keeps the model loaded and answers over a Unix socket.
use super::speak;
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{self, Read, Write},
    os::unix::{
        fs::{DirBuilderExt, PermissionsExt},
        net::{UnixListener, UnixStream},
        process::CommandExt,
    },
    path::Path,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};
use vieneu::{Config, Options, VieNeu, pcm16};

const DIR: &str = ".runtime";
const SOCKET: &str = ".runtime/voice.sock";
/// A flag and the PCM of the longest block.
const PACKET: usize = 1 + 2 * vieneu::MAX_BLOCK;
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
pub fn request(msg: &Value, mut emit: impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
    let mut s = UnixStream::connect(SOCKET)?;
    packet(&mut s, &serde_json::to_vec(msg)?)?;
    let mut data = Vec::with_capacity(PACKET);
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
pub fn running() -> bool {
    UnixStream::connect(SOCKET).is_ok()
}
pub fn serve(models: &Path, threads: usize) -> io::Result<()> {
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
    let engine = VieNeu::open_with(models, Config { threads }).map_err(io::Error::other)?;
    let listener = UnixListener::bind(SOCKET)?;
    let mut buf = Vec::with_capacity(PACKET);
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
            Some("pid") => {
                let id = std::process::id().to_le_bytes();
                let _ = packet(&mut s, &[&[0u8][..], &id].concat());
                let _ = packet(&mut s, &[]);
            }
            Some("speak") => {
                let options = Options {
                    voice: msg["voice"].as_str().unwrap_or_default().into(),
                    seed: msg["seed"].as_u64().unwrap_or(42) as u32,
                    speculate: msg["speculate"].as_bool().unwrap_or(true),
                    profile: msg["profile"].as_bool().unwrap_or(false),
                };
                let text = msg["text"].as_str().unwrap_or_default();
                let result = speak(&engine, text, &options, |x| {
                    buf.clear();
                    buf.push(0);
                    pcm16(x, &mut buf);
                    packet(&mut s, &buf)
                });
                match result {
                    Err(e) => {
                        let _ = packet(&mut s, &[&[1u8][..], e.to_string().as_bytes()].concat());
                    }
                    Ok(report) => {
                        if let Some(report) = report {
                            let _ = packet(
                                &mut s,
                                &[&[2u8][..], report.to_string().as_bytes()].concat(),
                            );
                        }
                        let _ = packet(&mut s, &[]);
                    }
                }
            }
            _ => {
                let _ = packet(&mut s, &[]);
            }
        }
    }
    Ok(())
}
/// `asked` says that the command named a folder or a number of threads.
pub fn start(models: &Path, threads: usize, asked: bool) -> io::Result<()> {
    if asked && running() {
        return Err(io::Error::other(
            "VieNeu is already running. Stop it with --stop first to use --models or --threads",
        ));
    }
    if !running() {
        let mut p = Command::new(env::current_exe()?)
            .arg("--serve")
            .arg("--models")
            .arg(models)
            .arg("--threads")
            .arg(threads.to_string())
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let end = Instant::now() + Duration::from_secs(60);
        while !running() {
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
        // Another process may have started meanwhile, with its own folder and threads.
        let mut owner = None;
        request(&json!({"command":"pid"}), |id| {
            owner = id.try_into().ok().map(u32::from_le_bytes);
            Ok(())
        })?;
        if asked && owner != Some(p.id()) {
            return Err(io::Error::other(
                "Another VieNeu started first. Stop it with --stop to use --models or --threads",
            ));
        }
    }
    println!("VieNeu ready");
    Ok(())
}
