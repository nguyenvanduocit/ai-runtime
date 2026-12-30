use serde_json::json;
use std::{
    io::{Write, stdout},
    path::PathBuf,
    process::ExitCode,
    time::Instant,
};
use vieneu_cuda::{Engine, RATE, server, wav};

const HELP: &str =
    "Usage: vieneu-cuda [-v VOICE] [--seed N] [--profile] [--stdout-f32 | -o FILE.wav] TEXT...
       vieneu-cuda --voices
       vieneu-cuda --serve [-v VOICE] [--port N]
       vieneu-cuda --say [--urgent] [-v VOICE] [--port N] TEXT...
       vieneu-cuda --skip | --clear | --status | --stop [--port N]
Each TEXT is one request to the same loaded model. With several, FILE gets a number.
--stdout-f32 streams mono 48 kHz little-endian float32.
--serve keeps the model loaded and reads aloud the lines that --say sends.
VIENEU_MODELS replaces the models folder.";

struct Options {
    voice: Option<String>,
    seed: u32,
    profile: bool,
    stream: bool,
    list: bool,
    serve: bool,
    say: bool,
    urgent: bool,
    command: Option<String>,
    port: u16,
    output: PathBuf,
    texts: Vec<String>,
}

fn options() -> Result<Options, String> {
    let mut o = Options {
        voice: None,
        seed: 42,
        profile: false,
        stream: false,
        list: false,
        serve: false,
        say: false,
        urgent: false,
        command: None,
        port: server::PORT,
        output: "sample.wav".into(),
        texts: Vec::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(HELP);
        match a.as_str() {
            "-v" | "--voice" => o.voice = Some(value()?),
            "--seed" => o.seed = value()?.parse().map_err(|e| format!("--seed: {e}"))?,
            "-o" | "--output" => o.output = value()?.into(),
            "--profile" => o.profile = true,
            "--stdout-f32" => o.stream = true,
            "--voices" => o.list = true,
            "--serve" => o.serve = true,
            "--say" => o.say = true,
            "--urgent" => o.urgent = true,
            "--port" => o.port = value()?.parse().map_err(|e| format!("--port: {e}"))?,
            "--skip" | "--clear" | "--status" | "--stop" => o.command = Some(a[2..].to_owned()),
            _ if a.starts_with('-') => return Err(HELP.into()),
            _ => o.texts.push(a),
        }
    }
    let needs_text = !(o.list || o.serve || o.command.is_some());
    if o.texts.is_empty() == needs_text {
        Err(HELP.into())
    } else {
        Ok(o)
    }
}

fn run() -> Result<(), String> {
    let o = options()?;
    if let Some(command) = &o.command {
        println!("{}", server::request(o.port, &json!({"command": command}))?);
        return Ok(());
    }
    if o.say {
        for text in &o.texts {
            // The server has its own default voice.
            let line = json!({"text": text, "urgent": o.urgent, "voice": o.voice});
            println!("{}", server::request(o.port, &line)?);
        }
        return Ok(());
    }
    let models = std::env::var_os("VIENEU_MODELS").map_or_else(
        || concat!(env!("CARGO_MANIFEST_DIR"), "/../models").into(),
        PathBuf::from,
    );
    let voice = o.voice.as_deref().unwrap_or("Hải Đăng");
    if o.serve {
        return server::serve(&models, o.port, voice);
    }
    let begin = Instant::now();
    let mut engine = Engine::open(&models)?;
    if o.list {
        engine.voices().for_each(|v| println!("{v}"));
        return Ok(());
    }
    if o.profile {
        eprintln!("load {:.0} ms", begin.elapsed().as_secs_f64() * 1e3);
    }
    for (i, text) in o.texts.iter().enumerate() {
        let begin = Instant::now();
        let mut first = None;
        let mut samples = 0;
        let mut data = Vec::new();
        engine.speak(text, voice, o.seed, |block| {
            first.get_or_insert_with(|| begin.elapsed());
            samples += block.len();
            if o.stream {
                let bytes: Vec<u8> = block.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut out = stdout().lock();
                return out
                    .write_all(&bytes)
                    .and_then(|()| out.flush())
                    .map_err(|e| e.to_string());
            }
            wav::pcm(block, &mut data);
            Ok(())
        })?;
        if o.profile {
            let total = begin.elapsed().as_secs_f64();
            let audio = samples as f64 / f64::from(RATE);
            eprintln!(
                "first {:.0} ms, total {:.0} ms, audio {:.2} s, {:.1}x real time",
                first.unwrap_or_default().as_secs_f64() * 1e3,
                total * 1e3,
                audio,
                audio / total
            );
        }
        if !o.stream {
            let mut path = o.output.clone();
            if o.texts.len() > 1 {
                let stem = path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                path.set_file_name(format!("{stem}-{}.wav", i + 1));
            }
            wav::save(&path, RATE, &data).map_err(|e| format!("{}: {e}", path.display()))?;
            println!("{}", path.display());
        }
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
