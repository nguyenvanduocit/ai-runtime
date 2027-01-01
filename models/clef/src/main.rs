mod server;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str =
    "usage: clef MODEL_DIR [PORT]   (default port 8914; CLEF_THREADS sets the CPU threads)";

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let Some(dir) = args.next().map(PathBuf::from) else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };
    let port = match args.next() {
        None => 8914,
        Some(text) => match text.to_str().and_then(|t| t.parse().ok()) {
            Some(port) => port,
            None => {
                eprintln!("{USAGE}");
                return ExitCode::FAILURE;
            }
        },
    };
    let mut options = clef::Options::default();
    if let Some(threads) = std::env::var("CLEF_THREADS")
        .ok()
        .and_then(|t| t.parse().ok())
    {
        options = options.threads(threads);
    }
    match server::run(dir, port, options, |address| {
        println!("ready on http://{address}/v1/systemone")
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
