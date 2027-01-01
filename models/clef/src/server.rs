//! `/v1/systemone` on 127.0.0.1, for programs that do not embed the engine.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

use clef::{Clef, Error, MODEL_NAME, Options};
use serde_json::{Value, json};

/// Request bodies carry images as base64.
const MAX_BODY: usize = 32 << 20;
const MAX_HEADERS: u64 = 16 << 10;

fn failure(status: u16, message: &str) -> (u16, Value) {
    (status, json!({"error": {"message": message}}))
}

/// `(method, path, body)`, refusing what was not addressed to this machine: a web page can
/// point its own name at 127.0.0.1 to read the answers.
fn read_request(stream: &TcpStream) -> Result<(String, String, Vec<u8>), (u16, Value)> {
    let bad = |_| failure(400, "malformed request");
    let mut reader = BufReader::new(stream);
    let mut head = (&mut reader).take(MAX_HEADERS);
    let mut line = String::new();
    head.read_line(&mut line).map_err(bad)?;
    let mut words = line.split_whitespace().map(str::to_owned);
    let (method, path) = (
        words.next().unwrap_or_default(),
        words.next().unwrap_or_default(),
    );
    let (mut length, mut local) = (0_usize, false);
    loop {
        line.clear();
        if head.read_line(&mut line).map_err(bad)? == 0 {
            return Err(failure(400, "malformed request"));
        }
        let Some((name, value)) = line.trim_end().split_once(':') else {
            if line.trim_end().is_empty() {
                break;
            }
            continue;
        };
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            length = value
                .parse()
                .map_err(|_| failure(400, "invalid content-length"))?;
        } else if name.eq_ignore_ascii_case("host") {
            let host = value.rsplit_once(':').map_or(value, |(host, _)| host);
            local = host == "127.0.0.1" || host == "localhost";
        }
    }
    if !local {
        return Err(failure(
            403,
            "only requests to 127.0.0.1 or localhost are answered",
        ));
    }
    if length > MAX_BODY {
        return Err(failure(413, "request body too large"));
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).map_err(bad)?;
    Ok((method, path, body))
}

fn serve(mut stream: TcpStream, clef: &Clef) {
    let timeout = Some(Duration::from_secs(30));
    if stream.set_read_timeout(timeout).is_err() || stream.set_write_timeout(timeout).is_err() {
        return;
    }
    let answer = |answered: Result<Value, Error>| match answered {
        Ok(reply) => (200, reply),
        Err(e) => {
            let status = match e {
                Error::Request(_) => 400,
                Error::Engine(_) => 500,
                Error::Stopped => 503,
            };
            failure(status, &e.to_string())
        }
    };
    let (status, reply) = match read_request(&stream) {
        Err(refused) => refused,
        Ok((method, path, body)) => match (method.as_str(), path.as_str()) {
            ("GET", "/health") => (200, json!({"status": "ok"})),
            ("GET", "/v1/models") => (
                200,
                json!({"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]}),
            ),
            ("POST", "/v1/systemone") => answer(clef.ask_json(body)),
            ("POST", "/v1/cache/clear") => answer(clef.forget().map(|()| json!({"status": "ok"}))),
            _ => failure(404, "unknown endpoint; use POST /v1/systemone"),
        },
    };
    let text = reply.to_string();
    // The client may be gone already; there is nothing to do about it.
    let _ = write!(
        stream,
        "HTTP/1.1 {status} -\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    );
}

/// Load the model in `dir` and serve it on `127.0.0.1:port` until the process is stopped.
/// `bound` is told the address once the model is ready.
pub fn run(
    dir: PathBuf,
    port: u16,
    options: Options,
    bound: impl FnOnce(std::net::SocketAddr),
) -> Result<(), String> {
    let listener =
        TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("port {port}: {e}"))?;
    let clef = Clef::open_with(dir, options).map_err(|e| e.to_string())?;
    bound(listener.local_addr().map_err(|e| e.to_string())?);
    for stream in listener.incoming().flatten() {
        let clef = clef.clone();
        std::thread::spawn(move || serve(stream, &clef));
    }
    Ok(())
}
