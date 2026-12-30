//! `/v1/systemone` on 127.0.0.1. One engine thread owns the model and answers in turn.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::Checkpoint;
use crate::clef::{self, JointHead};
use crate::vision::{self, PromptMultimodal, VisionEncoder};

/// What clients and the menu bar app know the model by.
const MODEL_NAME: &str = "clef-flash";
/// Request bodies carry images as base64.
const MAX_BODY: usize = 32 << 20;
const MAX_HEADERS: u64 = 16 << 10;

enum Job {
    Decide(Vec<u8>, mpsc::Sender<(u16, Value)>),
    Forget(mpsc::Sender<(u16, Value)>),
}

fn failure(status: u16, message: &str) -> (u16, Value) {
    (status, json!({"error": {"message": message}}))
}

/// The status and body of the reply to one `/v1/systemone` request.
fn answer<'a>(
    head: &JointHead,
    model: &'a Checkpoint,
    tokenizer: &Tokenizer,
    vision: &mut VisionEncoder,
    memo: &mut Option<clef::Memo<'a>>,
    body: &[u8],
) -> (u16, Value) {
    let started = Instant::now();
    // What is wrong with the request is a 400; what goes wrong running it is a 500.
    let prepared = (|| {
        let request = clef::Request::parse(body)?;
        let (mut media, mut spans) = (Vec::new(), Vec::new());
        for image in &request.images {
            let mut span = vision.encode(model, &image_bytes(image)?)?;
            media.push(vision::VISION_START_TOKEN);
            span.start = media.len();
            media.resize(media.len() + span.n_tokens(), vision::IMAGE_TOKEN);
            media.push(vision::VISION_END_TOKEN);
            spans.push(span);
        }
        if !spans.is_empty() {
            let newline = tokenizer
                .encode("\n", false)
                .map_err(|e| format!("tokenizer: {e}"))?;
            media.extend_from_slice(newline.get_ids());
        }
        let encoded = clef::encode(tokenizer, &request, &media)?;
        let multimodal = (!spans.is_empty()).then(|| {
            for span in &mut spans {
                span.start += encoded.media_offset;
            }
            Arc::new(PromptMultimodal::build(encoded.ids.len(), spans))
        });
        Ok::<_, String>((request, encoded, multimodal))
    })();
    let (request, encoded, multimodal) = match prepared {
        Ok(prepared) => prepared,
        Err(e) => return failure(400, &e),
    };
    match clef::decide(head, model, &request, &encoded, multimodal, memo) {
        Ok(mut reply) => {
            reply["usage"]["latency_ms"] =
                json!((started.elapsed().as_secs_f64() * 10_000.0).round() / 10.0);
            (200, reply)
        }
        Err(e) => failure(500, &e),
    }
}

/// A data URL or bare base64. Nothing here reads files or fetches URLs, so a leading `/`
/// is base64 (every JPEG starts with `/9j/`), not a path.
fn image_bytes(image: &str) -> Result<Vec<u8>, String> {
    let image = image.trim();
    if ["file://", "http://", "https://"]
        .iter()
        .any(|scheme| image.starts_with(scheme))
    {
        return Err(
            "images must be base64 or a data:image/... URL; files and links are not read".into(),
        );
    }
    let payload = if image.starts_with("data:") {
        image
            .split_once(',')
            .ok_or("malformed data: image URL (missing comma separator)")?
            .1
    } else {
        image
    };
    vision::decode_base64(payload)
}

/// Load the model, then answer jobs until every sender is gone.
fn engine(dir: &Path, ready: mpsc::Sender<Result<(), String>>, jobs: mpsc::Receiver<Job>) {
    let loaded = (|| {
        let head = JointHead::load(dir)?;
        // SAFETY: the model files are not modified while the server runs.
        let model = unsafe { Checkpoint::open(dir) }?;
        #[cfg(not(windows))]
        model.load_projections()?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("tokenizer: {e}"))?;
        Ok::<_, String>((head, model, tokenizer))
    })();
    let (head, model, tokenizer) = match loaded {
        Ok(loaded) => loaded,
        Err(e) => {
            let _ = ready.send(Err(e)); // the caller reports it and exits
            return;
        }
    };
    let mut vision = VisionEncoder::default();
    let mut memo = None;
    // The last request answered and its reply: asking the same again needs no GPU.
    let mut last: Option<(Vec<u8>, Value)> = None;
    if ready.send(Ok(())).is_err() {
        return;
    }
    for job in jobs {
        // A send fails only when the client has gone; there is nobody to tell.
        match job {
            Job::Decide(body, reply) => {
                let answered = match &last {
                    Some((asked, answered)) if *asked == body => (200, answered.clone()),
                    _ => {
                        let (status, answered) =
                            answer(&head, &model, &tokenizer, &mut vision, &mut memo, &body);
                        last = (status == 200).then(|| {
                            let mut again = answered.clone();
                            again["usage"]["cached_tokens"] =
                                again["usage"]["input_tokens"].clone();
                            again["usage"]["latency_ms"] = json!(0.0);
                            (body, again)
                        });
                        (status, answered)
                    }
                };
                let _ = reply.send(answered);
            }
            Job::Forget(reply) => {
                memo = None;
                last = None;
                let _ = reply.send((200, json!({"status": "ok"})));
            }
        }
    }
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

fn serve(mut stream: TcpStream, jobs: &mpsc::Sender<Job>) {
    let timeout = Some(Duration::from_secs(30));
    if stream.set_read_timeout(timeout).is_err() || stream.set_write_timeout(timeout).is_err() {
        return;
    }
    let ask = |job: fn(Vec<u8>, mpsc::Sender<(u16, Value)>) -> Job, body: Vec<u8>| {
        let (reply, answer) = mpsc::channel();
        match jobs.send(job(body, reply)) {
            Ok(()) => answer
                .recv()
                .unwrap_or_else(|_| failure(503, "inference engine stopped")),
            Err(_) => failure(503, "inference engine stopped"),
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
            ("POST", "/v1/systemone") => ask(Job::Decide, body),
            ("POST", "/v1/cache/clear") => ask(|_, reply| Job::Forget(reply), body),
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
    bound: impl FnOnce(std::net::SocketAddr),
) -> Result<(), String> {
    let listener =
        TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("port {port}: {e}"))?;
    let (jobs, inbox) = mpsc::channel();
    let (ready, loaded) = mpsc::channel();
    std::thread::spawn(move || engine(&dir, ready, inbox));
    loaded
        .recv()
        .map_err(|_| "inference engine stopped while loading".to_owned())??;
    bound(listener.local_addr().map_err(|e| e.to_string())?);
    for stream in listener.incoming().flatten() {
        let jobs = jobs.clone();
        std::thread::spawn(move || serve(stream, &jobs));
    }
    Ok(())
}
