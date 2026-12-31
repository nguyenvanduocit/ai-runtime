use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::clef::{self, JointHead};
use crate::vision::{self, PromptMultimodal, VisionEncoder};
use crate::{Checkpoint, Error, Reply, Request};

#[derive(PartialEq)]
enum Input {
    Json(Vec<u8>),
    Typed(Request),
}

enum Job {
    Ask(Input, mpsc::Sender<Result<Value, Error>>),
    Forget(mpsc::Sender<()>),
}

/// The Metal code keeps one model for the whole process.
static OPEN: AtomicBool = AtomicBool::new(false);

struct Opened;
impl Opened {
    fn claim() -> Result<Self, Error> {
        if OPEN.swap(true, Ordering::AcqRel) {
            return Err(Error::Engine(
                "Clef is already open in this program; clone that handle".into(),
            ));
        }
        Ok(Self)
    }
}
impl Drop for Opened {
    fn drop(&mut self) {
        OPEN.store(false, Ordering::Release);
    }
}

/// The loaded model. Clones share it, also from several threads. It is freed with the last clone.
#[derive(Clone)]
pub struct Clef(Arc<Worker>);

/// The thread that owns the model.
struct Worker {
    jobs: Option<mpsc::Sender<Job>>,
    thread: Option<JoinHandle<()>>,
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Clef {
    /// Loads the model from the folder with the checkpoint. A program has one open at a time.
    pub fn open(models: impl AsRef<Path>) -> Result<Self, Error> {
        #[cfg(target_os = "macos")]
        if !crate::supported() {
            return Err(Error::Engine(
                "Clef needs a Mac with an M4 chip or later".into(),
            ));
        }
        let opened = Opened::claim()?;
        let dir = models.as_ref().to_owned();
        let (jobs, inbox) = mpsc::channel();
        let (ready, loaded) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("clef".into())
            .spawn(move || {
                // Released after the model.
                let _opened = opened;
                engine(&dir, &ready, inbox);
            })
            .map_err(|e| Error::Engine(e.to_string()))?;
        let worker = Worker {
            jobs: Some(jobs),
            thread: Some(thread),
        };
        loaded
            .recv()
            .map_err(|_| Error::Stopped)?
            .map_err(Error::Engine)?;
        Ok(Self(Arc::new(worker)))
    }

    /// Answers all questions of a request at once. Requests wait for each other.
    pub fn ask(&self, request: &Request) -> Result<Reply, Error> {
        let reply = self.input(Input::Typed(request.clone()))?;
        Reply::new(&reply).ok_or(Error::Engine("the engine's reply is incomplete".into()))
    }

    /// Answers a request in the JSON form of `/v1/systemone`, which the server also takes.
    pub fn ask_json(&self, request: impl Into<Vec<u8>>) -> Result<Value, Error> {
        self.input(Input::Json(request.into()))
    }

    /// Drops what is kept of earlier requests to answer similar ones faster.
    pub fn forget(&self) -> Result<(), Error> {
        self.send(Job::Forget)
    }

    fn input(&self, input: Input) -> Result<Value, Error> {
        self.send(|reply| Job::Ask(input, reply))?
    }

    fn send<T>(&self, job: impl FnOnce(mpsc::Sender<T>) -> Job) -> Result<T, Error> {
        let (reply, answer) = mpsc::channel();
        let jobs = self.0.jobs.as_ref().ok_or(Error::Stopped)?;
        jobs.send(job(reply)).map_err(|_| Error::Stopped)?;
        answer.recv().map_err(|_| Error::Stopped)
    }
}

fn answer<'a>(
    head: &JointHead,
    model: &'a Checkpoint,
    tokenizer: &Tokenizer,
    vision: &mut VisionEncoder,
    memo: &mut Option<clef::Memo<'a>>,
    input: &Input,
) -> Result<Value, Error> {
    let started = Instant::now();
    let prepared = (|| {
        let request = match input {
            Input::Json(body) => clef::Request::parse(body)?,
            Input::Typed(request) => request.prepare()?,
        };
        let (mut media, mut spans) = (Vec::new(), Vec::new());
        for image in &request.images {
            let mut span = vision.encode(model, image)?;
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
        Ok((request, encoded, multimodal))
    })();
    let (request, encoded, multimodal) = prepared.map_err(Error::Request)?;
    let mut reply =
        clef::decide(head, model, &request, &encoded, multimodal, memo).map_err(Error::Engine)?;
    reply["usage"]["latency_ms"] =
        json!((started.elapsed().as_secs_f64() * 10_000.0).round() / 10.0);
    Ok(reply)
}

/// Load the model, then answer jobs until every sender is gone.
fn engine(dir: &Path, ready: &mpsc::Sender<Result<(), String>>, jobs: mpsc::Receiver<Job>) {
    let loaded = (|| {
        let head = JointHead::load(dir)?;
        // SAFETY: the model files are not modified while the engine runs.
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
            let _ = ready.send(Err(e)); // the caller reports it
            return;
        }
    };
    let mut vision = VisionEncoder::default();
    let mut memo = None;
    // The last request answered and its reply: asking the same again needs no GPU.
    let mut last: Option<(Input, Value)> = None;
    if ready.send(Ok(())).is_err() {
        return;
    }
    for job in jobs {
        // A send fails only when the caller has gone; there is nobody to tell.
        match job {
            Job::Ask(input, reply) => {
                let answered = match &last {
                    Some((asked, answered)) if *asked == input => Ok(answered.clone()),
                    _ => {
                        let answered =
                            answer(&head, &model, &tokenizer, &mut vision, &mut memo, &input);
                        last = answered.as_ref().ok().map(|answered| {
                            let mut again = answered.clone();
                            again["usage"]["cached_tokens"] =
                                again["usage"]["input_tokens"].clone();
                            again["usage"]["latency_ms"] = json!(0.0);
                            (input, again)
                        });
                        answered
                    }
                };
                let _ = reply.send(answered);
            }
            Job::Forget(reply) => {
                memo = None;
                last = None;
                let _ = reply.send(());
            }
        }
    }
}
