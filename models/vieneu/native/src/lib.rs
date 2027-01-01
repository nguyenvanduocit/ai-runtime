//! Vietnamese text to speech inside your program.
//!
//! On a Mac with an M4 chip or later it uses the GPU, the matrix unit and Core ML. On Linux,
//! Windows, Android and iOS it runs on the processor alone.
//!
//! ```no_run
//! use vieneu::{Options, VieNeu};
//!
//! # fn main() -> Result<(), vieneu::Error> {
//! let tts = VieNeu::open("path/to/models")?;
//! let options = Options { voice: "Hải Đăng".into(), ..Options::default() };
//!
//! // Blocks of 48 kHz mono samples, the first one after a few hundredths of a second.
//! for block in tts.stream("Chào bạn, hôm nay bạn thế nào?", &options)? {
//!     let samples: Vec<f32> = block?;
//!     // Hand them to the speaker, a call or a file.
//! }
//! # Ok(())
//! # }
//! ```
//!
//! The model runs on a thread of its own and speaks one text at a time. Others wait in line.
//! There is no server, no other process and no network access.

#[cfg(test)]
mod check;
mod codec;
#[cfg(any(test, not(vn_metal)))]
mod cpu;
mod draft;
mod engine;
mod layout;
mod math;
mod pipeline;
mod profile;
mod transformer;

use engine::Engine;
use profile::Profile;
use serde_json::Value;
use std::{
    fmt, io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, Sender, SyncSender, channel, sync_channel},
    },
    thread::{self, JoinHandle},
};

/// Samples per second. All audio is mono.
pub const SAMPLE_RATE: u32 = 48000;

/// Samples in the longest block, 480 ms. The first block of a sentence is shorter.
pub const MAX_BLOCK: usize = codec::SAMPLES;

/// What went wrong, as text for a log or a person.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    /// For a playback callback that wants to stop with its own message.
    pub fn new(message: impl fmt::Display) -> Self {
        Self(message.to_string())
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<String> for Error {
    fn from(message: String) -> Self {
        Self(message)
    }
}
impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::new(error)
    }
}
fn stopped() -> Error {
    Error::new("the speech engine stopped")
}

/// How to speak a text.
#[derive(Clone, Debug)]
pub struct Options {
    /// One of [`VieNeu::voices`].
    pub voice: String,
    /// The same text, voice and seed give the same samples.
    pub seed: u32,
    #[doc(hidden)]
    pub speculate: bool,
    #[doc(hidden)]
    pub profile: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            voice: "Mai Anh".into(),
            seed: 42,
            speculate: true,
            profile: false,
        }
    }
}

/// Whether the model can run here. A Mac needs an M4 chip or later; [`VieNeu::open`] fails
/// on others. Every 64-bit ARM and x86 processor elsewhere will do.
pub fn supported() -> bool {
    math::supported()
}

/// The voices in the folder `models`, sorted, without loading the model.
pub fn voices(models: impl AsRef<Path>) -> Result<Vec<String>, Error> {
    let weights = math::Weights::open(models.as_ref())?;
    Ok(weights.voices.into_keys().collect())
}

/// Settings for [`VieNeu::open_with`].
#[derive(Clone, Debug, Default)]
pub struct Config {
    /// How many threads share the arithmetic when it runs on the CPU alone. 0, the default,
    /// takes the fast cores of the device, at most four on ARM and eight on x86-64.
    /// Generation and decoding are always two threads, so 1 behaves like 2.
    /// A Mac with Metal ignores it.
    pub threads: usize,
}

/// Appends samples as 16-bit little-endian PCM.
pub fn pcm16(samples: &[f32], out: &mut Vec<u8>) {
    out.extend(
        samples
            .iter()
            .flat_map(|v| ((v * 32768.).floor() as i16).to_le_bytes()),
    );
}

struct Job {
    text: String,
    options: Options,
    cancelled: Arc<AtomicBool>,
    audio: SyncSender<Packet>,
}
enum Packet {
    Audio(Vec<f32>),
    /// Nothing follows. A channel that closes without it means that the engine died.
    End(Result<Option<Value>, Error>),
}

/// The native parts keep one Metal queue and one set of Core ML inputs per process.
static OPEN: AtomicBool = AtomicBool::new(false);
struct Only;
impl Only {
    fn claim() -> Result<Self, Error> {
        if OPEN.swap(true, Ordering::Acquire) {
            return Err(Error::new(
                "VieNeu is already open in this process. Clone the first handle instead",
            ));
        }
        Ok(Self)
    }
}
impl Drop for Only {
    fn drop(&mut self) {
        OPEN.store(false, Ordering::Release);
    }
}

struct Worker {
    jobs: Option<Sender<Job>>,
    thread: Option<JoinHandle<()>>,
    voices: Vec<String>,
}
impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the channel ends the thread, and the join gives the memory back before this returns.
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The loaded model. Clones share it, and it is freed with the last of them.
#[derive(Clone)]
pub struct VieNeu(Arc<Worker>);

impl VieNeu {
    /// Loads the model, which takes a fraction of a second. `models` is the folder that setup
    /// fills: `native.bin`, `sea_g2p.bin`, `int8/tokenizer.json` and, for more speed on a
    /// Mac, `ane/`.
    ///
    /// A process can have one model open at a time. Clone the handle to use it in several places.
    pub fn open(models: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_with(models, Config::default())
    }

    /// [`open`](Self::open) with other settings than the usual ones.
    pub fn open_with(models: impl AsRef<Path>, config: Config) -> Result<Self, Error> {
        if !supported() {
            return Err(Error::new("VieNeu needs a Mac with an M4 chip or later"));
        }
        let only = Only::claim()?;
        let models = models.as_ref().to_owned();
        let (jobs, inbox) = channel();
        let (ready, loaded) = channel();
        let thread = thread::Builder::new()
            .name("vieneu".into())
            .spawn(move || {
                // Freed last, after the model.
                let _only = only;
                work(models, config, &ready, &inbox);
            })?;
        let mut worker = Worker {
            jobs: Some(jobs),
            thread: Some(thread),
            voices: Vec::new(),
        };
        worker.voices = loaded.recv().map_err(|_| stopped())??;
        Ok(Self(Arc::new(worker)))
    }

    /// The names of all voices, sorted.
    pub fn voices(&self) -> &[String] {
        &self.0.voices
    }

    /// Starts to speak and returns the blocks of samples as they are ready. Generation runs
    /// ahead of the reader by one or two seconds. Drop the iterator to stop in the middle.
    pub fn stream(&self, text: &str, options: &Options) -> Result<Speech, Error> {
        if text.trim().is_empty() {
            return Err(Error::new("there is no text to speak"));
        }
        if !self.0.voices.contains(&options.voice) {
            return Err(Error::new(format!("unknown voice {}", options.voice)));
        }
        let (audio, blocks) = sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let job = Job {
            text: text.to_owned(),
            options: options.clone(),
            cancelled: cancelled.clone(),
            audio,
        };
        let jobs = self.0.jobs.as_ref().ok_or_else(stopped)?;
        jobs.send(job).map_err(|_| stopped())?;
        Ok(Speech {
            blocks: Some(blocks),
            cancelled,
            report: None,
            _engine: self.0.clone(),
        })
    }

    /// Speaks `text`, passes each block of samples to `play` on this thread and returns after the
    /// last one. An error from `play` stops the speech.
    pub fn speak(
        &self,
        text: &str,
        options: &Options,
        mut play: impl FnMut(&[f32]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        for block in self.stream(text, options)? {
            play(&block?)?;
        }
        Ok(())
    }
}

/// Speech in progress, from [`VieNeu::stream`].
pub struct Speech {
    /// Empty after the end.
    blocks: Option<Receiver<Packet>>,
    cancelled: Arc<AtomicBool>,
    report: Option<Value>,
    // The worker cannot stop while it waits to send, so the receiver goes first: see `drop`.
    _engine: Arc<Worker>,
}
impl Speech {
    #[doc(hidden)]
    pub fn report(&self) -> Option<&Value> {
        self.report.as_ref()
    }
}
impl Iterator for Speech {
    type Item = Result<Vec<f32>, Error>;
    fn next(&mut self) -> Option<Self::Item> {
        let result = match self.blocks.as_ref()?.recv() {
            Ok(Packet::Audio(block)) => return Some(Ok(block)),
            Ok(Packet::End(result)) => result,
            Err(_) => Err(stopped()),
        };
        self.blocks = None;
        match result {
            Ok(report) => {
                self.report = report;
                None
            }
            Err(e) => Some(Err(e)),
        }
    }
}
impl Drop for Speech {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.blocks = None;
    }
}

/// Compiles the Core ML networks in `models` for this Mac. Part of the setup.
#[doc(hidden)]
pub fn compile_core_ml(models: &Path) -> bool {
    if !supported() {
        return false;
    }
    // It uses the process-wide Core ML parts that a running model uses.
    let Ok(_only) = Only::claim() else {
        return false;
    };
    #[cfg(vn_metal)]
    return codec::coreml(models, true);
    #[cfg(not(vn_metal))]
    {
        let _ = models;
        false
    }
}

/// Loads the model, then speaks one job after another until every handle is gone.
fn work(
    models: PathBuf,
    config: Config,
    ready: &Sender<Result<Vec<String>, Error>>,
    jobs: &Receiver<Job>,
) {
    let weights = match math::Weights::open(&models) {
        Ok(weights) => weights,
        Err(e) => return drop(ready.send(Err(e.into()))),
    };
    #[cfg(not(vn_metal))]
    math::prioritize();
    let compute = math::Compute::new(config.threads);
    let engine = thread::scope(|scope| {
        #[cfg(vn_metal)]
        let _ = engine::spawn(scope, || {
            if !math::metal() {
                eprintln!("Metal unavailable, using the CPU");
            }
        })?;
        #[cfg(vn_metal)]
        let _ = engine::spawn(scope, || {
            if std::env::var_os("VIENEU_NO_ANE").is_some() {
                codec::forget_coreml();
            } else if !codec::coreml(&models, false) {
                eprintln!("Core ML unavailable, using Accelerate for MOSS");
            }
        })?;
        // Scoped threads join before the engine can submit any inference work.
        let _ = scope;
        Engine::new(&weights, &compute, &models)
    });
    let engine = match engine {
        Ok(engine) => engine,
        Err(e) => return drop(ready.send(Err(e.into()))),
    };
    if ready.send(Ok(engine.voices())).is_err() {
        return;
    }
    for job in jobs {
        if job.cancelled.load(Ordering::Relaxed) {
            continue;
        }
        let profile = Profile::new(job.options.profile);
        let result = engine.speak(
            &job.text,
            &job.options.voice,
            job.options.seed,
            job.options.speculate,
            &profile,
            |block| {
                job.audio
                    .send(Packet::Audio(block.to_vec()))
                    .map_err(|_| io::ErrorKind::BrokenPipe.into())
            },
        );
        let end = result.map(|()| profile.report()).map_err(Error::from);
        // Nobody listens after a cancellation.
        let _ = job.audio.send(Packet::End(end));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_models_are_an_error_and_leave_no_engine_behind() {
        let _device = math::DEVICE_TEST.lock().unwrap();
        for _ in 0..2 {
            let error = VieNeu::open("no/such/folder").err().unwrap().to_string();
            let file = std::path::Path::new("no/such/folder").join("native.bin");
            assert!(error.contains(&file.display().to_string()), "{error}");
        }
        let folder = std::env::temp_dir().join(format!("vieneu-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for bytes in [
            &b""[..],
            b"\xff\xff\xff\x7f{}",
            b"\x0f\0\0\0{\"a\":[0,99999]}",
        ] {
            std::fs::write(folder.join("native.bin"), bytes).unwrap();
            assert!(VieNeu::open(&folder).is_err());
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    #[ignore = "requires packed weights and voice assets"]
    fn one_engine_serves_many_callers_and_survives_interruptions() {
        let _device = math::DEVICE_TEST.lock().unwrap();
        let tts = VieNeu::open(check::models()).unwrap();
        assert!(VieNeu::open(check::models()).is_err());
        assert_eq!(tts.voices().len(), 25);
        assert_eq!(voices(check::models()).unwrap(), tts.voices());
        let options = Options {
            voice: "Hải Đăng".into(),
            ..Options::default()
        };
        assert!(tts.stream(" ", &options).is_err());
        let nobody = Options {
            voice: "Nobody".into(),
            ..Options::default()
        };
        assert!(tts.stream("Xin chào.", &nobody).is_err());
        let text = "Xin chào các bạn. Hôm nay chúng ta cùng học tiếng Việt.";
        let say = |tts: &VieNeu| {
            let mut all = Vec::new();
            tts.speak(text, &options, |block| {
                all.extend_from_slice(block);
                Ok(())
            })
            .unwrap();
            all
        };
        let whole = say(&tts);
        assert!(whole.len() > SAMPLE_RATE as usize);
        // Stop after one block, stop one that waits in line, then stop from the callback.
        let mut first = tts.stream(text, &options).unwrap();
        let waiting = tts.stream(text, &options).unwrap();
        assert_eq!(first.next().unwrap().unwrap(), whole[..7680]);
        drop(waiting);
        drop(first);
        let error = tts.speak(text, &options, |_| Err(Error::new("hung up")));
        assert_eq!(error, Err(Error::new("hung up")));
        // Callers on several threads get complete, separate speech.
        thread::scope(|scope| {
            for _ in 0..3 {
                let (tts, whole) = (tts.clone(), &whole);
                scope.spawn(move || assert!(say(&tts) == *whole));
            }
        });
        // Speech keeps the engine alive after the last handle, and dropping both frees it.
        let mut rest = tts.stream(text, &options).unwrap();
        drop(tts);
        assert_eq!(rest.next().unwrap().unwrap(), whole[..7680]);
        drop(rest);
        assert!(say(&VieNeu::open(check::models()).unwrap()) == whole);
    }
}
