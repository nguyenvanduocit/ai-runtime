//! Vietnamese speech to text inside your program, on the CPU of a Mac (M4 or later), an iPhone, Android, Linux or
//! Windows.
//!
//! ```no_run
//! # fn main() -> Result<(), tinyasr_vi::Error> {
//! # let recording: Vec<i16> = Vec::new();
//! use tinyasr_vi::{Event, TinyAsr};
//!
//! let asr = TinyAsr::open("path/to/models")?;
//!
//! // A recording: 16 kHz mono samples.
//! println!("{}", asr.transcribe_i16(&recording)?.text());
//!
//! // Live audio, in blocks of any length.
//! let mut live = asr.live()?;
//! for block in recording.chunks(320) {
//!     for event in live.push_i16(block)? {
//!         match event {
//!             Event::Partial(words) => println!("... {}", tinyasr_vi::text(&words)),
//!             Event::Commit(words) => println!("{}", tinyasr_vi::text(&words)),
//!             Event::Replace(words) => println!("in full: {}", tinyasr_vi::text(&words)),
//!         }
//!     }
//! }
//! live.finish();
//! # Ok(())
//! # }
//! ```
//!
//! There is no server, no other process and no network access.

mod audio;
mod decimate;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
mod device;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
mod encoder;
mod live;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
mod speech;

pub use audio::Transcript;
pub use live::{Event, Live, LiveOptions};
pub use tinyasr::Word;

use std::{
    fmt,
    io::Read,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};
use tinyasr::{Models, Vad, VadState};

/// Samples per second that the model hears. All audio is mono.
pub const SAMPLE_RATE: u32 = tinyasr::SAMPLE_RATE;

/// What went wrong, as text for a log or a person.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);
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
impl From<&str> for Error {
    fn from(message: &str) -> Self {
        Self(message.to_owned())
    }
}

/// Where the encoder runs. All but the CPU are for Macs and need `zap-v1.mlmodelc` in the models folder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    /// The best choice for one recording or call at a time. It loads fastest and leaves the GPU alone.
    #[default]
    Cpu,
    /// The front end on the GPU.
    Metal,
    /// The front end on the Neural Engine.
    NeuralEngine,
    /// The whole encoder on the GPU.
    Gpu,
    /// The front end on the Neural Engine and the rest on the GPU: the fastest for many recordings.
    Hybrid,
}

/// Which other stages run on the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Offload {
    #[default]
    None,
    Vad,
    Decoder,
    Both,
}

/// How to load and run the model.
#[derive(Clone, Debug)]
pub struct Options {
    pub device: Device,
    pub offload: Offload,
    /// Threads for the larger steps, counting the calling one. By default one per performance
    /// core (see `default_threads`), or two when the GPU does the encoding.
    pub threads: Option<usize>,
    /// Follow only the best guess at each step: faster and a little less accurate.
    pub fast: bool,
    /// Try again in other ways when speech gives no words.
    pub retry: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            offload: Offload::None,
            threads: None,
            fast: false,
            retry: true,
        }
    }
}

/// One thread per performance core, which is where the larger steps run best: on a Mac or an iPhone the fastest kind of
/// core (one thread on an iPhone with the matrix unit), on an Android or Linux arm64 chip with big and little cores all
/// but the little ones. At most 4 elsewhere (and on those chips), as more adds little.
#[doc(hidden)]
pub fn default_threads() -> usize {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    // Two fast cores share the matrix unit of an iPhone: the second adds heat and no speed.
    #[cfg(all(target_os = "ios", target_arch = "aarch64", feature = "accelerate"))]
    if tinyasr::supported() {
        return 1;
    }
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                value: *mut u32,
                size: *mut usize,
                new: *mut std::ffi::c_void,
                len: usize,
            ) -> i32;
        }
        let mut cores = 0u32;
        let mut size = size_of::<u32>();
        // SAFETY: read a single 32-bit count into a live buffer of the declared size.
        let status = unsafe {
            sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                &mut cores,
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if status == 0 && size == size_of::<u32>() && cores > 0 {
            return (cores as usize).min(available);
        }
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        target_arch = "aarch64"
    ))]
    {
        let cores = allowed_cpus().and_then(|cpus| {
            big_cores(&cpus, |cpu| {
                let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
                std::fs::read_to_string(path).ok()?.trim().parse().ok()
            })
        });
        if let Some(cores) = cores {
            return cores.min(4).min(available);
        }
    }
    available.min(4)
}

/// The CPUs this thread may run on.
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    target_arch = "aarch64"
))]
fn allowed_cpus() -> Option<Vec<usize>> {
    let status = std::fs::read_to_string("/proc/thread-self/status").ok()?;
    cpu_list(
        status
            .lines()
            .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?,
    )
}

/// "0-3,6" as the kernel writes a set of CPUs.
#[cfg(any(
    test,
    all(
        any(target_os = "linux", target_os = "android"),
        target_arch = "aarch64"
    )
))]
fn cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        let (first, last): (usize, usize) = (first.parse().ok()?, last.parse().ok()?);
        if first > last || last - first > 4096 {
            return None;
        }
        cpus.extend(first..=last);
    }
    Some(cpus)
}

/// How many of `cpus` are not little ones, from the kernel's capacity of each (the fastest is 1024): a little core does
/// well under 40% of the fastest core's work, and a step that waits for it is slower than one without it. None when the
/// capacity of any of them is not known.
#[cfg(any(
    test,
    all(
        any(target_os = "linux", target_os = "android"),
        target_arch = "aarch64"
    )
))]
fn big_cores(cpus: &[usize], capacity: impl Fn(usize) -> Option<u32>) -> Option<usize> {
    let all: Vec<u64> = cpus
        .iter()
        .map(|&cpu| capacity(cpu).map(u64::from))
        .collect::<Option<_>>()?;
    let most = *all.iter().max()?;
    Some(all.iter().filter(|&&c| c * 5 >= most * 2).count())
}

/// The words as a sentence.
pub fn text(words: &[Word]) -> String {
    let mut text = String::new();
    for w in words {
        if !text.is_empty() && !w.join {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
    text
}

static VERBOSE: AtomicBool = AtomicBool::new(false);

/// Says on stderr where each stage runs. Call it before opening a model.
#[doc(hidden)]
pub fn verbose() {
    VERBOSE.store(true, Ordering::Relaxed);
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
    device::verbose();
}
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
fn note(message: &str) {
    if VERBOSE.load(Ordering::Relaxed) {
        eprintln!("{message}");
    }
}

/// Whether this computer can run the model: any but a Mac older than the M4.
pub fn supported() -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
    return tinyasr::supported();
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate")))]
    true
}

/// The loaded model. Several threads can use one at the same time, through an `Arc` for example.
pub struct TinyAsr {
    models: Models,
    beam: usize,
    retry: bool,
}

impl TinyAsr {
    /// Loads the model for the CPU. `models` is the folder that setup fills: `vi.tzf` and
    /// `silero_vad.onnx`.
    pub fn open(models: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_with(models, &Options::default())
    }

    pub fn open_with(models: impl AsRef<Path>, options: &Options) -> Result<Self, Error> {
        if !supported() {
            return Err("TinyASR needs a Mac with an M4 chip or later".into());
        }
        let mut loaded = load(models.as_ref(), options)?;
        loaded.set_threads(options.threads.unwrap_or_else(|| {
            let most = match options.device {
                Device::Gpu | Device::Hybrid => 2,
                _ => usize::MAX,
            };
            default_threads().min(most)
        }));
        Ok(Self {
            models: loaded,
            beam: if options.fast {
                1
            } else {
                tinyasr::DEFAULT_BEAM
            },
            retry: options.retry,
        })
    }

    /// Transcribes a recording of 16 kHz mono samples between -1 and 1.
    pub fn transcribe(&self, samples: &[f32]) -> Result<Transcript, Error> {
        if !samples.iter().all(|v| v.is_finite()) {
            return Err("the audio has a sample that is not a number".into());
        }
        self.run(|emit| {
            let mut block = [0.; audio::BLOCK];
            for part in samples.chunks(block.len()) {
                for (to, v) in block.iter_mut().zip(part) {
                    *to = v.clamp(-1., 1.);
                }
                emit(&block[..part.len()]);
            }
            Ok(())
        })
    }

    /// Transcribes a recording of 16 kHz mono 16-bit samples.
    pub fn transcribe_i16(&self, samples: &[i16]) -> Result<Transcript, Error> {
        self.run(|emit| {
            floats(samples, emit);
            Ok(())
        })
    }

    /// Transcribes a WAV file of 8 to 192 kHz with up to 8 channels.
    pub fn transcribe_wav(&self, wav: impl Read) -> Result<Transcript, Error> {
        self.run(|emit| audio::decode(wav, emit))
    }

    fn run(
        &self,
        source: impl FnOnce(&mut dyn FnMut(&[f32])) -> Result<(), String>,
    ) -> Result<Transcript, Error> {
        audio::transcribe(source, &self.models, self.beam, self.retry).map_err(Error)
    }

    /// Follows live 16 kHz audio, with previews of the sentence being spoken.
    pub fn live(&self) -> Result<Live<'_>, Error> {
        self.live_with(&LiveOptions::default())
    }

    pub fn live_with(&self, options: &LiveOptions) -> Result<Live<'_>, Error> {
        Live::new(&self.models, self.beam, options)
    }

    /// For the engines that replace stages of the model.
    #[doc(hidden)]
    pub fn models_mut(&mut self) -> &mut Models {
        &mut self.models
    }
}

/// Passes 16-bit samples on as floats, in blocks.
fn floats(samples: &[i16], mut emit: impl FnMut(&[f32])) {
    let mut block = [0.; audio::BLOCK];
    for part in samples.chunks(block.len()) {
        for (to, &v) in block.iter_mut().zip(part) {
            *to = f32::from(v) / 32768.;
        }
        emit(&block[..part.len()]);
    }
}

fn load(dir: &Path, options: &Options) -> Result<Models, Error> {
    let load = || {
        Models::load_file(dir.join("vi.tzf"), dir.join("silero_vad.onnx"))
            .map_err(|e| format!("{}: {e}", dir.display()))
    };
    if options.device == Device::Cpu && options.offload == Offload::None {
        return Ok(load()?);
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
    {
        let mut models = if options.device == Device::Cpu {
            load()?
        } else {
            let whole = matches!(options.device, Device::Gpu | Device::Hybrid);
            let ane = matches!(options.device, Device::NeuralEngine | Device::Hybrid);
            // Core ML validation and TinyASR packing read the same immutable
            // checkpoint independently. Keep Core ML on the caller's thread.
            std::thread::scope(|scope| -> Result<Models, String> {
                let worker = scope.spawn(|| -> Result<Models, String> {
                    let mut models = load()?;
                    if whole {
                        encoder::install(&mut models)?;
                    }
                    Ok(models)
                });
                let frontend = device::Frontend::open(dir, ane)?;
                let mut models = worker.join().map_err(|_| "model loader panicked")??;
                device::install(&mut models, frontend)?;
                Ok(models)
            })?
        };
        speech::install(&mut models, options.offload)?;
        Ok(models)
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate")))]
    Err("Metal and ANE require Apple Silicon and the accelerate feature".into())
}

/// Tells speech from silence and noise every 32 ms, for example to notice that a person starts to
/// talk over the program. It needs only `silero_vad.onnx` and is separate from the recognizer.
pub struct VoiceDetector {
    model: Vad,
    state: VadState,
}
impl VoiceDetector {
    /// Samples in one frame, 32 ms at 16 kHz.
    pub const FRAME: usize = 512;

    pub fn open(models: impl AsRef<Path>) -> Result<Self, Error> {
        if !supported() {
            return Err("TinyASR needs a Mac with an M4 chip or later".into());
        }
        let path = models.as_ref().join("silero_vad.onnx");
        let bad = |e: &dyn fmt::Display| Error(format!("{}: {e}", path.display()));
        let bytes = std::fs::read(&path).map_err(|e| bad(&e))?;
        Ok(Self {
            model: Vad::from_onnx(&bytes).map_err(|e| bad(&e))?,
            state: VadState::new(),
        })
    }

    /// The probability, from 0 to 1, that the next frame of 16 kHz audio is speech. Frames must
    /// follow each other without gaps. 0.5 is a common threshold.
    pub fn probability(&mut self, frame: &[f32; Self::FRAME]) -> f32 {
        self.model.chunk(&mut self.state, frame)
    }

    pub fn probability_i16(&mut self, frame: &[i16; Self::FRAME]) -> f32 {
        self.probability(&frame.map(|v| f32::from(v) / 32768.))
    }

    /// Forgets the audio so far. Call it before another recording or call.
    pub fn reset(&mut self) {
        self.state = VadState::new();
    }
}

const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<TinyAsr>();
    shared::<VoiceDetector>();
};

#[cfg(test)]
mod tests {
    #[test]
    fn little_cores_are_not_counted() {
        use super::{big_cores, cpu_list};
        let all = |c: &[u32]| {
            let cpus: Vec<usize> = (0..c.len()).collect();
            big_cores(&cpus, |i| c.get(i).copied())
        };
        // 4 big + 4 little, 2 + 6, 1 prime + 3 big + 4 little with lower middle cores, all alike
        assert_eq!(all(&[250, 250, 250, 250, 1024, 1024, 1024, 1024]), Some(4));
        assert_eq!(all(&[300, 300, 300, 300, 300, 300, 1024, 1024]), Some(2));
        assert_eq!(all(&[182, 182, 182, 182, 498, 498, 498, 1024]), Some(4));
        assert_eq!(all(&[1024; 4]), Some(4));
        assert_eq!(all(&[]), None);
        assert_eq!(all(&[0, 0]), Some(2));
        // gaps in the numbers (a core off, or not ours), and a core whose capacity cannot be read
        let sparse = |i| match i {
            0 => Some(250),
            6 | 7 => Some(1024),
            _ => None,
        };
        assert_eq!(big_cores(&[0, 6, 7], sparse), Some(2));
        assert_eq!(big_cores(&[0], sparse), Some(1));
        assert_eq!(big_cores(&[0, 1, 6, 7], sparse), None);
        assert_eq!(cpu_list(" 0,6-7\n"), Some(vec![0, 6, 7]));
        assert_eq!(cpu_list("0-3"), Some(vec![0, 1, 2, 3]));
        assert_eq!(cpu_list(""), None);
        assert_eq!(cpu_list("3-1"), None);
    }

    use super::*;

    fn models() -> &'static Path {
        concat!(env!("CARGO_MANIFEST_DIR"), "/models").as_ref()
    }
    /// A sample as 16 kHz 16-bit audio, the way a phone call or a microphone delivers it.
    fn sample(name: &str) -> Vec<i16> {
        let folder = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/examples"));
        let mut pcm = Vec::new();
        audio::decode(std::fs::File::open(folder.join(name)).unwrap(), |x| {
            pcm.extend(x.iter().map(|v| (v * 32767.) as i16));
        })
        .unwrap();
        pcm
    }

    #[test]
    #[ignore = "requires the downloaded models"]
    fn every_way_in_gives_the_same_words_on_several_threads() {
        let asr = TinyAsr::open(models()).unwrap();
        let pcm = sample("hai-dang.wav");
        let expected = asr.transcribe_i16(&pcm).unwrap();
        assert!(expected.text().starts_with("Hôm nay trời rất đẹp"));
        assert!(!expected.uncertain);
        let floats: Vec<_> = pcm.iter().map(|&v| f32::from(v) / 32768.).collect();
        let mut wav = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
        pcm.iter().for_each(|&v| writer.write_sample(v).unwrap());
        writer.finalize().unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| assert_eq!(asr.transcribe(&floats).unwrap(), expected));
            scope.spawn(|| assert_eq!(asr.transcribe_wav(&wav.get_ref()[..]).unwrap(), expected));
            scope.spawn(|| {
                let options = LiveOptions {
                    previews: false,
                    ..LiveOptions::default()
                };
                let mut live = asr.live_with(&options).unwrap();
                let mut events = Vec::new();
                for block in pcm.chunks(320) {
                    events.extend(live.push_i16(block).unwrap());
                }
                events.extend(live.finish());
                let words: Vec<_> = events
                    .into_iter()
                    .flat_map(|e| match e {
                        Event::Commit(words) => words,
                        other => panic!("{other:?}"),
                    })
                    .collect();
                assert_eq!(words, expected.words);
            });
        });
        assert!(asr.transcribe_i16(&[]).unwrap().words.is_empty());
        assert!(asr.transcribe(&[f32::NAN]).is_err());
        assert!(asr.live().unwrap().push(&[f32::INFINITY]).is_err());
        let rate = LiveOptions {
            rate: 44100,
            ..LiveOptions::default()
        };
        assert!(asr.live_with(&rate).is_err());
    }

    #[test]
    #[ignore = "requires the downloaded models"]
    fn the_detector_hears_speech_and_not_silence() {
        let mut vad = VoiceDetector::open(models()).unwrap();
        let mut heard = |pcm: &[i16]| {
            let frames = pcm.as_chunks().0;
            let count = frames.iter().filter(|f| vad.probability_i16(f) > 0.5);
            count.count() as f32 / frames.len() as f32
        };
        assert_eq!(heard(&[0; 16000]), 0.);
        assert!(heard(&sample("mai-anh.wav")) > 0.6);
        let frame = *sample("mai-anh.wav")[8000..].first_chunk().unwrap();
        vad.reset();
        let first = vad.probability_i16(&frame);
        vad.probability_i16(&frame);
        vad.reset();
        assert_eq!(vad.probability_i16(&frame), first);
    }

    #[test]
    fn missing_models_are_named() {
        let error = TinyAsr::open("no/such/folder").err().unwrap();
        assert!(error.to_string().contains("no/such/folder"));
        let error = VoiceDetector::open("no/such/folder").err().unwrap();
        assert!(error.to_string().contains("silero_vad.onnx"));
    }
}
