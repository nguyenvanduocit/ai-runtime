//! Speed, memory and transcripts of the engine on this computer.
//!
//! `bench MODELS [--threads N] [--rounds N] [--text] [--no-files] [--no-live] WAV|FOLDER...` with 16 kHz mono WAVs. A
//! path that is not there is looked for next to the executable, which is where an app on a phone has its files.
//!
//! Live audio arrives in blocks of 20 ms. `push` is the time one block takes to go in, `final` the decoding left when a
//! recording ends, and `s_per_audio_s` both of them, for all recordings, over the length of the audio. `live` has
//! previews of the words as they come, `sentences` only whole sentences.
//!
//! It uses only what the original library also has, so that the same file measures both.

use std::path::{Path, PathBuf};
use std::time::Instant;
use tinyasr::{Models, Options, Session, Transcription};

const BEAM: usize = 4;
/// 20 ms of audio, one packet of a call.
const PACKET: usize = 320;

fn main() {
    if let Err(e) = run(std::env::args().skip(1).collect()) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    let mut args = args.into_iter();
    let dir = find(&args.next().ok_or(
        "bench MODELS [--threads N] [--rounds N] [--text] [--no-files] [--no-live] WAV|FOLDER...",
    )?);
    let (mut threads, mut rounds, mut text, mut live, mut files) =
        (None, 5, false, true, Vec::new());
    let mut whole = true;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--threads" => threads = Some(number(args.next())?),
            "--rounds" => rounds = number(args.next())?.max(1),
            "--text" => text = true,
            "--no-files" => whole = false,
            "--no-live" => live = false,
            _ => {
                for path in wavs(find(&arg))? {
                    let name = path.display().to_string();
                    files.push((read(&name)?, name));
                }
            }
        }
    }
    let seconds: f64 = files.iter().map(|(x, _)| x.len() as f64 / 16000.).sum();

    let start = Instant::now();
    let mut models = Models::load_file(dir.join("vi.tzf"), dir.join("silero_vad.onnx"))
        .map_err(str::to_owned)?;
    let load = ms(start);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = threads.unwrap_or_else(|| cores.min(4));
    models.set_threads(threads);
    println!("threads {threads}\ncores {cores}\nload_ms {load:.1}");
    if files.is_empty() {
        println!("peak_mb {:.1}", usage::peak_mb());
        return Ok(());
    }

    let start = Instant::now();
    let first = transcribe(&models, &files[0].0)?;
    println!("first_file_ms {:.1}", ms(start));
    if text {
        println!("text\t{}\t{first}", files[0].1);
        for (pcm, name) in &files[1..] {
            println!("text\t{name}\t{}", transcribe(&models, pcm)?);
        }
        println!("peak_mb {:.1}", usage::peak_mb());
        return Ok(());
    }

    println!("files {}\naudio_s {seconds:.2}", files.len());
    if whole {
        let (mut wall, mut cpu) = (Vec::new(), Vec::new());
        for _ in 0..rounds {
            let (start, used) = (Instant::now(), usage::cpu_seconds());
            for (pcm, _) in &files {
                std::hint::black_box(transcribe(&models, pcm)?);
            }
            wall.push(ms(start));
            cpu.push((usage::cpu_seconds() - used) * 1000.);
        }
        let wall = median(&mut wall);
        println!("file_ms {:.2}", wall / files.len() as f64);
        println!("rtf {:.5}", wall / 1000. / seconds);
        println!(
            "file_cpu_s_per_audio_s {:.4}",
            median(&mut cpu) / 1000. / seconds
        );
        println!("peak_mb_files {:.1}", usage::peak_mb());
    }

    // Live: every block is timed, and the end of every recording.
    for previews in [true, false] {
        if !live {
            break;
        }
        let (mut pushes, mut finals) = (Vec::new(), Vec::new());
        let used = usage::cpu_seconds();
        for (pcm, _) in &files {
            if previews {
                let options = Options {
                    beam: BEAM,
                    ..Options::default()
                };
                let mut session = Session::new(&models, "vi", options)?;
                for packet in pcm.chunks(PACKET) {
                    let start = Instant::now();
                    std::hint::black_box(session.push(packet));
                    pushes.push(ms(start));
                }
                let start = Instant::now();
                std::hint::black_box(session.finish());
                finals.push(ms(start));
            } else {
                let mut pass = Transcription::new(&models, "vi", BEAM)?;
                for packet in pcm.chunks(PACKET) {
                    let start = Instant::now();
                    pass.push(packet);
                    std::hint::black_box(pass.by_ref().count());
                    pushes.push(ms(start));
                }
                let start = Instant::now();
                pass.finish();
                std::hint::black_box(pass.count());
                finals.push(ms(start));
            }
        }
        let name = if previews { "live" } else { "sentences" };
        let cpu = usage::cpu_seconds() - used;
        let (pushed, ended): (f64, f64) = (pushes.iter().sum(), finals.iter().sum());
        pushes.sort_by(f64::total_cmp);
        finals.sort_by(f64::total_cmp);
        let at = |q: f64| pushes[((pushes.len() - 1) as f64 * q) as usize];
        println!("{name}_push_ms {:.4}", pushed / pushes.len() as f64);
        println!(
            "{name}_push_p95_ms {:.3}\n{name}_push_p99_ms {:.3}\n{name}_push_max_ms {:.2}",
            at(0.95),
            at(0.99),
            at(1.)
        );
        println!(
            "{name}_final_ms {:.3}\n{name}_final_max_ms {:.2}",
            ended / finals.len() as f64,
            finals[finals.len() - 1]
        );
        println!(
            "{name}_s_per_audio_s {:.5}",
            (pushed + ended) / 1000. / seconds
        );
        println!("{name}_cpu_s_per_audio_s {:.4}", cpu / seconds);
    }
    println!("peak_mb {:.1}", usage::peak_mb());
    Ok(())
}

fn find(path: &str) -> PathBuf {
    let here = PathBuf::from(path);
    if here.exists() {
        return here;
    }
    let exe = std::env::current_exe().ok();
    let beside = exe.as_deref().and_then(Path::parent).map(|d| d.join(path));
    beside.filter(|p| p.exists()).unwrap_or(here)
}

/// The file itself, or the WAVs of a folder in the order of their names.
fn wavs(path: PathBuf) -> Result<Vec<PathBuf>, String> {
    if !path.is_dir() {
        return Ok(vec![path]);
    }
    let bad = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut all = Vec::new();
    for entry in std::fs::read_dir(&path).map_err(bad)? {
        let file = entry.map_err(bad)?.path();
        if file.extension().is_some_and(|e| e == "wav") {
            all.push(file);
        }
    }
    all.sort();
    Ok(all)
}

fn number(arg: Option<String>) -> Result<usize, String> {
    arg.and_then(|v| v.parse().ok())
        .ok_or_else(|| "a number is missing".into())
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}

fn read(path: &str) -> Result<Vec<f32>, String> {
    let wav = hound::WavReader::open(path).map_err(|e| format!("{path}: {e}"))?;
    let spec = wav.spec();
    if spec.sample_rate != 16000 || spec.channels != 1 {
        return Err(format!("{path}: a 16 kHz mono WAV is needed"));
    }
    if wav.duration() == 0 {
        return Err(format!("{path}: the recording is empty"));
    }
    let bad = |e: hound::Error| format!("{path}: {e}");
    match spec.sample_format {
        hound::SampleFormat::Float => wav.into_samples::<f32>().map(|v| v.map_err(bad)).collect(),
        hound::SampleFormat::Int => {
            let scale = 2f32.powi(1 - spec.bits_per_sample as i32);
            wav.into_samples::<i32>()
                .map(|v| v.map(|v| v as f32 * scale).map_err(bad))
                .collect()
        }
    }
}

fn transcribe(models: &Models, pcm: &[f32]) -> Result<String, String> {
    let mut pass = Transcription::new(models, "vi", BEAM)?;
    let mut words = Vec::new();
    for block in pcm.chunks(4096) {
        pass.push(block);
        words.extend(pass.by_ref().flatten());
    }
    pass.finish();
    words.extend(pass.flatten());
    let mut text = String::new();
    for w in words {
        if !text.is_empty() && !w.join {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
    Ok(text)
}

/// Processor time and the most memory this program has used.
#[cfg(unix)]
mod usage {
    use std::ffi::c_long;

    #[repr(C)]
    #[derive(Default)]
    struct Time {
        seconds: c_long,
        /// 32 bits on Apple, a long elsewhere: the padding makes both read right on little-endian.
        micros: c_long,
    }
    /// `struct rusage`: two times, the peak resident size and 13 more longs.
    #[repr(C)]
    #[derive(Default)]
    struct Usage {
        user: Time,
        system: Time,
        peak: c_long,
        rest: [c_long; 13],
    }
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut Usage) -> i32;
    }

    fn get() -> Usage {
        let mut usage = Usage::default();
        // SAFETY: the struct has the size and layout the call writes.
        unsafe { getrusage(0, &mut usage) };
        usage
    }

    pub fn cpu_seconds() -> f64 {
        let u = get();
        let s = |t: &Time| t.seconds as f64 + (t.micros as u32) as f64 / 1e6;
        s(&u.user) + s(&u.system)
    }

    pub fn peak_mb() -> f64 {
        let unit = if cfg!(target_vendor = "apple") {
            1
        } else {
            1024
        };
        (get().peak as f64) * unit as f64 / 1e6
    }
}

#[cfg(windows)]
mod usage {
    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        size: u32,
        faults: u32,
        peak_working_set: usize,
        rest: [usize; 7],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, memory: *mut Memory, size: u32) -> i32;
        fn GetProcessTimes(
            process: isize,
            created: *mut u64,
            exited: *mut u64,
            kernel: *mut u64,
            user: *mut u64,
        ) -> i32;
    }

    pub fn cpu_seconds() -> f64 {
        let (mut created, mut exited, mut kernel, mut user) = (0, 0, 0, 0);
        // SAFETY: four 64-bit FILETIMEs of this process.
        unsafe {
            GetProcessTimes(
                GetCurrentProcess(),
                &mut created,
                &mut exited,
                &mut kernel,
                &mut user,
            )
        };
        (kernel + user) as f64 / 1e7
    }

    pub fn peak_mb() -> f64 {
        let mut memory = Memory {
            size: size_of::<Memory>() as u32,
            ..Memory::default()
        };
        // SAFETY: the struct is PROCESS_MEMORY_COUNTERS and says its size.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut memory, memory.size) };
        memory.peak_working_set as f64 / 1e6
    }
}
