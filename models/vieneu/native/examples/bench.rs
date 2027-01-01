//! Warm timings through the library, the same on every system.
//!
//! `cargo run --release --example bench -- MODELS [--threads N] [--rounds N] [--stages]
//! [--out FOLDER]`
//!
//! Each round speaks a short, a medium and a long sentence in turn, so no request repeats
//! the one before it. A first round is not counted. Reported are medians of the time to the
//! first block of sound, the time for the whole clip, the speed against real time and, after
//! all of it, the peak memory of the process. MODELS may also be next to the program, which is
//! where an app on a phone has its files.
use std::{env, error::Error, fs, path::PathBuf, time::Instant};
use vieneu::{Config, Options, SAMPLE_RATE, VieNeu, pcm16};

const TEXTS: [(&str, &str); 3] = [
    ("short", "Chào bạn, hôm nay bạn thế nào?"),
    (
        "medium",
        "Xin chào, mình là Hải Đăng. Bạn đang nghe bản thử nghiệm mới, được tạo trực tiếp trên máy Mac mini.",
    ),
    (
        "long",
        "Sáng nay, khi thành phố còn chưa thức giấc, tôi đi bộ dọc theo bờ sông. Gió thổi nhẹ qua những hàng cây, mang theo mùi cà phê mới pha từ một quán nhỏ nằm ngay bên kia đường.",
    ),
];

#[derive(Default)]
struct Timing {
    first_ms: Vec<f64>,
    total_ms: Vec<f64>,
    audio_s: f64,
    stages: Vec<(String, Vec<f64>)>,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    (values[(n - 1) / 2] + values[n / 2]) / 2.
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn peak_bytes() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
    Some(line.trim().split(' ').next()?.parse::<u64>().ok()? * 1024)
}
#[cfg(target_vendor = "apple")]
fn peak_bytes() -> Option<u64> {
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
    }
    let mut usage = [0i64; 18];
    // SAFETY: the structure is eighteen longs on 64-bit Apple systems. The fifth is the
    // largest resident size in bytes.
    (unsafe { getrusage(0, &mut usage) } == 0).then_some(usage[4] as u64)
}
#[cfg(windows)]
fn peak_bytes() -> Option<u64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut [u64; 9], size: u32) -> i32;
    }
    let mut counters = [0u64; 9];
    // SAFETY: PROCESS_MEMORY_COUNTERS is nine 8-byte fields on 64-bit Windows, after a size
    // and a count of page faults. The first of them is the peak working set.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, 72) };
    (ok != 0).then_some(counters[1])
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let mut models = PathBuf::from(args.next().ok_or("give the folder with the models")?);
    if !models.exists() {
        models = env::current_exe()?.with_file_name(&models);
    }
    let (mut threads, mut rounds, mut stages, mut out) = (0, 5usize, false, None::<PathBuf>);
    let mut voice = String::from("Hải Đăng");
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or("an option needs a value");
        match arg.as_str() {
            "--threads" => threads = value()?.parse()?,
            "--rounds" => rounds = value()?.parse()?,
            "--voice" => voice = value()?,
            "--out" => out = Some(value()?.into()),
            "--stages" => stages = true,
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    if rounds == 0 {
        return Err("--rounds must be at least 1".into());
    }
    let begin = Instant::now();
    let tts = VieNeu::open_with(&models, Config { threads })?;
    println!("open {:.0} ms", begin.elapsed().as_secs_f64() * 1e3);
    let options = Options {
        voice,
        profile: stages,
        ..Options::default()
    };
    let mut timings: [Timing; 3] = Default::default();
    for round in 0..=rounds {
        for ((name, text), timing) in TEXTS.iter().zip(&mut timings) {
            let begin = Instant::now();
            let mut first = None;
            let mut pcm = Vec::new();
            let mut speech = tts.stream(text, &options)?;
            for block in speech.by_ref() {
                let block = block?;
                first.get_or_insert_with(|| begin.elapsed());
                pcm16(&block, &mut pcm);
            }
            let total = begin.elapsed().as_secs_f64() * 1e3;
            if round == 0 {
                if let Some(out) = &out {
                    fs::create_dir_all(out)?;
                    write_wav(&out.join(format!("{name}.wav")), &pcm)?;
                }
                continue;
            }
            timing
                .first_ms
                .push(first.ok_or("no sound")?.as_secs_f64() * 1e3);
            timing.total_ms.push(total);
            timing.audio_s = pcm.len() as f64 / 2. / SAMPLE_RATE as f64;
            if let Some(report) = speech.report().and_then(|r| r.as_object()) {
                for (key, value) in report {
                    let value = value.as_f64().unwrap_or(0.);
                    match timing.stages.iter_mut().find(|(k, _)| k == key) {
                        Some((_, values)) => values.push(value),
                        None => timing.stages.push((key.clone(), vec![value])),
                    }
                }
            }
        }
    }
    println!("sentence  first_ms  total_ms  audio_s  x_real_time");
    for ((name, _), mut t) in TEXTS.iter().zip(timings) {
        let total = median(&mut t.total_ms);
        println!(
            "{name:8}  {:8.0}  {total:8.0}  {:7.2}  {:11.1}",
            median(&mut t.first_ms),
            t.audio_s,
            t.audio_s * 1e3 / total
        );
        if stages {
            let line: Vec<_> = t
                .stages
                .iter_mut()
                .map(|(k, v)| format!("{k} {:.1}", median(v)))
                .collect();
            println!("  {}", line.join(", "));
        }
    }
    if let Some(bytes) = peak_bytes() {
        println!("peak memory {:.0} MiB", bytes as f64 / 1048576.);
    }
    Ok(())
}

fn write_wav(path: &std::path::Path, pcm: &[u8]) -> std::io::Result<()> {
    let n = pcm.len() as u32;
    let mut wav = Vec::with_capacity(pcm.len() + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(n + 36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    wav.extend_from_slice(b"\x02\0\x10\0data");
    wav.extend_from_slice(&n.to_le_bytes());
    wav.extend_from_slice(pcm);
    fs::write(path, wav)
}
