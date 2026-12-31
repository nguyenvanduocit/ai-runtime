use serde_json::Value;
use std::{
    io::Write,
    process::{Command, Stdio},
};

fn words(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric() || *c == ' ')
        .collect::<String>()
        .to_lowercase()
}

#[test]
fn recognizes_both_vieneu_voices_and_flushes_stream() {
    check_voices("cpu", "none");
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
#[ignore = "requires ./build-apple.sh on Apple Silicon"]
fn metal_and_ane_recognize_both_vieneu_voices() {
    for device in ["metal", "ane", "gpu", "hybrid"] {
        check_voices(device, "none");
    }
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
#[ignore = "requires ./build-apple.sh on Apple Silicon"]
fn metal_tdt_and_vad_preserve_vieneu_results() {
    check_voices("hybrid", "both");
    let wav = |mode| {
        let out = Command::new(env!("CARGO_BIN_EXE_clef-asr"))
            .args([
                "--device",
                "hybrid",
                "--offload",
                mode,
                "examples/mai-anh.wav",
                "examples/hai-dang.wav",
            ])
            .output()
            .unwrap();
        check_device(&out, "hybrid", mode);
        out.stdout
    };
    let reference = wav("none");
    for mode in ["vad", "decoder", "both"] {
        assert_eq!(wav(mode), reference, "{mode}");
    }
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_recognizes_both_vieneu_voices() {
    check_voices("cuda", "none");
}

/// The CUDA build runs these tests from its own folder.
fn enter() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if cfg!(feature = "cuda") {
        std::env::set_current_dir(root).unwrap();
    }
}

fn check_device(output: &std::process::Output, device: &str, offload: &str) {
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{device}: {log}");
    if device == "cuda" {
        assert!(log.contains("CUDA encoder active"), "{log}");
        assert!(!log.contains("switching to CPU"), "{log}");
        return;
    }
    for (mode, stage) in [("vad", "VAD"), ("decoder", "decoder")] {
        assert_eq!(
            log.contains(&format!("Metal {stage} active")),
            offload == "both" || offload == mode,
            "{log}"
        );
    }
    if device != "cpu" {
        let expected = if matches!(device, "metal" | "gpu") {
            "Metal GPU"
        } else {
            "ANE"
        };
        assert!(log.contains(&format!("{expected} preferred")), "{log}");
        assert!(
            !log.contains("switching to CPU") && !log.contains("using CPU for this window"),
            "{log}"
        );
        if matches!(device, "gpu" | "hybrid") {
            assert!(log.contains("Metal encoder completed 23/23"), "{log}");
        }
    }
}

fn check_voices(device: &str, offload: &str) {
    enter();
    let paths = ["examples/mai-anh.wav", "examples/hai-dang.wav"];
    let expected = [
        "Xin chào các bạn. Hôm nay chúng ta cùng học tiếng Việt.",
        "Hôm nay trời rất đẹp. Bạn có muốn đi dạo cùng mình không?",
    ];
    let cmd = env!("CARGO_BIN_EXE_clef-asr");
    let files = Command::new(cmd)
        .args(["--device", device, "--offload", offload])
        .args(paths)
        .output()
        .unwrap();
    check_device(&files, device, offload);
    let stdout = std::str::from_utf8(&files.stdout).unwrap();
    assert_eq!(stdout.lines().count(), 2);
    for ((path, wanted), line) in paths.into_iter().zip(expected).zip(stdout.lines()) {
        let result: Value = serde_json::from_str(line).unwrap();
        assert_eq!(result["file"], path);
        assert_eq!(words(result["text"].as_str().unwrap()), words(wanted));
        let mut last = 0.;
        for word in result["words"].as_array().unwrap() {
            let start = word["start"].as_f64().unwrap();
            let end = word["end"].as_f64().unwrap();
            assert!(start >= last && end >= start);
            last = end;
        }
        assert!(last > 0.);
        for mode in [None, Some("--fast"), Some("--final-only")] {
            let mut reader = hound::WavReader::open(path).unwrap();
            assert_eq!(reader.spec().sample_rate, 48000);
            let mut child = Command::new(cmd)
                .args(mode)
                .args([
                    "--device",
                    device,
                    "--offload",
                    offload,
                    "--stream",
                    "48000",
                ])
                .stderr(Stdio::piped())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let mut input = child.stdin.take().unwrap();
            let writer = std::thread::spawn(move || {
                let raw: Vec<_> = reader
                    .samples::<i16>()
                    .flat_map(|s| (s.unwrap() as f32 / 32768.).to_le_bytes())
                    .collect();
                for block in raw.chunks(1777) {
                    input.write_all(block).unwrap();
                }
            });
            let output = child.wait_with_output().unwrap();
            writer.join().unwrap();
            check_device(&output, device, offload);
            let events: Vec<Value> = std::str::from_utf8(&output.stdout)
                .unwrap()
                .lines()
                .map(|s| serde_json::from_str(s).unwrap())
                .collect();
            if mode == Some("--final-only") {
                assert!(events.iter().all(|e| e["type"] == "commit"));
                let timed: Vec<_> = events
                    .iter()
                    .flat_map(|e| e["words"].as_array().unwrap().iter().cloned())
                    .collect();
                assert_eq!(Value::Array(timed), result["words"]);
            } else {
                assert!(
                    events
                        .iter()
                        .any(|e| e["type"] == "partial" && !e["text"].as_str().unwrap().is_empty())
                );
            }
            let final_text = events
                .iter()
                .filter(|e| e["type"] == "commit")
                .map(|e| e["text"].as_str().unwrap())
                .collect::<Vec<_>>()
                .join(" ");
            assert_eq!(words(&final_text), words(wanted));
        }
    }
}

#[test]
fn hints_reach_files_batches_and_streams() {
    check_hints("cpu");
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_follows_hints() {
    check_hints("cuda");
}

/// The hint is close to what the speaker says ("học"), so it wins only where it is applied.
fn check_hints(device: &str) {
    enter();
    let path = "examples/mai-anh.wav";
    let list = std::env::temp_dir().join(format!("hints-{device}-{}.txt", std::process::id()));
    std::fs::write(
        &list,
        "\u{feff}Byzantine\r\nchúng ta cùng đọc tiếng Việt\r\n",
    )
    .unwrap();
    let samples: Vec<u8> = hound::WavReader::open(path)
        .unwrap()
        .samples::<i16>()
        .flat_map(|s| (s.unwrap() as f32 / 32768.).to_le_bytes())
        .collect();
    let inputs = [
        (vec![path], Vec::new()),
        (vec!["--batch"], format!("{path}\n").into_bytes()),
        (vec!["--stream", "48000"], samples.clone()),
        (vec!["--final-only", "--stream", "48000"], samples),
    ];
    for (args, input) in inputs {
        for (hinted, wanted) in [
            (false, "cùng học tiếng việt"),
            (true, "cùng đọc tiếng việt"),
        ] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_clef-asr"));
            command.args(["--device", device]);
            if hinted {
                command.arg("--hints").arg(&list);
            }
            let mut child = command
                .args(&args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let mut stdin = child.stdin.take().unwrap();
            let output = std::thread::scope(|scope| {
                scope.spawn(|| {
                    stdin.write_all(&input).unwrap();
                    drop(stdin);
                });
                child.wait_with_output().unwrap()
            });
            check_device(&output, device, "none");
            let text: Vec<_> = std::str::from_utf8(&output.stdout)
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str::<Value>(l).unwrap())
                .filter(|e| e["type"] != "partial")
                .map(|e| words(e["text"].as_str().unwrap()))
                .collect();
            assert!(text.join(" ").contains(wanted), "{args:?}: {text:?}");
        }
    }
    std::fs::remove_file(list).unwrap();
}

#[test]
fn rejects_unusable_hints() {
    enter();
    let fails = |args: &[&str], reason: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_clef-asr"))
            .args(args)
            .arg("examples/mai-anh.wav")
            .output()
            .unwrap();
        assert!(!output.status.success() && output.stdout.is_empty());
        let log = String::from_utf8_lossy(&output.stderr);
        assert!(log.contains(reason), "{log}");
    };
    fails(&["--hints", "examples/not-found.txt"], "not-found.txt");
    fails(&["--fast", "--hints", "Cargo.toml"], "--fast");
}

#[test]
fn rejects_partial_float() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_clef-asr"))
        .args(["--stream", "16000"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&[0; 3]).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Incomplete"));
}

#[test]
fn batch_reuses_models_and_recovers_after_missing_file() {
    enter();
    use std::io::{BufRead, BufReader};
    let mut child = Command::new(env!("CARGO_BIN_EXE_clef-asr"))
        .arg("--batch")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut first = None;
    for path in [
        "examples/mai-anh.wav",
        "examples/not-found.wav",
        "examples/hai-dang.wav",
        "examples/mai-anh.wav",
    ] {
        writeln!(input, "{path}").unwrap();
        let result: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
        assert_eq!(result["file"], path);
        if path.ends_with("not-found.wav") {
            assert!(result["error"].is_string());
        } else {
            assert!(!result["text"].as_str().unwrap().is_empty());
            if path.ends_with("mai-anh.wav") {
                assert_eq!(first.get_or_insert_with(|| result.clone()), &result);
            }
        }
    }
    drop(input);
    assert!(child.wait().unwrap().success());
}

#[test]
fn final_only_handles_silence_and_incomplete_pcm() {
    for n in [16000 * 4, 16000 * 4 + 1] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_clef-asr"))
            .args(["--final-only", "--stream", "16000"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(&vec![0; n]).unwrap();
        let output = child.wait_with_output().unwrap();
        assert_eq!(output.status.success(), n % 4 == 0);
        assert!(output.stdout.is_empty());
    }
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
#[ignore = "requires ./build-apple.sh on Apple Silicon"]
fn long_stream_across_multiple_contexts() {
    let mut audio = vec![];
    for file in ["examples/mai-anh.wav", "examples/hai-dang.wav"] {
        let mut reader = hound::WavReader::open(file).unwrap();
        let clip: Vec<_> = reader
            .samples::<i16>()
            .flat_map(|s| (s.unwrap() as f32 / 32768.).to_le_bytes())
            .collect();
        audio.push(clip);
    }
    let mut pcm = vec![];
    for _ in 0..3 {
        pcm.extend_from_slice(&vec![0; 48000 * 4]);
        pcm.extend_from_slice(&audio[0]);
        pcm.extend_from_slice(&vec![0; 72000 * 4]);
        pcm.extend_from_slice(&audio[1]);
        pcm.extend_from_slice(&vec![0; 48000 * 4]);
    }
    let expected = ["Xin chào các bạn hôm nay chúng ta cùng học tiếng Việt. Hôm nay trời rất đẹp bạn có muốn đi dạo cùng mình không?";3].join(" ");
    for (device, offload) in [("hybrid", "none"), ("gpu", "none"), ("hybrid", "both")] {
        for mode in [None, Some("--final-only")] {
            let mut child = Command::new(env!("CARGO_BIN_EXE_clef-asr"))
                .args(["--device", device, "--offload", offload])
                .args(mode)
                .args(["--stream", "48000"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let mut input = child.stdin.take().unwrap();
            let pcm = &pcm;
            let output = std::thread::scope(|scope| {
                scope.spawn(move || {
                    input.write_all(pcm).unwrap();
                });
                child.wait_with_output().unwrap()
            });
            check_device(&output, device, offload);
            let mut complete = Vec::new();
            for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
                let item: Value = serde_json::from_str(line).unwrap();
                if item["type"] == "replace" {
                    complete.clear();
                }
                if item["type"] == "commit" || item["type"] == "replace" {
                    complete.push(item["text"].as_str().unwrap().to_owned());
                }
            }
            assert_eq!(words(&complete.join(" ")), words(&expected));
        }
    }
}
