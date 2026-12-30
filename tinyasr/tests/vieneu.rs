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
    check_voices("cpu");
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]
#[ignore = "requires ./build-apple.sh on Apple Silicon"]
fn metal_and_ane_recognize_both_vieneu_voices() {
    for device in ["metal", "ane"] {
        check_voices(device);
    }
}

fn check_device(output: &std::process::Output, device: &str) {
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{device}: {log}");
    if device != "cpu" {
        let expected = if device == "metal" {
            "Metal GPU"
        } else {
            "ANE"
        };
        assert!(log.contains(&format!("{expected} preferred")), "{log}");
        assert!(!log.contains("switching to CPU"), "{log}");
    }
}

fn check_voices(device: &str) {
    let paths = ["examples/mai-anh.wav", "examples/hai-dang.wav"];
    let expected = [
        "Xin chào các bạn. Hôm nay chúng ta cùng học tiếng Việt.",
        "Hôm nay trời rất đẹp. Bạn có muốn đi dạo cùng mình không?",
    ];
    let cmd = env!("CARGO_BIN_EXE_clef-asr");
    let files = Command::new(cmd)
        .args(["--device", device])
        .args(paths)
        .output()
        .unwrap();
    check_device(&files, device);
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
        let mut reader = hound::WavReader::open(path).unwrap();
        assert_eq!(reader.spec().sample_rate, 48000);
        let mut child = Command::new(cmd)
            .args(["--device", device, "--stream", "48000"])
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
        check_device(&output, device);
        let events: Vec<Value> = std::str::from_utf8(&output.stdout)
            .unwrap()
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        assert!(events.iter().any(|e| e["type"] == "partial"));
        let final_text = events
            .iter()
            .filter(|e| e["type"] == "commit")
            .map(|e| e["text"].as_str().unwrap())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(words(&final_text), words(wanted));
    }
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
