#![cfg(all(target_os = "macos", target_arch = "aarch64", feature = "accelerate"))]

use std::process::Command;

#[test]
#[ignore = "requires ./build-apple.sh on Apple Silicon"]
fn concurrent_wavs_match_serial_json_including_word_times() {
    let a = "examples/mai-anh.wav";
    let b = "examples/hai-dang.wav";
    for device in ["gpu", "hybrid"] {
        let recognize = |threads| {
            let out = Command::new(env!("CARGO_BIN_EXE_clef-asr"))
                .args([
                    "--device",
                    device,
                    "--threads",
                    threads,
                    a,
                    b,
                    b,
                    a,
                    b,
                    a,
                    a,
                ])
                .output()
                .unwrap();
            let log = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{log}");
            assert!(log.contains("Metal encoder completed 23/23"), "{log}");
            assert!(
                !log.contains("switching to CPU") && !log.contains("using CPU for this window"),
                "{log}"
            );
            assert_eq!(out.stdout.iter().filter(|&&c| c == b'\n').count(), 7);
            out.stdout
        };
        let serial = recognize("1");
        for threads in ["2", "3", "4"] {
            assert_eq!(recognize(threads), serial, "{device}, {threads} threads");
        }
    }
}
