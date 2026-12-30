use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=frontend.m");
    println!("cargo:rerun-if-changed=native/metal/encoder.m");
    println!("cargo:rerun-if-changed=native/metal/speech.m");
    if env::var("TARGET").unwrap() != "aarch64-apple-darwin"
        || env::var_os("CARGO_FEATURE_ACCELERATE").is_none()
    {
        return;
    }
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let objects = [
        dir.join("frontend.o"),
        dir.join("encoder.o"),
        dir.join("speech.o"),
    ];
    for (source, object) in [
        "frontend.m",
        "native/metal/encoder.m",
        "native/metal/speech.m",
    ]
    .into_iter()
    .zip(&objects)
    {
        assert!(
            Command::new("xcrun")
                .args([
                    "clang",
                    "-arch",
                    "arm64",
                    "-O3",
                    "-fobjc-arc",
                    "-Wall",
                    "-c",
                    source,
                    "-o"
                ])
                .arg(object)
                .status()
                .unwrap()
                .success()
        );
    }
    assert!(
        Command::new("xcrun")
            .args(["ar", "rcs"])
            .arg(dir.join("libfrontend.a"))
            .args(objects)
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=frontend");
    for name in ["Foundation", "Metal", "CoreML", "Accelerate"] {
        println!("cargo:rustc-link-lib=framework={name}");
    }
}
