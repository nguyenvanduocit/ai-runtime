use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=frontend.m");
    if env::var("TARGET").unwrap() != "aarch64-apple-darwin"
        || env::var_os("CARGO_FEATURE_ACCELERATE").is_none()
    {
        return;
    }
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let object = dir.join("frontend.o");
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
                "frontend.m",
                "-o"
            ])
            .arg(&object)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("xcrun")
            .args(["ar", "rcs"])
            .arg(dir.join("libfrontend.a"))
            .arg(object)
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
