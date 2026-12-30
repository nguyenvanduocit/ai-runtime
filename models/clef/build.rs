use std::path::PathBuf;
use std::process::Command;

fn main() {
    match std::env::var("TARGET").unwrap().as_str() {
        "x86_64-pc-windows-msvc" => return cuda(),
        "aarch64-apple-darwin" => (),
        _ => panic!("Clef needs a Mac with an M4 chip or later, or Windows x64 with NVIDIA CUDA"),
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(out.join("libclef_metal.a"));
    for name in ["backbone", "vision", "clef"] {
        let object = out.join(format!("{name}.o"));
        let source = format!("native/metal/{name}.m");
        println!("cargo::rerun-if-changed={source}");
        let compiled = Command::new("clang")
            .args([
                "-arch",
                "arm64",
                "-fobjc-arc",
                "-O3",
                "-Wall",
                "-Wextra",
                "-c",
            ])
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .expect("could not launch Apple Clang");
        assert!(compiled.success(), "compiling {source} failed");
        ar.arg(object);
    }
    assert!(
        ar.status().expect("could not launch ar").success(),
        "archiving the Metal code failed"
    );
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=clef_metal");
    println!("cargo::rustc-link-lib=framework=Foundation");
    println!("cargo::rustc-link-lib=framework=Metal");
    println!("cargo::rustc-link-lib=framework=CoreGraphics");
    println!("cargo::rustc-link-lib=framework=ImageIO");
    println!("cargo::rustc-link-lib=objc");
}

fn cuda() {
    println!("cargo::rerun-if-changed=native/cuda");
    println!("cargo::rerun-if-env-changed=CUDA_TOOLKIT_PATH");
    let root = PathBuf::from(std::env::var_os("CUDA_TOOLKIT_PATH").expect("set CUDA_TOOLKIT_PATH"));
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let status = Command::new(root.join("bin/nvcc.exe"))
        .args([
            "-ptx",
            "-arch=compute_89",
            "-O3",
            "native/cuda/kernels.cu",
            "-o",
        ])
        .arg(out.join("clef.ptx"))
        .status()
        .expect("could not launch CUDA nvcc");
    assert!(status.success(), "compiling Clef CUDA kernels failed");
    println!(
        "cargo::rustc-link-search=native={}",
        root.join("lib/x64").display()
    );
    println!("cargo::rustc-link-lib=cublas");
}
