use std::{path::PathBuf, process::Command};

fn main() {
    println!("cargo::rerun-if-changed=kernels.cu");
    println!("cargo::rerun-if-env-changed=CUDA_TOOLKIT_PATH");
    assert_eq!(
        std::env::var("TARGET").unwrap(),
        "x86_64-pc-windows-msvc",
        "this engine is for Windows x64 with NVIDIA CUDA"
    );
    let root = PathBuf::from(std::env::var_os("CUDA_TOOLKIT_PATH").expect("set CUDA_TOOLKIT_PATH"));
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let status = Command::new(root.join("bin/nvcc.exe"))
        .args(["-ptx", "-arch=compute_89", "-O3", "kernels.cu", "-o"])
        .arg(out.join("tinyasr.ptx"))
        .status()
        .expect("could not launch CUDA nvcc");
    assert!(status.success(), "compiling the TinyASR kernels failed");
}
