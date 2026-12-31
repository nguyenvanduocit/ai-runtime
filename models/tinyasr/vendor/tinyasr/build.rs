//! Compiles the matrix unit kernels of `native/cpu/sme.c` for the Apple Silicon build.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=../../native/cpu/sme.c");
    if env::var("TARGET").unwrap() != "aarch64-apple-darwin" || env::var_os("CARGO_FEATURE_ACCELERATE").is_none() {
        return;
    }
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let run = |cmd: &mut Command| assert!(cmd.status().unwrap().success());
    let object = dir.join("sme.o");
    run(Command::new("xcrun").args(["clang", "-O3", "-mcpu=apple-m4", "-Wall", "-c", "../../native/cpu/sme.c", "-o"]).arg(&object));
    run(Command::new("xcrun").args(["ar", "rcs"]).arg(dir.join("libtinysme.a")).arg(&object));
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=tinysme");
    // rustc leaves out clang's runtime, which saves the ZA state around SME calls.
    let runtime = Command::new("xcrun").args(["clang", "--print-file-name=libclang_rt.osx.a"]).output().unwrap();
    let runtime = PathBuf::from(String::from_utf8(runtime.stdout).unwrap().trim());
    println!("cargo:rustc-link-search=native={}", runtime.parent().unwrap().display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
}
