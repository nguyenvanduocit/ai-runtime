use std::{env, path::Path, process::Command};
fn main() {
    let out = env::var("OUT_DIR").unwrap();
    println!("cargo:rerun-if-changed=metal/prefill.m");
    let obj = format!("{out}/apple.o");
    println!("cargo:rerun-if-changed=apple.m");
    println!("cargo:rerun-if-changed=ane.m");
    println!("cargo:rerun-if-changed=sme.c");
    assert!(
        Command::new("clang")
            .args([
                "-O3",
                "-mcpu=apple-m4",
                "-fobjc-arc",
                "-c",
                "apple.m",
                "-o",
                &obj
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("ar")
            .args(["rcs", &format!("{out}/libvn.a"), &obj])
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=vn");
    // rustc leaves out clang's runtime, which saves the ZA state for SME calls.
    // As a library it reaches the final link of any program that uses this crate.
    let runtime = Command::new("clang")
        .arg("--print-file-name=libclang_rt.osx.a")
        .output()
        .unwrap();
    let runtime = String::from_utf8(runtime.stdout).unwrap();
    let folder = Path::new(runtime.trim()).parent().unwrap();
    println!("cargo:rustc-link-search=native={}", folder.display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
    for lib in ["Foundation", "Metal", "Accelerate", "CoreML"] {
        println!("cargo:rustc-link-lib=framework={lib}");
    }
}
