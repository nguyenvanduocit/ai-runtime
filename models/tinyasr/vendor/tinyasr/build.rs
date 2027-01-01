//! Compiles the matrix unit (SME2) kernels of `native/cpu/sme.c` for Apple Silicon: Macs and iPhones. Whether the chip
//! has the unit is asked at run time.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=../../native/cpu/sme.c");
    // what chooses the compiler, the SDK and the oldest system
    for name in ["DEVELOPER_DIR", "TOOLCHAINS", "SDKROOT", "MACOSX_DEPLOYMENT_TARGET", "IPHONEOS_DEPLOYMENT_TARGET"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo::rustc-check-cfg=cfg(sme)");
    if env::var_os("CARGO_FEATURE_ACCELERATE").is_none() {
        return;
    }
    let ios = |least: &str| env::var("IPHONEOS_DEPLOYMENT_TARGET").unwrap_or_else(|_| least.into());
    // the SDK, how clang is told the target, and clang's runtime library for it
    let (sdk, target, runtime) = match env::var("TARGET").unwrap().as_str() {
        "aarch64-apple-darwin" => ("macosx", vec!["-arch".to_string(), "arm64".into(), "-mcpu=apple-m4".into()], "clang_rt.osx"),
        "aarch64-apple-ios" => {
            let target = format!("--target=arm64-apple-ios{}", ios("10.0"));
            ("iphoneos", vec![target, "-march=armv8-a+sme2".into()], "clang_rt.ios")
        }
        "aarch64-apple-ios-sim" => {
            let target = format!("--target=arm64-apple-ios{}-simulator", ios("14.0"));
            ("iphonesimulator", vec![target, "-march=armv8-a+sme2".into()], "clang_rt.iossim")
        }
        _ => return,
    };
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let xcrun = || {
        let mut command = Command::new("xcrun");
        command.args(["--sdk", sdk]);
        command
    };
    let run = |cmd: &mut Command| assert!(cmd.status().unwrap().success());
    let object = dir.join("sme.o");
    run(xcrun().args(["clang", "-O3", "-Wall"]).args(target).args(["-c", "../../native/cpu/sme.c", "-o"]).arg(&object));
    run(xcrun().args(["ar", "rcs"]).arg(dir.join("libtinysme.a")).arg(&object));
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=tinysme");
    // rustc leaves out clang's runtime, which saves the ZA state around SME calls.
    let file = format!("--print-file-name=lib{runtime}.a");
    let path = xcrun().args(["clang", &file]).output().unwrap();
    let path = PathBuf::from(String::from_utf8(path.stdout).unwrap().trim());
    if sdk == "macosx" {
        println!("cargo:rustc-link-search=native={}", path.parent().unwrap().display());
        println!("cargo:rustc-link-lib=static={runtime}");
    } else {
        // rustc cannot read the iOS one, which holds several architectures: take ours out of it
        run(xcrun().arg("lipo").arg(&path).args(["-thin", "arm64", "-output"]).arg(dir.join("libtinysme_rt.a")));
        println!("cargo:rustc-link-lib=static=tinysme_rt");
    }
    println!("cargo:rustc-cfg=sme");
}
