"""Rebuild the CPU control for the M4 comparison using the measured CLI sources."""

import os
import subprocess
from pathlib import Path

REVISION = "7bda5199267a0dc8a24a472c7f319a242bfaa788"


def source(name):
    return subprocess.check_output(
        ["git", "show", f"{REVISION}:models/tinyasr/{name}"], text=True
    )


def main():
    root = Path("models/tinyasr").resolve()
    work = root / "target/upstream-c2e03f2"
    src = work / "src"
    src.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["shasum", "-a", "256", "-c", "-"],
        input=source("upstream.sha256"),
        text=True,
        cwd=root / "vendor/cache/upstream",
        check=True,
    )
    if not (work / "models").exists():
        (work / "models").symlink_to(root / "models", target_is_directory=True)

    # Use the original library without the local Accelerate feature or GPU hooks.
    manifest = source("Cargo.toml").split("[features]")[0]
    manifest = manifest.replace('"vendor/tinyasr"', '"../../vendor/cache/upstream"')
    (work / "Cargo.toml").write_text(manifest + "[features]\ndefault = []\naccelerate = []\n")
    (work / "Cargo.lock").write_text(source("Cargo.lock"))
    (src / "live.rs").write_text(source("src/live.rs"))

    # Keep the same vDSP resampler in both WAV readers.
    decimate = source("src/decimate.rs").replace('feature = "accelerate", ', "")
    (src / "decimate.rs").write_text(decimate)

    # Match the library's single-thread default while retaining --threads.
    cli = source("src/main.rs")
    cli = cli[:cli.index("fn default_threads()")] + (
        "fn default_threads() -> usize { 1 }\n\n"
    ) + cli[cli.index("fn run()"):]
    (src / "main.rs").write_text(cli)

    # Upstream only supports the non-batched VAD branch.
    audio = source("src/audio.rs")
    prefix, body = audio.split("    // WAV input", 1)
    branch, suffix = body.split("    pass.finish();", 1)
    regular = branch.split("    } else {\n", 1)[1].rsplit("    }", 1)[0]
    (src / "audio.rs").write_text(prefix + regular + "    pass.finish();" + suffix)

    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--offline"],
        cwd=work,
        env=dict(os.environ, RUSTFLAGS="-C target-cpu=native"),
        check=True,
    )


if __name__ == "__main__":
    main()
