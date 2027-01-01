"""Developer commands delegate to each engine's existing build."""

import argparse
import os
import shutil
import subprocess as sp
import sys

from cli.catalog import APPLE, BINARIES, MODELS, ROOT, binary, installed, select

REVISION = "b5adbe2c3a95200d4bf04a0727c8ec457157d5e1"


def call(folder, *cmd, native=False):
    env = os.environ.copy()
    if native:
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-cpu=native").strip()
    sp.run(cmd, cwd=folder, check=True, env=env)


def pull(name):
    root = MODELS / name
    if name == "clef":
        if installed(name):
            print("Using existing Clef checkpoint")
            return
        hf = ["hf"] if shutil.which("hf") else ["uvx", "--from", "huggingface-hub", "hf"]
        call(
            root,
            *hf,
            "download",
            "mlx-community/clef-flash-4bit",
            "--revision",
            REVISION,
            "--local-dir",
            "model",
        )
    elif name == "tinyasr":
        call(root, sys.executable, "setup.py")
    else:
        call(root, "./setup.sh")


def command(action, name, features=None):
    root = MODELS / name
    if action == "setup":
        if name == "tinyasr":
            if APPLE:
                call(root, "./build-apple.sh")
                return
        pull(name)
        if name == "vieneu":
            return
        action = "build"
    if action == "build" and name == "tinyasr" and APPLE:
        call(root, "./build-native.sh")
        return
    packages = [root]
    if name == "vieneu":
        packages.append(root / "native")
    extra = ["--features", features] if features else []
    for package in packages:
        # Other computers pick their instructions at run time, as an app that embeds the crate does.
        native = APPLE and (name == "tinyasr" or (name == "vieneu" and package == root))
        if action == "clean":
            call(package, "cargo", "clean", "--target-dir", "target")
        elif action == "lint":
            call(package, "cargo", "fmt", "--check")
            call(
                package,
                "cargo",
                "clippy",
                "--release",
                "--locked",
                "--all-targets",
                *extra,
                "--",
                "-D",
                "warnings",
                native=native,
            )
        elif action == "build":
            call(package, "cargo", "build", "--release", "--locked", *extra, native=native)
        else:
            flags = ["--include-ignored"] if action == "verify" else []
            call(
                package,
                "cargo",
                "test",
                "--locked",
                "--release",
                *extra,
                "--",
                "--test-threads=1",
                *flags,
                native=native,
            )
    if action == "verify" and name == "vieneu" and APPLE:
        listen(root)


def listen(root):
    """Check VieNeu's speech with TinyASR when both engines are installed."""
    python = root / ".venv/bin/python"
    if not (python.is_file() and binary("tinyasr").is_file() and installed("tinyasr")):
        print("Skipping the listening check. It needs the VieNeu .venv and TinyASR")
        return
    call(root, str(python), "tools/listen.py")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["setup", "build", "test", "verify", "lint", "clean"])
    p.add_argument("model", choices=[*BINARIES, "all"])
    p.add_argument("--features", help="Cargo features of one model, such as cuda for clef")
    args = p.parse_args()
    if args.features and args.model == "all":
        p.error("--features needs one model")
    if args.action in ("test", "verify", "lint") and args.model == "all":
        if args.action == "lint":
            for op in (["check"], ["format", "--check"]):
                call(ROOT, "uvx", "ruff@0.17.8", *op, "air", "cli", "gateway", "tools", "tests")
        else:
            call(ROOT, sys.executable, "-m", "unittest", "discover", "-s", "tests")
    for name in select(args.model):
        command(args.action, name, args.features)
    if args.action == "verify" and args.model == "all":
        call(ROOT, sys.executable, "-m", "tools.check_gateway")
        if APPLE:
            example = ROOT / "examples/assistant"
            call(example, "cargo", "run", "--release", "--locked", "--", str(MODELS))


if __name__ == "__main__":
    try:
        main()
    except sp.CalledProcessError as e:
        sys.exit(e.returncode)
