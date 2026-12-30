"""Fetch just the pinned Rust sources and Vietnamese models, without the other languages."""
import concurrent.futures
import gzip
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
REVISION = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
UPSTREAM = f"https://raw.githubusercontent.com/dkaraush/tinyasr/{REVISION}/"


CACHE = ROOT / "vendor" / "cache" / "upstream"


def fetch(line):
    digest, name = line.split("  ")
    dest = CACHE / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            part = Path(tmp) / "download"
            subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "240",
                            "-o", str(part), UPSTREAM + name], check=True)
            verify(part, digest)
            part.replace(dest)
    else:
        verify(dest, digest)

    if name.endswith(".gz"):
        model = (ROOT / name).with_suffix("")
        model.parent.mkdir(exist_ok=True)
        if model.is_file():
            with gzip.open(dest, "rb") as src, model.open("rb") as current:
                while (block := src.read(1024 * 1024)) == current.read(1024 * 1024):
                    if not block:
                        return
        with tempfile.TemporaryDirectory(dir=model.parent) as tmp:
            output = Path(tmp) / model.name
            with gzip.open(dest, "rb") as src, output.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            output.replace(model)
        print("Ready:", model.name)


def verify(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")


if __name__ == "__main__":
    manifest = (ROOT / "upstream.sha256").read_text().splitlines()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, manifest))

    # Keep the verified downloads pristine, patch a separate build tree.
    with tempfile.TemporaryDirectory(dir=ROOT / "vendor") as tmp:
        source = Path(tmp) / "tinyasr"
        shutil.copytree(CACHE, source, ignore=shutil.ignore_patterns("models"))
        subprocess.run(["patch", "-s", "-p1", "-i", str(ROOT / "accelerate.patch")],
                       cwd=source, check=True)
        for path in source.rglob("*"):
            if path.is_file():
                dest = ROOT / "vendor" / "tinyasr" / path.relative_to(source)
                if not dest.is_file() or path.read_bytes() != dest.read_bytes():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(dest)
