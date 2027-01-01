"""Make the files the native engine reads, on any system: native.bin, sea_g2p.bin and the tokenizer.

Downloads the pinned models and packs them. Run it with a Python that has requirements.txt
installed. The Core ML files of a Mac are made by setup-native.sh.
"""

import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script):
    subprocess.run([sys.executable, str(ROOT / script)], check=True)


def install(source, target):
    """Copy a file that a running engine may have mapped."""
    if target.is_file() and filecmp.cmp(source, target, shallow=False):
        return
    # Writing over a mapped file ends the engine. Replacing the file leaves it the old one.
    handle, part = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".part")
    os.close(handle)
    try:
        shutil.copy(source, part)
        os.replace(part, target)
    finally:
        Path(part).unlink(missing_ok=True)


def main():
    run("fetch.py")
    install(files("sea_g2p") / "sea_g2p.bin", ROOT / "models/sea_g2p.bin")
    run("tools/pack.py")
    print(ROOT / "models")


if __name__ == "__main__":
    main()
