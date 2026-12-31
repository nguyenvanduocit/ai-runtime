"""One benchmark at a time across this user's checkouts. Preserve raw model reports."""

import csv
import json
import os
import platform
import subprocess as sp
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from cli.catalog import MODELS, ROOT, executable, select


@contextmanager
def exclusive():
    directory = Path.home() / ".cache" / "ai-runtime"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "benchmark.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another air benchmark is running under this account") from exc
        yield


def summary(name, directory):
    if name == "vieneu":
        if (directory / "startups.json").exists():
            rows = json.loads((directory / "startups.json").read_text())
            return {"startup.first_ms": median(r["launch_first_ms"] for r in rows)}
        with (directory / "medians.csv").open() as f:
            return {
                ".".join((r["engine"], r["mode"], r["text"], k)): float(r[k])
                for r in csv.DictReader(f)
                for k in ("first_ms", "total_ms")
            }
    data = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
    if name == "tinyasr":
        return {
            k + ".warm_pair_ms": median(t for r in runs for t in r["warm"]) * 1000
            for k, runs in data["runs"].items()
        }
    return {
        state + "." + k + "_ms": median(
            r[k]["latency_ms"] for r in data["runs"] if r["state"] == state
        )
        for state in data["states"]
        for k in ("cleared", "reused")
    }


def compare(paths):
    if len(paths) != 2:
        raise ValueError("Expected two report directories")
    a, b = [json.loads((Path(path) / "report.json").read_text()) for path in paths]
    if (
        any(a[k] != b[k] for k in ("model", "options", "platform"))
        or a["metrics"].keys() != b["metrics"].keys()
    ):
        raise ValueError("Choose reports with matching models, options, platforms and metrics")
    for k, v in a["metrics"].items():
        print(f"{k}: {v:.3f} -> {b['metrics'][k]:.3f} ({b['metrics'][k] - v:+.3f} ms)")


def bench(model, options):
    if model == "compare":
        return compare(options)
    if (model in ("all", "clef") and options) or any(opt.startswith("--out") for opt in options):
        raise ValueError(
            "Use model-specific flags for a single speech model. air chooses output paths."
        )
    if options in (["--help"], ["-h"]):
        if model not in ("vieneu", "tinyasr"):
            print("Use air bench clef or air bench all without model-specific options.")
            return
        sp.run([sys.executable, "tools/benchmark.py", "--help"], cwd=MODELS / model, check=True)
        return
    with exclusive():
        for name in select(model):
            executable(name)
            root = MODELS / name
            python = root / ".venv/bin/python" if name == "vieneu" else sys.executable
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            out = ROOT / "benchmarks/runs" / name / stamp
            out.mkdir(parents=True)
            print(out, flush=True)
            report = dict(model=name, options=options, utc=stamp, platform=platform.platform())
            if (ROOT / ".git").exists():
                report["commit"] = sp.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip()
                report["dirty"] = bool(sp.check_output(["git", "status", "--porcelain"], cwd=ROOT))
            sp.run(
                [python, "tools/benchmark.py", *options],
                cwd=root,
                check=True,
                env=dict(os.environ, AIR_BENCH_DIR=str(out)),
            )
            report["metrics"] = summary(name, out)
            (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
