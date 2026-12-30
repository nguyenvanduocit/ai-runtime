"""Unified commands for the three standalone engines."""

import argparse
import json
import os
import subprocess as sp
import sys
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from cli.catalog import BINARIES, DEVICES, MODELS, doctor, executable, inventory, select
from gateway.server import control_path, serve
from gateway.workers import Clef


def control(args):
    conn = HTTPConnection("127.0.0.1", args.port, timeout=30)
    try:
        if args.command == "status":
            conn.request("GET", "/v1/status")
        else:
            token = control_path(args.port).read_text()
            conn.request("POST", "/_stop/" + args.model, b"", {"Authorization": "Bearer " + token})
        response = conn.getresponse()
        data = json.load(response)
        if response.status != 200:
            raise RuntimeError(data["error"]["message"])
        print(json.dumps(data, indent=2))
    except (FileNotFoundError, ConnectionRefusedError):
        print("No managed gateway running on this port")
    finally:
        conn.close()


def run(name, options):
    if name == "clef":
        p = argparse.ArgumentParser(prog="air run clef")
        p.add_argument("--input", required=True, help="JSON file or - for stdin")
        p.add_argument("--device", choices=DEVICES[name])
        args = p.parse_args(options)
        data = sys.stdin.buffer.read() if args.input == "-" else Path(args.input).read_bytes()
        with Clef() as worker:
            code, body = worker.request("/v1/systemone", data)
        print(body.decode())
        return int(code != 200)
    if name == "vieneu":
        flags = options[: options.index("--")] if "--" in options else options
        if "--device" in flags:
            i = flags.index("--device")
            if flags[i + 1 : i + 2] != ["metal"]:
                raise ValueError("VieNeu native uses Metal with NEON and optional Core ML")
            del options[i : i + 2]
        exe = MODELS / name / "speak"
    else:
        exe = executable(name)
    return sp.call([exe, *options])


def entry():
    parser = argparse.ArgumentParser(prog="air")
    commands = parser.add_subparsers(dest="command", required=True)
    targets = [*BINARIES, "all"]
    commands.add_parser("list", help="list native engines and local files")
    commands.add_parser("doctor", help="show hardware and tool paths")
    commands.add_parser("pull", help="prepare pinned model assets").add_argument(
        "model", choices=targets
    )
    r = commands.add_parser("run", help="run an engine once, forwarding its flags")
    r.add_argument("model", choices=BINARIES)
    r.add_argument("options", nargs=argparse.REMAINDER)
    for command in ("serve", "status", "stop"):
        p = commands.add_parser(command)
        p.add_argument("--port", type=int, default=8914)
        if command != "status":
            p.add_argument("model", nargs="?", choices=targets, default="all")
        if command == "serve":
            p.add_argument(
                "--idle-seconds", type=int, default=300, help="release inactive engines, 0 disables"
            )
            p.add_argument("--asr-device", choices=DEVICES["tinyasr"], default="cpu")
            p.add_argument(
                "--asr-offload", choices=["none", "vad", "decoder", "both"], default="none"
            )
    b = commands.add_parser("bench", help="serialize benchmarks or compare two reports")
    b.add_argument("model", choices=[*targets, "compare"])
    b.add_argument("options", nargs=argparse.REMAINDER)
    a = parser.parse_args()
    if not 0 <= getattr(a, "port", 0) <= 65535 or getattr(a, "idle_seconds", 0) < 0:
        parser.error("Invalid port or idle time")
    if a.command == "list":
        print(json.dumps([inventory(k) for k in BINARIES], indent=2))
    elif a.command == "doctor":
        doctor()
    elif a.command == "run":
        return run(a.model, a.options)
    elif a.command in ("status", "stop"):
        control(a)
    elif a.command == "serve":
        serve(select(a.model), a.port, a.idle_seconds, a.asr_device, a.asr_offload)
    elif a.command == "pull":
        from tools.dev import pull

        for name in select(a.model):
            pull(name)
    elif a.command == "bench":
        from tools.bench import bench

        bench(a.model, a.options)


def main():
    if os.name == "nt":
        toolkit = os.getenv("CUDA_TOOLKIT_PATH") or os.getenv("CUDA_PATH")
        if toolkit:
            os.environ["PATH"] = os.pathsep.join(
                [toolkit + r"\bin\x64", toolkit + r"\bin", os.environ["PATH"]]
            )
    try:
        sys.exit(entry())
    except (OSError, RuntimeError, ValueError, sp.SubprocessError, HTTPException) as e:
        sys.exit(f"air: {e}")
