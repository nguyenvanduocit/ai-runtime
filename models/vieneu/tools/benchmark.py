"""Compare local 48 kHz PCM streams. Run with .venv/bin/python on the Mac mini."""

import argparse
import contextlib
import csv
import ctypes as C
import hashlib
import json
import os
import platform
import shutil
import socket
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter as clock
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
VOICE = "Hải Đăng"
TEXT = {
    "short": "Chào bạn, hôm nay bạn thế nào?",
    "medium": "Xin chào, mình là Hải Đăng. Bạn đang nghe bản thử nghiệm mới, được tạo trực tiếp trên máy Mac mini.",
    "long": "Sáng nay, khi thành phố còn chưa thức giấc, tôi đi bộ dọc theo bờ sông. Gió thổi nhẹ qua những hàng cây, mang theo mùi cà phê mới pha từ một quán nhỏ nằm ngay bên kia đường.",
    "warm": "Hẹn gặp bạn vào một ngày đẹp trời.",
}


def packet(sock, b):
    sock.sendall(len(b).to_bytes(4, "little") + b)


def receive(f):
    header = f.read(4)
    if len(header) != 4:
        raise EOFError("missing header")
    n = int.from_bytes(header, "little")
    data = f.read(n)
    if len(data) != n:
        raise EOFError("short packet")
    return data


def onnx(name, path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from air import pcm16
    from speak import load, stream

    engine = load(reference=name == "onnx")
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(path)
        server.listen()
        while True:
            client, _ = server.accept()
            with client, client.makefile("rb") as f:
                msg = json.loads(receive(f))
                if msg["command"] == "stop":
                    packet(client, b"")
                    return
                np.random.seed(msg["seed"])
                for chunk in stream(engine, msg["text"], msg["voice"]):
                    packet(client, b"\0" + pcm16(chunk))
                packet(client, b"")


def cpu_time(pid):
    # Darwin proc_taskinfo, user and system time in Mach ticks.
    lib = C.CDLL(None)
    info = (C.c_uint64 * 12)()
    scale = (C.c_uint32 * 2)()
    lib.mach_timebase_info(C.byref(scale))
    if lib.proc_pidinfo(pid, 4, 0, info, C.sizeof(info)) != C.sizeof(info):
        raise OSError("proc_pidinfo failed")
    return (info[2] + info[3]) * scale[0] / scale[1] / 1e9


def speak(path, text, voice=VOICE, seed=42, spec=True, profile=False):
    """Return timed PCM16 blocks, the elapsed time and any stage times."""
    b = json.dumps(
        {
            "command": "speak",
            "voice": voice,
            "seed": seed,
            "text": text,
            "speculate": spec,
            "profile": profile,
        },
        ensure_ascii=False,
    ).encode()
    blocks = []
    stages = None
    t = clock()
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(120)
        s.connect(str(path))
        packet(s, b)
        with s.makefile("rb") as f:
            while data := receive(f):
                if data[0] == 2:
                    stages = json.loads(data[1:])
                    continue
                if data[0] != 0:
                    raise RuntimeError(data[1:].decode(errors="replace"))
                blocks.append((clock() - t, data[1:]))
            elapsed = clock() - t
    return blocks, elapsed, stages


def measure(path, key, spec=True, stages=None):
    """Time one prompt. Pass a dict as stages to also collect stage times."""
    blocks, elapsed, spent = speak(path, TEXT[key], spec=spec, profile=stages is not None)
    if stages is not None and spent:
        stages.update(spent)
    raw = b"".join(x for _, x in blocks)
    first = blocks[0][0]
    duration = len(raw) / 96000
    assert duration > 0 and len(raw) % 2 == 0
    return {
        "text": key,
        "first_ms": round(first * 1000, 3),
        "block_ms": len(blocks[0][1]) / 96,
        "total_ms": round(elapsed * 1000, 3),
        "audio_s": duration,
        "x": round(duration / elapsed, 4),
        "pcm_hash": hashlib.sha256(raw).hexdigest(),
    }


@contextlib.contextmanager
def worker(name, info, baseline, directory=None):
    isolated = (
        contextlib.nullcontext(directory)
        if directory is not None
        else tempfile.TemporaryDirectory(dir="/tmp", prefix="vnb-")
    )
    with isolated as tmp:
        d = Path(tmp)
        path = d / ".runtime/voice.sock"
        path.parent.mkdir(mode=0o700, exist_ok=True)
        if path.exists():
            raise RuntimeError("Previous worker left a socket behind")
        env = os.environ.copy()
        env.pop("VIENEU_NO_ANE", None)
        env.pop("VIENEU_LEGACY_PREFILL", None)
        if name == "legacy":
            env["VIENEU_LEGACY_PREFILL"] = "1"
        if name.startswith("onnx"):
            cmd = [sys.executable, __file__, "--worker", name, str(path)]
            exe = ROOT / "speak.py"
        else:
            src = baseline if name == "previous" else ROOT / "native/target/release/vieneu-native"
            exe = d / "native/target/release" / src.name
            info["reused_executable"] = exe.exists()
            if not exe.exists():
                (d / "models").symlink_to(ROOT / "models", target_is_directory=True)
                exe.parent.mkdir(parents=True)
                shutil.copy2(src, exe)
            cmd = [str(exe), "--serve"]
            if name == "no_ane":
                env["VIENEU_NO_ANE"] = "1"
        info["sha256"] = hashlib.sha256(exe.read_bytes()).hexdigest()
        t = clock()
        proc = subprocess.Popen(cmd, env=env)
        try:
            while not path.exists():
                if proc.poll() is not None or clock() - t > 90:
                    raise RuntimeError(f"Cannot start {name}")
                sleep(0.001)
            info["ready_ms"] = round(1000 * (clock() - t), 2)
            info["initial"] = measure(path, "medium")
            info["launch_first_ms"] = round(
                info["ready_ms"] + info["initial"]["first_ms"], 2
            )
            measure(path, "warm")
            yield path, proc.pid
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(10)
                s.connect(str(path))
                packet(s, b'{"command":"stop"}')
                with s.makefile("rb") as f:
                    assert receive(f) == b""
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            assert proc.returncode == 0
            info["peak_rss_mib"] = round(usage.ru_maxrss / 1048576, 2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


def print_stages(profiles):
    """Print median stage times for changed prompts, one column per text."""
    keys = list(dict.fromkeys(x["text"] for x in profiles))
    for engine in dict.fromkeys(x["engine"] for x in profiles):
        rows = [x for x in profiles if x["engine"] == engine and x["mode"] == "fresh"]
        print(f"{engine:16}" + "".join(f"{key:>10}" for key in keys))
        for name in list(rows[0])[4:]:
            values = [st.median(x[name] for x in rows if x["text"] == key) for key in keys]
            print(f"{name:16}" + "".join(f"{v:10.1f}" for v in values))


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "voice": VOICE,
        "seed": 42,
        "rounds": args.rounds,
        "macos": platform.mac_ver()[0],
        "inputs": TEXT,
        "workers": {},
    }
    if args.startups:
        names = ["current", "previous"] if args.paired else ["current"]
        runs = {name: [] for name in names}
        with contextlib.ExitStack() as stack:
            # Keep one isolated installation per build. Each launch still creates
            # a new process and a new socket with an empty prompt cache.
            dirs = {}
            if args.reuse_executable:
                for name in names:
                    dirs[name] = stack.enter_context(
                        tempfile.TemporaryDirectory(dir="/tmp", prefix="vnb-")
                    )
            for i in range(args.startups):
                for name in names if i % 2 == 0 else reversed(names):
                    info = {}
                    with worker(name, info, args.baseline, dirs.get(name)):
                        pass
                    runs[name].append(info)
        for name, trials in runs.items():
            filename = (
                "startups.json" if name == "current" else "previous-startups.json"
            )
            (out / filename).write_text(
                json.dumps(trials, indent=2, ensure_ascii=False)
            )
            print(
                name,
                "median launch to first PCM (ms)",
                st.median(x["launch_first_ms"] for x in trials),
            )
        return
    rows = []
    profiles = []
    meta["interleaved"] = not args.serial

    def save():
        (out / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        if rows:
            with (out / "raw.csv").open("w") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        if profiles:
            with (out / "stages.csv").open("w") as f:
                w = csv.DictWriter(f, fieldnames=list(profiles[0]))
                w.writeheader()
                w.writerows(profiles)

    groups = [[name] for name in args.engines] if args.serial else [args.engines]
    keys = ["short", "medium", "long"]
    for names in groups:
        with contextlib.ExitStack() as stack:
            workers = {}
            for name in names:
                print("starting", name, flush=True)
                info = meta["workers"][name] = {}
                workers[name] = stack.enter_context(worker(name, info, args.baseline))
            for r in range(args.rounds):
                order = r % len(names)
                for name in names[order:] + names[:order]:
                    path, pid = workers[name]
                    sleep(0.08)
                    for key in keys[r % 3 :] + keys[: r % 3]:
                        modes = ["fresh"]
                        if name == "current" or (
                            args.paired and name in ("previous", "legacy")
                        ):
                            modes += (
                                ["repeat", "repeat_off"]
                                if r % 2 == 0
                                else ["repeat_off", "repeat"]
                            )
                        for mode in modes:
                            cpu = cpu_time(pid)
                            stages = {} if args.profile else None
                            result = measure(path, key, mode != "repeat_off", stages)
                            dt = cpu_time(pid) - cpu
                            rows.append(
                                dict(
                                    engine=name,
                                    mode=mode,
                                    trial=r + 1,
                                    cpu_cores=round(dt * 1000 / result["total_ms"], 3),
                                    **result,
                                )
                            )
                            # Older builds and the ONNX worker report no stages.
                            if stages:
                                profiles.append(
                                    dict(engine=name, mode=mode, trial=r + 1, text=key, **stages)
                                )
                    save()
                    print(
                        name,
                        r + 1,
                        [
                            (x["text"], x["first_ms"], x["total_ms"], x["x"])
                            for x in rows
                            if x["trial"] == r + 1
                            and x["engine"] == name
                            and x["mode"] == "fresh"
                        ],
                        flush=True,
                    )
        save()
    fields = ["first_ms", "total_ms", "audio_s", "x", "block_ms", "cpu_cores"]
    table = []
    for engine, mode, key in dict.fromkeys(
        (x["engine"], x["mode"], x["text"]) for x in rows
    ):
        group = [
            x
            for x in rows
            if (x["engine"], x["mode"], x["text"]) == (engine, mode, key)
        ]
        table.append(
            dict(
                engine=engine,
                mode=mode,
                text=key,
                **{k: round(st.median(x[k] for x in group), 3) for k in fields},
                peak_rss_mib=meta["workers"][engine]["peak_rss_mib"],
            )
        )
    with (out / "medians.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    if profiles:
        print_stages(profiles)
    for key in keys:
        hashes = {
            x["pcm_hash"]
            for x in rows
            if x["engine"] in ("current", "previous", "legacy") and x["text"] == key
        }
        if len(hashes) > 1:
            print("PCM differs for", key)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        onnx(*sys.argv[2:])
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--out", default=os.getenv("AIR_BENCH_DIR", "target/benchmark"))
        p.add_argument("--serial", action="store_true")
        p.add_argument(
            "--paired",
            action="store_true",
            help="Run the same fresh and repeated prompts on both Rust builds",
        )
        p.add_argument(
            "--startups",
            type=int,
            default=0,
            help="Run only the current native engine from a fresh process N times",
        )
        p.add_argument("--rounds", type=int, default=5)
        p.add_argument(
            "--profile",
            action="store_true",
            help="Also record the time spent in each stage to stages.csv",
        )
        p.add_argument(
            "--engines",
            nargs="+",
            choices=["current", "previous", "legacy", "no_ane", "onnx", "onnx_turbo"],
            default=["current", "no_ane", "onnx", "onnx_turbo"],
        )
        p.add_argument(
            "--baseline",
            type=Path,
            default=ROOT / "native/target/release/before-stream",
            help="Previous executable, relative to models/vieneu or absolute",
        )
        p.add_argument(
            "--reuse-executable",
            action="store_true",
            help="Keep the same executable on disk across fresh process launches",
        )
        args = p.parse_args()
        if args.reuse_executable and not args.startups:
            p.error("--reuse-executable requires --startups")
        if args.startups < 0 or args.rounds < 1:
            p.error("Expected positive rounds and nonnegative startups")
        run(args)
