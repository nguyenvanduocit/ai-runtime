"""Adapters for the existing process protocols. Each owns only its children."""

import json
import os
import subprocess as sp
import tempfile
import time
from http.client import HTTPConnection
from pathlib import Path

from cli.catalog import MODELS, executable


class Worker:
    process = None

    def close(self):
        p = self.process
        if p is not None:
            self.process = None
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except sp.TimeoutExpired:
                    p.kill()
                    p.wait()
            for stream in (p.stdin, p.stdout):
                if stream:
                    stream.close()

    def __enter__(self):
        try:
            self.start()
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *_):
        self.close()


class Clef(Worker):
    def start(self):
        exe = executable("clef")
        model = MODELS / "clef" / "model"
        self.process = sp.Popen([exe, model, "0"], stdout=sp.PIPE, text=True)
        line = self.process.stdout.readline().strip()
        if not line.startswith("ready on http://127.0.0.1:"):
            raise RuntimeError("Clef failed to start")
        self.port = int(line.rsplit(":", 1)[1].split("/")[0])

    def request(self, path, data):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=180)
        try:
            conn.request("POST", path, data, {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()


class TinyASR(Worker):
    def __init__(self, device="cpu", offload="none"):
        self.options = ["--device", device, "--offload", offload]

    def start(self):
        self.process = sp.Popen(
            [executable("tinyasr"), *self.options, "--batch"],
            stdin=sp.PIPE,
            stdout=sp.PIPE,
            text=True,
            encoding="utf-8",
        )

    def transcribe(self, wav):
        if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
            raise ValueError("Expected a WAV file")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.wav"
            path.write_bytes(wav)
            self.process.stdin.write(str(path) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("TinyASR stopped")
            result = json.loads(line)
            if "error" in result:
                raise ValueError("Invalid or unsupported WAV")
            result.pop("file", None)
            return result


class VieNeu(Worker):
    def running(self):
        return sp.check_output([self.exe, "--status"], timeout=5).strip() == b"running"

    def start(self):
        self.exe = executable("vieneu")
        if os.name == "nt":
            # No resident process without Unix sockets. Each request loads the model.
            return
        if self.running():
            # A separately started resident process belongs to the user.
            return
        self.process = sp.Popen([self.exe, "--serve"], stdin=sp.DEVNULL, stdout=sp.DEVNULL)
        deadline = time.monotonic() + 60
        while not self.running():
            if self.process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("VieNeu failed to start")
            time.sleep(0.05)

    def close(self):
        # Ask our resident worker to unlink its own Unix socket before exiting.
        if self.process is not None and self.process.poll() is None:
            try:
                sp.run([self.exe, "--stop"], check=True, timeout=5, stdout=sp.DEVNULL)
                self.process.wait(timeout=5)
            except (OSError, sp.SubprocessError):
                pass
        super().close()

    def speech(self, data):
        text = data.get("input")
        voice, seed = data.get("voice", "Mai Anh"), data.get("seed", 42)
        if not isinstance(text, str) or not text.strip() or len(text) > 4096:
            raise ValueError("input must contain 1 to 4096 characters")
        if not isinstance(voice, str) or len(voice) > 128 or "\x00" in voice + text:
            raise ValueError("Invalid voice or input")
        if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError("Invalid seed")
        if data.get("response_format", "wav") != "wav":
            raise ValueError("Only WAV output is supported")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "speech.wav"
            sp.run(
                [self.exe, "-o", path, "-v", voice, "--seed", str(seed), "--", text],
                check=True,
                stdout=sp.DEVNULL,
                timeout=180,
            )
            return path.read_bytes()
