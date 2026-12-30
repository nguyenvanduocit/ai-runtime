"""Local, serial gateway. Load each engine on demand and reclaim idle children."""

import json
import os
import secrets
import signal
import subprocess
import sys
import time
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, HTTPServer

from cli.catalog import ROOT, inventory
from gateway.workers import Clef, TinyASR, VieNeu

ROUTES = {
    "/v1/systemone": "clef",
    "/v1/cache/clear": "clef",
    "/v1/audio/transcriptions": "tinyasr",
    "/v1/audio/speech": "vieneu",
}


def control_path(port):
    return ROOT / ".runtime" / f"gateway-{port}.key"


class Gateway(HTTPServer):
    def __init__(self, names, port=8914, idle=300, device="cpu", offload="none"):
        self.factories = {
            k: factory
            for k, factory in (
                ("clef", Clef),
                ("tinyasr", lambda: TinyASR(device, offload)),
                ("vieneu", VieNeu),
            )
            if k in names
        }
        self.active = {}
        self.last = {}
        self.idle = idle
        self.token = secrets.token_hex()
        self.done = False
        super().__init__(("127.0.0.1", port), Handler)
        self.timeout = 0.5

    def release(self, name):
        if name in self.active:
            self.active.pop(name).close()
            self.last.pop(name, None)

    def expire(self):
        for name, worker in list(self.active.items()):
            crashed = worker.process is not None and worker.process.poll() is not None
            if crashed or (self.idle and time.monotonic() - self.last[name] >= self.idle):
                self.release(name)

    def run(self):
        path = control_path(self.server_port)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        tmp = path.with_suffix("." + secrets.token_hex(8))
        with open(tmp, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
            f.write(self.token)
        os.replace(tmp, path)
        try:
            print(f"air ready on http://127.0.0.1:{self.server_port}", flush=True)
            while not self.done:
                self.expire()
                self.handle_request()
        finally:
            for name in list(self.active):
                self.release(name)
            path.unlink(missing_ok=True)

    def infer(self, name, path, body):
        if name not in self.active:
            self.active[name] = self.factories[name]().__enter__()
        worker = self.active[name]
        try:
            if name == "clef":
                code, result = worker.request(path, body)
                return code, result, "application/json"
            if name == "tinyasr":
                return 200, worker.transcribe(body), "application/json"
            return 200, worker.speech(body), "audio/wav"
        except ValueError:
            raise
        except Exception:
            self.release(name)
            raise
        finally:
            if name in self.active:
                self.last[name] = time.monotonic()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def respond(self, code, obj, mime="application/json"):
        data = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def error(self, code, reason):
        self.respond(code, {"error": {"message": reason}})

    def local(self):
        host = self.headers.get("Host", "").lower()
        return host in {
            f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")
        } and not self.headers.get("Origin")

    def do_GET(self):
        s = self.server
        if not self.local():
            return self.error(403, "Local clients only")
        if self.path == "/health":
            return self.respond(200, {"status": "ok"})
        if self.path in ("/v1/status", "/v1/models"):
            return self.respond(
                200,
                {
                    "data": [dict(inventory(k), loaded=k in s.active) for k in s.factories],
                    "idle_seconds": s.idle,
                },
            )
        self.error(404, "Unknown endpoint")

    def do_POST(self):
        s = self.server
        if not self.local():
            return self.error(403, "Local clients only")
        if self.path.startswith("/_stop/"):
            if self.headers.get("Authorization") != "Bearer " + s.token:
                return self.error(403, "Use air stop")
            name = self.path.removeprefix("/_stop/")
            if name == "all":
                s.done = True
            elif name in s.factories:
                s.release(name)
                del s.factories[name]
                s.done = not s.factories
            else:
                return self.error(404, "Model not served")
            return self.respond(200, {"stopped": name})
        name = ROUTES.get(self.path)
        if name not in s.factories:
            return self.error(404, "Unknown endpoint or model not served")
        try:
            n = int(self.headers.get("Content-Length", "-1"))
            if n < 0 or self.headers.get("Transfer-Encoding"):
                return self.error(411, "Content-Length required")
            if n > 32 << 20:
                return self.error(413, "Body too large")
            body = self.rfile.read(n)
            if len(body) != n:
                raise ValueError("Incomplete request")
            if name == "vieneu":
                body = json.loads(body)
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
            response = s.infer(name, self.path, body)
        except ValueError as e:
            return self.error(400, str(e))
        except (RuntimeError, OSError, HTTPException, subprocess.SubprocessError) as e:
            print(f"{name} error: {type(e).__name__}", file=sys.stderr)
            return self.error(503, f"{name} failed. Check air doctor and the engine log")
        self.respond(*response)


def serve(names, port, idle, device, offload):
    with Gateway(names, port, idle, device, offload) as server:

        def stop(*_):
            server.done = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        server.run()
