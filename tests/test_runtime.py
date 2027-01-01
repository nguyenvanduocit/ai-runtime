import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from cli.catalog import ROOT
from gateway.server import Gateway
from gateway.workers import VieNeu, Worker
from tools.bench import exclusive, summary


class Fake(Worker):
    closed = False

    def start(self):
        pass

    def close(self):
        self.closed = True

    def transcribe(self, data):
        if data == b"fail":
            raise RuntimeError("private")
        return {"length": len(data)}


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.server = Gateway(["tinyasr"], port=0, idle=300)
        self.server.factories["tinyasr"] = Fake
        self.thread = threading.Thread(target=self.server.run)
        self.thread.start()

    def tearDown(self):
        self.server.done = True
        self.thread.join(timeout=3)
        self.server.server_close()
        self.assertFalse(self.thread.is_alive())

    def send(self, path, body=None, **headers):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=4)
        try:
            conn.request("GET" if body is None else "POST", path, body, headers)
            response = conn.getresponse()
            return response.status, json.load(response)
        finally:
            conn.close()

    def test_lazy_load_reuse_and_expiry(self):
        self.assertFalse(self.send("/v1/models")[1]["data"][0]["loaded"])
        self.assertEqual(self.send("/v1/audio/transcriptions", b"wav"), (200, {"length": 3}))
        first = self.server.active["tinyasr"]
        self.send("/v1/audio/transcriptions", b"again")
        self.assertIs(first, self.server.active["tinyasr"])
        self.server.last["tinyasr"] -= 310
        self.send("/health")
        self.assertFalse(self.send("/v1/status")[1]["data"][0]["loaded"])
        self.assertTrue(first.closed)

    def test_restart_after_failed_request(self):
        status, data = self.send("/v1/audio/transcriptions", b"fail")
        self.assertEqual(status, 503)
        self.assertNotIn("private", str(data))
        self.assertEqual(self.send("/v1/audio/transcriptions", b"ok")[0], 200)

    def test_boundaries(self):
        self.assertEqual(self.send("/v1/systemone", b"{}")[0], 404)
        self.assertEqual(self.send("/health", Host="invalid")[0], 403)
        self.assertEqual(self.send("/health", Origin="https://example.org")[0], 403)
        self.assertEqual(self.send("/_stop/all", b"")[0], 403)
        self.assertEqual(
            self.send("/v1/audio/transcriptions", b"", **{"Content-Length": str(33 << 20)})[0], 413
        )


class ToolsTest(unittest.TestCase):
    def test_vieneu_starts_no_resident_process_on_windows(self):
        with (
            patch("gateway.workers.executable", return_value="vieneu-native.exe"),
            patch("gateway.workers.os.name", "nt"),
            patch("gateway.workers.sp.Popen") as start,
            patch("gateway.workers.sp.check_output") as status,
        ):
            worker = VieNeu()
            worker.start()
            worker.close()
        start.assert_not_called()
        status.assert_not_called()

    def test_benchmark_lock(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(Path, "home", return_value=Path(folder)),
        ):
            with exclusive():
                with self.assertRaises(RuntimeError), exclusive():
                    self.fail("two simultaneous benchmarks")
            with exclusive():
                pass

    def test_offline_cli(self):
        output = subprocess.check_output([sys.executable, ROOT / "air", "list"], cwd=ROOT.parent)
        self.assertEqual({x["id"] for x in json.loads(output)}, {"clef", "tinyasr", "vieneu"})

    def test_existing_reports(self):
        with tempfile.TemporaryDirectory() as base:
            p = Path(base)
            for name, file in (("clef", "clef.json"), ("tinyasr", "tinyasr-hybrid.json")):
                (p / "benchmark.json").write_bytes((ROOT / "docs/data" / file).read_bytes())
                self.assertTrue(summary(name, p))
            (p / "medians.csv").write_bytes(
                (ROOT / "models/vieneu/benchmarks/m4-metal/medians.csv").read_bytes()
            )
            self.assertIn("current.fresh.short.first_ms", summary("vieneu", p))
