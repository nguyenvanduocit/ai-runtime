"""Smoke test against real local weights, on a private ephemeral port."""

import json
import subprocess as sp
import sys
from http.client import HTTPConnection

from cli.catalog import ROOT


def check():
    air = [sys.executable, str(ROOT / "air")]
    with sp.Popen([*air, "serve", "all", "--port", "0"], stdout=sp.PIPE, text=True) as process:
        try:
            port = int(process.stdout.readline().strip().rsplit(":", 1)[1])

            def send(path, data=None):
                conn = HTTPConnection("127.0.0.1", port, timeout=180)
                try:
                    body = json.dumps(data).encode() if isinstance(data, dict) else data
                    conn.request("GET" if body is None else "POST", path, body)
                    reply = conn.getresponse()
                    buf = reply.read()
                    assert reply.status == 200, (reply.status, buf[:200])
                    return (
                        buf if reply.getheader("Content-Type") == "audio/wav" else json.loads(buf)
                    )
                finally:
                    conn.close()

            assert not any(x["loaded"] for x in send("/v1/status")["data"])
            audio = send(
                "/v1/audio/speech",
                {
                    "input": "Xin chào các bạn. Hôm nay chúng ta cùng học tiếng Việt.",
                    "voice": "Mai Anh",
                },
            )
            assert audio[:4] == b"RIFF"
            result = send("/v1/audio/transcriptions", audio)
            assert "tiếng việt" in result["text"].lower(), result
            print(result["text"])
            req = {
                "model": "clef-flash",
                "state": "The room is empty. Nobody is present.",
                "questions": {"person": {"type": "noul", "instructions": "Is anyone present?"}},
            }
            first = send("/v1/systemone", req)
            assert first["answers"]["person"]["noul"] < 0.1
            repeat = send("/v1/systemone", req)
            assert repeat["answers"] == first["answers"]
            assert repeat["usage"]["cached_tokens"] == repeat["usage"]["input_tokens"]
            assert send("/v1/cache/clear", {})["status"] == "ok"
            assert all(x["loaded"] for x in send("/v1/status")["data"])
            sp.run([*air, "stop", "clef", "--port", str(port)], check=True)
            assert len(send("/v1/models")["data"]) == 2
            sp.run([*air, "stop", "all", "--port", str(port)], check=True)
            assert process.wait(timeout=15) == 0
        finally:
            if process.poll() is None:
                process.terminate()


if __name__ == "__main__":
    check()
