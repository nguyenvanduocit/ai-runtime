"""Measure a follow-up on the same state with and without Clef prompt reuse."""

import os
import json
import subprocess
from http.client import HTTPConnection
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
QUESTION = {
    "room": {
        "type": "choice",
        "instructions": "What is the state of the room?",
        "criteria": {"empty": "No people", "asleep": "Someone is sleeping", "awake": "Someone is awake"},
    },
    "brightness": {
        "type": "score",
        "instructions": "How bright is the room?",
        "criteria": ["dark", "dim", "bright"],
    },
    "person": {"type": "noul", "instructions": "Is anyone present?"},
}
PRIME = {"light": {"type": "noul", "instructions": "Is the light on?"}}
END = "The room is brightly lit, and a man is sitting at the table reading a book."
STATES = {"short": END, "long": "The room has a table and chairs. " * 78 + END}


def post(addr, route, data):
    conn = HTTPConnection(addr, timeout=90)
    try:
        conn.request("POST", route, json.dumps(data), {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = json.load(response)
        if response.status != 200:
            raise RuntimeError(body)
        return body
    finally:
        conn.close()


def run(addr):
    def ask(state, questions):
        return post(
            addr, "/v1/systemone", {"model": "clef-flash", "state": state, "questions": questions}
        )

    def clear():
        post(addr, "/v1/cache/clear", {})

    runs = []
    for key, state in STATES.items():
        clear()
        ask(state, PRIME)
        expected = ask(state, QUESTION)["answers"]
        assert expected["room"]["choice"] == "awake"
        for i in range(6):
            pair = {}
            # Alternate whether the cleared or primed measurement comes first.
            for primed in (False, True) if i % 2 == 0 else (True, False):
                clear()
                if primed:
                    ask(state, PRIME)
                response = ask(state, QUESTION)
                usage = response["usage"]
                assert (usage["cached_tokens"] > 0) == primed
                assert usage["output_tokens"] == 0 and response["answers"] == expected
                pair["reused" if primed else "cleared"] = usage
            runs.append({"state": key, "trial": i + 1, **pair})
            print(key, i + 1, pair, flush=True)
        print(
            key,
            {
                k: median(r[k]["latency_ms"] for r in runs if r["state"] == key)
                for k in ("cleared", "reused")
            },
        )
    return runs


if __name__ == "__main__":
    with subprocess.Popen(
        [ROOT / "target/release/clef", ROOT / "model", "0"], stdout=subprocess.PIPE, text=True
    ) as server:
        try:
            ready = server.stdout.readline().strip()
            assert ready.startswith("ready on http://127.0.0.1:")
            data = run(ready.split("://")[1].split("/")[0])
        finally:
            server.terminate()
    result = {"states": STATES, "prime": PRIME, "questions": QUESTION, "runs": data}
    (Path(os.getenv("AIR_BENCH_DIR", ROOT / "target")) / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
