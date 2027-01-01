# Local runtime

The root command requires Python 3.10+ and uses the standard library. Inference stays in separate Rust programs. Use `./air doctor` to check tool paths and assets. `./air list` reports file presence and device choices. It does not initialize hardware. Use `python air` on Windows.

## One request

Run from the repository root. On a Mac, every engine needs an M4 chip or later.

- **VieNeu** on a Mac uses Metal for supported prompt shapes, the CPU matrix unit for everything else and optional Core ML. Its own `./speak` wrapper can fall back to ONNX. The gateway requires the native build. Elsewhere it runs on the CPU. On Windows the gateway loads it again for each request.
- **TinyASR** accepts its native flags before the filename.
- **Clef** uses Metal on macOS and the CPU elsewhere. On Windows, `just build clef --features cuda` builds it for an NVIDIA GPU.

```sh
./air run vieneu --device metal -v "Mai Anh" "Xin chào các bạn." -o hello.wav
./air run tinyasr --device hybrid --offload vad --text hello.wav
./air run clef --input - <<'JSON'
{"model":"clef-flash","state":"The room is empty.","questions":{"person":{"type":"noul","instructions":"Is anyone present?"}}}
JSON
```

## Gateway

`./air serve all` starts a foreground server at `127.0.0.1:8914`. Use a single engine name instead of `all` to limit the routes. Options include `--port 8915`, `--asr-device hybrid`, `--asr-offload vad` and `--idle-seconds 60`. Workers start on demand. Idle workers unload after 300 seconds by default. Use 0 to keep them resident. A pre-existing VieNeu resident process stays under its original owner's control.

Send requests from another terminal. The server processes one request at a time and accepts bodies up to 32 MiB. It binds only to loopback, checks Host and rejects browser Origin headers. It is intended for trusted local clients. Avoid exposing it on a network.

| Method and path | Request | Response |
|---|---|---|
| GET /health | None | Gateway status |
| GET /v1/models or /v1/status | None | Enabled engines, installed files, loaded state, idle policy |
| POST /v1/systemone | [Clef JSON](../models/clef/README.md#api) | Answers and usage |
| POST /v1/cache/clear | Empty JSON object | Clears Clef request and prefix caches |
| POST /v1/audio/speech | JSON with input, optional voice, seed and response_format set to wav | Complete mono 48 kHz WAV |
| POST /v1/audio/transcriptions | Raw WAV bytes | Vietnamese text, word timestamps and language |

```sh
curl -fsS http://127.0.0.1:8914/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Xin chào các bạn.","voice":"Mai Anh"}' -o hello.wav
curl -fsS http://127.0.0.1:8914/v1/audio/transcriptions -H 'Content-Type: audio/wav' --data-binary @hello.wav
./air status
./air stop clef
./air stop all
```

Stopping a model disables its routes until restart. The last stop closes the gateway. Use the same port for status and stop. The control token is local to this checkout. Batch and streaming options remain available through the [direct TinyASR interface](../models/tinyasr/) and [VieNeu interface](../models/vieneu/).
