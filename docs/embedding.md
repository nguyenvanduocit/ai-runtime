# Put the models inside a Rust app

Each engine is a library. Your app loads the model itself and calls it like any other crate: no server, no second program and no network access. The command line tools and servers in this repository use the same libraries.

VieNeu runs on a Mac with an M4 chip or later. So does TinyASR. Clef also runs [on Windows with an NVIDIA GPU](../models/clef/README.md#windows-with-nvidia), with the same interface.

## Add the crates

Take the ones you need. Building needs Rust 1.89 or later and Xcode Command Line Tools, with no build flags and no script to run first.

```toml
[dependencies]
vieneu     = { git = "https://github.com/nguyenvanduocit/ai-runtime", rev = "COMMIT" }
tinyasr-vi = { git = "https://github.com/nguyenvanduocit/ai-runtime", rev = "COMMIT" }
clef       = { git = "https://github.com/nguyenvanduocit/ai-runtime", rev = "COMMIT" }
```

`tinyasr-vi` brings its own changed copy of the `tinyasr` crate. Use what `tinyasr_vi` exports instead of depending on `tinyasr` yourself.

## Ship the model files

The models are not in the crates. Run `just setup all` once in this repository, copy the files into your app, for example the `Resources` folder of a Mac bundle, and pass the folder to `open`. A missing file is an error that names it.

| Crate | Files | Size |
|---|---|---:|
| `vieneu` | From `models/vieneu/models/`: `native.bin`, `sea_g2p.bin`, `int8/tokenizer.json` and, for more speed, `ane/*.mlmodelc` | 242 MB |
| `tinyasr-vi` | From `models/tinyasr/models/`: `vi.tzf`, `silero_vad.onnx`. For the Neural Engine and hybrid mode also `zap-v1.mlmodelc` | 43 MB |
| `clef` | `models/clef/model/` | 6.2 GB |

Check the terms of each model before you distribute it. The [credits](../README.md#credits-and-licenses) link to them.

## Speak

```rust
use vieneu::{Options, VieNeu};

let tts = VieNeu::open(models)?;
let options = Options { voice: "Hải Đăng".into(), ..Options::default() };
for block in tts.stream("Chào bạn, hôm nay bạn thế nào?", &options)? {
    speaker.play(&block?);   // f32 samples, 48 kHz mono
}
```

Generation runs ahead of the reader. Drop the iterator to stop in the middle of a sentence. `speak` takes a callback instead, and `voices` lists the names.

## Listen

```rust
use tinyasr_vi::{Event, TinyAsr, VoiceDetector};

let asr = TinyAsr::open(models)?;
let text = asr.transcribe_i16(&recording)?.text();   // 16 kHz mono

let mut live = asr.live()?;                          // or audio as it arrives
for event in live.push_i16(&block)? {
    match event {
        Event::Partial(words) => show(words),        // can still change
        Event::Commit(words) => append(words),
        Event::Replace(words) => replace_all(words),
    }
}

let mut detector = VoiceDetector::open(models)?;     // is anyone speaking?
let speaking = detector.probability_i16(&frame) > 0.5;   // 512 samples, 32 ms
```

`live_with` also takes 48 kHz audio and can leave out the previews. `open_with` selects the GPU or the Neural Engine. The [device table](../models/tinyasr/README.md#which-device-to-use) says when that helps.

## Decide

```rust
use clef::{Clef, Request};

let clef = Clef::open(model)?;
let reply = clef.ask(
    &Request::new(text)
        .noul("urgent", "Is this urgent?")
        .choice("wish", "What does the speaker want?", [("music", "Play music"), ("light", "Switch a light")]),
)?;
let urgent = reply.noul("urgent");             // probability of yes
let wish = &reply.choice("wish").unwrap().name;
```

`image` adds a PNG, JPEG or WebP file, `score` asks for a place on a scale, and `ask_json` takes the [JSON of the server](../models/clef/README.md#api).

## Good to know

- **Open once, at the start of the app.** Loading takes most of the time. Keep the handle.
- **Threads.** `VieNeu` and `Clef` have a thread of their own and take one request at a time. Clone the handle to use it elsewhere. A process can have one of each open. `TinyAsr` runs on the caller's thread, and several threads can share one through an `Arc`.
- **Async apps.** All calls block. Use `tokio::task::spawn_blocking` or a thread.
- **Audio callbacks.** Keep these calls off the thread that records or plays. Pass blocks through a channel.
- **Closing.** Dropping the last handle frees the memory of the model.
- **Panics.** VieNeu and Clef report an engine that died as an error. Open it again.

[examples/assistant](../examples/assistant/src/main.rs) is a complete app with all three models. It hears a sentence, decides what it asks for and answers aloud:

```sh
cd examples/assistant
cargo run --release -- ../../models
```
