# Put the models inside a Rust app

Each engine is a library. Your app loads the model itself and calls it like any other crate: no server, no second program and no network access. The command line tools and servers in this repository use the same libraries.

The interface is the same on every system:

| System | What the engines run on |
|---|---|
| Mac with an M4 chip or later | CPU matrix unit, GPU and Neural Engine |
| iPhone, Android phone (arm64) | CPU |
| Linux (x86-64, arm64), Windows (x86-64) | CPU. On Windows, Clef can use [an NVIDIA GPU](../models/clef/README.md#windows-with-nvidia) instead with its `cuda` feature |

The CPU build looks at the processor when it starts and takes the fastest instructions it has, so one program serves old and new computers. Clef needs about 6 GB for its model, which is more than an app may use on most phones.

## Add the crates

Take the ones you need. Building needs Rust 1.89 or later, with no build flags and no script to run first. For a Mac or an iPhone it also needs Xcode, and for Android the NDK with its linker set in Cargo.

```toml
[dependencies]
vieneu     = { git = "https://github.com/nguyenvanduocit/ai-runtime", rev = "COMMIT" }
tinyasr-vi = { git = "https://github.com/nguyenvanduocit/ai-runtime", rev = "COMMIT" }
clef       = { git = "https://github.com/nguyenvanduocit/ai-runtime", rev = "COMMIT" }
```

`tinyasr-vi` brings its own changed copy of the `tinyasr` crate. Use what `tinyasr_vi` exports instead of depending on `tinyasr` yourself.

## Ship the model files

The models are not in the crates. Run `just setup all` once in this repository, copy the files into your app, for example the `Resources` folder of a Mac bundle, and pass the folder to `open`. A missing file is an error that names it. Files made on one system work on all the others, except the `.mlmodelc` folders, which are for a Mac.

| Crate | Files | Size |
|---|---|---:|
| `vieneu` | From `models/vieneu/models/`: `native.bin`, `sea_g2p.bin`, `int8/tokenizer.json` and, for more speed on a Mac, `ane/*.mlmodelc` | 242 MB |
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
- **Cores.** On the CPU, VieNeu takes the fast cores by default, at most four on ARM and eight on x86-64, and four cores on an iPhone. `VieNeu::open_with(models, Config { threads })` sets another number. TinyASR takes the performance cores of a Mac, one or two threads on an iPhone and at most four elsewhere; set `threads` in the `Options` of `TinyAsr::open_with`. Clef takes one thread per physical core on the CPU; `Options::default().threads(n)` with `Clef::open_with` changes it, up to 256.
- **Async apps.** All calls block. Use `tokio::task::spawn_blocking` or a thread.
- **Audio callbacks.** Keep these calls off the thread that records or plays. Pass blocks through a channel.
- **Model files.** Do not change or cut short a model file while it is open: the engines read from it as they run. To update one, write a new file and open that.
- **Closing.** Dropping the last handle frees the memory of the model.
- **Panics.** VieNeu and Clef report an engine that died as an error. Open it again.

[examples/assistant](../examples/assistant/src/main.rs) is a complete app with all three models. It hears a sentence, decides what it asks for and answers aloud:

```sh
cd examples/assistant
cargo run --release -- ../../models
```
