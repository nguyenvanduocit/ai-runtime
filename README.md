[![AI Runtime on Mac mini M4. VieNeu-TTS by Phạm Nguyễn Ngọc Bảo, TinyASR by Dmytro Karaush and Clef Flash by Cloudflare. QR code links to the repository.](docs/figures/ai-runtime-m4-qr.png)](https://github.com/nguyenvanduocit/ai-runtime)

# AI Runtime

Three AI models that run entirely on your own computer or phone: one speaks Vietnamese, one transcribes it and one answers questions about a text or an image. After setup, no text or audio leaves the machine.

![On a Mac mini M4, a 5 s sentence takes 0.24 s instead of 0.61 s with the original ONNX engine. 36 recordings take 1.05 s on the CPU or 0.52 s in hybrid mode instead of 1.54 s with the original library. A question about a cached long text takes 1.22 s instead of 4.00 s.](docs/figures/overview.svg)

| Engine | What it does | Measured on a Mac mini M4 |
|---|---|---|
| [**VieNeu**](models/vieneu/) | Vietnamese text to speech, 25 voices | First sound after 36 ms. Speaks about 20× faster than real time |
| [**TinyASR**](models/tinyasr/) | Vietnamese speech to text with word times | First line 58 ms after launch. Over 200× faster than real time on a batch |
| [**Clef**](models/clef/) | Yes/no, choice and score answers about text and images | 1.2 s for three new questions about a text it has already read |

**Requirements:** a Mac with an **M4 chip or later** and macOS 26 or later. M1, M2 and M3 are not supported. The engines also run on [the CPU of Linux, Windows, Android and iOS](#other-systems).

[Quick start](#quick-start) · [Other systems](#other-systems) · [Use it in a Rust app](#use-it-in-a-rust-app) · [Why it is fast](#why-it-is-fast) · [Command line and local API](docs/runtime.md) · [How it was measured](docs/README.md)

## Quick start

Install Rust with rustup, Xcode Command Line Tools, Python 3.10 or later, uv, curl and just. Then run from the repository root:

```sh
./air doctor        # Check the Mac and the tools
just setup all      # Download the models and build the engines

./air run vieneu -v "Hải Đăng" "Chào bạn, hôm nay bạn thế nào?" -o chao.wav
./air run tinyasr --text chao.wav
```

Setup is the only step that needs the internet. For a smaller installation, name one engine, as in `just setup tinyasr`.

### Start the Clef server

```sh
just setup clef     # Downloads a 6.2 GB model
./air serve clef
```

The server listens on this Mac only and loads the model on the first request. `./air serve all` adds speech and transcription to the same address. The [runtime guide](docs/runtime.md) lists the HTTP routes and shows example requests.

## Other systems

Every engine also runs on the CPU alone, with the same model files and the same Rust interface. The program looks at the processor when it starts and takes the fastest instructions it has, so it needs no build flags.

| System | VieNeu | TinyASR | Clef |
|---|---|---|---|
| Linux, x86-64 and arm64 | CPU | CPU | CPU |
| Windows, x86-64 | CPU or [NVIDIA GPU](models/vieneu/README.md#windows-with-an-nvidia-gpu) | CPU or [NVIDIA GPU](models/tinyasr/README.md#windows-with-nvidia-cuda) | CPU or [NVIDIA GPU](models/clef/README.md#windows-with-nvidia) |
| Android, arm64 | CPU | CPU | Builds, but needs about 6 GB of memory |
| iPhone | CPU | CPU | Builds, but needs about 6 GB of memory |

Speed, accuracy and what was not tested on each system: [VieNeu](models/vieneu/README.md#linux-windows-android-and-ios-cpu-only) · [TinyASR](models/tinyasr/README.md#iphone-android-linux-and-windows-on-the-cpu) · [Clef](models/clef/README.md#cpu)

## Use it in a Rust app

Each engine is also a library that runs inside your program, with no server and no second process:

```toml
[dependencies]
vieneu     = { git = "https://github.com/nguyenvanduocit/ai-runtime" }
tinyasr-vi = { git = "https://github.com/nguyenvanduocit/ai-runtime" }
clef       = { git = "https://github.com/nguyenvanduocit/ai-runtime" }
```

```rust
let heard = TinyAsr::open("models/tinyasr")?.transcribe_i16(&recording)?.text();
for block in VieNeu::open("models/vieneu")?.stream(&heard, &Options::default())? {
    speaker.play(&block?);
}
```

The [embedding guide](docs/embedding.md) covers the model files, live audio, threads and a complete example.

## Why it is fast

**1. The CPU work runs on the M4's matrix unit.** The M4 has a part built for multiplying matrices, called SME2, and neural networks do little else. One thread using it does the integer work of about four ordinary CPU threads. VieNeu now generates a clip in 19 to 24% less time and TinyASR finishes a batch on the CPU in 23% less, while both keep fewer cores busy. This is why the M4 is the minimum.

**2. The GPU gets one large job instead of many small ones.** VieNeu reads a new sentence through 12 layers in a single Metal command buffer instead of waiting 48 times. TinyASR does the same for its 23 encoder layers.

**3. Stages overlap.** VieNeu generates the voice on one thread while another turns it into sound, so playback starts before the sentence is finished. In hybrid mode TinyASR prepares one recording while the GPU works on another.

**4. Nothing is read twice.** Clef keeps the text it has read, so a new question only costs the new part. VieNeu starts a repeated sentence in under 10 ms.

**Speed did not cost quality.** Moving to the matrix unit did not change the output: 400 VieNeu clips across all 25 voices match the earlier build byte for byte, and TinyASR returned identical words and times for 112 clips in every device mode.

## The three engines

### VieNeu: text to speech

![Time to generate a whole clip. Short: 213 ms with the original ONNX engine, 110 ms with the earlier Rust build, 89 ms now. Medium: 611, 306 and 238 ms. Long: 1053, 566 and 433 ms.](docs/figures/tts.svg)

- **It starts talking right away.** All 15 test requests returned the first 160 ms of audio in under 90 ms, with the model loaded.
- **It uses a third of the memory.** 299 MiB at peak against 897 MiB for the original engine.
- **It launches quickly.** A new process returns its first sound after about 93 ms when macOS has already checked the program and cached the model file. The first launch after a build takes about 0.4 s.

[Use VieNeu, voices and options](models/vieneu/README.md) · [Measurements](models/vieneu/benchmarks/m4-sme/)

### TinyASR: speech to text

![Launch to the first line for one file: 58 ms on the CPU, 108 to 122 ms in the other modes, 130 ms with the original library. Launch to the last line for 36 files: 0.52 s in hybrid mode, 1.05 s on the CPU, 1.54 s with the original library.](docs/figures/asr.svg)

- **One file: use the default, CPU.** The other modes spend longer loading than they save.
- **Many files: use `--device hybrid`.** It combines the Neural Engine, the GPU and the CPU.
- **GPU already busy: stay on the CPU.** In a [run with competing GPU work](docs/data/tinyasr-contention.json), hybrid mode became the slowest choice.
- **Short sentences get a second try.** When the model hears speech but writes nothing, TinyASR tries again and marks the result as uncertain. [How the retries work](models/tinyasr/README.md#when-the-first-try-is-empty)

[Use TinyASR, live audio and options](models/tinyasr/README.md) · [Measurements](models/tinyasr/benchmarks/m4-sme/)

### Clef: questions about a text or an image

![With the text cached, three questions take 1.19 s instead of 1.37 s on a 327-token input and 1.22 s instead of 4.00 s on a 951-token input.](docs/figures/clef.svg)

- **It scores answers instead of writing them.** You define the questions and the allowed answers, and get probabilities back as JSON.
- **The longer the shared text, the more you save.** Keep the text in `state` the same and change only the questions.

[Use Clef and its API](models/clef/README.md) · [Measurements](models/clef/benchmarks/m4/)

## What the numbers do not show

- They come from one Mac mini M4 with 16 GiB of memory. Other M4 Macs will differ. Other systems are slower and have [their own numbers](#other-systems).
- The transcription tests use two recordings made with VieNeu. They measure speed, not accuracy on real voices or in noise.
- The Clef figures compare a new text with a cached one on the same engine, not with another engine.
- "Original" means VieNeu's own Python and ONNX engine, and the unmodified TinyASR library with four threads.

[How each number was measured and how to repeat it](docs/README.md)

## Work on the code

| Command | What it does |
|---|---|
| `just build all` | Build the three engines after setup |
| `just test all` | Run the tests that need no model files |
| `just verify all` | Add the hardware and model tests and a full request through the gateway |
| `just lint` | Check Python and Rust style |
| `./air bench tinyasr` | Measure one engine. See [Running benchmarks](benchmarks/) |

Each folder in `models/` is a complete engine with its own kernels, setup and tests, and builds without the others. `cli/` and `gateway/` start those programs. `tools/` builds, tests and measures them. [AGENTS.md](AGENTS.md) has the rules for contributors.

## Credits and licenses

- **VieNeu-TTS** by Phạm Nguyễn Ngọc Bảo. [Sources and versions of the weights](models/vieneu/models.json). Check each project's terms before you redistribute a model.
- **TinyASR** by Dmytro Karaush. [Our copy](models/tinyasr/vendor/tinyasr/) starts from [this version](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) and lists its changes. [License](models/tinyasr/LICENSE.upstream)
- **Clef Flash** by Cloudflare. The engine is adapted from [inferrax](https://github.com/erfanzar/inferrax) by Erfan Zare Chavoshi. [License](models/clef/LICENSE)
