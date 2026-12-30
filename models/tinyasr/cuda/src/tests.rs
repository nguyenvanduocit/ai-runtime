//! `cargo test --release -- --include-ignored` compares the GPU with plain loops over the same program.
use crate::encoder::Encoder;
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};
use tinyasr::{
    Models,
    graph::{Buffer, Graph, MAX_ROWS},
};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}
fn load() -> Models {
    let dir = root().join("models");
    Models::load_file(dir.join("vi.tzf"), dir.join("silero_vad.onnx")).unwrap()
}
fn front() -> Vec<Vec<f32>> {
    tinyasr::frontend_weights(std::fs::File::open(root().join("models/vi.tzf")).unwrap()).unwrap()
}

/// The GPU engine with the first `count` steps of the encoder.
fn cut(models: &Models, count: usize) -> Encoder {
    let mut graph = models.encoder_graph().unwrap();
    graph.steps.truncate(count);
    let (weights, codes) = (
        models.decoder_weights().unwrap(),
        models.decoder_codes().unwrap(),
    );
    Encoder::open(graph, &front(), (&weights, &codes)).unwrap()
}

/// What the CPU engine passes between its stages for the first window of a recording.
#[derive(Default)]
struct Trace {
    features: Vec<f32>,
    lang: Vec<f32>,
    embedding: Vec<f32>,
}

fn trace(name: &str) -> Trace {
    let mut models = load();
    let trace = Arc::new(Mutex::new(Trace::default()));
    let t = trace.clone();
    models
        .set_encoder(Box::new(move |features, lang, _, _| {
            let mut t = t.lock().unwrap();
            (t.features, t.lang) = (features.to_vec(), lang.to_vec());
            None
        }))
        .unwrap();
    let t = trace.clone();
    models
        .set_encoder_backend(Box::new(move |x, _, _| {
            t.lock().unwrap().embedding = x.to_vec();
            false
        }))
        .unwrap();
    let mut wav = hound::WavReader::open(root().join("examples").join(name)).unwrap();
    let step = wav.spec().sample_rate as usize / 16000;
    let pcm: Vec<f32> = wav
        .samples::<i16>()
        .map(|v| v.unwrap() as f32 / 32768.)
        .step_by(step)
        .collect();
    let mut pass = tinyasr::Transcription::new(&models, "vi", 4).unwrap();
    pass.push(&pcm);
    pass.finish();
    pass.for_each(drop);
    drop(models);
    Arc::into_inner(trace).unwrap().into_inner().unwrap()
}

/// Cosine and the largest difference relative to the largest reference value.
fn compare(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut ab, mut aa, mut bb, mut worst, mut top) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (&a, &b) in got.iter().zip(want) {
        let (a, b) = (a as f64, b as f64);
        ab += a * b;
        aa += a * a;
        bb += b * b;
        worst = worst.max((a - b).abs());
        top = top.max(b.abs());
    }
    (ab / (aa * bb).sqrt(), worst / top)
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

/// Runs the first `count` steps of the program with plain loops. Returns the work buffers.
/// `window`: rows per chunk and earlier chunks in sight, or 0 for all rows.
fn reference(g: &Graph<'_>, count: usize, x: &[f32], window: (usize, usize)) -> Vec<Vec<f32>> {
    let rows = x.len() / 256;
    let mut int4 = std::collections::HashMap::new();
    let mut mem: Vec<Vec<f32>> = g
        .buffers
        .iter()
        .enumerate()
        .map(|(i, b)| match b {
            Buffer::Temp(n) => vec![0.; n * rows],
            Buffer::Values(v) => v.to_vec(),
            Buffer::Relative(v) => v.clone(),
            Buffer::Int4(w) => {
                int4.insert(i, w.wide());
                Vec::new()
            }
            _ => unreachable!(),
        })
        .collect();
    mem[0].copy_from_slice(x);
    for op in &g.steps[..count] {
        let t = rows / op.ds;
        let d = op.dims[0] as usize;
        let [fa, fb, fc, fe] = op.factors;
        let b = &op.buffers;
        match op.name {
            "zap_int4" | "zap_dense" => {
                let (n, k, flags) = (d, op.dims[1] as usize, op.dims[2]);
                let mut w = vec![0f32; n * k];
                for j in 0..n {
                    for i in 0..k {
                        w[j * k + i] = if let Some((codes, scales)) = int4.get(&b[1]) {
                            let byte = codes[j / 64 * k * 32 + i / 8 * 256 + j % 64 * 4 + i % 4];
                            let code = if i % 8 < 4 { byte << 4 } else { byte & 0xf0 } as i8;
                            code as f32 * scales[j / 64 * k + i / 64 * 64 + j % 64]
                        } else {
                            mem[b[1]][(j / 16 * k + i) * 16 + j % 16]
                        };
                    }
                }
                let x = &mem[b[0]];
                let mut out = vec![0f32; t * n];
                std::thread::scope(|scope| {
                    for (part, out) in out.chunks_mut(n * t.div_ceil(8)).enumerate() {
                        let (w, x) = (&w, &x);
                        scope.spawn(move || {
                            for (r, out) in out.chunks_mut(n).enumerate() {
                                let x = &x[(part * t.div_ceil(8) + r) * k..][..k];
                                for (out, w) in out.iter_mut().zip(w.chunks(k)) {
                                    let sum: f64 =
                                        x.iter().zip(w).map(|(&a, &b)| a as f64 * b as f64).sum();
                                    *out = sum as f32;
                                }
                            }
                        });
                    }
                });
                for (i, v) in out.iter_mut().enumerate() {
                    if flags & 4 != 0 {
                        *v *= 3.;
                    }
                    if flags & 8 != 0 {
                        *v += mem[b[3]][i % n];
                    }
                    if flags & 2 != 0 {
                        *v *= sigmoid(*v);
                    }
                    if flags & 1 != 0 {
                        *v += mem[b[4]][i];
                    }
                }
                mem[b[5]][..t * n].copy_from_slice(&out);
            }
            "zap_init" => {
                for i in 0..t * d {
                    mem[b[1]][i] = mem[b[0]][i] * fb;
                    mem[b[0]][i] *= fa;
                }
            }
            "zap_copy" => {
                let x = mem[b[0]][..t * d].to_vec();
                mem[b[1]][..t * d].copy_from_slice(&x);
            }
            "zap_rms" => {
                for r in 0..t {
                    let x = mem[b[0]][r * d..(r + 1) * d].to_vec();
                    let f = fa / (x.iter().map(|v| v * v).sum::<f32>() / d as f32 + fb).sqrt();
                    for (y, x) in mem[b[1]][r * d..].iter_mut().zip(x) {
                        *y = x * f;
                    }
                }
            }
            "zap_gates" => {
                for c in 0..256 {
                    let mut sum = 0.;
                    for r in 0..t {
                        let vg = &mem[b[0]][r * 768..];
                        let v = vg[c] * sigmoid(vg[c + 256]);
                        sum += v;
                        mem[b[2]][r * 256 + c] = v;
                        mem[b[3]][r * 256 + c] = sum / (r + 1) as f32 * mem[b[1]][c];
                    }
                }
            }
            "zap_attention" => {
                for r in 0..t {
                    for head in 0..4 {
                        let row = |j: usize| &mem[b[0]][j * 400..(j + 1) * 400];
                        let (lo, hi) = match window.0 / op.ds {
                            0 => (0, t),
                            size => {
                                let c = r / size;
                                let first = c.saturating_sub(window.1) * size;
                                (first, ((c + 1) * size).min(t))
                            }
                        };
                        let mut s: Vec<f32> = (lo..hi)
                            .map(|j| {
                                let (q, k) = (&row(r)[head * 48..], &row(j)[192 + head * 48..]);
                                let dot: f32 = (0..48).map(|l| q[l] * k[l]).sum();
                                let at = MAX_ROWS - 1 + j - r;
                                let rel =
                                    |l: usize| mem[b[4]][(head * 4 + l) * (2 * MAX_ROWS - 1) + at];
                                let pos: f32 =
                                    (0..4).map(|l| row(r)[384 + head * 4 + l] * rel(l)).sum();
                                dot / 48f32.sqrt() + pos
                            })
                            .collect();
                        let best = s.iter().copied().fold(f32::MIN, f32::max);
                        s.iter_mut().for_each(|v| *v = (*v - best).exp());
                        let total: f32 = s.iter().sum();
                        for c in head * 64..(head + 1) * 64 {
                            let v: f32 = (lo..hi).map(|j| s[j - lo] * mem[b[1]][j * 256 + c]).sum();
                            mem[b[5]][r * 256 + c] = (v / total + mem[b[2]][r * 256 + c])
                                * sigmoid(mem[b[3]][r * 768 + 512 + c]);
                        }
                    }
                }
            }
            "zap_mean" => {
                for c in 0..d {
                    let mut sum = 0.;
                    for r in 0..t {
                        sum += mem[b[0]][r * 2 * d + c];
                        mem[b[2]][r * d + c] = sum / (r + 1) as f32 * mem[b[1]][c];
                    }
                }
            }
            "zap_depth" => {
                for r in 0..t {
                    for c in 0..d {
                        let xy = &mem[b[0]];
                        let x: f32 = (0..=r.min(30))
                            .map(|j| mem[b[2]][(30 - j) * d + c] * xy[(r - j) * 2 * d + c])
                            .sum();
                        let x = (x + mem[b[1]][r * d + c]) * sigmoid(xy[r * 2 * d + d + c]);
                        mem[b[3]][r * d + c] = x * sigmoid(x);
                    }
                }
            }
            "zap_mix" => {
                for r in 0..t {
                    let mut sum = 0.;
                    for i in r * d..(r + 1) * d {
                        let v = mem[b[0]][i] + 0.25 * (mem[b[1]][i] - mem[b[0]][i]);
                        mem[b[0]][i] = v;
                        sum += v * v;
                    }
                    mem[b[2]][r] = sum / d as f32;
                }
            }
            "zap_seq" => {
                let mut sum = 0.;
                for r in 0..t {
                    sum += mem[b[1]][r];
                    let f = fa * ((fc + r as f32 + 1.) / (fe + sum).max(1e-12)).sqrt() + fb;
                    for i in r * d..(r + 1) * d {
                        let v = (mem[b[0]][i] * f).clamp(-5., 5.);
                        mem[b[0]][i] = v;
                        mem[b[2]][i] += f32::from_bits(op.dims[3]) * v;
                    }
                }
            }
            other => panic!("{other}"),
        }
    }
    mem.truncate(14);
    mem
}

#[test]
#[ignore = "needs the model files and an NVIDIA GPU"]
fn front_end_and_layers_match_the_reference() {
    let t = trace("mai-anh.wav");
    let models = load();
    let rows = t.embedding.len() / 256;
    // The front end alone: the CPU rounds the inputs of its integer layers.
    let total = models.encoder_graph().unwrap().steps.len();
    let embedding = gpu_embedding(&models, &t, rows);
    let near = compare(&embedding, &t.embedding);
    println!("front end {near:?}");
    assert!(near.1 < 1e-4);
    // Every operation of the first layer, the other stacks, and all.
    for count in (1..=18).chain([60, 150, 300, total - 1, total]) {
        let graph = models.encoder_graph().unwrap();
        let next = graph.steps.get(count).map(|s| s.name);
        if matches!(next, Some("zap_init" | "zap_copy")) {
            continue;
        }
        let want = reference(&graph, count, &embedding, (0, 0));
        let last = &graph.steps[count - 1];
        let name = last.name;
        let written = match name {
            "zap_gates" => vec![6 + 1, 8],
            "zap_init" => vec![1, 2],
            "zap_seq" => vec![1, 2],
            "zap_mix" => vec![1, 12],
            _ => vec![*last.buffers.last().unwrap()],
        };
        let mut gpu = cut(&models, count);
        gpu.run(&t.features, &t.lang, 0, 0).unwrap();
        for b in written {
            let got = gpu.work(b, want[b].len());
            // Compare what this size of window uses.
            let used = want[b].iter().rposition(|v| *v != 0.).unwrap_or(0) + 1;
            let near = compare(&got[..used], &want[b][..used]);
            println!("{count:3} {name:13} buffer {b:2} {near:?}");
            assert!(near.1 < 1e-5);
        }
    }
}

#[test]
#[ignore = "needs the model files and an NVIDIA GPU"]
fn chunks_and_long_windows_match() {
    let models = load();
    let t = trace("hai-dang.wav");
    let mut gpu = cut(&models, usize::MAX);
    let (chunk, left) = (32, 64);
    let rows = t.embedding.len() / 256;
    let short = gpu.run(&t.features, &t.lang, chunk, left).unwrap();
    let embedding = gpu_embedding(&models, &t, rows);
    let graph = models.encoder_graph().unwrap();
    let want = reference(&graph, graph.steps.len(), &embedding, (chunk, left / chunk));
    let near = compare(&short, &want[0][..short.len()]);
    println!("front end in chunks {near:?}");
    assert!(near.1 < 1e-5);
    assert!(
        gpu.tokens(&short, 4).is_none(),
        "a chunk goes on from earlier tokens"
    );
    // More audio after a chunk's horizon must not change it, also in the memory for long windows.
    for copies in [3, 6] {
        let long = gpu
            .run(&t.features.repeat(copies), &t.lang, chunk, left)
            .unwrap();
        // The convolutions look three rows ahead, so the last chunk differs.
        let same = (rows / chunk - 1) * chunk / 2 * 512;
        let near = compare(&long[..same], &short[..same]);
        println!("front end, {} rows {near:?}", long.len() / 256);
        assert!(near.1 < 1e-5);
    }
    // The longest window the graph takes, and one more frame.
    let full = vec![0.1; crate::encoder::MAX_FRAMES * 80];
    assert_eq!(
        gpu.run(&full, &t.lang, 0, 0).unwrap().len(),
        MAX_ROWS / 2 * 512
    );
    assert!(
        gpu.run(&vec![0.1; 80 * 8], &t.lang, 0, 0)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        gpu.run(&vec![0.1; 80 * 9], &t.lang, 0, 0).unwrap().len(),
        512
    );
}

fn gpu_embedding(models: &Models, t: &Trace, rows: usize) -> Vec<f32> {
    let mut gpu = cut(models, 0);
    gpu.run(&t.features, &t.lang, 0, 0).unwrap();
    gpu.work(0, rows * 256)
}

fn times(w: &[f32], bias: &[f32], x: &[f64]) -> Vec<f64> {
    let row = |r: &[f32]| r.iter().zip(x).map(|(&w, x)| w as f64 * x).sum::<f64>();
    let sums = w.chunks(x.len()).map(row);
    sums.zip(bias).map(|(s, &b)| s + b as f64).collect()
}

/// Log probability of `id` after `context` at an encoder row, without the CPU engine's rounding of layer inputs.
fn score(w: &[Vec<f32>], row: &[f32], context: &[u32], id: u32) -> f64 {
    let logistic = |x: f64| 1. / (1. + (-x).exp());
    let mut y = vec![0f64; 512];
    let mut mid = vec![0f64; 512];
    for c in 0..512 {
        mid[c] = w[3][c] as f64;
        for t in 0..4 {
            let mut a = 0f64;
            for k in 0..3 {
                for l in 0..4 {
                    let e = w[0][context[t + k] as usize * 512 + c / 4 * 4 + l];
                    a += e as f64 * w[1][(c / 4 * 3 + k) * 16 + l * 4 + c % 4] as f64;
                }
            }
            y[c] = a.max(0.);
            mid[c] += w[2][c * 4 + t] as f64 * y[c];
        }
    }
    let vg = times(&w[6], &w[7], &mid);
    let gated: Vec<f64> = (0..256)
        .map(|c| vg[c] * vg[c + 256] * logistic(vg[c + 256]))
        .collect();
    let more = times(&w[8], &w[9], &gated);
    for c in 0..512 {
        y[c] += w[5][0] as f64 * more[c] + w[4][c] as f64;
    }
    let dec = times(&w[10], &w[11], &y);
    let row: Vec<f64> = row.iter().map(|&v| v as f64).collect();
    let enc = times(&w[12], &w[13], &row);
    let h: Vec<f64> = enc.iter().zip(dec).map(|(e, d)| (e + d).tanh()).collect();
    let logits = times(&w[14], &w[15], &h);
    logits[id as usize] - logits.iter().map(|v| v.exp()).sum::<f64>().ln()
}

#[test]
#[ignore = "needs the model files and an NVIDIA GPU"]
fn searches_match_the_cpu() {
    let models = load();
    let weights = models.decoder_weights().unwrap();
    let mut gpu = cut(&models, usize::MAX);
    for name in ["mai-anh.wav", "hai-dang.wav"] {
        let t = trace(name);
        let output = gpu.run(&t.features, &t.lang, 0, 0).unwrap();
        for beam in [1, 4] {
            let got = gpu.tokens(&output, beam).unwrap();
            let want = models.search(&output, beam);
            let plain = |t: &[(u32, u32, f32)]| t.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>();
            assert!(!want.is_empty());
            assert_eq!(plain(&got), plain(&want), "{name}, beam {beam}");
            let mut context = vec![0; 6];
            let mut worst = 0f64;
            for (id, frame, logp) in got {
                let row = &output[frame as usize * 512..][..512];
                worst = worst.max((score(&weights, row, &context, id) - logp as f64).abs());
                context.remove(0);
                context.push(id);
            }
            println!(
                "{name} beam {beam}: {} tokens, front {worst:.2e}",
                want.len()
            );
            assert!(worst < 2e-5, "{worst}");
        }
    }
}

#[test]
#[ignore = "timing, run alone"]
fn profile() {
    let models = load();
    let mut gpu = cut(&models, usize::MAX);
    for frames in [60, 390, 1190] {
        gpu.run(&vec![0.1; frames * 80], &[0.; 256], 0, 0).unwrap();
        println!(
            "{frames} frames: one graph {:.2} ms",
            gpu.graph_time(frames, 60)
        );
        let launches = gpu.profile(frames, 12);
        if std::env::var_os("EACH").is_some() {
            let mut seen = std::collections::BTreeMap::<_, Vec<f64>>::new();
            for ((name, us), step) in launches.iter().zip(gpu.steps(frames)) {
                if name.starts_with("linear") {
                    seen.entry(step).or_default().push(*us);
                }
            }
            for ((rows, n, k), us) in seen {
                let mean = us.iter().sum::<f64>() / us.len() as f64;
                let ideal = (rows * n * k) as f64 / 3072. / 2700.;
                println!(
                    "  {rows:5} x {n:4} x {k:4} {:3} times {mean:6.1} us, ideal {ideal:5.1}",
                    us.len()
                );
            }
        }
        let mut names = std::collections::BTreeMap::<_, (usize, f64)>::new();
        for (name, us) in &launches {
            let sum = names.entry(*name).or_default();
            sum.0 += 1;
            sum.1 += us;
        }
        let total: f64 = names.values().map(|v| v.1).sum();
        println!(
            "{frames} frames: {:.2} ms, {} launches",
            total / 1e3,
            launches.len()
        );
        for (name, (count, us)) in names {
            println!(
                "  {name:13} {count:4} x {:6.1} us = {:.2} ms",
                us / count as f64,
                us / 1e3
            );
        }
    }
}

#[test]
#[ignore = "timing, run alone"]
fn rounds() {
    let models = load();
    let mut gpu = cut(&models, usize::MAX);
    let t = trace("mai-anh.wav");
    gpu.run(&t.features, &t.lang, 0, 0).unwrap();
    let [advance, vote, round] = gpu.profile_search();
    println!("advance {advance:.1} us, vote {vote:.1} us, a whole round {round:.1} us, ms");
}
