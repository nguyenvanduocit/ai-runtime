//! The GPU against tools/cuda_reference.py, which runs the published graphs in FP32.
use super::*;
use std::path::PathBuf;

fn models() -> PathBuf {
    concat!(env!("CARGO_MANIFEST_DIR"), "/../models").into()
}

fn fixture<T: bytemuck::Pod>(name: &str) -> Vec<T> {
    let bytes = std::fs::read(models().join("check-cuda").join(name)).unwrap();
    bytemuck::pod_collect_to_vec(&bytes)
}

/// Cosine and the largest difference relative to the largest value.
fn compare(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    };
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max);
    let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    (
        dot(got, want) / (dot(got, got) * dot(want, want)).sqrt(),
        f64::from(worst / peak),
    )
}

fn prompt() -> (Vec<i32>, Vec<[i32; CHANNELS]>) {
    let rows = fixture::<i32>("prompt");
    let rows = rows.as_chunks::<17>().0;
    (
        rows.iter().map(|r| r[0]).collect(),
        rows.iter().map(|r| r[1..].try_into().unwrap()).collect(),
    )
}

fn draws(n: usize) -> Vec<f64> {
    let mut rng = Rng::new(42);
    (0..n * CHANNELS).map(|_| rng.draw()).collect()
}

#[test]
#[ignore = "requires the packed weights and tools/cuda_reference.py"]
fn networks_match_the_reference() {
    let weights = Weights::open(&models().join("cuda.bin")).unwrap();
    let mut model = Model::new(&weights).unwrap();
    let (tokens, rows) = prompt();
    let codes: Vec<[i32; CHANNELS]> = fixture("codes");
    let (hidden, local, mono) = (
        fixture::<f32>("hidden"),
        fixture::<f32>("local"),
        fixture::<f32>("mono"),
    );
    model
        .begin(
            &tokens,
            &rows,
            &fixture::<f32>("anchor"),
            &draws(codes.len()),
        )
        .unwrap();
    let mut worst = [(1f64, 0f64); 3];
    let mut note = |i: usize, (cos, max): (f64, f64)| {
        worst[i] = (worst[i].0.min(cos), worst[i].1.max(max));
    };
    // The reference codes go in, so an early difference cannot hide a later one.
    model.set_codes(&codes).unwrap();
    for frame in 0..codes.len() {
        let (state, passes) = model.probe().unwrap();
        note(0, compare(&state, &hidden[frame * H..(frame + 1) * H]));
        let want = &local[frame * 17 * H..(frame + 1) * 17 * H];
        note(1, compare(&passes, want));
    }
    let mut audio = Vec::new();
    let mut wave = Vec::new();
    let mut at = 0;
    for size in [2, 6, 1, 3, 5, 4].into_iter().cycle() {
        let block = size.min(codes.len() - at);
        if block == 0 {
            break;
        }
        model.decode(block).unwrap();
        at += block;
        model.read_audio(block, &mut audio).unwrap();
        wave.extend_from_slice(&audio);
    }
    note(2, compare(&wave, &mono));
    eprintln!(
        "backbone {:?}\nacoustic {:?}\ndecoder {:?}",
        worst[0], worst[1], worst[2]
    );
    assert!(worst.iter().all(|w| w.0 > 0.99999999), "{worst:?}");
}

#[test]
#[ignore = "requires the packed weights and tools/cuda_reference.py"]
fn sampled_codes_match_the_reference() {
    let weights = Weights::open(&models().join("cuda.bin")).unwrap();
    let mut model = Model::new(&weights).unwrap();
    let (tokens, rows) = prompt();
    let codes: Vec<[i32; CHANNELS]> = fixture("codes");
    model
        .begin(
            &tokens,
            &rows,
            &fixture::<f32>("anchor"),
            &draws(codes.len()),
        )
        .unwrap();
    let mut same = 0;
    for frame in 0..codes.len() {
        // Every frame starts from the reference past.
        model.speak(1).unwrap();
        let got = model.codes(frame..frame + 1).unwrap()[0];
        let at = got.iter().zip(&codes[frame]).position(|(a, b)| a != b);
        same += usize::from(at.is_none());
        if let Some(at) = at {
            eprintln!("frame {frame} differs from channel {at}");
        }
        let end = model.status(frame).unwrap();
        assert_eq!(
            end,
            i32::from(frame + 1 == codes.len()),
            "status of frame {frame}"
        );
        model.set_codes(&codes).unwrap();
    }
    eprintln!("{same} of {} frames are equal", codes.len());
    assert_eq!(same, codes.len());
}

#[test]
#[ignore = "requires the packed weights"]
fn sampler_matches_the_cpu() {
    let weights = Weights::open(&models().join("cuda.bin")).unwrap();
    let model = Model::new(&weights).unwrap();
    let mut rng = Rng::new(7);
    let codes: Vec<[i32; CHANNELS]> = (0..100)
        .map(|_| std::array::from_fn(|_| (rng.draw() * 40.) as i32))
        .collect();
    model.set_codes(&codes).unwrap();
    let mut distinct = std::collections::BTreeSet::new();
    for round in 0..400 {
        // Few distinct scores in some rounds, so ties at the cut are common.
        let levels = [6., 40., 1e6][round % 3];
        let spread = [2., 8., 30.][round / 3 % 3];
        let logits: Vec<f32> = (0..1024)
            .map(|_| ((rng.draw() * levels).floor() / levels * spread - spread * 0.7) as f32)
            .collect();
        let (frame, channel) = (round % 100, round % CHANNELS);
        let draws: Vec<f64> = (0..100 * CHANNELS).map(|_| rng.draw()).collect();
        let mut seen: Vec<i32> = codes[frame.saturating_sub(64)..frame]
            .iter()
            .map(|f| f[channel])
            .collect();
        seen.sort();
        seen.dedup();
        let draw = draws[frame * CHANNELS + channel];
        let want = vieneu_sampler::sample(&logits, &seen, 1.2, 0.8, 25, 0.95, draw);
        let got = model.draw(&logits, frame, channel, &draws).unwrap();
        assert_eq!(got, want, "round {round}");
        distinct.insert(got);
        model.set_codes(&codes).unwrap();
    }
    assert!(distinct.len() > 100);
    let mut logits = vec![0f32; 1024];
    logits[700] = f32::NAN;
    assert_eq!(model.draw(&logits, 3, 0, &[0.5; 64]).unwrap(), None);
}

#[test]
#[ignore = "requires the packed weights and tools/cuda_reference.py"]
fn requests_do_not_affect_each_other() {
    let mut engine = Engine::open(&models()).unwrap();
    let info = std::fs::read(models().join("check-cuda/info.json")).unwrap();
    let info: serde_json::Value = serde_json::from_slice(&info).unwrap();
    let (text, voice) = (
        info["text"].as_str().unwrap(),
        info["voice"].as_str().unwrap(),
    );
    let mut render = |text: &str, voice: &str| {
        let mut wave = Vec::new();
        engine.speak(text, voice, 42, |block| {
            wave.extend_from_slice(block);
            Ok(())
        })?;
        Ok::<_, String>(wave)
    };
    // From text to sound, with the codes that the GPU chose itself.
    let wave = render(text, voice).unwrap();
    let close = compare(&wave, &fixture::<f32>("mono"));
    assert!(close.0 > 0.999999, "{close:?}");
    assert!(render("Xin chào.", "nobody").is_err());
    assert!(render("  ", voice).is_err());
    assert!(
        !render("Một hai ba. Bốn năm sáu!", "Mai Anh")
            .unwrap()
            .is_empty()
    );
    assert_eq!(render(text, voice).unwrap(), wave);
    // A listener that stops in the middle leaves the engine usable.
    let stopped = engine.speak(text, voice, 42, |_| Err("stopped".into()));
    assert_eq!(stopped.unwrap_err(), "stopped");
    let mut again = Vec::new();
    engine
        .speak(text, voice, 42, |block| {
            again.extend_from_slice(block);
            Ok(())
        })
        .unwrap();
    assert_eq!(again, wave);
}
