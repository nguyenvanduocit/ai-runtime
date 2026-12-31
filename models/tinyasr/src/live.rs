use crate::{decimate::Decimator, hints::Hints, transcript};
use std::io::Read;
use tinyasr::{Event, Models, Options, Session, Transcription};

/// Read mono little-endian float32 audio. Input can stop in the middle of any block.
pub fn stream(
    source: impl Read,
    models: &Models,
    rate: u32,
    fast: bool,
    final_only: bool,
    hints: &Hints,
) -> Result<(), String> {
    let beam = if fast { 1 } else { tinyasr::DEFAULT_BEAM };
    if final_only {
        // Use the same endpointing and full-context beam as WAV. Committed
        // sentences are emitted incrementally, with no speculative previews.
        let mut pass = Transcription::new(models, "vi", beam)?;
        hints.guide(&mut pass);
        let emit = |pass: &mut Transcription<'_>| {
            for words in pass {
                if !words.is_empty() {
                    let mut result = transcript(&words);
                    result["type"] = "commit".into();
                    println!("{result}");
                }
            }
        };
        read_pcm(source, rate, |x| {
            pass.push(x);
            emit(&mut pass);
        })?;
        pass.finish();
        emit(&mut pass);
        return Ok(());
    }
    let options = Options {
        low_cpu: fast,
        beam,
        ..Options::default()
    };
    let mut session = Session::new(models, "vi", options)?;
    hints.guide_live(&mut session);
    let publish = |events: Vec<Event>| {
        for event in events {
            let (kind, words) = match event {
                Event::Commit(words) => ("commit", words),
                Event::Replace(words) => ("replace", words),
                Event::Partial { mut open, tail } => {
                    open.extend(tail);
                    ("partial", open)
                }
                Event::Eou { .. } => continue,
            };
            let mut result = transcript(&words);
            result["type"] = kind.into();
            println!("{result}");
        }
    };
    read_pcm(source, rate, |x| publish(session.push(x)))?;
    publish(session.finish());
    Ok(())
}

fn read_pcm(mut source: impl Read, rate: u32, mut push: impl FnMut(&[f32])) -> Result<(), String> {
    let mut downsample = match rate {
        16000 => None,
        48000 => Some(Decimator::new()),
        _ => return Err("--stream 16000 | 48000".into()),
    };
    let mut bytes = [0; 4096 * 4];
    let mut pcm = [0.; 4096];
    let mut used = 0;
    loop {
        let n = source.read(&mut bytes[used..]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        used += n;
        for (v, chunk) in pcm.iter_mut().zip(bytes[..used].as_chunks::<4>().0) {
            let sample = f32::from_le_bytes(*chunk);
            if !sample.is_finite() {
                return Err("Non-finite PCM sample".into());
            }
            *v = sample.clamp(-1., 1.);
        }
        let x = &pcm[..used / 4];
        if let Some(d) = &mut downsample {
            d.push(x, &mut push);
        } else {
            push(x);
        }
        bytes.copy_within(used / 4 * 4..used, 0);
        used %= 4;
    }
    if used != 0 {
        return Err("Incomplete float32 sample".into());
    }
    if let Some(d) = downsample {
        d.finish(push);
    }
    Ok(())
}
