use crate::{decimate::Decimator, transcript};
use std::io::Read;
use tinyasr::{Event, Models, Options, Session};

/// Read mono little-endian float32 audio. Input can stop in the middle of any block.
pub fn stream(mut source: impl Read, models: &Models, rate: u32, fast: bool) -> Result<(), String> {
    let mut downsample = match rate {
        16000 => None,
        48000 => Some(Decimator::new()),
        _ => return Err("--stream 16000 | 48000".into()),
    };
    let options = Options {
        low_cpu: fast,
        beam: if fast { 1 } else { tinyasr::DEFAULT_BEAM },
        ..Options::default()
    };
    let mut session = Session::new(models, "vi", options)?;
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
    let mut push = |x: &[f32]| publish(session.push(x));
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
    publish(session.finish());
    Ok(())
}
