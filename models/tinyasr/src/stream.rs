use crate::transcript;
use std::io::Read;
use tinyasr_vi::{Event, LiveOptions, TinyAsr};

/// Read mono little-endian float32 audio. Input can stop in the middle of any block.
pub fn stream(
    mut source: impl Read,
    asr: &TinyAsr,
    rate: u32,
    final_only: bool,
) -> Result<(), String> {
    let mut live = asr
        .live_with(&LiveOptions {
            rate,
            previews: !final_only,
        })
        .map_err(|e| e.to_string())?;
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
        publish(live.push(&pcm[..used / 4]).map_err(|e| e.to_string())?);
        bytes.copy_within(used / 4 * 4..used, 0);
        used %= 4;
    }
    if used != 0 {
        return Err("Incomplete float32 sample".into());
    }
    publish(live.finish());
    Ok(())
}

fn publish(events: Vec<Event>) {
    for event in events {
        let (kind, words) = match event {
            Event::Commit(words) => ("commit", words),
            Event::Replace(words) => ("replace", words),
            Event::Partial(words) => ("partial", words),
        };
        let mut result = transcript(&words);
        result["type"] = kind.into();
        println!("{result}");
    }
}
