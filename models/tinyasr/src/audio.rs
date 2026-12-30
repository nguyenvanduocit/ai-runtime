use hound::{SampleFormat, WavReader};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use std::io::Read;
use tinyasr::{Models, SAMPLE_RATE, Transcription, Word};

const BLOCK: usize = 4096;

/// Decode a WAV in fixed blocks. Only the transcript grows with recording length.
pub fn transcribe(reader: impl Read, models: &Models, beam: usize) -> Result<Vec<Word>, String> {
    let mut pass = Transcription::new(models, "vi", beam)?;
    let mut words = Vec::new();
    // WAV input is already recorded. Amortize command submission without
    // delaying any interactive input or buffering an entire recording.
    if models.batched_vad() {
        let mut pcm = Vec::with_capacity(65536);
        let mut lengths = Vec::new();
        decode(reader, |audio| {
            pcm.extend_from_slice(audio);
            lengths.push(audio.len());
            if pcm.len() >= 64 * 512 {
                pass.push_blocks(&pcm, &lengths, &mut words);
                pcm.clear();
                lengths.clear();
            }
        })?;
        pass.push_blocks(&pcm, &lengths, &mut words);
    } else {
        decode(reader, |audio| {
            pass.push(audio);
            words.extend(pass.by_ref().flatten());
        })?;
    }
    pass.finish();
    words.extend(pass.flatten());
    Ok(words)
}

fn decode(reader: impl Read, mut emit: impl FnMut(&[f32])) -> Result<(), String> {
    let mut wav = WavReader::new(reader).map_err(|e| e.to_string())?;
    let spec = wav.spec();
    let rate = spec.sample_rate;
    if !(8000..=192000).contains(&rate) || !(1..=8).contains(&spec.channels) {
        return Err("Cần WAV 8–192 kHz, từ 1 đến 8 kênh.".into());
    }
    let frames = wav.duration() as usize;
    let mut pcm = [0f32; BLOCK];
    let mut decimator = (rate == 48000).then(crate::decimate::Decimator::new);
    let mut converter = if rate == SAMPLE_RATE || rate == 48000 {
        None
    } else {
        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: 0.92,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let ratio = SAMPLE_RATE as f64 / rate as f64;
        let r = SincFixedIn::<f32>::new(ratio, 1., params, BLOCK, 1).map_err(|e| e.to_string())?;
        let buffer = r.output_buffer_allocate(true);
        let delay = r.output_delay();
        Some((r, buffer, delay))
    };
    let mut remaining = ((frames as u64 * SAMPLE_RATE as u64).div_ceil(rate as u64)) as usize;
    let mut input = frames;
    let mut samples: Box<dyn Iterator<Item = Result<f32, hound::Error>> + '_> =
        match spec.sample_format {
            SampleFormat::Float => Box::new(wav.samples::<f32>()),
            SampleFormat::Int => {
                let scale = 2f32.powi(1 - spec.bits_per_sample as i32);
                Box::new(
                    wav.samples::<i32>()
                        .map(move |x| x.map(|v| v as f32 * scale)),
                )
            }
        };
    // Pad the last block and flush the filter tail, excluding its initial delay.
    while input > 0 || (converter.is_some() && remaining > 0) {
        let n = input.min(BLOCK);
        for x in &mut pcm[..n] {
            let mut sum = 0.;
            for _ in 0..spec.channels {
                let v = samples
                    .next()
                    .ok_or("WAV bị cắt ngắn")?
                    .map_err(|e| e.to_string())?;
                if !v.is_finite() {
                    return Err("Mẫu âm thanh không hợp lệ".into());
                }
                sum += v.clamp(-1., 1.);
            }
            *x = sum / spec.channels as f32;
        }
        input -= n;
        if let Some(d) = &mut decimator {
            d.push(&pcm[..n], &mut emit);
        } else if let Some((r, out, skip)) = &mut converter {
            pcm[n..].fill(0.);
            let (_, count) = r
                .process_into_buffer(&[&pcm[..]], out, None)
                .map_err(|e| e.to_string())?;
            let begin = count.min(*skip);
            *skip -= begin;
            let take = remaining.min(count - begin);
            emit(&out[0][begin..begin + take]);
            remaining -= take;
        } else {
            emit(&pcm[..n]);
            remaining -= n;
        }
    }
    if let Some(d) = decimator {
        d.finish(emit);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    #[test]
    fn mixes_stereo_and_flushes_filter() {
        for rate in [8000, 16000, 44100, 48000, 192000] {
            for frames in [1, BLOCK - 1, BLOCK, BLOCK + 5] {
                let mut bytes = Cursor::new(Vec::new());
                let spec = hound::WavSpec {
                    channels: 2,
                    sample_rate: rate,
                    bits_per_sample: 16,
                    sample_format: SampleFormat::Int,
                };
                let mut writer = hound::WavWriter::new(&mut bytes, spec).unwrap();
                for _ in 0..frames {
                    writer.write_sample(16384i16).unwrap();
                    writer.write_sample(0i16).unwrap();
                }
                writer.finalize().unwrap();
                let mut result = vec![];
                decode(&bytes.into_inner()[..], |x| result.extend_from_slice(x)).unwrap();
                assert_eq!(result.len(), (frames * 16000).div_ceil(rate as usize));
                if frames > 1 {
                    assert!((result[result.len() / 2] - 0.25).abs() < 0.001);
                }
            }
        }
    }
}
