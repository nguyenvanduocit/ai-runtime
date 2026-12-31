use hound::{SampleFormat, WavReader};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use std::io::Read;
use tinyasr::{Models, SAMPLE_RATE, Transcription, Word};

pub(crate) const BLOCK: usize = 4096;

/// Longest recording kept in memory for a second try when the first pass writes nothing.
const RETRY_LIMIT: usize = 30 * SAMPLE_RATE as usize;

#[derive(Clone, Copy)]
enum Retry {
    /// Play the audio this many times faster.
    Speed(f64),
    /// Make the decoder less willing to write nothing.
    BlankPenalty(f32),
}

/// Tried in this order until one writes words. The model sometimes goes blank
/// on a short sentence that the voice detector hears. A larger penalty writes
/// words over noise.
const RETRIES: [Retry; 3] = [
    Retry::Speed(1.1),
    Retry::Speed(0.9),
    Retry::BlankPenalty(0.5),
];

/// The text of a recording.
#[derive(Clone, Debug, PartialEq)]
pub struct Transcript {
    /// Each word with its start and end in seconds.
    pub words: Vec<Word>,
    /// The words come from a second try and are often wrong.
    pub uncertain: bool,
}
impl Transcript {
    pub fn text(&self) -> String {
        crate::text(&self.words)
    }
}

/// Recognize 16 kHz audio that `source` passes on in blocks. Only the transcript grows with recording length,
/// apart from up to `RETRY_LIMIT` samples kept while there are no words yet.
pub(crate) fn transcribe(
    source: impl FnOnce(&mut dyn FnMut(&[f32])) -> Result<(), String>,
    models: &Models,
    beam: usize,
    retry: bool,
) -> Result<Transcript, String> {
    let mut pass = Transcription::new(models, "vi", beam)?;
    let mut words = Vec::new();
    // Greedy decoding has no second try.
    let mut kept = (retry && beam > 1).then(Vec::new);
    // WAV input is already recorded. Amortize command submission without
    // delaying any interactive input or buffering an entire recording.
    if models.batched_vad() {
        let mut pcm = Vec::with_capacity(65536);
        let mut lengths = Vec::new();
        source(&mut |audio| {
            keep(&mut kept, audio, &words);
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
        source(&mut |audio| {
            keep(&mut kept, audio, &words);
            pass.push(audio);
            words.extend(pass.by_ref().flatten());
        })?;
    }
    pass.finish();
    words.extend(pass.flatten());
    if !says_something(&words)
        && let Some(pcm) = kept
    {
        for attempt in RETRIES {
            let words = try_again(&pcm, models, beam, attempt)?;
            if says_something(&words) {
                return Ok(Transcript {
                    words,
                    uncertain: true,
                });
            }
        }
    }
    Ok(Transcript {
        words,
        uncertain: false,
    })
}

fn keep(kept: &mut Option<Vec<f32>>, audio: &[f32], words: &[Word]) {
    if let Some(pcm) = kept {
        if !says_something(words) && pcm.len() + audio.len() <= RETRY_LIMIT {
            pcm.extend_from_slice(audio);
        } else {
            *kept = None;
        }
    }
}

/// A lone punctuation mark is as good as nothing.
fn says_something(words: &[Word]) -> bool {
    words
        .iter()
        .any(|w| w.text.chars().any(char::is_alphanumeric))
}

fn try_again(
    pcm: &[f32],
    models: &Models,
    beam: usize,
    attempt: Retry,
) -> Result<Vec<Word>, String> {
    let mut pass = Transcription::new(models, "vi", beam)?;
    let (changed, speed) = match attempt {
        Retry::Speed(speed) => (Some(change_speed(pcm, speed)?), speed as f32),
        Retry::BlankPenalty(penalty) => {
            pass.set_blank_penalty(penalty);
            (None, 1.)
        }
    };
    let mut words = Vec::new();
    for block in changed.as_deref().unwrap_or(pcm).chunks(BLOCK) {
        pass.push(block);
        words.extend(pass.by_ref().flatten());
    }
    pass.finish();
    words.extend(pass.flatten());
    // Word times go back to the original recording.
    for word in &mut words {
        word.start *= speed;
        word.end *= speed;
    }
    Ok(words)
}

/// Resample so the same sample rate plays `speed` times faster (pitch moves too).
fn change_speed(pcm: &[f32], speed: f64) -> Result<Vec<f32>, String> {
    if pcm.is_empty() {
        return Ok(Vec::new());
    }
    // Extra zeros push the filter tail out.
    let mut input = pcm.to_vec();
    input.resize(pcm.len() + BLOCK, 0.);
    let mut resampler = SincFixedIn::<f32>::new(1. / speed, 1., sinc(), input.len(), 1)
        .map_err(|e| e.to_string())?;
    let mut output = resampler.output_buffer_allocate(true);
    let (_, count) = resampler
        .process_into_buffer(&[&input[..]], &mut output, None)
        .map_err(|e| e.to_string())?;
    let begin = resampler.output_delay().min(count);
    let length = (pcm.len() as f64 / speed).ceil() as usize;
    Ok(output[0][begin..count.min(begin + length)].to_vec())
}

fn sinc() -> SincInterpolationParameters {
    SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.92,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    }
}

/// Reads a WAV file as 16 kHz mono blocks.
pub(crate) fn decode(reader: impl Read, mut emit: impl FnMut(&[f32])) -> Result<(), String> {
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
        let ratio = SAMPLE_RATE as f64 / rate as f64;
        let r = SincFixedIn::<f32>::new(ratio, 1., sinc(), BLOCK, 1).map_err(|e| e.to_string())?;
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
    fn speed_change_keeps_the_signal_and_scales_length() {
        let tone: Vec<f32> = (0..16000)
            .map(|i| (i as f32 * std::f32::consts::TAU * 440. / 16000.).sin() * 0.5)
            .collect();
        for speed in [0.9, 1.1] {
            let out = change_speed(&tone, speed).unwrap();
            assert_eq!(out.len(), (16000. / speed).ceil() as usize);
            let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
            assert!((rms(&out[500..out.len() - 500]) - rms(&tone)).abs() < 0.01);
        }
        assert!(change_speed(&[], 1.1).unwrap().is_empty());
    }

    #[test]
    fn keeps_audio_only_while_a_retry_is_possible() {
        let word = Word {
            text: "a".into(),
            start: 0.,
            end: 0.1,
            join: false,
        };
        let mut kept = Some(Vec::new());
        keep(&mut kept, &[0.; 8], &[]);
        assert_eq!(kept.as_ref().map(Vec::len), Some(8));
        keep(&mut kept, &[0.; 8], std::slice::from_ref(&word));
        assert!(kept.is_none());
        let dot = Word {
            text: ".".into(),
            ..word.clone()
        };
        let mut kept = Some(Vec::new());
        keep(&mut kept, &[0.; 8], std::slice::from_ref(&dot));
        assert!(kept.is_some() && !says_something(&[dot]));
        let mut kept = Some(vec![0.; RETRY_LIMIT]);
        keep(&mut kept, &[0.], &[]);
        assert!(kept.is_none());
    }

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
