//! VieNeu-TTS v3 Turbo on an NVIDIA GPU: Vietnamese text to 48 kHz mono speech, block by block.
mod gpu;
mod model;
mod player;
pub mod server;
mod text;
pub mod wav;
mod weights;

pub use model::SAMPLES;
use model::{BLOCK, CHANNELS, FIRST, FRAMES, H, Model, POSITIONS};
use std::{collections::BTreeMap, path::Path};
use text::{Reader, Rng, Sentence};
use weights::Weights;

pub const RATE: u32 = 48000;
/// 150 ms between two sentences.
const PAUSE: usize = 7200;

struct Voice {
    anchor: Vec<f32>,
    reference: Vec<[i32; CHANNELS]>,
}

fn voices(w: &Weights) -> Result<BTreeMap<String, Voice>, String> {
    let entries: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(w.get("voices")?).map_err(|e| e.to_string())?;
    let (rows, bias) = (w.floats("xvec_w", H * 192)?, w.floats("xvec_b", H)?);
    let (scale, shift) = (w.floats("xvec_ln_w", H)?, w.floats("xvec_ln_b", H)?);
    let mut voices = BTreeMap::new();
    for (name, mut entry) in entries {
        let bad = |e: serde_json::Error| format!("voice {name}: {e}");
        let speaker: Vec<f32> = serde_json::from_value(entry["speaker_emb"].take()).map_err(bad)?;
        let mut reference: Vec<[i32; CHANNELS]> =
            serde_json::from_value(entry["codes"].take()).map_err(bad)?;
        if speaker.len() != 192 {
            return Err(format!("voice {name}: {} speaker values", speaker.len()));
        }
        // The encoder adds one audible padding frame.
        if reference.len() > 1 && reference.last().is_some_and(|f| f[0] == 455) {
            reference.pop();
        }
        let mut anchor: Vec<f32> = rows
            .as_chunks::<192>()
            .0
            .iter()
            .zip(bias)
            .map(|(row, b)| b + row.iter().zip(&speaker).map(|(a, b)| a * b).sum::<f32>())
            .collect();
        let mean = anchor.iter().sum::<f32>() / H as f32;
        let var = anchor.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / H as f32;
        for ((v, s), b) in anchor.iter_mut().zip(scale).zip(shift) {
            *v = (*v - mean) / (var + 1e-5).sqrt() * s + b;
        }
        voices.insert(name, Voice { anchor, reference });
    }
    Ok(voices)
}

/// The loaded model. It serves one request at a time.
pub struct Engine {
    reader: Reader,
    voices: BTreeMap<String, Voice>,
    model: Model,
    audio: Vec<f32>,
}

impl Engine {
    /// `models` is the folder with cuda.bin, sea_g2p.bin and fp32/tokenizer.json.
    pub fn open(models: &Path) -> Result<Self, String> {
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| Reader::open(models));
            let weights = Weights::open(&models.join("cuda.bin"))?;
            let model = Model::new(&weights)?;
            let voices = voices(&weights)?;
            let reader = reader
                .join()
                .map_err(|_| "loading the text rules failed")??;
            Ok(Self {
                reader,
                voices,
                model,
                audio: Vec::new(),
            })
        })
    }

    pub fn voices(&self) -> impl Iterator<Item = &str> {
        self.voices.keys().map(String::as_str)
    }

    /// Speaks `text` and passes each block of samples to `emit` as soon as it is ready.
    pub fn speak(
        &mut self,
        text: &str,
        voice: &str,
        seed: u32,
        mut emit: impl FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        let voice = self.voices.get(voice).ok_or("unknown voice")?;
        let sentences = self.reader.sentences(text)?;
        if sentences.is_empty() {
            return Err("there is nothing to say".into());
        }
        let mut rng = Rng::new(seed);
        for (i, sentence) in sentences.iter().enumerate() {
            if i > 0 {
                emit(&[0.; PAUSE])?;
            }
            say(
                &mut self.model,
                sentence,
                voice,
                &mut rng,
                &mut self.audio,
                &mut emit,
            )?;
        }
        Ok(())
    }
}

/// Speaks one sentence. Returns the number of frames.
fn say(
    model: &mut Model,
    sentence: &Sentence,
    voice: &Voice,
    rng: &mut Rng,
    audio: &mut Vec<f32>,
    mut emit: impl FnMut(&[f32]) -> Result<(), String>,
) -> Result<usize, String> {
    let text = [16, 3]
        .into_iter()
        .chain(sentence.ids.iter().copied())
        .chain([4]);
    let mut tokens: Vec<i32> = text.map(|id| id as i32).collect();
    let mut codes = vec![[-1; CHANNELS]; tokens.len()];
    tokens.resize(tokens.len() + voice.reference.len(), 7);
    codes.extend_from_slice(&voice.reference);
    let room = (POSITIONS + 1).checked_sub(tokens.len()).filter(|&n| n > 1);
    let cap = sentence
        .cap
        .min(FRAMES)
        .min(room.ok_or("the sentence is too long")?);
    let mut ahead = rng.clone();
    let draws: Vec<f64> = (0..cap * CHANNELS).map(|_| ahead.draw()).collect();
    model.begin(&tokens, &codes, &voice.anchor, &draws)?;
    let mut done = 0;
    while done < cap {
        let block = (cap - done).min(if done == 0 { FIRST } else { BLOCK });
        // Frames after the end of the speech are wasted, but the CPU waits only once.
        model.speak(block)?;
        model.decode(block)?;
        let (count, end) = model.read(block, audio)?;
        done += count;
        emit(audio)?;
        if end {
            break;
        }
    }
    // The next sentence continues where a loop with one draw per code would be.
    for _ in 0..done * CHANNELS {
        rng.draw();
    }
    Ok(done)
}

#[cfg(test)]
mod tests;
