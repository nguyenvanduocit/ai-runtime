//! From text to prompt tokens, and the random draws of the sampler. The rules and constants are
//! the ones of native/src/engine.rs, so both engines read a line the same way.
use sea_g2p_rs::{g2p::G2PEngine, lang::vi::Normalizer};
use std::path::Path;
use tokenizers::Tokenizer;

const EMOTIONS: [(&str, &str); 3] = [
    ("[cười]", "<|emotion_1|>"),
    ("[thở dài]", "<|emotion_2|>"),
    ("[hắng giọng]", "<|emotion_3|>"),
];

pub struct Reader {
    norm: Normalizer,
    g2p: G2PEngine,
    tokens: Tokenizer,
}

pub struct Sentence {
    pub ids: Vec<u32>,
    /// Most speech frames this text can need.
    pub cap: usize,
}

impl Reader {
    pub fn open(models: &Path) -> Result<Self, String> {
        let dictionary = models.join("sea_g2p.bin");
        let name = dictionary.to_str().ok_or("the path is not UTF-8")?;
        let reader = Self {
            g2p: G2PEngine::new(name).map_err(|e| format!("{name}: {e}"))?,
            norm: Normalizer::new("vi", Some(name)),
            tokens: Tokenizer::from_file(models.join("fp32/tokenizer.json"))
                .map_err(|e| e.to_string())?,
        };
        // Compiles the lazy text rules now instead of during the first sentence.
        reader.phones("Xin chào.");
        Ok(reader)
    }

    pub fn sentences(&self, text: &str) -> Result<Vec<Sentence>, String> {
        // A cue in brackets would not survive the normalizer.
        let cues = text.contains('[') || text.contains("<|emotion_");
        let lines = if cues {
            text.to_owned()
        } else {
            self.norm.normalize(text, false)
        };
        let mut sentences = Vec::new();
        for chunk in chunks(&lines) {
            let phones = self.phones(&chunk);
            if !phones.is_empty() {
                sentences.push(self.sentence(&phones)?);
            }
        }
        Ok(sentences)
    }

    pub fn sentence(&self, phones: &str) -> Result<Sentence, String> {
        let encoded = self
            .tokens
            .encode(phones, false)
            .map_err(|e| e.to_string())?;
        Ok(Sentence {
            ids: encoded.get_ids().to_vec(),
            cap: frame_cap(phones),
        })
    }

    pub fn phones(&self, text: &str) -> String {
        let mut text = text.to_owned();
        for (cue, token) in EMOTIONS {
            text = text.replace(cue, token);
        }
        let mut parts = Vec::new();
        let mut rest = text.as_str();
        while !rest.is_empty() {
            if let Some((_, token)) = EMOTIONS.iter().find(|(_, token)| rest.starts_with(token)) {
                rest = &rest[token.len()..];
                parts.push((*token).to_owned());
                continue;
            }
            let first = rest.chars().next().map_or(0, char::len_utf8);
            let split = rest[first..]
                .find("<|emotion_")
                .map_or(rest.len(), |i| i + first);
            let plain = rest[..split].trim();
            if !plain.is_empty() {
                parts.push(
                    self.g2p
                        .phonemize(&self.norm.normalize(plain, split == rest.len())),
                );
            }
            rest = &rest[split..];
        }
        parts.join(" ")
    }
}

/// Bounds the speech of a short text, where a missed end token would let the voice go on.
fn frame_cap(phones: &str) -> usize {
    let mut plain = phones.replace("<en>", "").replace("</en>", "");
    let cue = plain.contains("<|emotion_");
    if cue {
        for (_, token) in EMOTIONS {
            plain = plain.replace(token, "");
        }
        if plain.trim().is_empty() {
            return 13;
        }
    }
    let n = plain.chars().count();
    let base = 24 + 2 * n;
    if cue || n > 96 {
        return base;
    }
    let mut syllables = 0;
    for word in plain
        .split_whitespace()
        .filter(|w| w.chars().any(char::is_alphabetic))
    {
        let mut groups = 0;
        let mut ready = true;
        for ch in word.chars() {
            if "aeiouyæɐɑɒɔəɘɛɜɤɯɵøœʉʊʌɪɨɚɝᵻᵿ".contains(ch) {
                groups += usize::from(ready);
                ready = false;
            } else if ch != 'ː' && !ch.is_numeric() {
                ready = true;
            }
        }
        syllables += groups.max(1);
    }
    let count = syllables.max(1);
    if count <= 4 && n <= 24 * count {
        base.min(13 + 5 * (count - 1))
    } else {
        base
    }
}

/// Lines in pieces of at most 200 characters, cut after punctuation or at a space.
fn chunks(text: &str) -> Vec<String> {
    let mut result = vec![];
    for line in text.lines() {
        let mut rest = line.trim();
        while !rest.is_empty() {
            let n = rest.char_indices().nth(200).map_or(rest.len(), |(i, _)| i);
            let split = if n == rest.len() {
                n
            } else {
                let s = &rest[..n];
                s.rfind(['.', '!', '?', ';', ','])
                    .filter(|&i| i > n / 3)
                    .map(|i| i + 1)
                    .or_else(|| s.rfind(' ').filter(|&i| i > 0))
                    .unwrap_or(n)
            };
            result.push(rest[..split].to_owned());
            rest = rest[split..].trim_start();
        }
    }
    result
}

/// MT19937 with the seeding and the doubles of NumPy's RandomState.
#[derive(Clone)]
pub struct Rng {
    state: [u32; 624],
    index: usize,
}

impl Rng {
    pub fn new(seed: u32) -> Self {
        let mut state = [seed; 624];
        for i in 1..624 {
            let last = state[i - 1];
            state[i] = 1812433253u32
                .wrapping_mul(last ^ (last >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.index == 624 {
            let s = &mut self.state;
            for i in 0..624 {
                let y = (s[i] & 0x80000000) | (s[(i + 1) % 624] & 0x7fffffff);
                s[i] = s[(i + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut z = self.state[self.index];
        self.index += 1;
        z ^= z >> 11;
        z ^= (z << 7) & 0x9d2c5680;
        z ^= (z << 15) & 0xefc60000;
        z ^ (z >> 18)
    }

    pub fn draw(&mut self) -> f64 {
        ((self.next() >> 5) as f64 * 67108864. + (self.next() >> 6) as f64) / 9007199254740992.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_texts_get_few_frames() {
        assert_eq!(frame_cap("kwˈaːɜ"), 13);
        assert_eq!(frame_cap("<en>kɹiːˈeɪt</en>"), 18);
        assert_eq!(frame_cap("<|emotion_1|>"), 13);
        assert!(frame_cap("a b c d e") > 28);
    }

    #[test]
    fn chunks_keep_all_text() {
        let text = "Đăng ơi! ".repeat(55);
        let parts = chunks(&text);
        assert!(parts.iter().all(|p| p.chars().count() <= 200));
        assert_eq!(parts.join(" "), text.trim());
        let word = "ă".repeat(450);
        assert_eq!(chunks(&word).concat(), word);
    }

    #[test]
    fn draws_match_numpy() {
        let mut rng = Rng::new(42);
        assert_eq!(rng.draw(), 0.3745401188473625);
        assert_eq!(rng.draw(), 0.9507143064099162);
    }
}
