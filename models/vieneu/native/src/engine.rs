use crate::{
    codec::Codec,
    draft::Draft,
    math::*,
    pipeline::{self, Frame},
    profile::{Profile, Stage},
    transformer::{H, Transformer, VERIFY},
};
use sea_g2p_rs::{g2p::G2PEngine, lang::vi::Normalizer};
use std::{cell::RefCell, cmp::Ordering, collections::HashMap, io, path::Path};
use tokenizers::Tokenizer;
use vieneu_sampler::sample;

// NumPy RandomState-compatible MT19937. Match the reference draw order across channels.
struct Rng {
    state: [u32; 624],
    index: usize,
}
impl Rng {
    fn new(seed: u32) -> Self {
        let mut s = [0u32; 624];
        s[0] = seed;
        for i in 1..624 {
            s[i] = 1812433253u32
                .wrapping_mul(s[i - 1] ^ (s[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            state: s,
            index: 624,
        }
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
    fn draw(&mut self) -> f64 {
        ((self.next() >> 5) as f64 * 67108864. + (self.next() >> 6) as f64) / 9007199254740992.
    }
}
struct Voice {
    anchor: Vec<f32>,
    reference: Vec<[usize; 16]>,
}
fn voices(w: &Weights, cx: &Compute) -> HashMap<String, Voice> {
    w.voices
        .iter()
        .map(|(name, record)| {
            let mut anchor = w.f("xvec_b").to_vec();
            for (v, row) in anchor.iter_mut().zip(w.f("xvec_w").as_chunks::<192>().0) {
                *v += row
                    .iter()
                    .zip(&record.speaker)
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
            }
            norm(cx, &mut anchor, w.f("xvec_ln_w"), Some(w.f("xvec_ln_b")));
            let mut reference = record.codes.clone();
            if reference.len() > 1 && reference.last().unwrap()[0] == 455 {
                reference.pop();
            }
            (name.clone(), Voice { anchor, reference })
        })
        .collect()
}
/// `Scope::spawn`, with an error instead of a panic when the system has no thread left.
pub fn spawn<'scope, T: Send + 'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    work: impl FnOnce() -> T + Send + 'scope,
) -> Result<std::thread::ScopedJoinHandle<'scope, T>, String> {
    std::thread::Builder::new()
        .spawn_scoped(scope, work)
        .map_err(|e| format!("cannot start a thread: {e}"))
}
// Only a complete match is reusable. Global input quantization and the
// voice frames at the end of the prompt rule out partial prefix reuse.
#[derive(Default)]
struct Prompt {
    voice: String,
    ids: Vec<u32>,
    last: Vec<f32>,
}
impl Prompt {
    fn matches(&self, voice: &str, ids: &[u32]) -> bool {
        self.last.len() == H && self.voice == voice && self.ids == ids
    }
    fn remember(&mut self, voice: &str, ids: &[u32], hidden: &[f32]) {
        self.voice.clear();
        self.voice.push_str(voice);
        self.ids.clear();
        self.ids.extend_from_slice(ids);
        self.last.clear();
        self.last.extend_from_slice(&hidden[hidden.len() - H..]);
    }
}
struct Workspace<'a> {
    previous: Prompt,
    backbone: Transformer<'a>,
    acoustic: Transformer<'a>,
    codec: Codec<'a>,
    hidden: Vec<f32>,
    draft: Draft,
}
pub struct Engine<'a> {
    work: RefCell<Workspace<'a>>,
    norm: Normalizer,
    g2p: G2PEngine,
    tok: Tokenizer,
    presets: HashMap<String, Voice>,
    text: &'a [f32],
    audio: &'a [u16],
    cx: &'a Compute,
}
// Mirror the SDK's guard against continued speech when EOS is missed on short prompts.
fn frame_cap(phones: &str) -> usize {
    let mut plain = phones.replace("<en>", "").replace("</en>", "");
    let cue = plain.contains("<|emotion_");
    if cue {
        for i in 1..=3 {
            plain = plain.replace(&format!("<|emotion_{i}|>"), "");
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
                    .or_else(|| s.rfind(' '))
                    .unwrap_or(n)
            };
            result.push(rest[..split].to_owned());
            rest = rest[split..].trim_start();
        }
    }
    result
}
const EOS: usize = 6;
/// Whether EOS scores highest of all text tokens. The last row wins a tie.
/// The scan stops at the first row that beats EOS and tries the previous one
/// first, so a speech frame rarely scores all rows.
fn ended(text: &[f32], local: &[f32], rival: &mut usize) -> bool {
    let rows = text.as_chunks::<H>().0;
    let score = |id: usize| rows[id].iter().zip(local).map(|(x, y)| x * y).sum::<f32>();
    let target = score(EOS);
    let beats = |id: usize| match score(id).total_cmp(&target) {
        Ordering::Less => false,
        Ordering::Equal => id > EOS,
        Ordering::Greater => true,
    };
    if beats(*rival) {
        return false;
    }
    match (0..rows.len()).find(|&id| beats(id)) {
        Some(id) => {
            *rival = id;
            false
        }
        None => true,
    }
}
impl<'a> Engine<'a> {
    /// `models` is the folder with the text dictionary and the tokenizer.
    pub fn new(w: &'a Weights, cx: &'a Compute, models: &Path) -> Result<Self, String> {
        let dict = models.join("sea_g2p.bin");
        let shown = dict.display();
        let path = dict
            .to_str()
            .ok_or_else(|| format!("{shown}: the path is not UTF-8"))?;
        let (g2p, norm, tok, presets, backbone, acoustic) = std::thread::scope(|s| {
            let backbone = spawn(s, || Transformer::new(w, cx, false))?;
            let acoustic = spawn(s, || Transformer::new(w, cx, true))?;
            spawn(s, || w.touch())?;
            let tok = spawn(s, || {
                Tokenizer::from_file(models.join("int8/tokenizer.json"))
            })?;
            let presets = spawn(s, || voices(w, cx))?;
            let g2p = G2PEngine::new(path).map_err(|e| format!("{shown}: {e}"))?;
            let norm = Normalizer::new("vi", Some(path));
            // Compile lazy text rules on the inference thread while the Metal
            // pipelines and Core ML models load on independent threads.
            let _ = g2p.phonemize(&norm.normalize("Xin chào.", true));
            Ok::<_, String>((
                g2p,
                norm,
                tok.join()
                    .unwrap()
                    .map_err(|e| format!("int8/tokenizer.json: {e}"))?,
                presets.join().unwrap(),
                backbone.join().unwrap(),
                acoustic.join().unwrap(),
            ))
        })?;
        Ok(Self {
            work: RefCell::new(Workspace {
                backbone,
                previous: Prompt::default(),
                acoustic,
                codec: Codec::new(w, cx),
                hidden: Vec::new(),
                draft: Draft::new(),
            }),
            norm,
            g2p,
            tok,
            presets,
            cx,
            text: w.f("text_emb"),
            audio: w.get("audio_emb"),
        })
    }
    pub fn voices(&self) -> Vec<String> {
        let mut names: Vec<_> = self.presets.keys().cloned().collect();
        names.sort_unstable();
        names
    }
    fn word(&self, id: usize) -> &[f32] {
        &self.text[id * H..(id + 1) * H]
    }
    fn code(&self, c: usize, id: usize) -> &[u16] {
        let start = (c * 1024 + id) * H;
        &self.audio[start..start + H]
    }
    fn embed(&self, x: &mut Vec<f32>, token: usize, codes: Option<&[usize; 16]>, v: &Voice) {
        let at = x.len();
        x.extend_from_slice(self.word(token));
        let row = &mut x[at..];
        if let Some(ids) = codes {
            for (c, &id) in ids.iter().enumerate() {
                for (t, &b) in row.iter_mut().zip(self.code(c, id)) {
                    *t += f32::from_bits((b as u32) << 16);
                }
            }
        }
        add(row, &v.anchor);
    }
    fn phones(&self, text: &str) -> String {
        let mut parts = Vec::new();
        let normalized = text
            .replace("[cười]", "<|emotion_1|>")
            .replace("[thở dài]", "<|emotion_2|>")
            .replace("[hắng giọng]", "<|emotion_3|>");
        let mut rest = normalized.as_str();
        while !rest.is_empty() {
            if let Some(n) = (1..=3)
                .map(|i| format!("<|emotion_{i}|>"))
                .find(|s| rest.starts_with(s))
            {
                rest = &rest[n.len()..];
                parts.push(n);
                continue;
            }
            let split = rest
                .char_indices()
                .skip(1)
                .find(|(i, _)| rest[*i..].starts_with("<|emotion_"))
                .map_or(rest.len(), |(i, _)| i);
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
    fn choose(
        &self,
        ch: usize,
        local: &[f32],
        history: &[Frame],
        rng: &mut Rng,
    ) -> io::Result<usize> {
        let w = &self.audio[ch * 1024 * H..(ch + 1) * 1024 * H];
        let mut logits = [0f32; 1024];
        self.cx.project(w, local, &mut logits);
        let mut unique = [0i32; 64];
        let mut n = 0;
        for frame in history.iter().rev().take(64) {
            let id = frame[ch] as i32;
            if !unique[..n].contains(&id) {
                unique[n] = id;
                n += 1;
            }
        }
        sample(&logits, &unique[..n], 1.2, 0.8, 25, 0.95, rng.draw())
            .map(|id| id as usize)
            .ok_or_else(|| io::Error::other("Nonfinite audio logits"))
    }
    pub fn speak(
        &self,
        text: &str,
        voice: &str,
        seed: u32,
        speculate: bool,
        profile: &Profile,
        emit: impl FnMut(&[f32]) -> io::Result<()> + Send,
    ) -> io::Result<()> {
        let v = self
            .presets
            .get(voice)
            .ok_or_else(|| io::Error::other("Unknown voice"))?;
        let mut rng = Rng::new(seed);
        let mut any = false;
        let normalized = profile.time(Stage::Text, || self.norm.normalize(text, false));
        let lines = if text.contains('[') || text.contains("<|emotion_") {
            text
        } else {
            &normalized
        };
        let mut work = self.work.borrow_mut();
        let Workspace {
            previous,
            backbone: b,
            acoustic: a,
            codec,
            hidden,
            draft,
        } = &mut *work;
        pipeline::stream(
            codec,
            profile,
            |queue| {
                for sentence in chunks(lines) {
                    let ph = profile.time(Stage::Text, || self.phones(&sentence));
                    if ph.is_empty() {
                        continue;
                    }
                    let ids = profile
                        .time(Stage::Text, || self.tok.encode(ph.as_str(), false))
                        .map_err(|e| io::Error::other(e.to_string()))?;
                    let rows = self.text.len() / H;
                    if ids.get_ids().iter().any(|&id| id as usize >= rows) {
                        return Err(io::Error::other(
                            "int8/tokenizer.json does not fit this model",
                        ));
                    }
                    let prompt = ids.len() + v.reference.len() + 3;
                    if prompt > 1024 {
                        return Err(io::Error::other("Prompt exceeds 1024 tokens"));
                    }
                    any = true;
                    let cap = frame_cap(&ph).min(300).min(1024 - prompt + 1);
                    hidden.clear();
                    ensure(hidden, prompt * H);
                    let reuse = previous.matches(voice, ids.get_ids());
                    a.prepare(2, 17);
                    draft.begin(voice);
                    if reuse {
                        b.restore_prompt(prompt, prompt + cap - 1);
                        hidden.extend_from_slice(&previous.last);
                    } else {
                        b.prepare(prompt, prompt + cap - 1);
                        for id in [16, 3]
                            .into_iter()
                            .chain(ids.get_ids().iter().copied())
                            .chain([4])
                        {
                            self.embed(hidden, id as usize, None, v);
                        }
                        for codes in &v.reference {
                            self.embed(hidden, 7, Some(codes), v);
                        }
                        #[cfg(test)]
                        crate::check::begin();
                        profile.time(Stage::Prompt, || b.run(hidden));
                        #[cfg(test)]
                        crate::check::end();
                        previous.remember(voice, ids.get_ids(), hidden);
                    }
                    let mut rival = 0;
                    for step in 0..cap {
                        #[cfg(test)]
                        crate::check::begin();
                        if step > 0 {
                            profile.time(Stage::Backbone, || b.run(hidden));
                        }
                        let mut slots = [0.; 2 * H];
                        slots[..H].copy_from_slice(&hidden[hidden.len() - H..]);
                        slots[H..].copy_from_slice(self.word(5));
                        a.rollback(0);
                        profile.time(Stage::Acoustic, || a.run(&mut slots));
                        let eos = ended(self.text, &slots[..H], &mut rival);
                        let mut codes = [0; 16];
                        codes[0] = profile.time(Stage::Sample, || {
                            self.choose(0, &slots[H..], &draft.current, &mut rng)
                        })?;
                        let mut ch = 1;
                        let mut guess = None;
                        let mut rows = [0.; VERIFY * H];
                        while ch < 16 {
                            if ch == 2 && speculate {
                                guess = draft.propose(&codes, &v.reference);
                            }
                            let n = if guess.is_some() {
                                VERIFY.min(16 - ch)
                            } else {
                                1
                            };
                            let mut inputs = [0; VERIFY];
                            inputs[0] = codes[ch - 1];
                            if let Some(g) = guess {
                                inputs[1..n].copy_from_slice(&g[ch..ch + n - 1]);
                            }
                            let inputs = &inputs[..n];
                            for (i, &code) in inputs.iter().enumerate() {
                                let row = &mut rows[i * H..(i + 1) * H];
                                for (x, &bits) in row.iter_mut().zip(self.code(ch + i - 1, code)) {
                                    *x = f32::from_bits((bits as u32) << 16);
                                }
                            }
                            profile.time(Stage::Acoustic, || a.run(&mut rows[..inputs.len() * H]));
                            let taken =
                                draft.stats.verify(&mut codes, ch, inputs, |row, channel| {
                                    profile.time(Stage::Sample, || {
                                        self.choose(
                                            channel,
                                            &rows[row * H..(row + 1) * H],
                                            &draft.current,
                                            &mut rng,
                                        )
                                    })
                                })?;
                            ch += taken;
                            if let Some(g) = guess {
                                a.rollback(ch + 1);
                                if codes[..ch] != g[..ch] {
                                    guess = None;
                                }
                            }
                        }
                        draft.current.push(codes);
                        if !eos {
                            hidden.clear();
                            self.embed(hidden, 5, Some(&codes), v);
                        }
                        #[cfg(test)]
                        crate::check::end();
                        queue.push(codes, eos || step + 1 == cap)?;
                        if eos {
                            break;
                        }
                    }
                }
                if !any {
                    return Err(io::Error::other("Missing text"));
                }
                Ok(())
            },
            emit,
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_utterances() {
        assert_eq!(frame_cap("kwˈaːɜ"), 13);
        assert_eq!(frame_cap("<en>kɹiːˈeɪt</en>"), 18);
        assert_eq!(frame_cap("<|emotion_1|>"), 13);
        assert!(frame_cap("a b c d e") > 28);
        let text = "Đăng ơi! ".repeat(55);
        let parts = chunks(&text);
        assert!(parts.iter().all(|p| p.chars().count() <= 200));
        assert_eq!(parts.join(" "), text.trim());
    }
    #[test]
    fn prompt_key_includes_voice_and_all_ids() {
        let mut p = Prompt::default();
        assert!(!p.matches("", &[]));
        p.remember("Mai Anh", &[1, 2, 3], &[1.0; H]);
        assert!(p.matches("Mai Anh", &[1, 2, 3]));
        assert!(!p.matches("Hải Đăng", &[1, 2, 3]));
        assert!(!p.matches("Mai Anh", &[1, 2, 4]));
        assert!(!p.matches("Mai Anh", &[1, 2]));
    }

    #[test]
    fn early_exit_matches_full_scan() {
        // One nonzero column makes each score equal to that weight.
        let check = |scores: &[f32], rival: &mut usize| {
            let mut text = vec![0.; scores.len() * H];
            for (row, &s) in text.as_chunks_mut::<H>().0.iter_mut().zip(scores) {
                row[3] = s;
            }
            let mut local = [0.; H];
            local[3] = 1.;
            let best = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(ended(&text, &local, rival), best == EOS, "{scores:?}");
            best == EOS
        };
        let mut rng = Rng::new(7);
        let mut rival = 0;
        let mut ends = 0;
        for _ in 0..2000 {
            // Few distinct values, so ties on both sides of EOS are common.
            let mut scores: Vec<f32> = (0..12).map(|_| (rng.next() % 5) as f32 - 2.).collect();
            scores[EOS] += (rng.next() % 3) as f32;
            ends += usize::from(check(&scores, &mut rival));
        }
        assert!((200..1800).contains(&ends));
        let mut scores = [0.; 12];
        scores[EOS] = 1.;
        assert!(check(&scores, &mut rival));
        scores[11] = 1.;
        assert!(!check(&scores, &mut rival));
        scores[11] = f32::NAN;
        assert!(!check(&scores, &mut rival));
        scores[EOS] = f32::NAN;
        scores[11] = 0.;
        assert!(check(&scores, &mut rival));
    }

    #[test]
    fn reference_rng() {
        let mut rng = Rng::new(42);
        assert_eq!(rng.draw(), 0.3745401188473625);
        assert_eq!(rng.draw(), 0.9507143064099162);
    }

    #[test]
    #[ignore = "requires packed weights and voice assets"]
    fn verified_drafts_preserve_samples_and_rng() {
        let models = crate::check::models();
        let _device = DEVICE_TEST.lock().unwrap();
        crate::check::devices();
        let w = Weights::open(models).unwrap();
        let cx = Compute::new(0);
        let e = Engine::new(&w, &cx, models).unwrap();
        let render = |draft| {
            let mut out = Vec::new();
            // Profiled requests must follow the same path as ordinary ones.
            let profile = Profile::new(draft);
            e.speak(
                "Xin chào, mình là Hải Đăng.",
                "Hải Đăng",
                42,
                draft,
                &profile,
                |block| {
                    out.extend_from_slice(block);
                    Ok(())
                },
            )
            .unwrap();
            out
        };
        let sequential = render(false);
        let expected = e.work.borrow().draft.current.clone();
        assert!(!expected.is_empty());
        let verified = render(true);
        assert_eq!(e.work.borrow().draft.stats.accepted, expected.len() * 10);
        assert_eq!(e.work.borrow().draft.stats.rejected, 0);
        assert!(verified == sequential);
        // Force a mismatch in each speculative position. The verified prefix
        // and first corrected code survive, and rejected rows consume no draw.
        for (i, f) in e.work.borrow_mut().draft.current.iter_mut().enumerate() {
            let slot = 2 + i % 3;
            f[slot] = (f[slot] + 1) % 1024;
        }
        let corrected = render(true);
        assert_eq!(e.work.borrow().draft.stats.rejected, expected.len());
        assert_eq!(e.work.borrow().draft.current, expected);
        assert!(corrected == sequential);
    }
}
