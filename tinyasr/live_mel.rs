//! Per-session cache for full-context refreshes. A frame id names an
//! immutable 40 ms piece of the original stream, even after silence trimming.
use super::{FR, TAIL};
use crate::fbank::{BINS, Fbank};
use crate::model::Token;
use alloc::vec::Vec;

#[derive(Default)]
pub(super) struct Refresh {
    ids: Vec<i64>,
    features: Vec<f32>,
    pcm: Vec<f32>,
    silence: Option<[f32; BINS]>,
    pub(super) last: Option<(usize, Vec<Token>)>,
}

impl Refresh {
    pub(super) fn lookup(&self, ids: &[i64], beam: usize) -> Option<Vec<Token>> {
        let (width, tokens) = self.last.as_ref()?;
        (*width == beam && self.ids == ids).then(|| tokens.clone())
    }

    pub(super) fn update(&mut self, bank: &Fbank, audio: &[f32], base: i64, ids: &[i64]) -> &[f32] {
        const SAMPLES: usize = FR as usize;
        debug_assert!(!ids.is_empty());
        if self.ids == ids {
            return &self.features;
        }
        self.last = None;
        let common = self.ids.iter().zip(ids).take_while(|(a, b)| a == b).count();
        // Only reuse complete windows. The last window across a boundary
        // depends on the next block and must be recomputed after an append.
        let ready = Fbank::num_ready(common * SAMPLES);
        let first = common.saturating_sub(1);
        self.pcm.clear();
        for &id in &ids[first..] {
            let offset = (id - base) as usize * SAMPLES;
            self.pcm.extend_from_slice(&audio[offset..offset + SAMPLES]);
        }
        // One zero block covers the last window that straddles real audio
        // and padding. All subsequent windows are identical silence.
        self.pcm.resize(self.pcm.len() + SAMPLES, 0.);
        let end = Fbank::num_frames(ids.len() * SAMPLES) + 1;
        let total = Fbank::num_frames(ids.len() * SAMPLES + TAIL);
        self.features.resize(total * BINS, 0.);
        bank.write_frames(
            &self.pcm,
            first * SAMPLES,
            ready,
            &mut self.features[ready * BINS..end * BINS],
        );
        let silence = self.silence.get_or_insert_with(|| {
            let mut row = [0.; BINS];
            bank.frame(&[0.; SAMPLES], 0, 0, &mut row);
            row
        });
        for row in self.features[end * BINS..].chunks_exact_mut(BINS) {
            row.copy_from_slice(silence);
        }
        self.ids.clear();
        self.ids.extend_from_slice(ids);
        &self.features
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{compress, frame_map};

    #[test]
    fn exact_features_across_pauses_trims_and_new_context() {
        let bank = Fbank::new();
        let mut cache = Refresh::default();
        let audio: Vec<_> = (0..164 * FR)
            .map(|i| ((i * 139) % 1009) as f32 / 1009. - 0.5)
            .collect();
        let voiced: Vec<_> = (0..164)
            .map(|i| (36..66).contains(&i) || i >= 120)
            .collect();
        // Cross both silence-compression thresholds, then drop old audio.
        for (base, end) in [
            (0, 1),
            (0, 25),
            (0, 35),
            (0, 60),
            (0, 106),
            (0, 107),
            (0, 136),
            (29, 142),
            (29, 164),
            (120, 164),
        ] {
            let x = &audio[base * FR as usize..end * FR as usize];
            let v = &voiced[base..end];
            let (full, ids) = compress(x, v, base as i64);
            assert_eq!(ids, frame_map(end - base, v, base as i64));
            let reference = bank.frames(&full, 0, Fbank::num_frames(full.len()));
            let got = cache.update(&bank, x, base as i64, &ids);
            let diff = got
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert_eq!(got.len(), reference.len());
            assert_eq!(diff, 0., "{base}..{end}");
            let ptr = got.as_ptr();
            cache.last = Some((4, Vec::new()));
            assert_eq!(cache.update(&bank, x, base as i64, &ids).as_ptr(), ptr);
            assert!(cache.last.is_some());
        }
    }

    #[test]
    fn decoded_tokens_require_the_same_audio_and_beam() {
        let mut cache = Refresh::default();
        let bank = Fbank::new();
        let samples = [0.; 2 * FR as usize];
        cache.update(&bank, &samples, 0, &[0]);
        cache.last = Some((
            4,
            vec![Token {
                id: 10,
                frame: 0,
                logp: -1.,
            }],
        ));
        assert_eq!(cache.lookup(&[0], 4).unwrap()[0].id, 10);
        assert!(cache.lookup(&[0], 1).is_none());
        assert!(cache.lookup(&[1], 4).is_none());
        cache.update(&bank, &samples, 0, &[0, 1]);
        assert!(cache.lookup(&[0, 1], 4).is_none());
    }
}
