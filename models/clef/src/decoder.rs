//! One sequence through the Qwen3.5 backbone: append tokens, read their states, rewind.

use std::sync::Arc;

use crate::Checkpoint;
pub(crate) use crate::qwen35::Qwen35PromptSnap as PromptSnapshot;
use crate::qwen35::{OUTPUT_EMBEDDINGS, Qwen35};
use crate::vision::PromptMultimodal;

pub struct Decoder<'a> {
    checkpoint: &'a Checkpoint,
    model: Qwen35,
    vocab: usize,
    /// `None` after a failed append: the state is no longer usable.
    position: Option<usize>,
    multimodal: Option<Arc<PromptMultimodal>>,
}

impl Checkpoint {
    pub fn decoder(&self) -> Result<Decoder<'_>, String> {
        let vocab = self.text()["vocab_size"]
            .as_u64()
            .filter(|n| (1..=4_194_304).contains(n))
            .ok_or("invalid vocab_size")? as usize;
        let model = Qwen35::new(self)?;
        Ok(Decoder {
            checkpoint: self,
            model,
            vocab,
            position: Some(0),
            multimodal: None,
        })
    }
}

impl Decoder<'_> {
    /// Attach image features and their 3D positions for the upcoming prompt.
    pub fn set_multimodal(&mut self, mm: Option<Arc<PromptMultimodal>>) {
        self.multimodal = mm;
    }

    /// Append a chunk and return the final normalized state of each of its tokens, with a snapshot
    /// at each of the ascending positions `cuts` in it.
    pub fn hidden_states(
        &mut self,
        tokens: &[u32],
        cuts: &[usize],
    ) -> Result<(Vec<f32>, Vec<PromptSnapshot>), String> {
        let start = self.position.ok_or("decoder state is invalid")?;
        let end = start + tokens.len();
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(format!("token {t} is outside the vocabulary"));
        }
        let mm = self.multimodal.clone();
        let mut snapshots = Vec::new();
        self.position = None;
        #[cfg(not(windows))]
        let hidden = self.model.hidden_states(
            self.checkpoint,
            tokens,
            start,
            mm.as_deref(),
            cuts,
            &mut snapshots,
        )?;
        // CUDA stops at every cut instead.
        #[cfg(windows)]
        let hidden = {
            let mut hidden = Vec::new();
            let mut from = start;
            for to in cuts
                .iter()
                .copied()
                .chain([end])
                .filter(|&to| to > start && to <= end)
            {
                if to > from {
                    let part = &tokens[from - start..to - start];
                    hidden.extend(self.model.hidden_states(
                        self.checkpoint,
                        part,
                        from,
                        mm.as_deref(),
                    )?);
                    from = to;
                }
                if cuts.contains(&to)
                    && snapshots.last().is_none_or(|s: &PromptSnapshot| s.pos < to)
                {
                    snapshots.extend(self.model.snapshot_prompt(self.checkpoint, to));
                }
            }
            hidden
        };
        self.position = Some(end);
        Ok((hidden, snapshots))
    }

    /// The output-embedding (lm_head) row of one token, dequantized.
    pub fn output_row(&self, token: u32) -> Result<Vec<f32>, String> {
        let mut row = Vec::new();
        self.checkpoint
            .row_into(OUTPUT_EMBEDDINGS, token as usize, &mut row)?;
        Ok(row)
    }

    pub(crate) fn restore_prompt_snapshot(&mut self, snap: &PromptSnapshot) -> bool {
        let ok = self.model.restore_prompt_snapshot(self.checkpoint, snap);
        if ok {
            self.position = Some(snap.pos);
        }
        ok
    }
}
