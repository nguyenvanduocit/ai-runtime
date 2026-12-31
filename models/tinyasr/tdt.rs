//! Vietnamese stateless TDT. The predictor depends on six tokens, not
//! their timestamps. Cache only within a single encoder pass.
use super::*;
use alloc::boxed::Box;

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Score {
    pub ids: [u32; 4],
    pub tokens: [f32; 4],
    pub duration: [f32; 5],
}

pub type Predictor = Box<dyn Fn(&[f32], &[[u32; 6]], &mut [Score]) -> bool + Send + Sync>;
const WINDOW: usize = 8;
const CACHE: usize = 32;

struct Entry {
    ctx: [u32; 6],
    first: usize,
    scores: Vec<Score>,
}

#[derive(Default)]
pub(super) struct Cache {
    entries: alloc::collections::VecDeque<Entry>,
}

impl Cache {
    pub(super) fn get(
        &mut self,
        predict: &Predictor,
        enc: &[f32],
        frame: usize,
        keys: &[[u32; 6]],
    ) -> Option<Vec<Score>> {
        let mut result = vec![Score::default(); keys.len()];
        let mut missing = Vec::new();
        let mut indices = Vec::new();
        for (i, key) in keys.iter().enumerate() {
            if let Some(s) = self.entries.iter().rev().find_map(|e| {
                if e.ctx == *key {
                    e.scores.get(frame.checked_sub(e.first)?)
                } else {
                    None
                }
            }) {
                result[i] = *s;
            } else {
                missing.push(*key);
                indices.push(i);
            }
        }
        if !missing.is_empty() {
            let n = WINDOW.min(enc.len() / 512 - frame);
            let mut scores = vec![Score::default(); missing.len() * n];
            if !predict(&enc[frame * 512..(frame + n) * 512], &missing, &mut scores) {
                return None;
            }
            for ((ctx, i), rows) in missing.into_iter().zip(indices).zip(scores.chunks_exact(n)) {
                result[i] = rows[0];
                if self.entries.len() == CACHE {
                    self.entries.pop_front();
                }
                self.entries.push_back(Entry {
                    ctx,
                    first: frame,
                    scores: rows.to_vec(),
                });
            }
        }
        Some(result)
    }
}
pub(super) fn history(h: &Hyp) -> [u32; 6] {
    let mut ctx = [0; 6];
    for (v, tok) in ctx.iter_mut().rev().zip(h.toks.iter().rev()) {
        *v = tok.id;
    }
    ctx
}

pub(super) fn greedy(
    predict: &Predictor,
    enc: &[f32],
    t: usize,
    dec: &mut Decoding,
    frame0: u32,
) -> Option<Vec<Token>> {
    let mut ctx: [u32; 6] = dec.ctx[dec.ctx.len() - 6..].try_into().ok()?;
    let mut i = dec.skip;
    let mut run = dec.run;
    let mut cache = Cache::default();
    let mut tokens = Vec::new();
    while i < t {
        let s = cache.get(predict, enc, i, &[ctx])?[0];
        let id = s.ids[0];
        let from = usize::from(id == 0);
        let mut d = (from..5).fold(
            from,
            |a, b| if s.duration[b] > s.duration[a] { b } else { a },
        );
        if id != 0 {
            tokens.push(Token {
                id,
                frame: frame0 + i as u32,
                logp: s.tokens[0],
            });
            ctx.rotate_left(1);
            ctx[5] = id;
        }
        run = if d == 0 { run + 1 } else { 0 };
        if run >= TDT_MAX_SYM {
            d = 1;
            run = 0;
        }
        i += d;
    }
    // Commit only after the whole pass succeeds. If a later call fails,
    // the CPU can rebuild its projection from these six tokens.
    dec.ctx.clear();
    dec.ctx.extend_from_slice(&ctx);
    dec.out.clear();
    dec.skip = i - t;
    dec.run = run;
    Some(tokens)
}

/// The decoder's INT8 matrices as stored: the gated block's two layers and the context projection, then the token
/// projection in panels of 16 outputs with a scale per row.
#[cfg(windows)]
pub struct Codes<'a> {
    pub layers: [crate::Grouped<'a>; 3],
    pub tokens: (&'a [i8], &'a [f32]),
}

impl Model {
    /// The tokens if a backend has already searched this encoder output.
    pub(crate) fn found(&self, enc: &[f32], t: usize, beam: usize) -> Option<Vec<Token>> {
        let tokens = self.searcher.as_ref()?(enc.get(..t * 512)?, beam)?;
        let token = |(id, frame, logp)| Token { id, frame, logp };
        Some(tokens.into_iter().map(token).collect())
    }

    #[cfg(windows)]
    pub(crate) fn decoder_codes(&self) -> R<Codes<'_>> {
        let c = self.dec_conv2.as_ref().ok_or(SHAPE)?;
        fn layer(l: &Linear, n: usize, k: usize) -> R<crate::Grouped<'_>> {
            l.w.grouped(n, k, false).ok_or(SHAPE)
        }
        Ok(Codes {
            layers: [
                layer(&c.lin_in, 512, 512)?,
                layer(&c.lin_out, 512, 256)?,
                layer(&self.joiner.dec, 512, 512)?,
            ],
            tokens: self.joiner.out.first().and_then(|o| o.0.w.int8(2080, 512)).ok_or(SHAPE)?,
        })
    }

    pub(crate) fn decoder_weights(&self) -> R<Vec<Vec<f32>>> {
        let c = self.dec_conv2.as_ref().ok_or(SHAPE)?;
        let dur = self.dur.as_ref().ok_or(SHAPE)?;
        let (out, ids) = self.joiner.out.first().ok_or(SHAPE)?;
        if self.langs.len() != 1
            || self.lstm.is_some()
            || self.context != 6
            || c.k2 != 4
            || self.dec_dim != 512
            || ids.len() != 2080
            || !ids.iter().copied().eq(0..2080)
            || self.lang_dec.len() != 1
            || self.dec_conv.len() != 6144
        {
            return Err(SHAPE);
        }
        let mut emb = vec![0.; 2080 * 512];
        for (i, row) in emb.chunks_exact_mut(512).enumerate() {
            self.dec_emb.row_into(i as u32, row);
        }
        let mut w = vec![
            emb,
            self.dec_conv.clone(),
            c.dw_w.clone(),
            c.dw_b.clone(),
            self.lang_dec[0].clone(),
            vec![c.gate],
        ];
        for (linear, n, k) in [
            (&c.lin_in, 512, 512),
            (&c.lin_out, 512, 256),
            (&self.joiner.dec, 512, 512),
            (&self.joiner.enc, 512, 512),
            (out, 2080, 512),
            (dur, 5, 512),
        ] {
            w.push(linear.w.decoder_rows(n, k).ok_or(SHAPE)?);
            w.push(linear.b.clone().unwrap_or_else(|| vec![0.; n]));
        }
        Ok(w)
    }
}

// CPU beam search also revisits the same text with different durations.
// Store only the projected predictor state and keep each path's timestamps.
#[derive(Default)]
pub(super) struct Projections(alloc::collections::VecDeque<([u32; 6], Vec<f32>)>);

impl Projections {
    pub(super) fn advance(&mut self, model: &Model, paths: &mut [Hyp], ihc: &mut IhCache) {
        let mut pending = Vec::new();
        for hyp in paths.iter_mut().filter(|h| h.pending) {
            hyp.pending = false;
            let key = history(hyp);
            if let Some((_, out)) = self.0.iter().rev().find(|(ctx, _)| *ctx == key) {
                hyp.dec.ctx.clear();
                hyp.dec.ctx.extend_from_slice(&key);
                hyp.dec.out.clone_from(out);
            } else {
                pending.push((key, &mut hyp.dec));
            }
        }
        if pending.is_empty() {
            return;
        }
        let ids: Vec<_> = pending.iter().map(|(key, _)| key[5]).collect();
        let mut decs: Vec<_> = pending.iter_mut().map(|(_, dec)| &mut **dec).collect();
        model.advance_batch(&mut decs, &ids, ihc);
        for (ctx, dec) in pending {
            if self.0.len() == CACHE {
                self.0.pop_front();
            }
            self.0.push_back((ctx, dec.out.clone()));
        }
    }
}
