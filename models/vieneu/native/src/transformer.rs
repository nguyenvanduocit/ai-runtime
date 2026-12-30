use crate::math::{Attention, Cache, Linear, Quant, Weights, add, ensure, norm, rotate};
mod prefill;
pub const H: usize = 768;
pub const VERIFY: usize = 4;

#[derive(Default)]
struct Scratch {
    temp: Vec<f32>,
    projected: Vec<f32>,
    hidden: Vec<f32>,
    quant: Quant,
    attn: Attention,
}
struct Block<'a> {
    qkv: Linear<'a>,
    out: Linear<'a>,
    gate: Linear<'a>,
    down: Linear<'a>,
    pre: &'a [f32],
    qn: &'a [f32],
    kn: &'a [f32],
    post: &'a [f32],
    cache: Cache,
}
impl<'a> Block<'a> {
    fn new(w: &'a Weights, prefix: &str) -> Self {
        let get = |s: &str| w.f(&format!("{prefix}.{s}"));
        let proj = |s: &str| Linear::new(w, &format!("{prefix}.{s}"));
        Self {
            qkv: proj("qkv"),
            out: proj("out"),
            gate: proj("gate_up"),
            down: proj("down"),
            pre: get("pre"),
            qn: get("qn"),
            kn: get("kn"),
            post: get("post"),
            cache: Cache::default(),
        }
    }
    fn forward(&mut self, x: &mut [f32], s: &mut Scratch, verify: bool) {
        let d = self.qn.len();
        let kv = if d == 64 { 256 } else { H };
        let Scratch {
            temp,
            projected,
            hidden,
            quant,
            attn,
        } = s;
        temp.clear();
        temp.extend_from_slice(x);
        norm(temp, self.pre, None);
        self.qkv.run(temp, projected, quant, verify);
        attn.split(projected, H, kv);
        norm(&mut attn.q, self.qn, None);
        norm(&mut attn.k, self.kn, None);
        if d == 64 {
            rotate(&mut attn.q, self.cache.pos, H, false);
            rotate(&mut attn.k, self.cache.pos, kv, false);
        }
        self.cache.attend(attn, [H, d, 2048], verify);
        self.out.run(&attn.result, projected, quant, verify);
        add(x, projected);
        temp.copy_from_slice(x);
        norm(temp, self.post, None);
        self.gate.run(temp, projected, quant, verify);
        let mid = self.gate.width() / 2;
        hidden.clear();
        for row in projected.chunks_exact(mid * 2) {
            let (gate, up) = row.split_at(mid);
            hidden.extend(
                gate.iter()
                    .zip(up)
                    .map(|(&g, &u)| g / (1. + (-g).exp()) * u),
            );
        }
        self.down.run(hidden, projected, quant, verify);
        add(x, projected)
    }
}
pub struct Transformer<'a> {
    blocks: Vec<Block<'a>>,
    last: &'a [f32],
    slot: Option<&'a [f32]>,
    work: Scratch,
    graph: Option<prefill::Graph<'a>>,
}
impl<'a> Transformer<'a> {
    pub fn new(w: &'a Weights, acoustic: bool) -> Self {
        let (blocks, last, slot) = if acoustic {
            (vec![Block::new(w, "a")], w.f("a.final"), Some(w.f("slot")))
        } else {
            (
                (0..12).map(|i| Block::new(w, &format!("b{i}"))).collect(),
                w.f("final"),
                None,
            )
        };
        Self {
            blocks,
            last,
            slot,
            work: Scratch::default(),
            graph: if acoustic {
                None
            } else {
                prefill::Graph::new(w)
            },
        }
    }
    pub fn prepare(&mut self, prompt: usize, tokens: usize) {
        let (rows, positions, kv) = if self.slot.is_some() {
            (VERIFY, 17, H)
        } else {
            (prompt, tokens, 256)
        };
        for block in &mut self.blocks {
            block.cache.prepare(positions * kv);
        }
        let mid = self.blocks[0].gate.width() / 2;
        let w = &mut self.work;
        ensure(&mut w.temp, rows * H);
        ensure(&mut w.projected, rows * (2 * mid).max(H + 2 * kv));
        ensure(&mut w.hidden, rows * mid);
        w.quant.reserve(rows, mid.max(H + kv));
        w.attn.reserve(rows * H, (rows * rows).max(positions));
    }
    // Generation only appends KV rows. The 1024-token sentence limit is
    // below the backbone window, so the full prompt is still at the front.
    pub fn restore_prompt(&mut self, prompt: usize, tokens: usize) {
        assert!(self.slot.is_none() && tokens <= 1024 && prompt <= tokens);
        for layer in &mut self.blocks {
            layer.cache.truncate(prompt, 256);
            ensure(&mut layer.cache.k, tokens * 256);
            ensure(&mut layer.cache.v, tokens * 256);
        }
        self.work.attn.reserve(H, tokens);
    }
    pub fn rollback(&mut self, positions: usize) {
        assert!(self.slot.is_some());
        self.blocks[0].cache.truncate(positions, H);
    }
    pub fn run(&mut self, x: &mut [f32]) {
        let mut verify = false;
        if let Some(emb) = self.slot {
            let i = self.blocks[0].cache.pos * H;
            // Only the initial pair shares a quantization range in the reference.
            verify = i > 0 && x.len() > H;
            add(x, &emb[i..i + x.len()])
        }
        if x.len() >= 16 * H
            && self.blocks[0].cache.pos == 0
            && let Some(graph) = &mut self.graph
            && graph.run(x, &mut self.blocks)
        {
            norm(x, self.last, None);
            return;
        }
        for block in &mut self.blocks {
            block.forward(x, &mut self.work, verify);
        }
        norm(x, self.last, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{DEVICE_TEST, metal};

    #[test]
    #[ignore = "requires Metal and packed weights"]
    fn prefill_dispatch_cache_and_tail_rows() {
        std::env::set_current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/..")).unwrap();
        let _device = DEVICE_TEST.lock().unwrap();
        assert!(metal());
        let w = Weights::open();
        let mut b = Transformer::new(&w, false);
        // A failed graph must leave the CPU input and caches intact for retry.
        let mut invalid = vec![1.0; 16 * H];
        invalid[16 * H - 1] = f32::INFINITY;
        let saved = invalid.clone();
        assert!(!b.graph.as_mut().unwrap().run(&mut invalid, &mut b.blocks));
        assert_eq!(saved, invalid);
        assert!(b.blocks.iter().all(|layer| layer.cache.k.is_empty()
            && layer.cache.v.is_empty()
            && layer.cache.pos == 0));
        let mut completed = 0;
        for rows in [15, 16, 33, 128, 1024, 17] {
            let input: Vec<_> = (0..rows * H)
                .map(|i| ((i * 17 % 107) as f32 - 53.) / 53.)
                .collect();
            b.prepare(rows, rows + 1);
            let mut x = input.clone();
            b.run(&mut x);
            completed += usize::from(rows >= 16);
            assert_eq!(b.graph.as_ref().unwrap().completed, completed);
            assert!(x.iter().all(|v| v.is_finite()));
            assert!(b.blocks.iter().all(|l| l.cache.pos == rows
                && l.cache.k.len() == rows * 256
                && l.cache.v.len() == rows * 256));
            if rows == 1024 {
                continue;
            }
            let mut next = input[..H].to_vec();
            b.run(&mut next);
            b.restore_prompt(rows, rows + 1);
            let mut repeat = input[..H].to_vec();
            b.run(&mut repeat);
            assert_eq!(next, repeat);
            let graph = b.graph.take();
            b.prepare(rows, rows + 1);
            let mut reference = input.clone();
            b.run(&mut reference);
            let mut tail = input[..H].to_vec();
            b.run(&mut tail);
            b.graph = graph;
            for (a, b) in [(&x, &reference), (&next, &tail)] {
                let dot = |u: &[f32], v: &[f32]| {
                    u.iter()
                        .zip(v)
                        .map(|(x, y)| *x as f64 * *y as f64)
                        .sum::<f64>()
                };
                let cos = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
                assert!(cos > 0.98, "rows={rows} cosine={cos}");
            }
        }
    }
}
