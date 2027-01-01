use crate::math::{Attention, Cache, Compute, Linear, Quant, Weights, add, ensure, norm, rotate};
#[cfg_attr(not(vn_metal), path = "transformer/no_graph.rs")]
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
    fn forward(&mut self, cx: &Compute, x: &mut [f32], s: &mut Scratch, verify: bool) {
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
        norm(cx, temp, self.pre, None);
        self.qkv.run(cx, temp, projected, quant, verify);
        attn.split(projected, H, kv);
        norm(cx, &mut attn.q, self.qn, None);
        norm(cx, &mut attn.k, self.kn, None);
        if d == 64 {
            rotate(&mut attn.q, self.cache.pos, H, false);
            rotate(&mut attn.k, self.cache.pos, kv, false);
        }
        self.cache.attend(cx, attn, [H, d, 2048], verify);
        self.out.run(cx, &attn.result, projected, quant, verify);
        add(x, projected);
        temp.copy_from_slice(x);
        norm(cx, temp, self.post, None);
        self.gate.run(cx, temp, projected, quant, verify);
        let mid = self.gate.width() / 2;
        hidden.clear();
        for row in projected.chunks_exact(mid * 2) {
            let (gate, up) = row.split_at(mid);
            cx.swiglu(gate, up, hidden);
        }
        self.down.run(cx, hidden, projected, quant, verify);
        add(x, projected)
    }
}
pub struct Transformer<'a> {
    blocks: Vec<Block<'a>>,
    last: &'a [f32],
    slot: Option<&'a [f32]>,
    work: Scratch,
    graph: Option<prefill::Graph<'a>>,
    cx: &'a Compute,
}
impl<'a> Transformer<'a> {
    pub fn new(w: &'a Weights, cx: &'a Compute, acoustic: bool) -> Self {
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
            cx,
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
        // The largest product of the attention is the history of one head.
        // The largest rearranged operand of the attention: all rows of one head's query
        // against its history, in the blocks of 32 rows that the matrix unit takes.
        let product = (rows + 32) * positions.max(64);
        w.attn
            .reserve(rows * H, (rows * rows).max(positions), product);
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
        self.work.attn.reserve(H, tokens, 33 * tokens.max(64));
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
            norm(self.cx, x, self.last, None);
            return;
        }
        for block in &mut self.blocks {
            block.forward(self.cx, x, &mut self.work, verify);
        }
        norm(self.cx, x, self.last, None);
    }
}

#[cfg(all(test, vn_metal))]
mod tests {
    use super::*;
    use crate::math::{DEVICE_TEST, metal};

    #[test]
    #[ignore = "requires Metal and packed weights"]
    fn prefill_dispatch_cache_and_tail_rows() {
        let _device = DEVICE_TEST.lock().unwrap();
        assert!(metal());
        let w = Weights::open(crate::check::models()).unwrap();
        let mut b = Transformer::new(&w, &Compute, false);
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
