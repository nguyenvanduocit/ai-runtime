//! Streaming causal attention and KV storage for VieNeu and MOSS.
use super::{ensure, mm_into, vvexpf};

#[derive(Default)]
pub struct Cache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub pos: usize,
}
#[derive(Default)]
pub struct Attention {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub result: Vec<f32>,
    scores: Vec<f32>,
}
impl Attention {
    pub fn split(&mut self, qkv: &[f32], width: usize, kv: usize) {
        self.q.clear();
        self.k.clear();
        self.v.clear();
        for r in qkv.chunks_exact(width + 2 * kv) {
            self.q.extend_from_slice(&r[..width]);
            self.k.extend_from_slice(&r[width..width + kv]);
            self.v.extend_from_slice(&r[width + kv..]);
        }
    }
    pub fn reserve(&mut self, size: usize, scores: usize) {
        for v in [&mut self.q, &mut self.k, &mut self.v, &mut self.result] {
            ensure(v, size);
        }
        ensure(&mut self.scores, scores);
    }
}
impl Cache {
    pub fn prepare(&mut self, size: usize) {
        self.truncate(0, 1);
        ensure(&mut self.k, size);
        ensure(&mut self.v, size);
    }
    pub fn truncate(&mut self, tokens: usize, width: usize) {
        assert!(tokens <= self.pos);
        self.pos = tokens;
        self.k.truncate(tokens * width);
        self.v.truncate(tokens * width);
    }
    pub fn attend(&mut self, a: &mut Attention, [width, d, window]: [usize; 3], verify: bool) {
        a.result.resize(a.q.len(), 0.);
        // Keep the same GEMM shapes and reduction order as a single-token
        // run when a speculative batch contains multiple causal queries.
        let stride = if verify { width } else { a.q.len() };
        let kv = a.k.len() / (a.q.len() / stride);
        for (i, q) in a.q.chunks_exact(stride).enumerate() {
            self.rows(
                q,
                &a.k[i * kv..(i + 1) * kv],
                &a.v[i * kv..(i + 1) * kv],
                [width, d, window],
                &mut a.result[i * stride..(i + 1) * stride],
                &mut a.scores,
            );
        }
    }
    fn rows(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        [width, d, window]: [usize; 3],
        result: &mut [f32],
        scores: &mut Vec<f32>,
    ) {
        let m = q.len() / width;
        let kv = k.len() / m;
        let group = width / kv;
        assert_eq!(k.len(), v.len());
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
        self.pos += m;
        let n = self.k.len() / kv;
        scores.resize(m * n, 0.);
        let scale = (d as f32).sqrt().recip();
        for h in 0..width / d {
            let base = h / group * d;
            mm_into(
                &q[h * d..],
                &self.k[base..],
                scores,
                [m, n, d],
                [width, kv, n],
                true,
            );
            for (i, row) in scores.chunks_exact_mut(n).enumerate() {
                let end = n - m + i + 1;
                let begin = end.saturating_sub(window);
                let active = &mut row[begin..end];
                let peak = active.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for x in active.iter_mut() {
                    *x = (*x - peak) * scale
                }
                if active.len() > 16 {
                    // vForce supports in-place exponential.
                    unsafe { vvexpf(active.as_mut_ptr(), active.as_ptr(), &(active.len() as i32)) };
                } else {
                    for x in active.iter_mut() {
                        *x = x.exp()
                    }
                }
                let inv = active.iter().sum::<f32>().recip();
                for x in active {
                    *x *= inv
                }
                row[..begin].fill(0.);
                row[end..].fill(0.);
            }
            mm_into(
                scores,
                &self.v[base..],
                &mut result[h * d..],
                [m, d, n],
                [n, kv, width],
                false,
            );
        }
        if n > window {
            let drop = (n - window) * kv;
            self.k.drain(..drop);
            self.v.drain(..drop);
        }
    }
}
