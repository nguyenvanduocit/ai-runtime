use crate::layout::{self, Record};
use memmap2::Mmap;
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    path::Path,
};
#[cfg(vn_metal)]
#[path = "math/metal.rs"]
mod backend;
#[cfg(not(vn_metal))]
#[path = "math/portable.rs"]
mod backend;
use backend::Stored;
#[cfg(vn_metal)]
pub use backend::metal;
#[cfg(not(vn_metal))]
pub use backend::prioritize;
pub use backend::{Compute, GemmScratch, IntScratch, supported};
/// Page size of the systems, to map the weights a page at a time.
const PAGE: usize = if cfg!(target_vendor = "apple") {
    16384
} else {
    4096
};

pub struct Weights {
    map: Mmap,
    index: HashMap<String, [usize; 2]>,
    pub voices: BTreeMap<String, Record>,
}
impl Weights {
    /// Maps `native.bin` in the folder `models`.
    pub fn open(models: &Path) -> Result<Self, String> {
        let path = models.join("native.bin");
        let bad = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let file = File::open(&path).map_err(|e| bad(&e))?;
        // SAFETY: pack.py replaces the complete file atomically. Never edit the mapped inode.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| bad(&e))?;
        let head = map.first_chunk().map(|n| u32::from_le_bytes(*n) as usize);
        let index: HashMap<String, [usize; 2]> = head
            .and_then(|n| map.get(4..4 + n))
            .and_then(|json| serde_json::from_slice(json).ok())
            .ok_or_else(|| bad(&"not a packed VieNeu model"))?;
        let inside = |&[p, n]: &[usize; 2]| p.checked_add(n).is_some_and(|end| end <= map.len());
        if !index.values().all(inside) {
            return Err(bad(&"the file is incomplete"));
        }
        let voices = layout::read(&map, &index).map_err(|e| bad(&e))?;
        Ok(Self { map, index, voices })
    }
    pub fn get<T: bytemuck::Pod>(&self, key: &str) -> &[T] {
        let [p, n] = self.index[key];
        bytemuck::cast_slice(&self.map[p..p + n])
    }
    #[cfg(vn_metal)]
    pub fn mapped(&self) -> &[u8] {
        &self.map
    }
    #[cfg(vn_metal)]
    pub fn offset(&self, key: &str, bytes: usize) -> Option<usize> {
        let &[offset, len] = self.index.get(key)?;
        (len == bytes && offset % 4 == 0 && offset.checked_add(len)? <= self.map.len())
            .then_some(offset)
    }
    pub fn f(&self, key: &str) -> &[f32] {
        self.get(key)
    }
    /// Map the pages of the backbone weights. The single generator thread
    /// would otherwise take these page faults during the first sentence.
    pub fn touch(&self) {
        #[cfg(all(unix, not(vn_metal)))]
        let _ = self.map.advise(memmap2::Advice::WillNeed);
        for (key, &[p, n]) in &self.index {
            if key.starts_with('b') && key.ends_with(".w") {
                for page in self.map[p..p + n].chunks(PAGE) {
                    std::hint::black_box(page[0]);
                }
            }
        }
    }
}
/// Whether `len` values hold `rows` rows of `cols` values, `stride` values apart.
pub fn holds(len: usize, rows: usize, stride: usize, cols: usize) -> bool {
    rows.checked_sub(1)
        .and_then(|gaps| gaps.checked_mul(stride))
        .and_then(|last| last.checked_add(cols))
        .is_some_and(|end| end <= len)
}
/// The shape and layout of one matrix product.
#[derive(Clone, Copy)]
struct GemmShape {
    m: usize,
    n: usize,
    k: usize,
    ldx: usize,
    ldw: usize,
    ldy: usize,
    transposed: bool,
}
#[allow(clippy::too_many_arguments)]
fn mm_into(
    cx: &Compute,
    x: &[f32],
    w: &[f32],
    y: &mut [f32],
    [m, n, k]: [usize; 3],
    [a, b, c]: [usize; 3],
    tr: bool,
    scratch: &mut GemmScratch,
) {
    let (r, s) = if tr { (n, k) } else { (k, n) };
    assert!(
        m > 0
            && k > 0
            && n > 0
            && holds(x.len(), m, a, k)
            && holds(w.len(), r, b, s)
            && holds(y.len(), m, c, n)
    );
    let shape = GemmShape {
        m,
        n,
        k,
        ldx: a,
        ldw: b,
        ldy: c,
        transposed: tr,
    };
    cx.gemm(x, w, y, shape, scratch)
}
pub fn mm(
    cx: &Compute,
    x: &[f32],
    w: &[f32],
    k: usize,
    y: &mut Vec<f32>,
    scratch: &mut GemmScratch,
) {
    let (m, n) = (x.len() / k, w.len() / k);
    assert_eq!((m * k, n * k), (x.len(), w.len()));
    y.resize(m * n, 0.);
    mm_into(cx, x, w, y, [m, n, k], [k, n, n], false, scratch);
}
pub fn norm(cx: &Compute, x: &mut [f32], w: &[f32], bias: Option<&[f32]>) {
    for r in x.chunks_exact_mut(w.len()) {
        let (mean, var) = cx.moments(r, bias.is_some());
        let inv = 1. / (var + if bias.is_some() { 1e-5 } else { 1e-6 }).sqrt();
        for (v, scale) in r.iter_mut().zip(w) {
            *v = (*v - mean) * inv * scale;
        }
        if let Some(b) = bias {
            add(r, b)
        }
    }
}
pub fn add(x: &mut [f32], b: &[f32]) {
    assert_eq!(x.len(), b.len());
    for (v, s) in x.iter_mut().zip(b) {
        *v += s
    }
}
// The MOSS decoder can expand 300 frames into 9,600 positions. The same
// table is shared across voices, layers, and both Q and K layouts.
pub fn rope_table() -> &'static [[[f32; 2]; 32]] {
    static ROPE: std::sync::OnceLock<Vec<[[f32; 2]; 32]>> = std::sync::OnceLock::new();
    ROPE.get_or_init(|| {
        let freq: [f32; 32] = std::array::from_fn(|i| 10000f32.powf(-(i as f32) / 32.));
        (0..9600)
            .map(|r| freq.map(|f| (r as f32 * f).sin_cos().into()))
            .collect()
    })
}
pub fn rotate(x: &mut [f32], start: usize, width: usize, paired: bool) {
    let tables = rope_table();
    for (r, row) in x.chunks_exact_mut(width).enumerate() {
        let extra;
        let table = if let Some(t) = tables.get(start + r) {
            t
        } else {
            extra = std::array::from_fn(|i| {
                ((start + r) as f32 * 10000f32.powf(-(i as f32) / 32.))
                    .sin_cos()
                    .into()
            });
            &extra
        };
        for h in row.as_chunks_mut::<64>().0 {
            for (i, &[s, c]) in table.iter().enumerate() {
                let (a, b) = if paired {
                    (2 * i, 2 * i + 1)
                } else {
                    (i, i + 32)
                };
                (h[a], h[b]) = (h[a] * c - h[b] * s, h[a] * s + h[b] * c);
            }
        }
    }
}

#[path = "attention.rs"]
mod attention;
#[path = "quantization.rs"]
mod quantization;
pub use attention::{Attention, Cache};
pub use quantization::{Linear, Quant};

pub fn ensure<T>(v: &mut Vec<T>, size: usize) {
    v.reserve_exact(size.saturating_sub(v.len()));
}
#[cfg(test)]
pub static DEVICE_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(test)]
mod tests {
    use super::holds;

    #[test]
    fn a_size_that_does_not_fit_is_not_held() {
        assert!(holds(10, 3, 4, 2) && !holds(9, 3, 4, 2));
        assert!(!holds(10, 0, 4, 2));
        // Sizes that would wrap around to a small number.
        assert!(!holds(1, 2, usize::MAX, 2));
        assert!(!holds(8, 3, usize::MAX / 2 + 1, 2));
    }
}
