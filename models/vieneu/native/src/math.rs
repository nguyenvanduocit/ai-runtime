use memmap2::Mmap;
use std::{collections::HashMap, ffi::CString, fs::File, path::Path};
pub struct Weights {
    map: Mmap,
    index: HashMap<String, [usize; 2]>,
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
        Ok(Self { map, index })
    }
    pub fn get<T: bytemuck::Pod>(&self, key: &str) -> &[T] {
        let [p, n] = self.index[key];
        bytemuck::cast_slice(&self.map[p..p + n])
    }
    pub fn mapped(&self) -> &[u8] {
        &self.map
    }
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
        for (key, &[p, n]) in &self.index {
            if key.starts_with('b') && key.ends_with(".w") {
                for page in self.map[p..p + n].chunks(16384) {
                    std::hint::black_box(page[0]);
                }
            }
        }
    }
}
unsafe extern "C" {
    fn vn_mm(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        ldx: i32,
        ldw: i32,
        ldy: i32,
        trans: i32,
    );
    fn vn_init(src: *const i8) -> i32;
    fn vn_prefill(x: *const i8, w: *const i8, y: *mut i32, m: i32, n: i32, k: i32) -> i32;
    fn vn_supported() -> i32;
    fn vn_rows(x: *const i8, w: *const i8, y: *mut i32, m: i32, n: i32, k: i32);
    fn vn_panels(x: *const i8, w: *const i8, y: *mut i32, m: i32, n: i32, k: i32);
    fn vvexpf(dst: *mut f32, src: *const f32, n: *const i32);
}
/// The projections need the matrix unit that arrived with the M4.
pub fn supported() -> bool {
    unsafe { vn_supported() != 0 }
}
pub fn metal() -> bool {
    let src = CString::new(include_str!("../metal/project.metal")).unwrap();
    unsafe { vn_init(src.as_ptr()) != 0 }
}
fn mm_into(
    x: &[f32],
    w: &[f32],
    y: &mut [f32],
    [m, n, k]: [usize; 3],
    [a, b, c]: [usize; 3],
    tr: bool,
) {
    let (r, s) = if tr { (n, k) } else { (k, n) };
    assert!(
        m > 0
            && k > 0
            && n > 0
            && x.len() >= (m - 1) * a + k
            && w.len() >= (r - 1) * b + s
            && y.len() >= (m - 1) * c + n
    );
    // SAFETY: the shapes and last addressed elements are checked above.
    unsafe {
        vn_mm(
            x.as_ptr(),
            w.as_ptr(),
            y.as_mut_ptr(),
            m as i32,
            n as i32,
            k as i32,
            a as i32,
            b as i32,
            c as i32,
            tr as i32,
        )
    }
}
pub fn mm(x: &[f32], w: &[f32], k: usize, y: &mut Vec<f32>) {
    let (m, n) = (x.len() / k, w.len() / k);
    assert_eq!((m * k, n * k), (x.len(), w.len()));
    y.resize(m * n, 0.);
    mm_into(x, w, y, [m, n, k], [k, n, n], false);
}
pub fn norm(x: &mut [f32], w: &[f32], bias: Option<&[f32]>) {
    let n = w.len() as f32;
    for r in x.chunks_exact_mut(w.len()) {
        let mean = if bias.is_some() {
            r.iter().sum::<f32>() / n
        } else {
            0.
        };
        let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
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
#[cfg(test)]
use quantization::panels;
pub use quantization::{Linear, Quant};

pub fn ensure<T>(v: &mut Vec<T>, size: usize) {
    v.reserve_exact(size.saturating_sub(v.len()));
}
#[cfg(test)]
pub static DEVICE_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(test)]
mod tests {
    use super::*;
    // Includes both INT8 extremes, so the largest sums are covered.
    fn inputs(m: usize, n: usize, k: usize) -> (Vec<i8>, Vec<i8>, Vec<i32>) {
        let mut x: Vec<i8> = (0..m * k).map(|i| (i * 19) as i8).collect();
        let mut w: Vec<i8> = (0..n * k).map(|i| (i * 77 + i / k * 5 + 3) as i8).collect();
        // The first dot hits 2^24 at 1024 terms. The second exercises
        // an odd integer above that bound after partial sums are merged.
        x[..k].fill(-128);
        w[..2 * k].fill(-128);
        if k > 1024 && m > 1 {
            x[k..2 * k].fill(-128);
            x[k + 1024] = 1;
            w[k + 1024] = 1;
        }
        let y = x
            .chunks_exact(k)
            .flat_map(|a| {
                w.chunks_exact(k)
                    .map(|b| a.iter().zip(b).map(|(&a, &b)| a as i32 * b as i32).sum())
            })
            .collect();
        (x, w, y)
    }
    #[test]
    fn matrix_unit_matches_scalar() {
        assert!(supported());
        // Every projection shape in the model, with each number of rows it can get.
        for (n, k) in [(1280, 768), (768, 768), (6144, 768), (768, 3072)] {
            for m in [1, 3] {
                let (x, w, expected) = inputs(m, n, k);
                let mut got = vec![0; m * n];
                unsafe {
                    vn_rows(
                        x.as_ptr(),
                        w.as_ptr(),
                        got.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                    )
                };
                assert!(got == expected, "rows m={m} n={n} k={k}");
            }
        }
        for (n, k) in [(2304, 768), (768, 768), (4096, 768), (768, 2048), (64, 16)] {
            for m in 1..=5 {
                let (x, w, expected) = inputs(m, n, k);
                let w = panels(&w, k);
                let mut got = vec![0; m * n];
                unsafe {
                    vn_panels(
                        x.as_ptr(),
                        w.as_ptr(),
                        got.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                    )
                };
                assert!(got == expected, "panels m={m} n={n} k={k}");
            }
        }
    }
    #[test]
    fn metal_matches_scalar() {
        let _device = DEVICE_TEST.lock().unwrap();
        assert!(metal());
        for (m, n, k) in [(33, 128, 768), (16, 32, 3072), (63, 96, 2048), (16, 32, 32)] {
            let (x, w, expected) = inputs(m, n, k);
            let mut got = vec![0i32; m * n];
            let ok = unsafe {
                vn_prefill(
                    x.as_ptr(),
                    w.as_ptr(),
                    got.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    k as i32,
                )
            };
            if k % 64 != 0 {
                assert_eq!(ok, 0);
                assert!(got.iter().all(|&v| v == 0));
                continue;
            }
            assert_eq!(ok, 1);
            assert!(got == expected);
        }
    }
}
