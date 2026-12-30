//! One command buffer per initial prompt. The graph borrows a read-only
//! mmap, and hands all KV rows back to the sequential NEON decoder.
use super::{Block, H, Weights};
use std::{
    ffi::{CString, c_char, c_void},
    ptr::NonNull,
};
const LAYERS: usize = 12;
const KV: usize = 256;
const MAX_ROWS: usize = 1024;
unsafe extern "C" {
    fn vn_graph_open(
        src: *const c_char,
        map: *const u8,
        len: usize,
        offsets: *const usize,
        rope: *const f32,
    ) -> *mut c_void;
    fn vn_graph_run(graph: *mut c_void, hidden: *mut f32, rows: usize) -> *const f32;
    fn vn_graph_close(graph: *mut c_void);
}
pub(super) struct Graph<'a> {
    handle: NonNull<c_void>,
    _weights: &'a Weights,
    #[cfg(test)]
    pub(super) completed: usize,
}
// SAFETY: the retained Metal resources may move between threads. The
// command encoder and scratch buffers are only used via &mut self.
unsafe impl Send for Graph<'_> {}
impl Drop for Graph<'_> {
    fn drop(&mut self) {
        // SAFETY: one retained handle. GPU work is synchronous.
        unsafe { vn_graph_close(self.handle.as_ptr()) }
    }
}
impl<'a> Graph<'a> {
    pub(super) fn new(w: &'a Weights) -> Option<Self> {
        if std::env::var_os("VIENEU_LEGACY_PREFILL").is_some() {
            return None;
        }
        let mut offsets = [[0usize; 16]; LAYERS];
        for (i, row) in offsets.iter_mut().enumerate() {
            for (j, (name, n, k)) in [
                ("qkv", 1280, H),
                ("out", H, H),
                ("gate_up", 6144, H),
                ("down", H, 3072),
            ]
            .into_iter()
            .enumerate()
            {
                let key = format!("b{i}.{name}");
                row[j * 3] = w.offset(&format!("{key}.w"), n * k)?;
                row[j * 3 + 1] = w.offset(&format!("{key}.scale"), n * 4)?;
                row[j * 3 + 2] = w.offset(&format!("{key}.sum"), n * 4)?;
            }
            for (j, (name, n)) in [("pre", H), ("post", H), ("qn", 64), ("kn", 64)]
                .into_iter()
                .enumerate()
            {
                row[12 + j] = w.offset(&format!("b{i}.{name}"), n * 4)?;
            }
        }
        let src = CString::new(concat!(
            include_str!("../../metal/project.metal"),
            "\n",
            include_str!("../../metal/prefill.metal")
        ))
        .unwrap();
        let map = w.mapped();
        // SAFETY: source, offsets and the first 1024 RoPE rows are copied at
        // construction. The mmap remains live until after the handle drops.
        let ptr = unsafe {
            vn_graph_open(
                src.as_ptr(),
                map.as_ptr(),
                map.len(),
                offsets.as_ptr().cast(),
                crate::math::rope_table().as_ptr().cast(),
            )
        };
        let handle = NonNull::new(ptr).or_else(|| {
            eprintln!("Metal graph unavailable, using individual projections");
            None
        })?;
        Some(Self {
            handle,
            _weights: w,
            #[cfg(test)]
            completed: 0,
        })
    }
    pub(super) fn run(&mut self, x: &mut [f32], blocks: &mut [Block<'_>]) -> bool {
        let m = x.len() / H;
        if !(16..=MAX_ROWS).contains(&m) || x.len() != m * H || blocks.len() != LAYERS {
            return false;
        }
        // SAFETY: run writes only on success. Returned [layer][K,V][m][256]
        // is shared storage owned by this handle until its next mutable use.
        let data = unsafe { vn_graph_run(self.handle.as_ptr(), x.as_mut_ptr(), m) };
        if data.is_null() {
            eprintln!("Metal prefill failed, retrying prompt on legacy path");
            return false;
        }
        let size = m * KV;
        let kv = unsafe { std::slice::from_raw_parts(data, LAYERS * 2 * size) };
        for (layer, pair) in blocks.iter_mut().zip(kv.chunks_exact(2 * size)) {
            layer.cache.k.extend_from_slice(&pair[..size]);
            layer.cache.v.extend_from_slice(&pair[size..]);
            layer.cache.pos = m;
        }
        #[cfg(test)]
        {
            self.completed += 1;
        }
        true
    }
}
