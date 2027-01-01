//! Read-only access to the model's SafeTensors shards, looked up by tensor name.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::ops::Range;
#[cfg(backend = "metal")]
use std::os::unix::fs::FileExt;
use std::path::{Component, Path};
use std::rc::Rc;
#[cfg(backend = "metal")]
use std::sync::atomic::{AtomicUsize, Ordering};

use half::bf16;
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

use crate::all_finite;
#[cfg(backend = "cpu")]
use crate::cpu::int::Weights4;
#[cfg(not(backend = "cpu"))]
use crate::gpu::Projection;
use crate::gpu::{Device, Packed};

#[cfg(backend = "metal")]
const LAYERS: &str = "language_model.model.layers.";

struct Entry {
    shard: usize,
    range: Range<usize>,
    dtype: Dtype,
    shape: Vec<usize>,
    #[cfg(not(backend = "cpu"))]
    packed: OnceCell<Packed>,
    decoded: OnceCell<Box<[f32]>>,
}

/// A 4-bit matrix with one BF16 scale and bias for every 64 columns.
struct Quantized<'a> {
    rows: usize,
    cols: usize,
    weights: &'a [u8],
    scales: &'a [u8],
    biases: &'a [u8],
}

/// The files in the model directory must remain unchanged while it is open.
/// Each weight is put in GPU memory once.
pub(crate) struct Checkpoint {
    config: Value,
    shards: Vec<Mmap>,
    #[cfg(backend = "metal")]
    files: Vec<File>,
    entries: Vec<Entry>,
    index: HashMap<String, usize>,
    aux_buffers: RefCell<HashMap<String, Rc<Packed>>>,
    gpu: OnceCell<Device>,
}

fn json(path: &Path) -> Result<Value, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// The values of a BF16 tensor, which all the model's float tensors are.
fn floats(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>, String> {
    if dtype != Dtype::BF16 {
        return Err(format!("expected a BF16 tensor, found {dtype:?}"));
    }
    let result: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect();
    if !all_finite(&result) {
        return Err("non-finite checkpoint values".into());
    }
    Ok(result)
}

impl Checkpoint {
    /// Map a trusted local model directory.
    ///
    /// # Safety
    /// No process may modify or truncate the SafeTensors files until the checkpoint is dropped.
    pub(crate) unsafe fn open(dir: &Path) -> Result<Self, String> {
        let config = json(&dir.join("config.json"))?;
        let quantization = &config["quantization"];
        if quantization["bits"] != 4 || quantization["group_size"] != 64 {
            return Err("only the 4-bit (group 64) Clef model is supported".into());
        }
        let index_file = json(&dir.join("model.safetensors.index.json"))?;
        let map = index_file["weight_map"]
            .as_object()
            .ok_or("missing SafeTensors weight_map")?;
        let mut files = BTreeSet::new();
        for file in map.values() {
            let file = file.as_str().ok_or("invalid shard name")?;
            let mut parts = Path::new(file).components();
            if !matches!(parts.next(), Some(Component::Normal(_))) || parts.next().is_some() {
                return Err(format!("invalid shard name: {file}"));
            }
            files.insert(file);
        }
        #[cfg(backend = "metal")]
        let mut sources = Vec::new();
        let (mut shards, mut entries, mut index) = (Vec::new(), Vec::new(), HashMap::new());
        for &file in &files {
            let source = File::open(dir.join(file)).map_err(|e| format!("{file}: {e}"))?;
            // SAFETY: the shards are not modified while mapped (see above).
            let mmap = unsafe { MmapOptions::new().map(&source) }
                .map_err(|e| format!("mapping {file}: {e}"))?;
            let tensors = SafeTensors::deserialize(&mmap).map_err(|e| format!("{file}: {e}"))?;
            for (name, tensor) in tensors.tensors() {
                let data = tensor.data();
                let start = data.as_ptr() as usize - mmap.as_ptr() as usize;
                if index.insert(name.clone(), entries.len()).is_some() {
                    return Err(format!("the tensor {name} is in two shards"));
                }
                entries.push(Entry {
                    shard: shards.len(),
                    range: start..start + data.len(),
                    dtype: tensor.dtype(),
                    shape: tensor.shape().to_vec(),
                    #[cfg(not(backend = "cpu"))]
                    packed: OnceCell::new(),
                    decoded: OnceCell::new(),
                });
            }
            shards.push(mmap);
            #[cfg(backend = "metal")]
            sources.push(source);
        }
        let shard_names: Vec<&str> = files.into_iter().collect();
        for (name, file) in map {
            let found = index.get(name).map(|&id| shard_names[entries[id].shard]);
            if found != file.as_str() {
                return Err(format!("the shard {file} does not hold the tensor {name}"));
            }
        }
        Ok(Self {
            config,
            shards,
            #[cfg(backend = "metal")]
            files: sources,
            entries,
            index,
            aux_buffers: RefCell::new(HashMap::new()),
            gpu: OnceCell::new(),
        })
    }

    /// A checkpoint of made-up tensors, each a range of `bytes`.
    #[cfg(test)]
    pub(crate) fn synthetic(
        config: Value,
        bytes: Mmap,
        tensors: Vec<(String, Range<usize>, Dtype, Vec<usize>)>,
    ) -> Self {
        let (mut entries, mut index) = (Vec::new(), HashMap::new());
        for (name, range, dtype, shape) in tensors {
            index.insert(name, entries.len());
            entries.push(Entry {
                shard: 0,
                range,
                dtype,
                shape,
                #[cfg(not(backend = "cpu"))]
                packed: OnceCell::new(),
                decoded: OnceCell::new(),
            });
        }
        Self {
            config,
            shards: vec![bytes],
            #[cfg(backend = "metal")]
            files: Vec::new(),
            entries,
            index,
            aux_buffers: RefCell::new(HashMap::new()),
            gpu: OnceCell::new(),
        }
    }

    pub(crate) fn gpu(&self) -> Result<&Device, String> {
        if self.gpu.get().is_none() {
            let gpu = Device::new()?;
            self.gpu.set(gpu).map_err(|_| "GPU already initialized")?;
        }
        self.gpu.get().ok_or_else(|| "missing GPU device".into())
    }

    pub(crate) fn text(&self) -> &Value {
        &self.config["text_config"]
    }

    fn entry(&self, name: &str) -> Result<&Entry, String> {
        self.index
            .get(name)
            .map(|&id| &self.entries[id])
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    fn data(&self, t: &Entry) -> &[u8] {
        &self.shards[t.shard][t.range.clone()]
    }

    /// The bytes of a BF16 tensor of exactly this shape.
    pub(crate) fn bf16(&self, name: &str, shape: &[usize]) -> Result<&[u8], String> {
        let t = self.entry(name)?;
        if t.dtype != Dtype::BF16 || t.shape != shape {
            return Err(format!(
                "{name}: expected BF16 {shape:?}, found {:?} {:?}",
                t.dtype, t.shape
            ));
        }
        Ok(self.data(t))
    }

    /// Decode small, repeatedly used norms and convolution filters once.
    pub(crate) fn cached_values(&self, name: &str) -> Result<&[f32], String> {
        let entry = self.entry(name)?;
        if entry.decoded.get().is_none() {
            let values =
                floats(entry.dtype, self.data(entry)).map_err(|e| format!("{name}: {e}"))?;
            let _ = entry.decoded.set(values.into_boxed_slice());
        }
        entry
            .decoded
            .get()
            .map(|v| &v[..])
            .ok_or_else(|| format!("{name}: not decoded"))
    }

    /// Upload a composite F32 buffer, such as a layer's norms and filters, once.
    pub(crate) fn cached_aux_f32_buffer(
        &self,
        key: &str,
        values: &[f32],
    ) -> Result<Rc<Packed>, String> {
        if let Some(buf) = self.aux_buffers.borrow().get(key) {
            return Ok(buf.clone());
        }
        // SAFETY: `values` is a contiguous f32 slice, read as its bytes.
        let raw = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        };
        let buffer = Rc::new(self.gpu()?.pack_plain(raw)?);
        self.aux_buffers
            .borrow_mut()
            .insert(key.to_owned(), buffer.clone());
        Ok(buffer)
    }

    /// That the 4-bit matrix `base` is there with this size. Its values are not read.
    pub(crate) fn check_matrix(&self, base: &str, rows: usize, cols: usize) -> Result<(), String> {
        let q = self.quantized(base)?;
        if (q.rows, q.cols) != (rows, cols) {
            return Err(format!(
                "{base}: expected {rows}x{cols}, found {}x{}",
                q.rows, q.cols
            ));
        }
        Ok(())
    }

    /// That the tensor `name` is there with `len` BF16 values. They are not read.
    pub(crate) fn check_values(&self, name: &str, len: usize) -> Result<(), String> {
        let t = self.entry(name)?;
        let found = t.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        if t.dtype != Dtype::BF16 || found != Some(len) {
            return Err(format!(
                "{name}: expected {len} BF16 values, found {:?} {:?}",
                t.dtype, t.shape
            ));
        }
        Ok(())
    }

    fn quantized(&self, base: &str) -> Result<Quantized<'_>, String> {
        let weights = self.entry(&format!("{base}.weight"))?;
        let scales = self.entry(&format!("{base}.scales"))?;
        let biases = self.entry(&format!("{base}.biases"))?;
        let (&[rows, words], Dtype::U32) = (weights.shape.as_slice(), weights.dtype) else {
            return Err(format!("{base}: expected a 4-bit matrix"));
        };
        let cols = words.checked_mul(8).filter(|_| rows > 0);
        let cols = cols.ok_or_else(|| format!("{base}: expected a 4-bit matrix"))?;
        let expected = [rows, cols / 64];
        if cols == 0
            || !cols.is_multiple_of(64)
            || scales.shape != expected
            || biases.shape != expected
            || scales.dtype != Dtype::BF16
            || biases.dtype != Dtype::BF16
        {
            return Err(format!(
                "{base}: expected BF16 scales and biases for 64 columns each"
            ));
        }
        Ok(Quantized {
            rows,
            cols,
            weights: self.data(weights),
            scales: self.data(scales),
            biases: self.data(biases),
        })
    }

    /// Read every projection of the backbone from disk straight into GPU memory. Mapping them
    /// would leave a second copy of the weights in the page cache.
    #[cfg(backend = "metal")]
    pub(crate) fn load_projections(&self) -> Result<(), String> {
        /// Bytes `at` of a shard and where they go.
        struct Part {
            shard: usize,
            at: u64,
            to: *mut u8,
            len: usize,
        }
        // SAFETY: every part is a separate range of a shared buffer that outlives the threads.
        unsafe impl Sync for Part {}

        const PIECE: usize = 8 << 20;
        let gpu = self.gpu()?;
        let (mut parts, mut buffers) = (Vec::new(), Vec::new());
        for name in self.index.keys() {
            let Some(base) = name
                .strip_suffix(".weight")
                .filter(|b| b.starts_with(LAYERS))
            else {
                continue;
            };
            let weights = self.entry(name)?;
            if weights.dtype != Dtype::U32 {
                continue;
            }
            let q = self.quantized(base)?;
            let (buffer, to) = gpu
                .new_4bit(q.weights.len(), q.scales.len())
                .map_err(|e| format!("{base}: {e}"))?;
            let sources = [
                weights,
                self.entry(&format!("{base}.scales"))?,
                self.entry(&format!("{base}.biases"))?,
            ];
            for (source, to) in sources.into_iter().zip(to) {
                let total = source.range.len();
                for skip in (0..total).step_by(PIECE) {
                    parts.push(Part {
                        shard: source.shard,
                        at: (source.range.start + skip) as u64,
                        // SAFETY: `skip` lies inside the `total` bytes the buffer has for this tensor.
                        to: unsafe { to.add(skip) },
                        len: PIECE.min(total - skip),
                    });
                }
            }
            buffers.push((weights, buffer));
        }
        parts.sort_by_key(|p| (p.shard, p.at));
        let (parts, files, next) = (&parts, &self.files, &AtomicUsize::new(0));
        std::thread::scope(|scope| {
            let readers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(move || {
                        while let Some(part) = parts.get(next.fetch_add(1, Ordering::Relaxed)) {
                            // SAFETY: only this thread took this part, and the buffer holds `len` bytes there.
                            let to = unsafe { std::slice::from_raw_parts_mut(part.to, part.len) };
                            files[part.shard].read_exact_at(to, part.at)?;
                        }
                        Ok::<_, std::io::Error>(())
                    })
                })
                .collect();
            readers.into_iter().try_for_each(|r| {
                r.join()
                    .map_err(|_| "a weight reader stopped".to_owned())?
                    .map_err(|e| format!("reading weights: {e}"))
            })
        })?;
        for (entry, buffer) in buffers {
            let _ = entry.packed.set(buffer);
        }
        Ok(())
    }

    /// A 4-bit matrix, read where it is mapped.
    #[cfg(backend = "cpu")]
    pub(crate) fn weights4(&self, base: &str) -> Result<Weights4<'_>, String> {
        let q = self.quantized(base)?;
        Ok(Weights4 {
            rows: q.rows,
            cols: q.cols,
            weights: q.weights,
            scales: q.scales,
            biases: q.biases,
        })
    }

    /// Ask the system to start reading the weights, which the first request needs.
    #[cfg(backend = "cpu")]
    pub(crate) fn prefetch(&self) {
        for shard in &self.shards {
            prefetch(shard);
        }
    }

    /// One projection of the backbone, in GPU memory: on CUDA uploaded on first use, on a Mac
    /// by [`Self::load_projections`].
    #[cfg(not(backend = "cpu"))]
    pub(crate) fn projection(&self, base: &str) -> Result<Projection, String> {
        let q = self.quantized(base)?;
        if !q.cols.is_multiple_of(256) || !q.rows.is_multiple_of(4) {
            return Err(format!(
                "{base}: unsupported projection size {}x{}",
                q.rows, q.cols
            ));
        }
        let entry = self.entry(&format!("{base}.weight"))?;
        #[cfg(backend = "cuda")]
        if entry.packed.get().is_none() {
            let buffer = self
                .gpu()?
                .pack_4bit(q.weights, q.scales, q.biases)
                .map_err(|e| format!("{base}: {e}"))?;
            let _ = entry.packed.set(buffer);
        }
        let packed = entry
            .packed
            .get()
            .ok_or_else(|| format!("{base}: not uploaded"))?;
        Ok(Projection::new(q.cols, q.rows, packed))
    }

    /// Append one dequantized row of a table, such as a token embedding, to `dst`.
    pub(crate) fn row_into(
        &self,
        base: &str,
        row: usize,
        dst: &mut Vec<f32>,
    ) -> Result<(), String> {
        let q = self.quantized(base)?;
        if row >= q.rows {
            return Err(format!("row {row} outside {base} ({} rows)", q.rows));
        }
        let bytes = row_bytes(q.weights, q.rows, row);
        let scales = row_bytes(q.scales, q.rows, row);
        let biases = row_bytes(q.biases, q.rows, row);
        let start = dst.len();
        dst.resize(start + q.cols, 0.0);
        for (g, out) in dst[start..].as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let scale = bf16::from_le_bytes([scales[2 * g], scales[2 * g + 1]]).to_f32();
            let bias = bf16::from_le_bytes([biases[2 * g], biases[2 * g + 1]]).to_f32();
            if !(15.0 * scale + bias).is_finite() {
                return Err(format!("non-finite row {row} in {base}"));
            }
            for (pair, &byte) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&bytes[g * 32..(g + 1) * 32])
            {
                pair[0] = (byte & 15) as f32 * scale + bias;
                pair[1] = (byte >> 4) as f32 * scale + bias;
            }
        }
        Ok(())
    }
}

/// A hint only: a failure leaves the pages to be read when first used.
#[cfg(all(backend = "cpu", unix))]
fn prefetch(shard: &Mmap) {
    let _ = shard.advise(memmap2::Advice::WillNeed);
}

#[cfg(all(backend = "cpu", windows))]
fn prefetch(shard: &Mmap) {
    #[repr(C)]
    struct Range {
        start: *const u8,
        len: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn PrefetchVirtualMemory(
            process: isize,
            count: usize,
            ranges: *const Range,
            flags: u32,
        ) -> i32;
    }
    let range = Range {
        start: shard.as_ptr(),
        len: shard.len(),
    };
    // SAFETY: the range is the mapping, which is live.
    unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0) };
}

fn row_bytes(bytes: &[u8], rows: usize, row: usize) -> &[u8] {
    let stride = bytes.len() / rows;
    &bytes[row * stride..(row + 1) * stride]
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use safetensors::Dtype;
    use safetensors::tensor::TensorView;

    use super::*;

    /// A model folder with these shards, and an index that lists `(tensor, shard)`.
    fn folder(name: &str, shards: &[(&str, &[&str])], index: &[(&str, &str)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("clef-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = r#"{"quantization": {"bits": 4, "group_size": 64}}"#;
        std::fs::write(dir.join("config.json"), config).unwrap();
        let map: serde_json::Map<String, Value> = index
            .iter()
            .map(|(tensor, file)| (tensor.to_string(), Value::from(*file)))
            .collect();
        let index = serde_json::json!({ "weight_map": map }).to_string();
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        for (file, names) in shards {
            let bytes = [0u8; 4];
            let tensors = names.iter().map(|&name| {
                let view = TensorView::new(Dtype::BF16, vec![2], &bytes).unwrap();
                (name, view)
            });
            let shard = safetensors::serialize(tensors, None).unwrap();
            std::fs::write(dir.join(file), shard).unwrap();
        }
        dir
    }

    fn open(dir: PathBuf) -> Result<(), String> {
        // SAFETY: nothing else touches the folder of this test.
        let opened = unsafe { Checkpoint::open(&dir) }.map(|_| ());
        std::fs::remove_dir_all(dir).unwrap();
        opened
    }

    #[test]
    fn shards_and_index_must_agree() {
        let two = [("one", "a"), ("two", "b")];
        let good = folder("good", &[("a", &["one", "extra"]), ("b", &["two"])], &two);
        open(good).unwrap();
        let twice = folder("twice", &[("a", &["one"]), ("b", &["two", "one"])], &two);
        assert!(open(twice).unwrap_err().contains("one"));
        let absent = folder("absent", &[("a", &["one"]), ("b", &["other"])], &two);
        assert!(open(absent).unwrap_err().contains("two"));
        let moved = folder("moved", &[("a", &["one", "two"]), ("b", &["other"])], &two);
        assert!(open(moved).unwrap_err().contains("two"));
    }

    #[test]
    fn a_matrix_of_no_rows_and_huge_width_is_an_error() {
        let tensor = |name: &str, dtype| (format!("m.{name}"), 0..0, dtype, vec![0, 1usize << 61]);
        let c = Checkpoint::synthetic(
            Value::Null,
            MmapOptions::new()
                .len(8)
                .map_anon()
                .unwrap()
                .make_read_only()
                .unwrap(),
            vec![
                tensor("weight", Dtype::U32),
                tensor("scales", Dtype::BF16),
                tensor("biases", Dtype::BF16),
            ],
        );
        assert!(c.quantized("m").is_err());
    }
}
