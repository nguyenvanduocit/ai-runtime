//! Read-only access to the model's SafeTensors shards, looked up by tensor name.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::ops::Range;
use std::path::{Component, Path};
use std::rc::Rc;

use half::bf16;
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

use crate::gpu::{Device, Packed, Projection};
use crate::all_finite;

struct Entry {
    shard: usize,
    range: Range<usize>,
    dtype: Dtype,
    shape: Vec<usize>,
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
/// Each weight is uploaded to GPU once, on first use.
pub(crate) struct Checkpoint {
    config: Value,
    shards: Vec<Mmap>,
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
    let result: Vec<f32> = bytes.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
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
        let map = index_file["weight_map"].as_object().ok_or("missing SafeTensors weight_map")?;
        let mut files = BTreeSet::new();
        for file in map.values() {
            let file = file.as_str().ok_or("invalid shard name")?;
            let mut parts = Path::new(file).components();
            if !matches!(parts.next(), Some(Component::Normal(_))) || parts.next().is_some() {
                return Err(format!("invalid shard name: {file}"));
            }
            files.insert(file);
        }
        let (mut shards, mut entries, mut index) = (Vec::new(), Vec::new(), HashMap::new());
        for file in files {
            let source = File::open(dir.join(file)).map_err(|e| format!("{file}: {e}"))?;
            // SAFETY: the shards are not modified while mapped (see above).
            let mmap = unsafe { MmapOptions::new().map(&source) }
                .map_err(|e| format!("mapping {file}: {e}"))?;
            let tensors = SafeTensors::deserialize(&mmap).map_err(|e| format!("{file}: {e}"))?;
            for (name, tensor) in tensors.tensors() {
                let data = tensor.data();
                let start = data.as_ptr() as usize - mmap.as_ptr() as usize;
                index.insert(name, entries.len());
                entries.push(Entry {
                    shard: shards.len(),
                    range: start..start + data.len(),
                    dtype: tensor.dtype(),
                    shape: tensor.shape().to_vec(),
                    packed: OnceCell::new(),
                    decoded: OnceCell::new(),
                });
            }
            shards.push(mmap);
        }
        Ok(Self { config, shards, entries, index, aux_buffers: RefCell::new(HashMap::new()), gpu: OnceCell::new() })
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
        self.index.get(name).map(|&id| &self.entries[id]).ok_or_else(|| format!("missing tensor {name}"))
    }

    fn data(&self, t: &Entry) -> &[u8] {
        &self.shards[t.shard][t.range.clone()]
    }

    /// The bytes of a BF16 tensor of exactly this shape.
    pub(crate) fn bf16(&self, name: &str, shape: &[usize]) -> Result<&[u8], String> {
        let t = self.entry(name)?;
        if t.dtype != Dtype::BF16 || t.shape != shape {
            return Err(format!("{name}: expected BF16 {shape:?}, found {:?} {:?}", t.dtype, t.shape));
        }
        Ok(self.data(t))
    }

    /// Decode small, repeatedly used norms and convolution filters once.
    pub(crate) fn cached_values(&self, name: &str) -> Result<&[f32], String> {
        let entry = self.entry(name)?;
        if entry.decoded.get().is_none() {
            let values = floats(entry.dtype, self.data(entry)).map_err(|e| format!("{name}: {e}"))?;
            let _ = entry.decoded.set(values.into_boxed_slice());
        }
        entry.decoded.get().map(|v| &v[..]).ok_or_else(|| format!("{name}: not decoded"))
    }

    /// Upload a composite F32 buffer, such as a layer's norms and filters, once.
    pub(crate) fn cached_aux_f32_buffer(&self, key: &str, values: &[f32]) -> Result<Rc<Packed>, String> {
        if let Some(buf) = self.aux_buffers.borrow().get(key) {
            return Ok(buf.clone());
        }
        // SAFETY: `values` is a contiguous f32 slice, read as its bytes.
        let raw = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        };
        let buffer = Rc::new(self.gpu()?.pack_plain(raw)?);
        self.aux_buffers.borrow_mut().insert(key.to_owned(), buffer.clone());
        Ok(buffer)
    }

    fn quantized(&self, base: &str) -> Result<Quantized<'_>, String> {
        let weights = self.entry(&format!("{base}.weight"))?;
        let scales = self.entry(&format!("{base}.scales"))?;
        let biases = self.entry(&format!("{base}.biases"))?;
        let (&[rows, words], Dtype::U32) = (weights.shape.as_slice(), weights.dtype) else {
            return Err(format!("{base}: expected a 4-bit matrix"));
        };
        let cols = words * 8;
        let expected = [rows, cols / 64];
        if rows == 0 || cols == 0 || !cols.is_multiple_of(64)
            || scales.shape != expected || biases.shape != expected
            || scales.dtype != Dtype::BF16 || biases.dtype != Dtype::BF16
        {
            return Err(format!("{base}: expected BF16 scales and biases for 64 columns each"));
        }
        Ok(Quantized { rows, cols, weights: self.data(weights), scales: self.data(scales), biases: self.data(biases) })
    }

    /// One projection of the backbone, uploaded to GPU on first use.
    pub(crate) fn projection(&self, base: &str) -> Result<Projection, String> {
        let q = self.quantized(base)?;
        if !q.cols.is_multiple_of(256) || !q.rows.is_multiple_of(4) {
            return Err(format!("{base}: unsupported projection size {}x{}", q.rows, q.cols));
        }
        let entry = self.entry(&format!("{base}.weight"))?;
        if entry.packed.get().is_none() {
            let buffer = self.gpu()?.pack_4bit(q.weights, q.scales, q.biases)
                .map_err(|e| format!("{base}: {e}"))?;
            let _ = entry.packed.set(buffer);
        }
        let packed = entry.packed.get().ok_or_else(|| format!("{base}: not uploaded"))?;
        Ok(Projection::new(q.cols, q.rows, packed))
    }

    /// Append one dequantized row of a table, such as a token embedding, to `dst`.
    pub(crate) fn row_into(&self, base: &str, row: usize, dst: &mut Vec<f32>) -> Result<(), String> {
        let q = self.quantized(base)?;
        if row >= q.rows {
            return Err(format!("row {row} outside {base} ({} rows)", q.rows));
        }
        let bytes = row_bytes(q.weights, q.rows, row);
        let scales = row_bytes(q.scales, q.rows, row);
        let biases = row_bytes(q.biases, q.rows, row);
        let start = dst.len();
        dst.resize(start + q.cols, 0.0);
        for (g, out) in dst[start..].chunks_exact_mut(64).enumerate() {
            let scale = bf16::from_le_bytes([scales[2 * g], scales[2 * g + 1]]).to_f32();
            let bias = bf16::from_le_bytes([biases[2 * g], biases[2 * g + 1]]).to_f32();
            if !(15.0 * scale + bias).is_finite() {
                return Err(format!("non-finite row {row} in {base}"));
            }
            for (pair, &byte) in out.chunks_exact_mut(2).zip(&bytes[g * 32..(g + 1) * 32]) {
                pair[0] = (byte & 15) as f32 * scale + bias;
                pair[1] = (byte >> 4) as f32 * scale + bias;
            }
        }
        Ok(())
    }
}

fn row_bytes(bytes: &[u8], rows: usize, row: usize) -> &[u8] {
    let stride = bytes.len() / rows;
    &bytes[row * stride..(row + 1) * stride]
}
