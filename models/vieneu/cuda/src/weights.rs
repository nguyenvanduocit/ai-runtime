//! `models/cuda.bin` from tools/pack_cuda.py: a JSON index, then plain arrays.
use memmap2::Mmap;
use std::{collections::HashMap, fs::File, path::Path};

pub struct Weights {
    map: Mmap,
    index: HashMap<String, [usize; 2]>,
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self, String> {
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let file = File::open(path).map_err(|e| fail(&e))?;
        // SAFETY: the packer replaces the complete file and never edits it in place.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| fail(&e))?;
        let head = map.first_chunk::<4>().ok_or_else(|| fail(&"too short"))?;
        let head = map.get(4..4 + u32::from_le_bytes(*head) as usize);
        let index: HashMap<String, [usize; 2]> =
            serde_json::from_slice(head.ok_or_else(|| fail(&"too short"))?)
                .map_err(|e| fail(&e))?;
        for (name, [offset, bytes]) in &index {
            if offset.checked_add(*bytes).is_none_or(|end| end > map.len()) {
                return Err(fail(&format_args!("{name} is outside the file")));
            }
        }
        Ok(Self { map, index })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    pub fn offset(&self, name: &str, bytes: usize) -> Result<usize, String> {
        match self.index.get(name) {
            Some(&[offset, len]) if len == bytes => Ok(offset),
            Some([_, len]) => Err(format!("{name} has {len} bytes instead of {bytes}")),
            None => Err(format!("{name} is missing. Run tools/pack_cuda.py again")),
        }
    }

    pub fn get(&self, name: &str) -> Result<&[u8], String> {
        let &[offset, bytes] = self
            .index
            .get(name)
            .ok_or_else(|| format!("{name} is missing"))?;
        Ok(&self.map[offset..offset + bytes])
    }

    pub fn floats(&self, name: &str, len: usize) -> Result<&[f32], String> {
        self.offset(name, len * 4)?;
        bytemuck::try_cast_slice(self.get(name)?).map_err(|e| format!("{name}: {e}"))
    }
}
