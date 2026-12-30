//! Collects the weights of a network and uploads them as one block.
use crate::gpu::{Buffer, Gpu, Result};

#[derive(Default)]
pub struct Weights(Vec<u8>);

impl Weights {
    /// Returns the byte offset of the copy.
    pub fn add<T: bytemuck::Pod>(&mut self, data: &[T]) -> u64 {
        self.0.resize(self.0.len().next_multiple_of(256), 0);
        let at = self.0.len() as u64;
        self.0.extend_from_slice(bytemuck::cast_slice(data));
        at
    }

    /// `n` rows of `k` weights as panels of 64 outputs.
    pub fn dense(&mut self, n: usize, k: usize, at: impl Fn(usize, usize) -> f32) -> u64 {
        let mut panels = vec![0f32; n.next_multiple_of(64) * k];
        for j in 0..n {
            for i in 0..k {
                panels[(j / 64 * k + i) * 64 + j % 64] = at(j, i);
            }
        }
        self.add(&panels)
    }

    pub fn upload(self, gpu: &Gpu) -> Result<Buffer> {
        let buffer = gpu.alloc(self.0.len())?;
        gpu.write(&buffer, 0, &self.0)?;
        Ok(buffer)
    }
}
