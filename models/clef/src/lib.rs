//! Clef decision models (`/v1/systemone`) on Apple Silicon and NVIDIA CUDA.

mod checkpoint;
mod clef;
mod clef_gpu;
mod decoder;
#[cfg_attr(windows, path = "cuda.rs")]
#[cfg_attr(not(windows), path = "metal.rs")]
mod gpu;
mod qwen35;
pub mod server;
mod vision;

pub(crate) use checkpoint::Checkpoint;
pub(crate) use decoder::Decoder;

#[cfg(not(windows))]
fn metal_error(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

pub(crate) fn all_finite(values: &[f32]) -> bool {
    values
        .iter()
        .map(|x| x.to_bits() & 0x7fff_ffff)
        .fold(0, u32::max)
        < f32::INFINITY.to_bits()
}
