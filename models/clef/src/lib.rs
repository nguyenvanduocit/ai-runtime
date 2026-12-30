//! Clef decision models (`/v1/systemone`) on Apple M4 and later and NVIDIA CUDA.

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

/// Whether this Mac has an M4 chip or later. SME2 arrived with the M4, and Clef is only tuned
/// and tested from that generation on.
#[cfg(target_os = "macos")]
pub fn supported() -> bool {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            value: *mut i32,
            size: *mut usize,
            new: *const std::ffi::c_void,
            len: usize,
        ) -> i32;
    }
    let mut found = 0;
    let mut size = size_of::<i32>();
    let name = c"hw.optional.arm.FEAT_SME2";
    // SAFETY: the name is a C string and the property is a 32-bit integer.
    let status = unsafe { sysctlbyname(name.as_ptr(), &mut found, &mut size, std::ptr::null(), 0) };
    status == 0 && found != 0
}

pub(crate) fn all_finite(values: &[f32]) -> bool {
    values
        .iter()
        .map(|x| x.to_bits() & 0x7fff_ffff)
        .fold(0, u32::max)
        < f32::INFINITY.to_bits()
}
