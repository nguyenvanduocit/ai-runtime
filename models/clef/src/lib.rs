//! Clef answers questions about a text or a picture with probabilities, inside your program. It
//! runs on the GPU of a Mac with an M4 chip or later, on NVIDIA CUDA with the `cuda` feature on
//! Windows, and on the CPU of Linux, Windows, Android and iOS.
//!
//! ```no_run
//! use clef::{Clef, Request};
//!
//! # fn main() -> Result<(), clef::Error> {
//! let clef = Clef::open("path/to/model")?;
//! let reply = clef.ask(
//!     &Request::new("The room is dark, empty and silent.")
//!         .noul("person", "Is anyone present?")
//!         .choice("room", "What is happening?", [("empty", "Nobody is here"), ("asleep", "Someone sleeps")])
//!         .score("light", "How bright is it?", ["dark", "dim", "bright"]),
//! )?;
//! assert!(reply.noul("person").unwrap() < 0.1);
//! assert_eq!(reply.choice("room").unwrap().name, "empty");
//! assert!(reply.score("light").unwrap().score < 0.2);
//! # Ok(())
//! # }
//! ```
//!
//! The model runs on a thread of its own and takes one request at a time. Loaded, it needs about
//! 6 GB of memory. There is no server, no other process and no network access. On a CPU,
//! [`Options`] sets how many threads it uses.

mod checkpoint;
mod clef;
mod clef_gpu;
#[cfg(backend = "cpu")]
mod cpu;
mod decoder;
mod engine;
#[cfg_attr(backend = "cuda", path = "cuda.rs")]
#[cfg_attr(backend = "metal", path = "metal.rs")]
#[cfg(not(backend = "cpu"))]
mod gpu;
#[cfg(backend = "cpu")]
use cpu as gpu;
mod qwen35;
mod request;
mod vision;

pub use clef::MODEL_NAME;
pub use engine::{Clef, Options};
pub use request::{Choice, Error, Reply, Request, Score};

pub(crate) use checkpoint::Checkpoint;
pub(crate) use decoder::Decoder;

#[cfg(backend = "metal")]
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
