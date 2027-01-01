//! Keeping the model loaded in a process of its own needs Unix sockets. Elsewhere each
//! command loads the model, and a program that wants it loaded uses the library.
use serde_json::Value;
use std::{io, path::Path};

fn unsupported() -> io::Error {
    io::Error::other("The resident process is only available on Unix systems")
}
pub fn running() -> bool {
    false
}
pub fn request(_: &Value, _: impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
    Err(unsupported())
}
pub fn serve(_: &Path, _: usize) -> io::Result<()> {
    Err(unsupported())
}
pub fn start(_: &Path, _: usize, _: bool) -> io::Result<()> {
    Err(unsupported())
}
