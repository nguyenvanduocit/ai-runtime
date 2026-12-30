//! The Metal side of the backbone (`native/metal/backbone.m`): uploads, states and the forward pass.

use std::ffi::{c_char, c_void};
use std::ptr::NonNull;

use crate::metal_error;

const KERNELS: &str = concat!(include_str!("../native/metal/backbone.metal"), "\0");

unsafe extern "C" {
    fn clef_metal_new(source: *const c_char, error: *mut c_char, capacity: usize) -> *mut c_void;
    fn clef_metal_free(metal: *mut c_void);
    fn clef_upload(metal: *mut c_void, data: *const u8, bytes: usize) -> *mut c_void;
    fn clef_new_4bit(
        metal: *mut c_void,
        bytes: usize,
        params: usize,
        parts: *mut *mut u8,
    ) -> *mut c_void;
    fn clef_release(buffer: *mut c_void);
    fn clef_clone_states(
        metal: *mut c_void,
        states: *const *mut c_void,
        count: usize,
    ) -> *mut c_void;
    fn clef_restore_states(
        metal: *mut c_void,
        snapshot: *mut c_void,
        states: *const *mut c_void,
        count: usize,
    ) -> bool;
}

pub(crate) type Device = Metal;

/// A Metal buffer this value owns.
pub(crate) struct Packed {
    pub(crate) handle: NonNull<c_void>,
}

impl Drop for Packed {
    fn drop(&mut self) {
        // SAFETY: the unique owner of the retained buffer.
        unsafe { clef_release(self.handle.as_ptr()) };
    }
}

/// An uploaded 4-bit weight matrix, as the forward pass takes it.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Projection {
    cols: u32,
    rows: u32,
    buffer: *mut c_void,
}

impl Projection {
    pub(crate) fn new(cols: usize, rows: usize, packed: &Packed) -> Self {
        Self {
            cols: cols as u32,
            rows: rows as u32,
            buffer: packed.handle.as_ptr(),
        }
    }
}

/// Copies of the recurrent states and attention caches.
pub(crate) struct Snapshot(NonNull<c_void>);

impl Drop for Snapshot {
    fn drop(&mut self) {
        // SAFETY: the unique owner of the retained array.
        unsafe { clef_release(self.0.as_ptr()) };
    }
}

pub(crate) struct Metal {
    handle: NonNull<c_void>,
}

impl Metal {
    pub(crate) fn new() -> Result<Self, String> {
        let mut error = [0_u8; 4096];
        // SAFETY: the source is NUL-terminated and the error buffer is writable.
        let handle = unsafe {
            clef_metal_new(
                KERNELS.as_ptr().cast(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        Ok(Self {
            handle: NonNull::new(handle).ok_or_else(|| metal_error(&error))?,
        })
    }

    pub(crate) fn handle(&self) -> *mut c_void {
        self.handle.as_ptr()
    }

    pub(crate) fn pack_plain(&self, data: &[u8]) -> Result<Packed, String> {
        // SAFETY: the bridge copies `data` before returning.
        let handle = unsafe { clef_upload(self.handle(), data.as_ptr(), data.len()) };
        Self::packed(handle)
    }

    /// A 4-bit matrix still to be filled: `bytes` of weights, `params` of scales and as many of
    /// biases go to the three places returned, which live as long as the buffer.
    pub(crate) fn new_4bit(
        &self,
        bytes: usize,
        params: usize,
    ) -> Result<(Packed, [*mut u8; 3]), String> {
        let mut parts = [std::ptr::null_mut(); 3];
        // SAFETY: `parts` has room for the three pointers.
        let handle = unsafe { clef_new_4bit(self.handle(), bytes, params, parts.as_mut_ptr()) };
        Ok((Self::packed(handle)?, parts))
    }

    fn packed(handle: *mut c_void) -> Result<Packed, String> {
        NonNull::new(handle)
            .map(|handle| Packed { handle })
            .ok_or_else(|| "out of GPU memory uploading the weights".into())
    }

    pub(crate) fn clone_states(&self, states: &[*mut c_void]) -> Option<Snapshot> {
        // SAFETY: every element is a live buffer of this device.
        let handle = unsafe { clef_clone_states(self.handle(), states.as_ptr(), states.len()) };
        NonNull::new(handle).map(Snapshot)
    }

    pub(crate) fn restore_states(&self, snapshot: &Snapshot, states: &[*mut c_void]) -> bool {
        // SAFETY: the snapshot and buffers are live; the copy completes before returning.
        unsafe {
            clef_restore_states(
                self.handle(),
                snapshot.0.as_ptr(),
                states.as_ptr(),
                states.len(),
            )
        }
    }
}

impl Drop for Metal {
    fn drop(&mut self) {
        // SAFETY: the unique owner of the bridge handle.
        unsafe { clef_metal_free(self.handle()) };
    }
}
