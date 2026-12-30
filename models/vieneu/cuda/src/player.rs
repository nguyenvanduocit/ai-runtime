//! Sound on the default Windows output device, through winmm.
use std::{collections::VecDeque, ffi::c_void, ptr, thread::sleep, time::Duration};

#[repr(C, packed)]
struct Format {
    tag: u16,
    channels: u16,
    rate: u32,
    bytes_per_second: u32,
    align: u16,
    bits: u16,
    extra: u16,
}

#[repr(C)]
struct Header {
    data: *mut i16,
    bytes: u32,
    recorded: u32,
    user: usize,
    flags: u32,
    loops: u32,
    next: *mut c_void,
    reserved: usize,
}

const HEADER: u32 = size_of::<Header>() as u32;
const DEFAULT_DEVICE: u32 = u32::MAX;
const DONE: u32 = 1;

#[link(name = "winmm")]
unsafe extern "system" {
    fn waveOutOpen(
        out: *mut *mut c_void,
        device: u32,
        format: *const Format,
        callback: usize,
        user: usize,
        flags: u32,
    ) -> u32;
    fn waveOutPrepareHeader(out: *mut c_void, header: *mut Header, size: u32) -> u32;
    fn waveOutUnprepareHeader(out: *mut c_void, header: *mut Header, size: u32) -> u32;
    fn waveOutWrite(out: *mut c_void, header: *mut Header, size: u32) -> u32;
    fn waveOutReset(out: *mut c_void) -> u32;
    fn waveOutClose(out: *mut c_void) -> u32;
}

/// One open device. Windows owns the header and the samples of a block until it is done.
pub struct Player {
    out: *mut c_void,
    blocks: VecDeque<(*mut Header, Box<[i16]>)>,
}

impl Player {
    /// Opened for each line, so a change of the default device takes effect.
    pub fn open(rate: u32) -> Result<Self, String> {
        let format = Format {
            tag: 1,
            channels: 1,
            rate,
            bytes_per_second: rate * 2,
            align: 2,
            bits: 16,
            extra: 0,
        };
        let mut out = ptr::null_mut();
        // SAFETY: both pointers are valid during the call, and no callback is set.
        match unsafe { waveOutOpen(&mut out, DEFAULT_DEVICE, &format, 0, 0, 0) } {
            0 => Ok(Self {
                out,
                blocks: VecDeque::new(),
            }),
            e => Err(format!("cannot open the sound device: winmm error {e}")),
        }
    }

    pub fn play(&mut self, samples: &[i16]) -> Result<(), String> {
        let mut data: Box<[i16]> = samples.into();
        let header = Box::into_raw(Box::new(Header {
            data: data.as_mut_ptr(),
            bytes: size_of_val(samples) as u32,
            recorded: 0,
            user: 0,
            flags: 0,
            loops: 0,
            next: ptr::null_mut(),
            reserved: 0,
        }));
        self.blocks.push_back((header, data));
        // SAFETY: the header and its samples stay in place until `release` frees them.
        let status = unsafe {
            match waveOutPrepareHeader(self.out, header, HEADER) {
                0 => waveOutWrite(self.out, header, HEADER),
                e => e,
            }
        };
        if status == 0 {
            Ok(())
        } else {
            Err(format!("cannot play: winmm error {status}"))
        }
    }

    /// Waits for the end of the sound, or until `cancelled`.
    pub fn finish(&mut self, cancelled: impl Fn() -> bool) {
        while let Some((header, _)) = self.blocks.front() {
            // SAFETY: the header is alive. Windows sets the flag from another thread.
            let done = unsafe { ptr::read_volatile(&raw const (**header).flags) } & DONE != 0;
            if cancelled() {
                return;
            }
            if done {
                self.release();
            } else {
                sleep(Duration::from_millis(5));
            }
        }
    }

    fn release(&mut self) {
        if let Some((header, _samples)) = self.blocks.pop_front() {
            // SAFETY: Windows is done with this block, and the header came from Box::into_raw.
            unsafe {
                waveOutUnprepareHeader(self.out, header, HEADER);
                drop(Box::from_raw(header));
            }
        }
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        // SAFETY: the reset returns every block, so all of them can be freed before the close.
        unsafe { waveOutReset(self.out) };
        while !self.blocks.is_empty() {
            self.release();
        }
        unsafe { waveOutClose(self.out) };
    }
}
