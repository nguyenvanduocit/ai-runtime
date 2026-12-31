use std::{
    ffi::{CString, c_char, c_void},
    path::Path,
    ptr::NonNull,
    sync::Mutex,
};

const TILE: usize = 64;
const DIM: usize = 256;
const BINS: usize = 80;
const HALO: usize = 3;

unsafe extern "C" {
    static mut zap_verbose: i32;
    fn zap_open(dir: *const c_char, ane: i32) -> *mut c_void;
    fn zap_close(handle: *mut c_void);
    fn zap_tile(
        handle: *mut c_void,
        input: *const f32,
        first: usize,
        valid: usize,
        dst: *mut f32,
        n: usize,
    ) -> i32;
}

// A partial transcript can re-encode the same audio repeatedly. Keep only
// the first two complete tiles of the 144-row live context, including the
// exact mel samples of the convolution halo. Never reuse a padded tail.
#[derive(Default)]
struct CachedTile {
    mel: Vec<f32>,
    output: Vec<f32>,
}

pub(crate) struct Frontend {
    handle: NonNull<c_void>,
    cache: [CachedTile; 2],
}

// SAFETY: Core ML predictions may run on different threads. The mutex
// serializes calls and protects the model's shared input and output arrays.
unsafe impl Send for Frontend {}

impl Drop for Frontend {
    fn drop(&mut self) {
        // SAFETY: the only retained handle is released here.
        unsafe { zap_close(self.handle.as_ptr()) }
    }
}

impl Frontend {
    pub(crate) fn open(dir: &Path, ane: bool) -> Result<Self, String> {
        let path = CString::new(dir.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: the path remains valid through this synchronous call.
        NonNull::new(unsafe { zap_open(path.as_ptr(), ane.into()) })
            .map(|handle| Self { handle, cache: Default::default() })
            .ok_or_else(|| format!("Cannot load Core ML frontend in {}. Check macOS 14.4+ and run ./build-apple.sh.", dir.display()))
    }

    fn predict(&mut self, mel: &[f32], out: &mut [f32]) -> bool {
        let rows = out.len() / DIM;
        if out.len() != rows * DIM || mel.len() < (2 * rows + 7) * BINS {
            return false;
        }
        for (i, tile) in out.chunks_mut(TILE * DIM).enumerate() {
            let start = i * TILE;
            let n = tile.len() / DIM;
            let left = start.saturating_sub(HALO);
            let right = rows.min(start + n + HALO);
            let first = HALO.saturating_sub(start);
            let input = &mel[2 * left * BINS..(2 * right + 7) * BINS];
            let cache = self
                .cache
                .get_mut(i)
                .filter(|_| n == TILE && right == start + n + HALO);
            if let Some(entry) = &cache
                && entry.mel == input
            {
                tile.copy_from_slice(&entry.output);
                continue;
            }
            // SAFETY: zap_tile reads (2*valid+7)*80 floats and writes n*256.
            // Both slices are live and disjoint for the synchronous prediction.
            let ok = unsafe {
                zap_tile(
                    self.handle.as_ptr(),
                    input.as_ptr(),
                    first,
                    right - left,
                    tile.as_mut_ptr(),
                    n,
                )
            };
            if ok == 0 || !tile.iter().all(|v| v.is_finite()) {
                return false;
            }
            if let Some(entry) = cache {
                entry.mel.clear();
                entry.mel.extend_from_slice(input);
                entry.output.clear();
                entry.output.extend_from_slice(tile);
            }
        }
        true
    }
}

pub fn verbose() {
    // SAFETY: called before any model opens, and only read by zap_open.
    unsafe { zap_verbose = 1 };
}

pub fn install(models: &mut tinyasr::Models, frontend: Frontend) -> Result<(), String> {
    let state = Mutex::new(Some(frontend));
    models
        .set_frontend(
            DIM,
            Box::new(move |mel, out| {
                let mut guard = state.lock().unwrap();
                let Some(frontend) = guard.as_mut() else {
                    return false;
                };
                if frontend.predict(mel, out) {
                    true
                } else {
                    eprintln!("Core ML prediction failed, switching to CPU");
                    *guard = None;
                    false
                }
            }),
        )
        .map_err(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        let error = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>();
        let energy = a.iter().map(|x| x * x).sum::<f32>();
        assert!(
            error < 0.0001 * energy,
            "relative RMS error {}",
            (error / energy).sqrt()
        );
    }

    #[test]
    #[ignore = "requires ./build-apple.sh on Apple Silicon"]
    fn tile_boundaries_and_stream_cache() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
        let mut metal = Frontend::open(&dir, false).unwrap();
        let mut ane = Frontend::open(&dir, true).unwrap();
        let mut seed = 1u32;
        let mut mel: Vec<_> = (0..(2 * 145 + 7) * BINS)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as f32 / u32::MAX as f32) * 18. - 14.
            })
            .collect();
        let run = |device: &mut Frontend, x: &[f32], n| {
            let mut y = vec![0.; n * DIM];
            assert!(device.predict(&x[..(2 * n + 7) * BINS], &mut y));
            y
        };
        for n in [1, 63, 64, 65, 67, 128, 145] {
            close(&run(&mut metal, &mel, n), &run(&mut ane, &mel, n));
        }
        // Move tile boundaries by one row. Only the new left edge can
        // change after cropping, because ConvNeXt looks three rows back.
        let original = run(&mut ane, &mel, 145);
        let shifted = run(&mut ane, &mel[2 * BINS..], 144);
        close(&original[4 * DIM..], &shifted[3 * DIM..]);
        let _ = run(&mut ane, &mel, 145);
        // Changing a halo sample invalidates both overlapping cached tiles.
        mel[130 * BINS..131 * BINS].fill(-16.);
        let cached = run(&mut ane, &mel, 145);
        ane.cache = Default::default();
        let fresh = run(&mut ane, &mel, 145);
        assert_eq!(cached, fresh);
        assert_ne!(original, fresh);
    }
}
