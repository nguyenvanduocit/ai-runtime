//! Apple Silicon audio kernels. Included inside TinyASR's fbank module by the patch.
use std::ffi::c_void;
use std::ptr::NonNull;

#[repr(C)]
struct Split {
    re: *mut f32,
    im: *mut f32,
}

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_create_fftsetup(log2n: usize, radix: i32) -> *mut c_void;
    fn vDSP_destroy_fftsetup(setup: *mut c_void);
    fn vDSP_fft_zrip(
        setup: *mut c_void,
        z: *mut Split,
        stride: isize,
        log2n: usize,
        direction: i32,
    );
    fn vDSP_zvmags(z: *const Split, stride: isize, dst: *mut f32, step: isize, len: usize);
    fn vvlogf(dst: *mut f32, src: *const f32, len: *const i32);
    fn vvsqrtf(dst: *mut f32, src: *const f32, len: *const i32);
}

struct Plan(NonNull<c_void>);
impl Drop for Plan {
    fn drop(&mut self) {
        // SAFETY: exactly one owner, destroyed on the creating thread.
        unsafe { vDSP_destroy_fftsetup(self.0.as_ptr()) }
    }
}

thread_local! {
    // One setup per worker, usable for both the 256 and 512 point transforms.
    static PLAN: Option<Plan> = NonNull::new(unsafe { vDSP_create_fftsetup(9, 0) }).map(Plan);
}

/// Real FFT power, including the Nyquist frequency. Zero-pad short windows.
fn spectrum(samples: &[f32], window: &[f32], out: &mut [f32]) -> bool {
    let n = (out.len() - 1) * 2;
    assert!(matches!(n, 256 | 512) && samples.len() <= n && samples.len() == window.len());
    assert!(samples.len().is_multiple_of(2));
    PLAN.with(|plan| {
        let Some(plan) = plan else { return false };
        #[repr(align(64))]
        struct Plane([f32; 256]);
        let re = &mut Plane([0.; 256]).0;
        let im = &mut Plane([0.; 256]).0;
        // The vDSP real forward transform returns twice the DFT.
        for i in 0..samples.len() / 2 {
            re[i] = samples[2 * i] * window[2 * i] * 0.5;
            im[i] = samples[2 * i + 1] * window[2 * i + 1] * 0.5;
        }
        let mut z = Split {
            re: re.as_mut_ptr(),
            im: im.as_mut_ptr(),
        };
        // SAFETY: setup supports log2(n) <= 9. Both planes and the destination
        // have at least n/2 contiguous elements. DC/Nyquist share slot zero.
        unsafe {
            vDSP_fft_zrip(plan.0.as_ptr(), &mut z, 1, n.ilog2() as usize, 1);
            vDSP_zvmags(&z, 1, out.as_mut_ptr(), 1, n / 2);
        }
        out[0] = re[0] * re[0];
        out[n / 2] = im[0] * im[0];
        true
    })
}

pub(super) fn log_mel(frame: &[f32], window: &[f32], mel: &[super::Mel], out: &mut [f32]) -> bool {
    let mut power = [0.; 257];
    if out.len() < super::BINS || !spectrum(frame, window, &mut power) {
        return false;
    }
    let mut energy = [0.; super::BINS];
    for (e, m) in energy.iter_mut().zip(mel) {
        *e =
            m.w.iter()
                .zip(&power[m.first..])
                .map(|(a, b)| a * b)
                .sum::<f32>()
                .max(f32::EPSILON);
    }
    // SAFETY: both arrays have at least BINS entries, no overlap.
    unsafe { vvlogf(out.as_mut_ptr(), energy.as_ptr(), &(super::BINS as i32)) };
    true
}

/// Silero stores a windowed DFT as 258 convolution filters. Only use the
/// fast path after checking every coefficient against the DC row's window.
pub(crate) fn vad_window(basis: &[f32]) -> Option<[f32; 256]> {
    if basis.len() != 258 * 256 {
        return None;
    }
    let window: [f32; 256] = basis[..256].try_into().ok()?;
    let roots: [_; 256] = std::array::from_fn(|i| {
        let (s, c) = (std::f64::consts::TAU * i as f64 / 256.).sin_cos();
        (c as f32, -s as f32)
    });
    for k in 0..129 {
        for (j, w) in window.iter().enumerate() {
            let (c, s) = roots[k * j % 256];
            if !((basis[k * 256 + j] - c * w).abs() <= 1e-6
                && (basis[(k + 129) * 256 + j] - s * w).abs() <= 1e-6)
            {
                return None;
            }
        }
    }
    Some(window)
}

pub(crate) fn vad_spectrum(audio: &[f32], window: &[f32; 256]) -> Option<[f32; 4 * 129]> {
    let mut power = [0.; 4 * 129];
    for (i, bins) in power.chunks_exact_mut(129).enumerate() {
        if !spectrum(&audio[i * 128..i * 128 + 256], window, bins) {
            return None;
        }
    }
    let mut out = [0.; 4 * 129];
    // SAFETY: equal, disjoint buffers.
    unsafe { vvsqrtf(out.as_mut_ptr(), power.as_ptr(), &(power.len() as i32)) };
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn log_mel_matches_direct_dft() {
        let bank = super::super::Fbank::new();
        for seed in [0, 1, 123] {
            let frame: [f32; 400] = std::array::from_fn(|j| {
                if seed == 0 {
                    return 0.;
                }
                let x = ((j + seed) as u32).wrapping_mul(2654435761);
                (x ^ (x >> 9)).rotate_left(12) as i32 as f32 * 1e-10
            });
            let mut got = [0.; 80];
            assert!(log_mel(&frame, &bank.window, &bank.mel, &mut got));
            let power: [f64; 257] = std::array::from_fn(|k| {
                let (mut re, mut im) = (0., 0.);
                for (j, (&x, &w)) in frame.iter().zip(&bank.window).enumerate() {
                    let (sin, cos) = (std::f64::consts::TAU * (j * k) as f64 / 512.).sin_cos();
                    re += (x * w) as f64 * cos;
                    im += (x * w) as f64 * sin;
                }
                re * re + im * im
            });
            for (m, v) in bank.mel.iter().zip(got) {
                let sum: f64 =
                    m.w.iter()
                        .zip(&power[m.first..])
                        .map(|(&a, b)| a as f64 * b)
                        .sum();
                let want = sum.max(f32::EPSILON as f64).ln();
                assert!(
                    (want - v as f64).abs() < 1e-4,
                    "vDSP {v} vs reference {want}"
                );
            }
        }
    }
}
