//! Operations on rows, shared by the backbone, the head and the image encoder.

use super::simd::{Kernel, LANES, Simd, dispatch, exp, logistic};
use super::{Level, Pool};

/// `Σ a[i] * b[i]` in sixteen lanes.
#[inline(always)]
pub(crate) unsafe fn dot<S: Simd>(a: *const f32, b: *const f32, n: usize) -> f32 {
    // SAFETY: the caller has `n` values at both.
    unsafe {
        let mut sum = S::splat(0.0);
        let whole = n / LANES * LANES;
        for i in (0..whole).step_by(LANES) {
            sum = S::fma(S::load(a.add(i)), S::load(b.add(i)), sum);
        }
        if whole < n {
            let a = S::load_part(a.add(whole), n - whole);
            let b = S::load_part(b.add(whole), n - whole);
            sum = S::fma(a, b, sum);
        }
        S::sum(sum)
    }
}

/// Put `$body` in place of the `$n` values at `$p`, sixteen at a time, `$v` being the values
/// and `$i` where they start.
///
/// A macro, not a function that takes a closure: on x86 a closure does not get the instructions
/// its caller was built for, and every operation in it becomes a call.
macro_rules! map {
    ($s:ty, $p:expr, $n:expr, |$i:pat_param, $v:ident| $body:expr) => {{
        use $crate::cpu::simd::LANES;
        let (p, n): (*mut f32, usize) = ($p, $n);
        let whole = n / LANES * LANES;
        for from in (0..whole).step_by(LANES) {
            let $i = from;
            let $v = <$s>::load(p.add(from));
            <$s>::store(p.add(from), $body);
        }
        if whole < n {
            let $i = whole;
            let $v = <$s>::load_part(p.add(whole), n - whole);
            <$s>::store_part(p.add(whole), $body, n - whole);
        }
    }};
}
pub(crate) use map;

/// Sixteen values of `p`, or those up to `n`, from `at`.
#[inline(always)]
pub(crate) unsafe fn at<S: Simd>(p: *const f32, at: usize, n: usize) -> S::V {
    // SAFETY: the caller has `n` values at `p`.
    unsafe {
        if at + LANES <= n {
            S::load(p.add(at))
        } else {
            S::load_part(p.add(at), n - at)
        }
    }
}

/// `out = x * rsqrt(mean(x²) + eps) * weight`. `false` for a row that is not finite.
struct RmsNormRow<'a> {
    x: &'a [f32],
    weight: &'a [f32],
    eps: f32,
    out: &'a mut [f32],
}

impl Kernel for RmsNormRow<'_> {
    type Out = bool;
    #[inline(always)]
    unsafe fn run<S: Simd>(self) -> bool {
        let n = self.x.len();
        assert!(self.weight.len() == n && self.out.len() == n);
        // SAFETY: all three rows hold `n` values.
        unsafe {
            let squares = dot::<S>(self.x.as_ptr(), self.x.as_ptr(), n);
            let scale = S::splat(1.0 / (squares / n as f32 + self.eps).sqrt());
            self.out.copy_from_slice(self.x);
            map!(S, self.out.as_mut_ptr(), n, |i, v| {
                let w = at::<S>(self.weight.as_ptr(), i, n);
                S::mul(S::mul(v, scale), w)
            });
            squares.is_finite()
        }
    }
}

/// Root mean square norm of every row of `x`, `weight.len()` values each.
pub(crate) fn rms_norm(
    level: Level,
    pool: &Pool,
    x: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) -> bool {
    let width = weight.len();
    assert_eq!(x.len(), out.len());
    let finite = std::sync::atomic::AtomicBool::new(true);
    pool.rows(out, width, |row, out| {
        let x = &x[row * width..][..width];
        if !dispatch(
            level,
            RmsNormRow {
                x,
                weight,
                eps,
                out,
            },
        ) {
            finite.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    });
    finite.into_inner()
}

struct AddRow<'a>(&'a mut [f32], &'a [f32]);

impl Kernel for AddRow<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        let n = self.0.len();
        assert_eq!(self.1.len(), n);
        // SAFETY: both hold `n` values.
        unsafe {
            map!(S, self.0.as_mut_ptr(), n, |i, y| {
                S::add(y, at::<S>(self.1.as_ptr(), i, n))
            })
        }
    }
}

/// `y += x`, in rows of `width`.
pub(crate) fn add(level: Level, pool: &Pool, y: &mut [f32], x: &[f32], width: usize) {
    assert_eq!(y.len(), x.len());
    pool.rows(y, width, |row, y| {
        dispatch(level, AddRow(y, &x[row * width..][..width]));
    });
}

struct SwiGluRow<'a>(&'a mut [f32], &'a [f32]);

impl Kernel for SwiGluRow<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        let n = self.0.len();
        assert_eq!(self.1.len(), n);
        // SAFETY: both hold `n` values.
        unsafe {
            map!(S, self.0.as_mut_ptr(), n, |i, gate| {
                let silu = S::mul(gate, logistic::<S>(gate));
                S::mul(silu, at::<S>(self.1.as_ptr(), i, n))
            })
        }
    }
}

/// `gate = silu(gate) * up`, in rows of `width`.
pub(crate) fn swiglu(level: Level, pool: &Pool, gate: &mut [f32], up: &[f32], width: usize) {
    assert_eq!(gate.len(), up.len());
    pool.rows(gate, width, |row, gate| {
        dispatch(level, SwiGluRow(gate, &up[row * width..][..width]));
    });
}

/// `(x - mean) * rsqrt(var + eps) * weight + bias`.
pub(crate) struct LayerNorm<'a> {
    pub x: &'a [f32],
    pub weight: &'a [f32],
    pub bias: &'a [f32],
    pub eps: f32,
    pub out: &'a mut [f32],
}

impl Kernel for LayerNorm<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        let n = self.x.len();
        assert!(self.weight.len() == n && self.bias.len() == n && self.out.len() == n);
        // SAFETY: all rows hold `n` values.
        unsafe {
            let mut total = S::splat(0.0);
            for i in (0..n).step_by(LANES) {
                total = S::add(total, at::<S>(self.x.as_ptr(), i, n));
            }
            let mean = S::splat(S::sum(total) / n as f32);
            self.out.copy_from_slice(self.x);
            // Zero past the end, or the padding would add to the squares.
            map!(S, self.out.as_mut_ptr(), n, |_, v| S::sub(v, mean));
            let squares = dot::<S>(self.out.as_ptr(), self.out.as_ptr(), n);
            let scale = S::splat(1.0 / (squares / n as f32 + self.eps).sqrt());
            map!(S, self.out.as_mut_ptr(), n, |i, v| {
                let v = S::mul(S::mul(v, scale), at::<S>(self.weight.as_ptr(), i, n));
                S::add(v, at::<S>(self.bias.as_ptr(), i, n))
            });
        }
    }
}

/// Softmax of `scale * row`, in place.
pub(crate) struct Softmax<'a> {
    pub row: &'a mut [f32],
    pub scale: f32,
}

impl Kernel for Softmax<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        let n = self.row.len();
        // SAFETY: the row holds `n` values.
        unsafe { softmax::<S>(self.row.as_mut_ptr(), n, self.scale) }
    }
}

#[inline(always)]
pub(crate) unsafe fn softmax<S: Simd>(row: *mut f32, n: usize, scale: f32) {
    // SAFETY: the caller has `n` values at `row`.
    unsafe {
        let scale = S::splat(scale);
        let lowest = S::splat(f32::MIN);
        let mut top = lowest;
        map!(S, row, n, |i, v| {
            let v = S::mul(v, scale);
            // Lanes past the end must not win.
            if i + LANES <= n {
                top = S::max(top, v);
            } else {
                let mut all = S::lanes(v);
                all[n - i..].fill(f32::MIN);
                top = S::max(top, S::load(all.as_ptr()));
            }
            v
        });
        let top = S::lanes(top).into_iter().fold(f32::MIN, f32::max);
        let top = S::splat(top);
        let mut total = S::splat(0.0);
        map!(S, row, n, |i, v| {
            let e = exp::<S>(S::sub(v, top));
            if i + LANES <= n {
                total = S::add(total, e);
            } else {
                let mut all = S::lanes(e);
                all[n - i..].fill(0.0);
                total = S::add(total, S::load(all.as_ptr()));
            }
            e
        });
        let total = S::splat(S::sum(total));
        map!(S, row, n, |_, v| S::div(v, total));
    }
}

/// `x * Φ(x)`, with erf as the GPU kernels compute it (Abramowitz and Stegun 7.1.26).
#[inline(always)]
pub(crate) unsafe fn gelu<S: Simd>(v: S::V) -> S::V {
    // SAFETY: as for the caller.
    unsafe {
        let x = S::mul(v, S::splat(std::f32::consts::FRAC_1_SQRT_2));
        let a = S::abs(x);
        let one = S::splat(1.0);
        let t = S::div(one, S::fma(S::splat(0.327_591_1), a, one));
        let mut p = S::splat(1.061_405_4);
        p = S::fma(p, t, S::splat(-1.453_152));
        p = S::fma(p, t, S::splat(1.421_413_7));
        p = S::fma(p, t, S::splat(-0.284_496_75));
        p = S::fma(p, t, S::splat(0.254_829_6));
        p = S::mul(p, t);
        let tail = exp::<S>(S::sub(S::splat(0.0), S::mul(a, a)));
        let erf = S::sub(one, S::mul(p, tail));
        // The sign of x; zero stays zero.
        let sign = S::min(
            S::max(S::mul(x, S::splat(1e38)), S::splat(-1.0)),
            S::splat(1.0),
        );
        let erf = S::mul(erf, sign);
        S::mul(S::mul(S::splat(0.5), v), S::add(one, erf))
    }
}

/// The `tanh` approximation of GELU.
#[inline(always)]
pub(crate) unsafe fn gelu_tanh<S: Simd>(v: S::V) -> S::V {
    // SAFETY: as for the caller.
    unsafe {
        let cube = S::mul(S::mul(v, v), v);
        let inner = S::fma(S::splat(0.044_715), cube, v);
        let inner = S::mul(S::splat(0.797_884_6), inner);
        // 0.5 (1 + tanh z) is the logistic function of 2 z.
        S::mul(v, logistic::<S>(S::add(inner, inner)))
    }
}

pub(crate) struct Gelu<'a>(pub &'a mut [f32]);

impl Kernel for Gelu<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        let n = self.0.len();
        // SAFETY: the slice holds `n` values.
        unsafe { map!(S, self.0.as_mut_ptr(), n, |_, v| gelu::<S>(v)) }
    }
}

pub(crate) struct GeluTanh<'a>(pub &'a mut [f32]);

impl Kernel for GeluTanh<'_> {
    type Out = ();
    #[inline(always)]
    unsafe fn run<S: Simd>(self) {
        let n = self.0.len();
        // SAFETY: the slice holds `n` values.
        unsafe { map!(S, self.0.as_mut_ptr(), n, |_, v| gelu_tanh::<S>(v)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::simd::scalar::Scalar;

    fn values(n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 + 3) % 101) as f32 / 101.0 * scale - scale / 2.0)
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    /// What a level gives, and what plain Rust gives with the same operations.
    fn alike(level: Level, got: &[f32], want: &[f32], what: &str) {
        #[cfg(target_arch = "x86_64")]
        if level == Level::Sse2 {
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() <= 1e-5 * w.abs() + 1e-5, "{what}: {g} vs {w}");
            }
            return;
        }
        assert_eq!(bits(got), bits(want), "{level:?} {what}");
    }

    #[test]
    fn every_level_gives_the_bits_of_plain_rust() {
        for level in Level::runnable() {
            for n in [1, 15, 16, 17, 64, 1000] {
                let x = values(n, 30.0);
                let w = values(n, 2.0);
                let b = values(n, 0.5);

                let mut got = vec![0.0; n];
                let mut want = vec![0.0; n];
                let eps = 1e-6;
                dispatch(
                    level,
                    RmsNormRow {
                        x: &x,
                        weight: &w,
                        eps,
                        out: &mut got,
                    },
                );
                // SAFETY: plain Rust runs anywhere.
                unsafe {
                    RmsNormRow {
                        x: &x,
                        weight: &w,
                        eps,
                        out: &mut want,
                    }
                    .run::<Scalar>()
                };
                alike(level, &got, &want, "rms norm");

                let norm = |out| LayerNorm {
                    x: &x,
                    weight: &w,
                    bias: &b,
                    eps: 1e-5,
                    out,
                };
                dispatch(level, norm(&mut got));
                // SAFETY: as above.
                unsafe { norm(&mut want).run::<Scalar>() };
                alike(level, &got, &want, "layer norm");

                let (mut got, mut want) = (x.clone(), x.clone());
                dispatch(
                    level,
                    Softmax {
                        row: &mut got,
                        scale: 0.7,
                    },
                );
                // SAFETY: as above.
                unsafe {
                    Softmax {
                        row: &mut want,
                        scale: 0.7,
                    }
                    .run::<Scalar>()
                };
                alike(level, &got, &want, "softmax");

                let (mut got, mut want) = (x.clone(), x.clone());
                dispatch(level, Gelu(&mut got));
                // SAFETY: as above.
                unsafe { Gelu(&mut want).run::<Scalar>() };
                alike(level, &got, &want, "gelu");

                let (mut got, mut want) = (x.clone(), x.clone());
                dispatch(level, SwiGluRow(&mut got, &w));
                // SAFETY: as above.
                unsafe { SwiGluRow(&mut want, &w).run::<Scalar>() };
                alike(level, &got, &want, "swiglu");
            }
        }
    }

    #[test]
    fn the_functions_match_their_definitions() {
        let level = Level::detect();
        let x: Vec<f32> = (-2000..2000).map(|i| i as f32 * 0.0437).collect();
        let check = |got: &[f32], want: &dyn Fn(f64) -> f64, what: &str| {
            for (&x, &got) in x.iter().zip(got) {
                let want = want(f64::from(x)) as f32;
                assert!(
                    (got - want).abs() <= 6e-7 * want.abs().max(1.0),
                    "{what}({x}) = {got}, not {want}"
                );
            }
        };
        struct Exp<'a>(&'a mut [f32]);
        impl Kernel for Exp<'_> {
            type Out = ();
            #[inline(always)]
            unsafe fn run<S: Simd>(self) {
                // SAFETY: the slice holds its length.
                unsafe { map!(S, self.0.as_mut_ptr(), self.0.len(), |_, v| exp::<S>(v)) }
            }
        }
        let mut got = x.clone();
        dispatch(level, Exp(&mut got));
        for (&x, &got) in x.iter().zip(&got) {
            let want = f64::from(x.min(88.0)).exp();
            let want = if x < -87.336_54 { 0.0 } else { want };
            assert!(
                (f64::from(got) - want).abs() <= want * 3e-7,
                "exp({x}) = {got}, not {want}"
            );
        }
        let mut got = x.clone();
        dispatch(level, GeluTanh(&mut got));
        check(
            &got,
            &|x| 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh()),
            "gelu_tanh",
        );
        let mut got = vec![-1.0, 0.0, 2.0];
        dispatch(level, Gelu(&mut got));
        for (got, want) in got.into_iter().zip([-0.158_655_26, 0.0, 1.954_499_7]) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }
}
