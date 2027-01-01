use super::*;

/// A 4-bit matrix made up of its parts.
pub(crate) struct Made {
    pub rows: usize,
    pub cols: usize,
    pub weights: Vec<u8>,
    pub scales: Vec<u8>,
    pub biases: Vec<u8>,
}

impl Made {
    pub(crate) fn view(&self) -> Weights4<'_> {
        Weights4 {
            rows: self.rows,
            cols: self.cols,
            weights: &self.weights,
            scales: &self.scales,
            biases: &self.biases,
        }
    }

    pub(crate) fn new(
        rows: usize,
        cols: usize,
        seed: u32,
        mut nibble: impl FnMut(u32) -> u8,
    ) -> Self {
        let mut next = random(seed);
        let weights = (0..rows * cols / 2)
            .map(|_| {
                let (a, b) = (nibble(next()), nibble(next()));
                a | b << 4
            })
            .collect();
        let mut bf16 = |scale: f32, offset: f32| -> Vec<u8> {
            (0..rows * cols / GROUP)
                .flat_map(|_| {
                    let v = (next() % 1000) as f32 / 1000.0 * scale + offset;
                    half::bf16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let scales = bf16(0.02, 0.001);
        let biases = bf16(0.2, -0.1);
        Self {
            rows,
            cols,
            weights,
            scales,
            biases,
        }
    }
}

pub(crate) fn random(seed: u32) -> impl FnMut() -> u32 {
    let mut state = u64::from(seed) * 2 + 1;
    move || {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        (state >> 32) as u32
    }
}

fn any_nibble(r: u32) -> u8 {
    (r >> 7 & 15) as u8
}

const WIDTHS: [Width; 2] = [Width::One, Width::Two];

/// The formula of the module, with no layout and no vectors.
pub(crate) fn reference(x: &[f32], width: Width, w: Weights4, out: &mut [f32]) {
    let bf16 = |v: &[u8], i: usize| half::bf16::from_le_bytes([v[2 * i], v[2 * i + 1]]).to_f32();
    let groups = w.cols / GROUP;
    for (t, row) in x.chunks_exact(w.cols).enumerate() {
        let quantized: Vec<_> = row
            .as_chunks::<GROUP>()
            .0
            .iter()
            .map(|values| {
                let mut q = [[0i8; GROUP]; 2];
                let (scale, total) = quantize_scalar(values, width, &mut q).expect("finite");
                let [high, low] = q;
                let v: [i32; GROUP] = std::array::from_fn(|i| match width {
                    Width::One => i32::from(high[i]),
                    Width::Two => 256 * i32::from(high[i]) + i32::from(low[i]),
                });
                assert_eq!(v.iter().sum::<i32>(), total);
                (v, scale, scale * total as f32)
            })
            .collect();
        for r in 0..w.rows {
            let mut y = 0.0f32;
            for (g, (q, scale, sum)) in quantized.iter().enumerate() {
                let dot: i32 = (0..GROUP)
                    .map(|i| {
                        let col = r * w.cols + g * GROUP + i;
                        let n = w.weights[col / 2] >> (4 * (col % 2)) & 15;
                        i32::from(n) * q[i]
                    })
                    .sum();
                y = (dot as f32 * scale).mul_add(bf16(w.scales, r * groups + g), y);
                y = sum.mul_add(bf16(w.biases, r * groups + g), y);
            }
            out[t * w.rows + r] = y;
        }
    }
}

/// Rows of activations of very different sizes, with a zero run and a zero row.
fn activations(tokens: usize, cols: usize, seed: u32) -> Vec<f32> {
    let mut next = random(seed);
    let mut x: Vec<f32> = (0..tokens * cols)
        .map(|i| {
            let size = [1e-3, 1.0, 40.0][i / GROUP % 3];
            ((next() % 20001) as f32 / 10000.0 - 1.0) * size
        })
        .collect();
    x[..GROUP.min(cols)].fill(0.0);
    if tokens > 2 {
        x[2 * cols..3 * cols].fill(0.0);
    }
    x
}

fn check(level: Level, x: &[f32], w: &Made) {
    for width in WIDTHS {
        check_width(level, x, width, w);
    }
}

fn check_width(level: Level, x: &[f32], width: Width, w: &Made) {
    let pool = Pool::new(3);
    let tokens = x.len() / w.cols;
    let mut want = vec![0.0; tokens * w.rows];
    reference(x, width, w.view(), &mut want);
    let acts = Activations::new(level, &pool, x, w.cols, width).expect("finite");
    let mut got = vec![f32::NAN; want.len()];
    multiply(level, &pool, &acts, w.view(), &mut got);
    #[cfg(target_arch = "x86_64")]
    if level == Level::Sse2 {
        // No fused multiply-add: the sums are the same, their rounding is not.
        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= w.abs() * 1e-5 + 1e-4, "{at}: {g} vs {w}");
        }
        return;
    }
    for (at, (g, expected)) in got.iter().zip(&want).enumerate() {
        assert!(
            g.to_bits() == expected.to_bits(),
            "{level:?} {width:?} {tokens}x{}x{} at token {} row {}: {g} vs {expected}",
            w.cols,
            w.rows,
            at / w.rows,
            at % w.rows,
        );
    }
}

#[test]
fn every_level_matches_the_reference() {
    for level in Level::runnable() {
        for (tokens, cols, rows) in [
            (1, 64, 16),
            (2, 128, 32),
            (3, 128, 48),
            (4, 64, 20),
            (5, 512, 16),
            (7, 576, 36),
            (9, 1088, 128),
            (17, 4096, 32),
            (33, 256, 8),
        ] {
            let w = Made::new(rows, cols, 7 + tokens as u32, any_nibble);
            check(level, &activations(tokens, cols, rows as u32), &w);
        }
    }
}

/// The largest sums the kernels can meet: every weight 15, every activation at full scale.
#[test]
fn every_level_adds_the_largest_values_exactly() {
    for level in Level::runnable() {
        for sign in [1.0f32, -1.0] {
            let w = Made::new(32, 1024, 3, |_| 15);
            let x = vec![sign * 3.5; 5 * 1024];
            check(level, &x, &w);
        }
        let w = Made::new(32, 1024, 5, |r| if r % 7 == 0 { 0 } else { 15 });
        let x: Vec<f32> = (0..6 * 1024)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        check(level, &x, &w);
    }
}

/// Every level gives the integers, scale and sum of the plain version, or refuses with it.
fn quantizes_as_plain_rust(values: &[f32; GROUP]) {
    for width in WIDTHS {
        let mut want = [[0i8; GROUP]; 2];
        let expected = quantize_scalar(values, width, &mut want);
        for level in Level::runnable() {
            let mut got = [[1i8; GROUP]; 2];
            if width == Width::One {
                // One byte writes only the first half, except that a group of zeros clears both.
                got[1] = [0; GROUP];
            }
            assert_eq!(
                quantize(level, values, width, &mut got),
                expected,
                "{level:?}"
            );
            if expected.is_some() {
                assert_eq!(got, want, "{level:?} {width:?} {values:?}");
            }
        }
    }
}

/// The tightest partial sums: two bytes whose low one is as far from zero as it goes. With one
/// value of 32512 the scale is one, so the others are their own integers.
#[test]
fn every_level_adds_the_furthest_low_bytes_exactly() {
    let (tokens, rows, cols) = (5, 20, GROUP);
    let one = half::bf16::ONE.to_le_bytes();
    let pool = Pool::new(3);
    for (rest, dot) in [(-128.0f32, -120_960.0f32), (127.0, 120_015.0)] {
        for at in [0, 17, 31, 32, 63] {
            let mut w = Made::new(rows, cols, 13, |_| 15);
            // The largest value itself is not counted, and there is nothing but the dot product.
            for r in 0..rows {
                let i = r * cols + at;
                w.weights[i / 2] &= !(15 << (4 * (i % 2)));
            }
            w.scales = one.repeat(rows);
            w.biases = vec![0; 2 * rows];
            let mut x = vec![rest; tokens * cols];
            x.chunks_exact_mut(cols).for_each(|row| row[at] = 32512.0);
            for level in Level::runnable() {
                let acts = Activations::new(level, &pool, &x, cols, Width::Two).expect("finite");
                let mut out = vec![f32::NAN; tokens * rows];
                multiply(level, &pool, &acts, w.view(), &mut out);
                assert!(
                    out.iter().all(|&y| y == dot),
                    "{level:?} {rest} at {at}: {out:?}"
                );
            }
        }
    }
}

/// Values halfway between two steps go to the even one, in both widths. The largest value of the
/// group makes the step one.
#[test]
fn every_level_rounds_ties_to_even() {
    // Under a largest value of 127 one byte cannot hold a tie further out than this.
    let narrow: &[(f32, i32)] = &[
        (0.5, 0),
        (-0.5, 0),
        (1.5, 2),
        (-1.5, -2),
        (125.5, 126),
        (-126.5, -126),
    ];
    let wide: &[(f32, i32)] = &[
        (0.5, 0),
        (-0.5, 0),
        (1.5, 2),
        (-1.5, -2),
        (127.5, 128),
        (-127.5, -128),
        (128.5, 128),
        (-128.5, -128),
    ];
    for (width, largest, ties) in [(Width::One, 127, narrow), (Width::Two, 32512, wide)] {
        let mut values = [0.0f32; GROUP];
        let mut expected = [0i32; GROUP];
        (values[0], expected[0]) = (largest as f32, largest);
        // Spread over the registers of every level.
        for (i, &(value, integer)) in ties.iter().enumerate() {
            (values[3 + 7 * i], expected[3 + 7 * i]) = (value, integer);
        }
        let total: i32 = expected.iter().sum();
        for level in Level::runnable() {
            let mut q = [[0i8; GROUP]; 2];
            assert_eq!(
                quantize(level, &values, width, &mut q),
                Some((1.0, total)),
                "{level:?}"
            );
            let got: [i32; GROUP] = std::array::from_fn(|i| match width {
                Width::One => i32::from(q[0][i]),
                Width::Two => 256 * i32::from(q[0][i]) + i32::from(q[1][i]),
            });
            assert_eq!(got, expected, "{level:?} {width:?}");
        }
    }
}

#[test]
fn the_output_bits_are_the_same_with_any_number_of_threads() {
    let (tokens, rows, cols) = (17, 132, 1088);
    let w = Made::new(rows, cols, 19, any_nibble);
    let x = activations(tokens, cols, 3);
    for level in Level::runnable() {
        for width in WIDTHS {
            let bits = |threads| {
                let pool = Pool::new(threads);
                let acts = Activations::new(level, &pool, &x, cols, width).expect("finite");
                let mut out = vec![f32::NAN; tokens * rows];
                multiply(level, &pool, &acts, w.view(), &mut out);
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            let alone = bits(1);
            for threads in [2, 3, 7] {
                assert!(bits(threads) == alone, "{level:?} {width:?} {threads}");
            }
        }
    }
}

#[test]
fn activations_that_are_not_finite_are_refused_in_both_widths() {
    let pool = Pool::new(3);
    let (tokens, cols) = (9, 128);
    for level in Level::runnable() {
        for width in WIDTHS {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for at in [0, 5 * cols + 70, tokens * cols - 1] {
                    let mut x = activations(tokens, cols, 5);
                    x[at] = bad;
                    assert!(
                        Activations::new(level, &pool, &x, cols, width).is_none(),
                        "{level:?} {width:?} {bad} at {at}"
                    );
                }
            }
        }
    }
}

#[test]
fn every_level_quantizes_alike_and_refuses_what_is_not_finite() {
    let mut next = random(11);
    let mut values = [0.0f32; GROUP];
    for round in 0..2000 {
        for v in &mut values {
            *v = f32::from_bits(next());
            if round % 2 == 0 {
                // Values that fall halfway between two steps.
                *v = (next() % 255) as f32 - 127.0 + 0.5;
            }
        }
        if round % 2 == 0 {
            values[5] = 127.0;
        }
        quantizes_as_plain_rust(&values);
    }
    // The largest and smallest values there are.
    for (at, v) in [f32::MAX, -f32::MAX, f32::MIN_POSITIVE, -1e-45, 1e20, -1e20]
        .into_iter()
        .enumerate()
    {
        let mut values = [v / 3.0; GROUP];
        values[at * 9] = v;
        quantizes_as_plain_rust(&values);
    }
    // Groups whose largest value is just below, at and above the smallest that gets a scale.
    for (largest, kept) in [
        (TINY.next_down(), false),
        (TINY, true),
        (TINY.next_up(), true),
    ] {
        let mut values = [largest * 0.3; GROUP];
        (values[7], values[40]) = (-largest, largest * -0.7);
        quantizes_as_plain_rust(&values);
        for width in WIDTHS {
            let scale = quantize_scalar(&values, width, &mut [[0; GROUP]; 2])
                .unwrap()
                .0;
            assert_eq!(scale != 0.0, kept, "{largest:e} {width:?}");
        }
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for at in [0, 31, 63] {
            let mut values = [1.0f32; GROUP];
            values[at] = bad;
            for level in Level::runnable() {
                for width in WIDTHS {
                    let mut q = [[0; GROUP]; 2];
                    assert_eq!(
                        quantize(level, &values, width, &mut q),
                        None,
                        "{level:?} {width:?} {bad}"
                    );
                }
            }
        }
    }
}
