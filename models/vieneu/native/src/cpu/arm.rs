//! INT8 kernels for ARM. The dot product instructions are written in assembly: their
//! intrinsics are not stable in all the Rust versions this crate supports.
//! The matrix multiply of i8mm was tried: on an M4 it was slower than `dot_four_rows`.
use super::int8::{Call, OUTPUTS};
use core::arch::{aarch64::*, asm};

/// NEON alone, for processors before ARMv8.2.
#[inline(never)]
pub unsafe fn neon(c: &Call) {
    for row in 0..c.m {
        for g in c.cols.clone().step_by(OUTPUTS) {
            // SAFETY: the caller checked every shape.
            unsafe {
                let x = c.x.add(row * c.k);
                let mut acc = [vdupq_n_s32(0); OUTPUTS];
                for i in (0..c.k).step_by(16) {
                    let v = vld1q_s8(x.add(i));
                    for (j, acc) in acc.iter_mut().enumerate() {
                        let w = vld1q_s8(c.w.add((g + j) * c.k + i));
                        *acc = vpadalq_s16(*acc, vmull_s8(vget_low_s8(w), vget_low_s8(v)));
                        *acc = vpadalq_s16(*acc, vmull_high_s8(w, v));
                    }
                }
                for (j, acc) in acc.into_iter().enumerate() {
                    *c.y.add(row * c.n + g + j) = vaddvq_s32(acc);
                }
            }
        }
    }
}

// Sixteen inputs of one output into the accumulator pair of that output, then the next ones.
macro_rules! dot_output {
    ($w:literal, $a:literal, $b:literal) => {
        concat!(
            "ldp q4, q5, [{",
            $w,
            "}], #32\n",
            "ldp q6, q7, [{",
            $w,
            "}], #32\n",
            "sdot v",
            $a,
            ".4s, v4.16b, v0.16b\n",
            "sdot v",
            $b,
            ".4s, v5.16b, v1.16b\n",
            "sdot v",
            $a,
            ".4s, v6.16b, v2.16b\n",
            "sdot v",
            $b,
            ".4s, v7.16b, v3.16b\n",
        )
    };
}

/// One row against the eight outputs that start at `w`.
#[inline(always)]
unsafe fn dot_row(x: *const i8, w: *const i8, k: usize, y: *mut i32) {
    // SAFETY: reads k bytes at x and at each of the eight rows of w, writes eight integers.
    unsafe {
        asm!(
            ".arch_extension dotprod",
            "movi v16.4s, #0", "movi v17.4s, #0", "movi v18.4s, #0", "movi v19.4s, #0",
            "movi v20.4s, #0", "movi v21.4s, #0", "movi v22.4s, #0", "movi v23.4s, #0",
            "movi v24.4s, #0", "movi v25.4s, #0", "movi v26.4s, #0", "movi v27.4s, #0",
            "movi v28.4s, #0", "movi v29.4s, #0", "movi v30.4s, #0", "movi v31.4s, #0",
            ".p2align 4",
            "2:",
            "ld1 {{v0.16b, v1.16b, v2.16b, v3.16b}}, [{x}], #64",
            dot_output!("w0", "16", "17"),
            dot_output!("w1", "18", "19"),
            dot_output!("w2", "20", "21"),
            dot_output!("w3", "22", "23"),
            dot_output!("w4", "24", "25"),
            dot_output!("w5", "26", "27"),
            dot_output!("w6", "28", "29"),
            dot_output!("w7", "30", "31"),
            "subs {chunks}, {chunks}, #1",
            "b.ne 2b",
            "add v16.4s, v16.4s, v17.4s",
            "add v18.4s, v18.4s, v19.4s",
            "add v20.4s, v20.4s, v21.4s",
            "add v22.4s, v22.4s, v23.4s",
            "add v24.4s, v24.4s, v25.4s",
            "add v26.4s, v26.4s, v27.4s",
            "add v28.4s, v28.4s, v29.4s",
            "add v30.4s, v30.4s, v31.4s",
            "addp v16.4s, v16.4s, v18.4s",
            "addp v20.4s, v20.4s, v22.4s",
            "addp v24.4s, v24.4s, v26.4s",
            "addp v28.4s, v28.4s, v30.4s",
            "addp v16.4s, v16.4s, v20.4s",
            "addp v24.4s, v24.4s, v28.4s",
            "stp q16, q24, [{y}]",
            x = inout(reg) x => _,
            w0 = inout(reg) w => _,
            w1 = inout(reg) w.add(k) => _,
            w2 = inout(reg) w.add(2 * k) => _,
            w3 = inout(reg) w.add(3 * k) => _,
            w4 = inout(reg) w.add(4 * k) => _,
            w5 = inout(reg) w.add(5 * k) => _,
            w6 = inout(reg) w.add(6 * k) => _,
            w7 = inout(reg) w.add(7 * k) => _,
            chunks = inout(reg) k / 64 => _,
            y = in(reg) y,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }
}

// One output against four rows. Each lane of the accumulators belongs to a row.
macro_rules! dot_lanes {
    ($w:literal, $a:literal, $b:literal) => {
        concat!(
            "ldp q8, q9, [{",
            $w,
            "}], #32\n",
            "sdot v",
            $a,
            ".4s, v0.16b, v8.4b[0]\n",
            "sdot v",
            $b,
            ".4s, v4.16b, v9.4b[0]\n",
            "sdot v",
            $a,
            ".4s, v1.16b, v8.4b[1]\n",
            "sdot v",
            $b,
            ".4s, v5.16b, v9.4b[1]\n",
            "sdot v",
            $a,
            ".4s, v2.16b, v8.4b[2]\n",
            "sdot v",
            $b,
            ".4s, v6.16b, v9.4b[2]\n",
            "sdot v",
            $a,
            ".4s, v3.16b, v8.4b[3]\n",
            "sdot v",
            $b,
            ".4s, v7.16b, v9.4b[3]\n",
        )
    };
}

/// Four rows, interleaved by four inputs, against eight outputs. `out` gets four rows of
/// each output in turn.
#[inline(always)]
unsafe fn dot_four_rows(x: *const i8, w: *const i8, k: usize, out: *mut i32) {
    // SAFETY: reads 4k bytes at x and k at each of the eight rows of w, writes 32 integers.
    unsafe {
        asm!(
            ".arch_extension dotprod",
            "movi v16.4s, #0", "movi v17.4s, #0", "movi v18.4s, #0", "movi v19.4s, #0",
            "movi v20.4s, #0", "movi v21.4s, #0", "movi v22.4s, #0", "movi v23.4s, #0",
            "movi v24.4s, #0", "movi v25.4s, #0", "movi v26.4s, #0", "movi v27.4s, #0",
            "movi v28.4s, #0", "movi v29.4s, #0", "movi v30.4s, #0", "movi v31.4s, #0",
            ".p2align 4",
            "2:",
            "ld1 {{v0.16b, v1.16b, v2.16b, v3.16b}}, [{x}], #64",
            "ld1 {{v4.16b, v5.16b, v6.16b, v7.16b}}, [{x}], #64",
            dot_lanes!("w0", "16", "17"),
            dot_lanes!("w1", "18", "19"),
            dot_lanes!("w2", "20", "21"),
            dot_lanes!("w3", "22", "23"),
            dot_lanes!("w4", "24", "25"),
            dot_lanes!("w5", "26", "27"),
            dot_lanes!("w6", "28", "29"),
            dot_lanes!("w7", "30", "31"),
            "subs {chunks}, {chunks}, #1",
            "b.ne 2b",
            "add v16.4s, v16.4s, v17.4s",
            "add v18.4s, v18.4s, v19.4s",
            "add v20.4s, v20.4s, v21.4s",
            "add v22.4s, v22.4s, v23.4s",
            "add v24.4s, v24.4s, v25.4s",
            "add v26.4s, v26.4s, v27.4s",
            "add v28.4s, v28.4s, v29.4s",
            "add v30.4s, v30.4s, v31.4s",
            "stp q16, q18, [{out}]",
            "stp q20, q22, [{out}, #32]",
            "stp q24, q26, [{out}, #64]",
            "stp q28, q30, [{out}, #96]",
            x = inout(reg) x => _,
            w0 = inout(reg) w => _,
            w1 = inout(reg) w.add(k) => _,
            w2 = inout(reg) w.add(2 * k) => _,
            w3 = inout(reg) w.add(3 * k) => _,
            w4 = inout(reg) w.add(4 * k) => _,
            w5 = inout(reg) w.add(5 * k) => _,
            w6 = inout(reg) w.add(6 * k) => _,
            w7 = inout(reg) w.add(7 * k) => _,
            chunks = inout(reg) k / 32 => _,
            out = in(reg) out,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }
}

/// ARMv8.2 with the dot product: Cortex-A76 and Apple A13 onwards.
#[inline(never)]
pub unsafe fn dotprod(c: &Call) {
    let (m, n, k) = (c.m, c.n, c.k);
    let fours = m - m % 4;
    let mut out = [0i32; 4 * OUTPUTS];
    for g in c.cols.clone().step_by(OUTPUTS) {
        // SAFETY: the caller checked every shape, and `packed` holds the first `fours` rows.
        unsafe {
            let w = c.w.add(g * k);
            for row in (0..fours).step_by(4) {
                dot_four_rows(c.packed.add(row * k), w, k, out.as_mut_ptr());
                for r in 0..4 {
                    for j in 0..OUTPUTS {
                        *c.y.add((row + r) * n + g + j) = out[j * 4 + r];
                    }
                }
            }
            for row in fours..m {
                dot_row(c.x.add(row * k), w, k, c.y.add(row * n + g));
            }
        }
    }
}

/// One row at a time, whatever the number of inputs. The matrix unit kernel falls back to it.
pub unsafe fn dot_rows(c: &Call) {
    for g in c.cols.clone().step_by(OUTPUTS) {
        // SAFETY: the caller checked every shape.
        unsafe {
            for row in 0..c.m {
                dot_row(
                    c.x.add(row * c.k),
                    c.w.add(g * c.k),
                    c.k,
                    c.y.add(row * c.n + g),
                );
            }
        }
    }
}
