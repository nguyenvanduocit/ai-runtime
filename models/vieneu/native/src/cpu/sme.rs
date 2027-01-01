//! Kernels for the matrix unit (SME and SME2) with 64-byte vectors, as in Apple M4 and A18.
//! They are assembly so that no C compiler is needed, and each block enters and leaves the
//! streaming mode itself, because compiled Rust code must not run in that mode.
use super::int8::{Call, OUTPUTS};
use core::arch::asm;

/// Bytes in a streaming vector. Other lengths are left to the plain ARM kernels.
const VECTOR: usize = 64;
const LANES: usize = VECTOR / 4;

#[cfg(any(target_os = "linux", target_os = "android"))]
fn flagged() -> bool {
    unsafe extern "C" {
        fn getauxval(kind: std::ffi::c_ulong) -> std::ffi::c_ulong;
    }
    const AT_HWCAP2: std::ffi::c_ulong = 26;
    // From the kernel's asm/hwcap.h.
    const SME: u64 = 1 << 23;
    const SME_F32F32: u64 = 1 << 29;
    const SME2: u64 = 1 << 37;
    // SAFETY: reads a value the kernel gave this process. Unknown kinds are zero.
    let caps = unsafe { getauxval(AT_HWCAP2) };
    let want = SME | SME_F32F32 | SME2;
    caps & want == want
}

#[cfg(target_vendor = "apple")]
fn flagged() -> bool {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut std::ffi::c_void,
            old_len: *mut usize,
            new: *const std::ffi::c_void,
            new_len: usize,
        ) -> i32;
    }
    let mut sme2 = 0i32;
    let mut size = size_of::<i32>();
    // SAFETY: the name is a C string and the value fits the size passed with it.
    let status = unsafe {
        sysctlbyname(
            c"hw.optional.arm.FEAT_SME2".as_ptr(),
            (&raw mut sme2).cast(),
            &mut size,
            std::ptr::null(),
            0,
        )
    };
    status == 0 && sme2 == 1
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
fn flagged() -> bool {
    false
}

/// Bytes in a streaming vector of the calling thread. Linux keeps a length for each thread,
/// which a program may change.
///
/// # Safety
/// The system reports SME.
unsafe fn length() -> u64 {
    #[cfg(test)]
    if let Some(bytes) = PRETEND.get() {
        return bytes;
    }
    let bytes: u64;
    // SAFETY: the instruction exists with SME.
    unsafe {
        asm!(".arch_extension sme", "rdsvl {}, #1", out(reg) bytes, options(nomem, nostack));
    }
    bytes
}

#[cfg(test)]
thread_local! {
    /// Another vector length for this thread, which no machine here can be made to have.
    pub static PRETEND: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Whether the system reports SME2 and its vectors are the length these kernels assume.
pub fn supported() -> bool {
    // SAFETY: only asked when the system reports SME.
    flagged() && unsafe { length() } == VECTOR as u64
}

/// Whether this thread has no matrix state waiting to be saved. Code that uses the matrix unit
/// leaves a note in this register while it calls other functions, and ZA must not be touched
/// while the note is there.
fn free() -> bool {
    let pending: u64;
    // SAFETY: only reached with SME present.
    unsafe {
        asm!(".arch_extension sme", "mrs {}, TPIDR2_EL0", out(reg) pending, options(nomem, nostack));
    }
    pending == 0
}

macro_rules! sdot_output {
    ($w:literal, $j:literal) => {
        concat!(
            "ld1b {{z4.b - z7.b}}, pn8/z, [{",
            $w,
            "}]\n",
            "add {",
            $w,
            "}, {",
            $w,
            "}, #256\n",
            "sdot za.s[w8, ",
            $j,
            ", vgx4], {{z0.b - z3.b}}, {{z4.b - z7.b}}\n",
        )
    };
}
macro_rules! reduce_output {
    ($j:literal) => {
        concat!(
            "mova {{z0.d - z3.d}}, za.d[w8, ",
            $j,
            ", vgx4]\n",
            "add z0.s, z0.s, z1.s\n",
            "add z2.s, z2.s, z3.s\n",
            "add z0.s, z0.s, z2.s\n",
            "saddv d0, p0, z0.s\n",
            "str s0, [{out}], #4\n",
        )
    };
}

/// `m` rows against groups of eight outputs. `k` is a multiple of 256.
///
/// # Safety
/// SME2 is present and free, `x` holds m rows of k, `w` holds `groups * 8` rows of k, and
/// eight times `groups` columns may be written in each of the m rows of `y`, `n` apart.
unsafe fn rows(
    x: *const i8,
    w: *const i8,
    y: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    groups: usize,
) {
    // SAFETY: the caller's promise. The block leaves the streaming mode before it ends.
    unsafe {
        asm!(
            ".arch_extension sme2",
            "smstart",
            "ptrue pn8.b",
            "ptrue p0.s",
            "mov w8, #0",
            // Rows.
            "2:",
            "mov {wg}, {w}",
            "mov {out}, {y}",
            "mov {g}, {groups}",
            // Groups of eight outputs.
            "3:",
            "mov {w0}, {wg}",
            "add {w1}, {w0}, {k}",
            "add {w2}, {w1}, {k}",
            "add {w3}, {w2}, {k}",
            "add {w4}, {w3}, {k}",
            "add {w5}, {w4}, {k}",
            "add {w6}, {w5}, {k}",
            "add {w7}, {w6}, {k}",
            "zero {{za}}",
            "mov {xi}, {x}",
            "lsr {i}, {k}, #8",
            // 256 inputs at a time.
            "4:",
            "ld1b {{z0.b - z3.b}}, pn8/z, [{xi}]",
            "add {xi}, {xi}, #256",
            sdot_output!("w0", "0"),
            sdot_output!("w1", "1"),
            sdot_output!("w2", "2"),
            sdot_output!("w3", "3"),
            sdot_output!("w4", "4"),
            sdot_output!("w5", "5"),
            sdot_output!("w6", "6"),
            sdot_output!("w7", "7"),
            "subs {i}, {i}, #1",
            "b.ne 4b",
            reduce_output!("0"),
            reduce_output!("1"),
            reduce_output!("2"),
            reduce_output!("3"),
            reduce_output!("4"),
            reduce_output!("5"),
            reduce_output!("6"),
            reduce_output!("7"),
            "add {wg}, {wg}, {k}, lsl #3",
            "subs {g}, {g}, #1",
            "b.ne 3b",
            "add {x}, {x}, {k}",
            "add {y}, {y}, {n}, lsl #2",
            "subs {m}, {m}, #1",
            "b.ne 2b",
            "smstop",
            x = inout(reg) x => _,
            w = in(reg) w,
            y = inout(reg) y => _,
            m = inout(reg) m => _,
            n = in(reg) n,
            k = in(reg) k,
            groups = in(reg) groups,
            wg = out(reg) _,
            out = out(reg) _,
            g = out(reg) _,
            xi = out(reg) _,
            i = out(reg) _,
            w0 = out(reg) _,
            w1 = out(reg) _,
            w2 = out(reg) _,
            w3 = out(reg) _,
            w4 = out(reg) _,
            w5 = out(reg) _,
            w6 = out(reg) _,
            w7 = out(reg) _,
            out("x8") _,
            // Entering the streaming mode clears every vector and predicate register.
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            out("p0") _, out("p1") _, out("p2") _, out("p3") _,
            out("p4") _, out("p5") _, out("p6") _, out("p7") _,
            out("p8") _, out("p9") _, out("p10") _, out("p11") _,
            out("p12") _, out("p13") _, out("p14") _, out("p15") _,
            options(nostack),
        );
    }
}

/// Whether the matrix unit may take rows of `k` values on this thread now.
///
/// # Safety
/// SME2 is present.
unsafe fn takes(k: usize) -> bool {
    // SAFETY: the caller's promise.
    k.is_multiple_of(4 * VECTOR) && unsafe { ready() }
}

pub(super) unsafe fn int8(c: &Call) {
    let groups = c.cols.len() / OUTPUTS;
    // SAFETY: the caller checked every shape.
    unsafe {
        if takes(c.k) {
            rows(
                c.x,
                c.w.add(c.cols.start * c.k),
                c.y.add(c.cols.start),
                c.m,
                c.n,
                c.k,
                groups,
            );
        } else {
            super::arm::dot_rows(c);
        }
    }
}

/// Floats in one side of a tile: four tiles make 32 rows by 32 columns.
pub const BLOCK: usize = 2 * LANES;

/// `c[row][col] = sum of a[i][row] * b[block][i][col]` for up to [`BLOCK`] rows and `n`
/// columns. `a` holds `k` groups of [`BLOCK`] rows, `b` one such panel for every block of
/// columns, both padded with zeros.
///
/// # Safety
/// SME2 is present, `a` holds k * BLOCK floats, `b` one panel of that size for each started
/// block of `n` columns, and `c` has `rows` rows of at least `n` floats, `ldc` apart.
pub unsafe fn outer(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    ldc: usize,
    rows: usize,
    n: usize,
    k: usize,
) {
    // SAFETY: the caller's promise.
    debug_assert!(rows > 0 && rows <= BLOCK && n > 0 && k > 0 && unsafe { ready() });
    // SAFETY: the caller's promise. Predicates keep every store inside `rows` by `n`.
    unsafe {
        asm!(
            ".arch_extension sme",
            "smstart",
            "ptrue p0.s",
            "whilelt p1.s, xzr, {rows}",
            "mov {t}, #16",
            "whilelt p2.s, {t}, {rows}",
            "mov {col}, #0",
            // Blocks of 32 columns.
            "2:",
            "whilelt p3.s, {col}, {n}",
            "add {t}, {col}, #16",
            "whilelt p4.s, {t}, {n}",
            "zero {{za}}",
            "mov {ai}, {a}",
            "mov {i}, {k}",
            "3:",
            "ld1w {{z0.s}}, p0/z, [{ai}]",
            "ld1w {{z1.s}}, p0/z, [{ai}, #1, mul vl]",
            "ld1w {{z2.s}}, p0/z, [{b}]",
            "ld1w {{z3.s}}, p0/z, [{b}, #1, mul vl]",
            "add {ai}, {ai}, #128",
            "add {b}, {b}, #128",
            "fmopa za0.s, p1/m, p3/m, z0.s, z2.s",
            "fmopa za1.s, p1/m, p4/m, z0.s, z3.s",
            "fmopa za2.s, p2/m, p3/m, z1.s, z2.s",
            "fmopa za3.s, p2/m, p4/m, z1.s, z3.s",
            "subs {i}, {i}, #1",
            "b.ne 3b",
            // Rows of the tiles, to the rows of c.
            "add {row0}, {c}, {col}, lsl #2",
            "add {row1}, {row0}, #64",
            "mov w12, #0",
            "4:",
            "cmp x12, {rows}",
            "b.hs 5f",
            "st1w {{za0h.s[w12, 0]}}, p3, [{row0}]",
            "st1w {{za1h.s[w12, 0]}}, p4, [{row1}]",
            "add {row0}, {row0}, {ldc}, lsl #2",
            "add {row1}, {row1}, {ldc}, lsl #2",
            "add w12, w12, #1",
            "cmp w12, #16",
            "b.lo 4b",
            "5:",
            // The lower two tiles hold rows 16 to 31.
            "add {row0}, {c}, {col}, lsl #2",
            "add {row0}, {row0}, {ldc}, lsl #6",
            "add {row1}, {row0}, #64",
            "mov w12, #0",
            "7:",
            "add {t}, x12, #16",
            "cmp {t}, {rows}",
            "b.hs 8f",
            "st1w {{za2h.s[w12, 0]}}, p3, [{row0}]",
            "st1w {{za3h.s[w12, 0]}}, p4, [{row1}]",
            "add {row0}, {row0}, {ldc}, lsl #2",
            "add {row1}, {row1}, {ldc}, lsl #2",
            "add w12, w12, #1",
            "cmp w12, #16",
            "b.lo 7b",
            "8:",
            "add {col}, {col}, #32",
            "cmp {col}, {n}",
            "b.lo 2b",
            "smstop",
            a = in(reg) a,
            b = inout(reg) b => _,
            c = in(reg) c,
            ldc = in(reg) ldc,
            rows = in(reg) rows,
            n = in(reg) n,
            k = in(reg) k,
            col = out(reg) _,
            ai = out(reg) _,
            i = out(reg) _,
            row0 = out(reg) _,
            row1 = out(reg) _,
            t = out(reg) _,
            out("x12") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            out("p0") _, out("p1") _, out("p2") _, out("p3") _,
            out("p4") _, out("p5") _, out("p6") _, out("p7") _,
            out("p8") _, out("p9") _, out("p10") _, out("p11") _,
            out("p12") _, out("p13") _, out("p14") _, out("p15") _,
            options(nostack),
        );
    }
}

/// Whether the calling thread may run these kernels now: its vectors have the length they
/// assume, and it has no matrix state waiting to be saved.
///
/// # Safety
/// SME2 is present.
pub unsafe fn ready() -> bool {
    // SAFETY: the caller's promise.
    unsafe { length() == VECTOR as u64 && free() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{Cpu, Level};

    #[test]
    fn another_vector_length_on_this_thread_leaves_the_matrix_unit_alone() {
        if !Cpu::detect().has(Level::Sme2) {
            return;
        }
        for bytes in [16, 32, 128, 256] {
            PRETEND.set(Some(bytes));
            // SAFETY: SME2 is present.
            assert!(unsafe { !ready() && !takes(768) }, "{bytes}");
        }
        PRETEND.set(None);
        // SAFETY: SME2 is present.
        assert!(unsafe { ready() && takes(768) && !takes(64) });
    }
}
