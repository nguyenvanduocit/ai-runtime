//! Kernels for running on the CPU alone, picked at run time from what the processor reports.
//! INT8 sums are exact at every level. Float results can differ in the last bits.
// A Mac with Metal builds these only to test them.
#![cfg_attr(vn_metal, allow(dead_code))]
#[cfg(target_arch = "aarch64")]
mod arm;
pub mod cores;
pub mod float;
pub mod int8;
pub mod pool;
#[cfg(target_arch = "aarch64")]
mod sme;
#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
compile_error!("VieNeu runs on 64-bit ARM and x86 processors");

/// Instruction sets with their own kernels, each a superset of the ones before it.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Neon,
    Dotprod,
    Sme2,
}
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Sse2,
    Avx2,
    AvxVnni,
    Avx512,
}

#[cfg(target_arch = "aarch64")]
pub const LEVELS: [Level; 3] = [Level::Neon, Level::Dotprod, Level::Sme2];
#[cfg(target_arch = "x86_64")]
pub const LEVELS: [Level; 4] = [Level::Sse2, Level::Avx2, Level::AvxVnni, Level::Avx512];

impl Level {
    pub fn name(self) -> &'static str {
        match self {
            #[cfg(target_arch = "aarch64")]
            Level::Neon => "neon",
            #[cfg(target_arch = "aarch64")]
            Level::Dotprod => "dotprod",
            #[cfg(target_arch = "aarch64")]
            Level::Sme2 => "sme2",
            #[cfg(target_arch = "x86_64")]
            Level::Sse2 => "sse2",
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => "avx2",
            #[cfg(target_arch = "x86_64")]
            Level::AvxVnni => "avxvnni",
            #[cfg(target_arch = "x86_64")]
            Level::Avx512 => "avx512",
        }
    }
}

const COUNT: usize = LEVELS.len();

/// What this processor and this operating system allow. Holding one is proof that every
/// level up to it may run, so it is only made here.
#[derive(Clone, Copy, Debug)]
pub struct Cpu {
    level: Level,
    /// Each feature on its own, since a processor can have a higher one without a lower one.
    has: [bool; COUNT],
}

impl Cpu {
    pub fn detect() -> Self {
        let has = features();
        let mut level = LEVELS[0];
        for (candidate, present) in LEVELS.into_iter().zip(has) {
            if present {
                level = candidate;
            }
        }
        Self { level, has }
    }
    /// The detected level, lowered to `VIENEU_CPU` if that names one of [`LEVELS`].
    pub fn from_env() -> Self {
        let cpu = Self::detect();
        match std::env::var("VIENEU_CPU") {
            Ok(name) => match LEVELS.into_iter().find(|l| l.name() == name) {
                Some(cap) => cpu.capped(cap),
                None => cpu,
            },
            Err(_) => cpu,
        }
    }
    /// The best level present that is not above `cap`.
    pub fn capped(self, cap: Level) -> Self {
        let mut level = LEVELS[0];
        let mut has = self.has;
        for (candidate, present) in LEVELS.into_iter().zip(&mut has) {
            *present &= candidate <= cap;
            if *present {
                level = candidate;
            }
        }
        Self { level, has }
    }
    pub fn level(self) -> Level {
        self.level
    }
    #[cfg(test)]
    pub fn has(self, level: Level) -> bool {
        LEVELS
            .into_iter()
            .zip(self.has)
            .any(|(l, present)| l == level && present)
    }
    /// Every level that may run here, lowest first.
    #[cfg(test)]
    pub fn available(self) -> impl Iterator<Item = Level> {
        LEVELS.into_iter().filter(move |&l| self.has(l))
    }
}

#[cfg(target_arch = "aarch64")]
fn features() -> [bool; COUNT] {
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    // The matrix unit kernel hands some shapes to the dot product.
    [true, dotprod, dotprod && sme::supported()]
}

#[cfg(target_arch = "x86_64")]
fn features() -> [bool; COUNT] {
    // The standard macro also checks that the operating system saves the wider registers.
    let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let vnni = avx2 && is_x86_feature_detected!("avxvnni");
    let wide = avx2
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni");
    [true, avx2, vnni, wide]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caps_only_remove_levels() {
        let cpu = Cpu::detect();
        assert!(cpu.has(LEVELS[0]));
        assert!(cpu.has(cpu.level()));
        eprintln!(
            "detected: {:?}",
            cpu.available().map(Level::name).collect::<Vec<_>>()
        );
        for cap in LEVELS {
            let capped = cpu.capped(cap);
            assert!(capped.level() <= cap && capped.level() <= cpu.level());
            assert!(capped.has(capped.level()));
            for level in LEVELS {
                assert_eq!(capped.has(level), level <= cap && cpu.has(level));
            }
        }
        assert_eq!(cpu.capped(LEVELS[0]).level(), LEVELS[0]);
    }
}
