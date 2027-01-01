//! Which instructions the kernels may use. Picked once at run time; `CLEF_CPU_OFF` names features
//! to treat as missing, for tests and for tracking down a problem.

/// What the processor and the system support. A field is only true when it may be used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Features {
    pub dotprod: bool,
    pub i8mm: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avxvnni: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vl: bool,
    pub avx512vnni: bool,
}

/// The kernels of one instruction set. A level is only made by [`Level::best`], so code holding
/// one may run its instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "aarch64")]
    DotProd,
    #[cfg(target_arch = "aarch64")]
    I8mm,
    #[cfg(target_arch = "x86_64")]
    Sse2,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    Scalar,
}

impl Features {
    pub(crate) fn detect() -> Self {
        #[allow(unused_mut)]
        let mut f = Self::default();
        #[cfg(target_arch = "aarch64")]
        {
            f.dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
            f.i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
        }
        #[cfg(target_arch = "x86_64")]
        {
            f.avx2 = std::arch::is_x86_feature_detected!("avx2");
            f.fma = std::arch::is_x86_feature_detected!("fma");
            f.f16c = std::arch::is_x86_feature_detected!("f16c");
            f.avxvnni = std::arch::is_x86_feature_detected!("avxvnni");
            f.avx512f = std::arch::is_x86_feature_detected!("avx512f");
            f.avx512bw = std::arch::is_x86_feature_detected!("avx512bw");
            f.avx512vl = std::arch::is_x86_feature_detected!("avx512vl");
            f.avx512vnni = std::arch::is_x86_feature_detected!("avx512vnni");
        }
        f
    }

    /// Without the features of a comma-separated list of names.
    pub(crate) fn without(mut self, names: &str) -> Self {
        for name in names.split(',').map(str::trim) {
            let flag = match name {
                "dotprod" => &mut self.dotprod,
                "i8mm" => &mut self.i8mm,
                "avx2" => &mut self.avx2,
                "fma" => &mut self.fma,
                "f16c" => &mut self.f16c,
                "avxvnni" => &mut self.avxvnni,
                "avx512f" => &mut self.avx512f,
                "avx512bw" => &mut self.avx512bw,
                "avx512vl" => &mut self.avx512vl,
                "avx512vnni" => &mut self.avx512vnni,
                _ => continue,
            };
            *flag = false;
        }
        self
    }
}

impl Level {
    /// The fastest level whose instructions are all in `f`.
    #[allow(unused_variables)]
    pub(crate) fn best(f: Features) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            if f.dotprod && f.i8mm {
                Self::I8mm
            } else if f.dotprod {
                Self::DotProd
            } else {
                Self::Neon
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = f.avx2 && f.fma && f.f16c;
            let avx512 = avx2 && f.avx512f && f.avx512bw && f.avx512vl;
            if avx512 && f.avx512vnni {
                Self::Avx512Vnni
            } else if avx2 && f.avxvnni {
                // Ahead of AVX-512 without VNNI: one instruction for three.
                Self::AvxVnni
            } else if avx512 {
                Self::Avx512
            } else if avx2 {
                Self::Avx2
            } else {
                Self::Sse2
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Self::Scalar
        }
    }

    pub(crate) fn detect() -> Self {
        let off = std::env::var("CLEF_CPU_OFF").unwrap_or_default();
        Self::best(Features::detect().without(&off))
    }

    /// Every level this processor can run, the plainest first and the one it picks last. For
    /// tests.
    #[cfg(test)]
    pub(crate) fn runnable() -> Vec<Self> {
        Self::runnable_with(Features::detect())
    }

    /// The levels left by turning any of the features of `detected` off.
    #[cfg(test)]
    fn runnable_with(detected: Features) -> Vec<Self> {
        let all = [
            "dotprod",
            "i8mm",
            "avx2",
            "avxvnni",
            "avx512f",
            "avx512vnni",
        ];
        let mut levels = Vec::new();
        for mask in 0..1u32 << all.len() {
            let off: Vec<_> = (0..all.len())
                .filter(|i| mask >> i & 1 == 1)
                .map(|i| all[i])
                .collect();
            let level = Self::best(detected.without(&off.join(",")));
            if !levels.contains(&level) {
                levels.push(level);
            }
        }
        let best = Self::best(detected);
        levels.sort_by_key(|&level| (level == best, level as u8));
        levels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: Features = Features {
        dotprod: true,
        i8mm: true,
        avx2: true,
        fma: true,
        f16c: true,
        avxvnni: true,
        avx512f: true,
        avx512bw: true,
        avx512vl: true,
        avx512vnni: true,
    };

    /// Every combination of features picks a level that needs none that is missing.
    #[test]
    fn no_level_needs_a_missing_feature() {
        const NAMES: [&str; 10] = [
            "dotprod",
            "i8mm",
            "avx2",
            "fma",
            "f16c",
            "avxvnni",
            "avx512f",
            "avx512bw",
            "avx512vl",
            "avx512vnni",
        ];
        for bits in 0..1u32 << NAMES.len() {
            let off: Vec<_> = (0..NAMES.len())
                .filter(|i| bits >> i & 1 == 1)
                .map(|i| NAMES[i])
                .collect();
            let f = ALL.without(&off.join(","));
            let level = Level::best(f);
            let ok = match level {
                #[cfg(target_arch = "aarch64")]
                Level::Neon => true,
                #[cfg(target_arch = "aarch64")]
                Level::DotProd => f.dotprod,
                #[cfg(target_arch = "aarch64")]
                Level::I8mm => f.dotprod && f.i8mm,
                #[cfg(target_arch = "x86_64")]
                Level::Sse2 => true,
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => f.avx2 && f.fma && f.f16c,
                #[cfg(target_arch = "x86_64")]
                Level::AvxVnni => f.avx2 && f.fma && f.f16c && f.avxvnni,
                #[cfg(target_arch = "x86_64")]
                Level::Avx512 => f.avx2 && f.fma && f.f16c && f.avx512f && f.avx512bw && f.avx512vl,
                #[cfg(target_arch = "x86_64")]
                Level::Avx512Vnni => {
                    let avx2 = f.avx2 && f.fma && f.f16c;
                    avx2 && f.avx512f && f.avx512bw && f.avx512vl && f.avx512vnni
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                Level::Scalar => true,
            };
            assert!(ok, "{level:?} without {off:?}");
        }
    }

    /// On a processor with everything, no level may be left out of the kernel tests.
    #[test]
    fn every_level_of_a_full_processor_is_tested() {
        #[cfg(target_arch = "aarch64")]
        let all = [Level::Neon, Level::DotProd, Level::I8mm];
        #[cfg(target_arch = "x86_64")]
        let all = [
            Level::Sse2,
            Level::Avx2,
            Level::AvxVnni,
            Level::Avx512,
            Level::Avx512Vnni,
        ];
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let all = [Level::Scalar];
        assert_eq!(Level::runnable_with(ALL), all);
    }

    #[test]
    fn without_any_feature_the_level_is_the_plainest() {
        let level = Level::best(Features::default());
        #[cfg(target_arch = "aarch64")]
        assert_eq!(level, Level::Neon);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(level, Level::Sse2);
        assert_eq!(Level::runnable()[0], level);
        assert_eq!(
            *Level::runnable().last().unwrap(),
            Level::best(Features::detect())
        );
    }

    #[test]
    fn names_the_levels_tested_on_this_processor() {
        // Shown with `--nocapture`: the kernel tests run each of these.
        eprintln!("kernel levels: {:?}", Level::runnable());
    }

    #[test]
    fn features_are_turned_off_by_name() {
        let f = ALL.without("i8mm, avx512vnni,nonsense");
        assert!(!f.i8mm && !f.avx512vnni && f.dotprod && f.avx2);
    }
}
