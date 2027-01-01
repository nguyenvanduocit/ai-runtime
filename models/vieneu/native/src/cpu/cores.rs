//! How many threads to use when the caller does not say: the fast cores of this device,
//! without hyper-threads and without the small cores of an Android phone, and at most [`MOST`].

/// More threads than this gain little: the backbone waits for memory, and speech is
/// already far ahead of playback. Desktop processors still gain up to eight.
pub const MOST: usize = if cfg!(target_arch = "x86_64") { 8 } else { 4 };

pub fn default_threads() -> usize {
    let allowed = std::thread::available_parallelism().map_or(1, |n| n.get());
    fast_cores().unwrap_or(allowed).clamp(1, allowed.min(MOST))
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn fast_cores() -> Option<usize> {
    // The mask of this thread, which an app may have set apart from the rest of the process.
    let status = std::fs::read_to_string("/proc/thread-self/status").ok()?;
    let list = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
    let read = |cpu: usize, file: &str| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/{file}")).ok()
    };
    let cpus = one_per_core(&list_of(list), |cpu| {
        read(cpu, "topology/thread_siblings_list")
    });
    let speeds = |file: &str| -> Option<Vec<u64>> {
        cpus.iter()
            .map(|&cpu| read(cpu, file)?.trim().parse().ok())
            .collect()
    };
    // The scheduler's own estimate on ARM. Small cores are well under half of the big ones.
    // The highest clock is a weaker hint, so it only drops cores that are far slower.
    let (speed, part) = match speeds("cpu_capacity") {
        Some(speed) => (speed, 50),
        None => match speeds("cpufreq/cpuinfo_max_freq") {
            Some(speed) => (speed, 65),
            None => return Some(cpus.len()),
        },
    };
    let fastest = *speed.iter().max()?;
    Some(speed.iter().filter(|&&s| s * 100 >= fastest * part).count())
}

/// The first allowed processor of each core. Hyper-threads share a core, and `siblings` gives
/// the kernel's list of the processors of the core that one belongs to.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn one_per_core(allowed: &[usize], siblings: impl Fn(usize) -> Option<String>) -> Vec<usize> {
    let mut seen = Vec::new();
    allowed
        .iter()
        .copied()
        .filter(|&cpu| {
            // All of a core have the same list, so its first number names the core.
            let core = siblings(cpu)
                .and_then(|s| list_of(&s).first().copied())
                .unwrap_or(cpu);
            let new = !seen.contains(&core);
            seen.push(core);
            new
        })
        .collect()
}

/// The numbers in a kernel list such as `0-3,8`.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn list_of(text: &str) -> Vec<usize> {
    text.trim()
        .split(',')
        .filter_map(|part| {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            Some(a.parse::<usize>().ok()?..=b.parse().ok()?)
        })
        .flatten()
        .collect()
}

/// An iPhone has two fast cores, which generation and decoding fill. The small ones still bring
/// the first sound a quarter sooner.
#[cfg(target_os = "ios")]
fn fast_cores() -> Option<usize> {
    None
}

#[cfg(all(target_vendor = "apple", not(target_os = "ios")))]
fn fast_cores() -> Option<usize> {
    let mut count = 0u32;
    let mut size = size_of::<u32>();
    // SAFETY: the name is a C string and the value fits the size passed with it.
    let status = unsafe {
        sysctlbyname(
            c"hw.perflevel0.physicalcpu".as_ptr(),
            (&raw mut count).cast(),
            &mut size,
            std::ptr::null(),
            0,
        )
    };
    (status == 0).then_some(count as usize)
}
#[cfg(all(target_vendor = "apple", not(target_os = "ios")))]
unsafe extern "C" {
    fn sysctlbyname(
        name: *const std::ffi::c_char,
        old: *mut std::ffi::c_void,
        old_len: *mut usize,
        new: *const std::ffi::c_void,
        new_len: usize,
    ) -> i32;
}

/// Cores of the fastest kind, from the list Windows keeps.
#[cfg(windows)]
fn fast_cores() -> Option<usize> {
    #[repr(C)]
    #[derive(Default)]
    struct GroupAffinity {
        mask: usize,
        group: u16,
        reserved: [u16; 3],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(kind: i32, buffer: *mut u8, len: *mut u32) -> i32;
        fn GetCurrentThread() -> isize;
        fn GetThreadGroupAffinity(thread: isize, affinity: *mut GroupAffinity) -> i32;
    }
    const CORE: i32 = 0;
    let mut own = GroupAffinity::default();
    // SAFETY: the structure is the one the call fills, for the calling thread.
    if unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut own) } == 0 {
        return None;
    }
    let mut len = 0u32;
    // SAFETY: a null buffer only asks for the length.
    unsafe { GetLogicalProcessorInformationEx(CORE, std::ptr::null_mut(), &mut len) };
    let mut buffer = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: the buffer is aligned and holds at least `len` bytes.
    if unsafe { GetLogicalProcessorInformationEx(CORE, buffer.as_mut_ptr().cast(), &mut len) } == 0
    {
        return None;
    }
    let bytes: &[u8] = &bytemuck::cast_slice(&buffer)[..len as usize];
    fastest_allowed(bytes, own.group, own.mask as u64)
}

/// The cores of the fastest kind among those with a processor in `mask` of `group`. Windows
/// gives one record a core: its size at byte 4, the efficiency class at byte 9, the number of
/// its groups at byte 30, then from byte 32 on 16 bytes a group, which are a mask and the
/// number of the group.
#[cfg(any(windows, test))]
fn fastest_allowed(records: &[u8], group: u16, mask: u64) -> Option<usize> {
    let mut classes = Vec::new();
    let mut at = 0;
    while let Some(head) = records.get(at..at + 32) {
        let size = u32::from_le_bytes(head[4..8].try_into().ok()?) as usize;
        if size < 32 {
            break;
        }
        let groups = records.get(at + 32..at + size)?.as_chunks::<16>().0;
        let allowed = groups
            .iter()
            .take(u16::from_le_bytes([head[30], head[31]]).into())
            .any(|g| {
                let cores = u64::from_le_bytes(std::array::from_fn(|i| g[i]));
                cores & mask != 0 && u16::from_le_bytes([g[8], g[9]]) == group
            });
        if allowed {
            classes.push(head[9]);
        }
        at += size;
    }
    let fastest = classes.iter().max()?;
    Some(classes.iter().filter(|&c| c == fastest).count())
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_vendor = "apple",
    windows
)))]
fn fast_cores() -> Option<usize> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_within_bounds() {
        let n = default_threads();
        eprintln!("default threads: {n}, fast cores: {:?}", fast_cores());
        assert!((1..=MOST).contains(&n));
    }

    #[test]
    fn a_core_counts_once_whichever_of_its_threads_are_allowed() {
        // Four cores, the threads of core i being i and i + 4.
        let siblings = |cpu: usize| Some(format!("{},{}\n", cpu % 4, cpu % 4 + 4));
        assert_eq!(one_per_core(&[0, 5, 6, 7], siblings), [0, 5, 6, 7]);
        assert_eq!(
            one_per_core(&[0, 1, 2, 3, 4, 5, 6, 7], siblings),
            [0, 1, 2, 3]
        );
        assert_eq!(one_per_core(&[4, 5], siblings), [4, 5]);
        // A system that does not say which threads share a core.
        assert_eq!(one_per_core(&[2, 3], |_| None), [2, 3]);
    }

    #[test]
    fn windows_counts_the_cores_the_thread_may_use() {
        let core = |class: u8, group: u16, mask: u64| {
            let mut record = [0u8; 48];
            record[4] = 48;
            record[9] = class;
            record[30] = 1;
            record[32..40].copy_from_slice(&mask.to_le_bytes());
            record[40..42].copy_from_slice(&group.to_le_bytes());
            record
        };
        // Two fast cores and two slow ones with two threads each, and a fast core elsewhere.
        let records = [
            core(1, 0, 0x03),
            core(1, 0, 0x0c),
            core(0, 0, 0x30),
            core(0, 0, 0xc0),
            core(1, 1, 0x03),
        ]
        .concat();
        assert_eq!(fastest_allowed(&records, 0, 0xff), Some(2));
        assert_eq!(fastest_allowed(&records, 0, 0x02), Some(1));
        assert_eq!(fastest_allowed(&records, 0, 0xf0), Some(2));
        assert_eq!(fastest_allowed(&records, 1, 0xff), Some(1));
        assert_eq!(fastest_allowed(&records, 2, 0xff), None);
        assert_eq!(fastest_allowed(&records[..40], 0, 0xff), None);
    }

    #[test]
    fn kernel_lists() {
        assert_eq!(list_of("0-2,5\n"), [0, 1, 2, 5]);
        assert_eq!(list_of("7"), [7]);
        assert!(list_of("").is_empty());
    }
}
