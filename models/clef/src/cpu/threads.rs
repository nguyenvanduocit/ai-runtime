//! How many threads to use: one for each core, efficiency cores included: they take fewer of the
//! tasks and add their part. Two threads on one core share its multipliers and only add waiting.

/// Cores the process may run on.
pub(super) fn cores() -> usize {
    let allowed = std::thread::available_parallelism().map_or(1, |n| n.get());
    physical().map_or(allowed, |cores| cores.clamp(1, allowed))
}

/// Cores among the processors this thread may run on, each counted once however many of its
/// threads are among them.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn physical() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/thread-self/status").ok()?;
    cores_among(&status, |cpu| {
        let list = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        std::fs::read_to_string(list).ok()
    })
}

/// `status` is the text of a thread's `/proc` status, `siblings` names the core of a processor.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn cores_among(status: &str, siblings: impl Fn(usize) -> Option<String>) -> Option<usize> {
    let list = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    let mut cores = std::collections::HashSet::new();
    for range in list.trim().split(',') {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        let (first, last) = (first.parse().ok()?, last.parse::<usize>().ok()?);
        // No system has this many processors; a list that says so is not read.
        if last >= 1 << 16 {
            return None;
        }
        for cpu in first..=last {
            cores.insert(siblings(cpu)?);
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(windows)]
fn physical() -> Option<usize> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut u8,
            length: *mut u32,
        ) -> i32;
    }
    /// `RelationProcessorCore`: one record for each core.
    const CORE: u32 = 0;
    let mut length = 0u32;
    // SAFETY: with no buffer the call only reports the size it needs.
    unsafe { GetLogicalProcessorInformationEx(CORE, std::ptr::null_mut(), &mut length) };
    let mut records = vec![0u8; length as usize];
    // SAFETY: the buffer holds `length` bytes.
    let ok = unsafe { GetLogicalProcessorInformationEx(CORE, records.as_mut_ptr(), &mut length) };
    if ok == 0 {
        return None;
    }
    let (mut at, mut cores) = (0usize, 0usize);
    // Each record starts with its relationship and its size.
    while let Some(size) = records.get(at + 4..at + 8) {
        let size = u32::from_le_bytes(size.try_into().ok()?) as usize;
        if size == 0 {
            break;
        }
        cores += 1;
        at += size;
    }
    (cores > 0).then_some(cores)
}

/// Apple chips run one thread on each core.
#[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
fn physical() -> Option<usize> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_cores_of_the_allowed_processors_count() {
        // 16 cores of two threads: processor `n` and `n + 16` are on one.
        let siblings = |cpu: usize| (cpu < 32).then(|| format!("{},{}", cpu % 16, cpu % 16 + 16));
        let cores = |list: &str| {
            let status = format!("Name:\tclef\nCpus_allowed_list:\t{list}\n");
            cores_among(&status, siblings)
        };
        assert_eq!(cores("0-31"), Some(16));
        assert_eq!(cores("0-1,16-17"), Some(2));
        assert_eq!(cores("3"), Some(1));
        assert_eq!(cores("0-7,20"), Some(8));
        // What cannot be read leaves the count to the system.
        assert_eq!(cores("0-40"), None);
        assert_eq!(cores("x"), None);
        assert_eq!(cores_among("Name:\tclef\n", siblings), None);
    }
}
