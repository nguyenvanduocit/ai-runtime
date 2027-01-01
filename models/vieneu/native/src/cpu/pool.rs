//! A few helper threads that share one loop with the thread that asks for it.
//!
//! The generator and the decoder both ask, sometimes at once, so there is a slot for each.
//! Work is handed out in pieces as threads get to it: a fast core takes more of them than a
//! slow one. Between pieces a helper stays awake for a moment, then sleeps until woken.
use std::{
    cell::{Cell, UnsafeCell},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*},
    },
    thread::{self, JoinHandle, Thread},
    time::{Duration, Instant},
};

const SLOTS: usize = 2;
const OPEN: u32 = 1 << 31;
/// Longer than the serial work between two shared loops, shorter than anything a battery notices.
const AWAKE: Duration = Duration::from_micros(100);
/// Looks at a busy count before the waiting thread starts to give the processor away.
const SPINS: u32 = 4096;

type Job = *const (dyn Fn(usize) + Sync);

#[derive(Default)]
struct Slot {
    /// A caller holds the slot.
    taken: AtomicBool,
    /// [`OPEN`] plus the number of helpers inside.
    state: AtomicU32,
    job: UnsafeCell<Option<Job>>,
    next: AtomicUsize,
    count: AtomicUsize,
    broken: AtomicBool,
}
// SAFETY: `job` is written only by the caller that took the slot, while no helper is inside,
// and read only by helpers that entered an open slot.
unsafe impl Sync for Slot {}
unsafe impl Send for Slot {}

impl Slot {
    /// Runs pieces until none are left.
    ///
    /// # Safety
    /// The caller of this has entered the slot, or holds it.
    unsafe fn work(&self) {
        // SAFETY: written before the slot opened, and it stays until every helper left.
        let Some(job) = (unsafe { *self.job.get() }) else {
            return;
        };
        let count = self.count.load(Relaxed);
        loop {
            let i = self.next.fetch_add(1, Relaxed);
            if i >= count {
                return;
            }
            // SAFETY: `run` does not return while anyone may still call this.
            unsafe { (*job)(i) };
        }
    }
}

struct Shared {
    slots: [Slot; SLOTS],
    asleep: Box<[AtomicBool]>,
    closed: AtomicBool,
}

impl Shared {
    fn waiting(&self) -> bool {
        self.slots
            .iter()
            .any(|s| s.state.load(SeqCst) & OPEN != 0 && s.next.load(SeqCst) < s.count.load(SeqCst))
    }
    /// Joins one open slot, if any has pieces left.
    fn help(&self) -> bool {
        for slot in &self.slots {
            let state = slot.state.load(Acquire);
            if state & OPEN == 0 || slot.next.load(Relaxed) >= slot.count.load(Relaxed) {
                continue;
            }
            if slot
                .state
                .compare_exchange(state, state + 1, Acquire, Relaxed)
                .is_err()
            {
                // Someone else came or went. Look again.
                return true;
            }
            struct Leave<'a>(&'a Slot);
            impl Drop for Leave<'_> {
                fn drop(&mut self) {
                    if thread::panicking() {
                        self.0.broken.store(true, Relaxed);
                    }
                    self.0.state.fetch_sub(1, Release);
                }
            }
            let inside = Leave(slot);
            // SAFETY: the slot is entered until `inside` drops.
            unsafe { inside.0.work() };
            return true;
        }
        false
    }
    fn serve(&self, me: usize) {
        let mut since = None;
        while !self.closed.load(Acquire) {
            if self.help() {
                since = None;
                continue;
            }
            let start = *since.get_or_insert_with(Instant::now);
            if start.elapsed() < AWAKE {
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
                continue;
            }
            // Say so before the last look, so a caller either sees this or is seen.
            self.asleep[me].store(true, SeqCst);
            if !self.waiting() && !self.closed.load(SeqCst) {
                thread::park();
            }
            self.asleep[me].store(false, SeqCst);
            since = None;
        }
    }
}

/// One look at a count that others will bring down. The counter stops where the looks start
/// to give the processor away, so that a long wait cannot overflow it.
fn pause(spins: &mut u32) {
    if *spins < SPINS {
        *spins += 1;
        std::hint::spin_loop();
    } else {
        thread::yield_now();
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    helpers: Vec<JoinHandle<()>>,
    /// Each helper that started, with its place in [`Shared::asleep`].
    threads: Vec<(usize, Thread)>,
}

impl Pool {
    /// Starts `helpers` threads. With none, [`run`](Self::run) is a plain loop.
    pub fn new(helpers: usize, start: impl Fn() + Send + Clone + 'static) -> Self {
        Self::build(helpers, start, |_| true)
    }
    /// `may_start` lets a test act as a system that refuses a thread.
    fn build(
        helpers: usize,
        start: impl Fn() + Send + Clone + 'static,
        may_start: impl Fn(usize) -> bool,
    ) -> Self {
        let shared = Arc::new(Shared {
            slots: Default::default(),
            asleep: (0..helpers).map(|_| AtomicBool::new(false)).collect(),
            closed: AtomicBool::new(false),
        });
        // A thread that cannot start leaves its share to the others.
        let (places, helpers): (Vec<_>, Vec<_>) = (0..helpers)
            .filter(|&me| may_start(me))
            .filter_map(|me| {
                let (shared, start) = (shared.clone(), start.clone());
                thread::Builder::new()
                    .name("vieneu-math".into())
                    .spawn(move || {
                        start();
                        shared.serve(me);
                    })
                    .ok()
                    .map(|helper| (me, helper))
            })
            .unzip();
        let threads = places
            .into_iter()
            .zip(&helpers)
            .map(|(me, helper)| (me, helper.thread().clone()))
            .collect();
        Self {
            shared,
            helpers,
            threads,
        }
    }
    /// The caller and its helpers.
    pub fn threads(&self) -> usize {
        self.helpers.len() + 1
    }
    /// Calls `f` once for each index below `count`, on this thread and on helpers that are free.
    pub fn run(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        let free = (count > 1 && !self.helpers.is_empty())
            .then(|| {
                self.shared.slots.iter().find(|s| {
                    s.taken
                        .compare_exchange(false, true, Acquire, Relaxed)
                        .is_ok()
                })
            })
            .flatten();
        let Some(slot) = free else {
            (0..count).for_each(f);
            return;
        };
        // Closes and empties the slot even if `f` panics, before `f` can go away.
        struct Close<'a>(&'a Slot, &'a Cell<bool>);
        impl Drop for Close<'_> {
            fn drop(&mut self) {
                let slot = self.0;
                slot.next.store(usize::MAX / 2, Relaxed);
                slot.state.fetch_and(!OPEN, AcqRel);
                // Nothing here may panic: the job must outlive every helper inside.
                let mut spins = 0;
                while slot.state.load(Acquire) != 0 {
                    pause(&mut spins);
                }
                // SAFETY: no helper is inside and none can enter a closed slot.
                unsafe { *slot.job.get() = None };
                // Before the next caller can take the slot and clear the mark.
                self.1.set(slot.broken.load(Relaxed));
                slot.taken.store(false, Release);
            }
        }
        // SAFETY: only the lifetime is erased. `Close` outlives every use of the pointer.
        let job: Job = unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Job>(f as *const _)
        };
        // SAFETY: the slot is taken and closed, so no helper reads the job now.
        unsafe { *slot.job.get() = Some(job) };
        slot.next.store(0, Relaxed);
        slot.count.store(count, Relaxed);
        slot.broken.store(false, Relaxed);
        slot.state.store(OPEN, SeqCst);
        let broken = Cell::new(false);
        let close = Close(slot, &broken);
        let mut wanted = count - 1;
        for (me, thread) in &self.threads {
            if wanted == 0 {
                break;
            }
            if self.shared.asleep[*me].swap(false, SeqCst) {
                thread.unpark();
            }
            wanted -= 1;
        }
        // SAFETY: this thread holds the slot.
        unsafe { close.0.work() };
        drop(close);
        assert!(!broken.get(), "a math thread failed");
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.closed.store(true, SeqCst);
        for helper in self.helpers.drain(..) {
            helper.thread().unpark();
            let _ = helper.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_piece_runs_once_with_two_callers() {
        for helpers in [0, 1, 3] {
            let pool = Pool::new(helpers, || {});
            thread::scope(|scope| {
                for _ in 0..3 {
                    scope.spawn(|| {
                        for round in 0..400 {
                            let count = round % 17;
                            let ran: Vec<_> = (0..count).map(|_| AtomicUsize::new(0)).collect();
                            pool.run(count, &|i| {
                                ran[i].fetch_add(1, Relaxed);
                            });
                            assert!(ran.iter().all(|n| n.load(Relaxed) == 1));
                            if round % 97 == 0 {
                                // Long enough for the helpers to fall asleep.
                                thread::sleep(Duration::from_millis(1));
                            }
                        }
                    });
                }
            });
        }
    }

    /// Holds a piece until `count` threads are in one, so that each of them has its own.
    fn meet(arrived: &AtomicUsize, count: usize) {
        arrived.fetch_add(1, SeqCst);
        let end = Instant::now() + Duration::from_secs(10);
        while arrived.load(SeqCst) < count {
            assert!(Instant::now() < end, "a helper did not come");
            thread::yield_now();
        }
    }

    /// Both threads of a pool of one helper are needed for this to finish.
    fn with_a_helper(pool: &Pool, f: impl Fn(bool) + Sync) {
        let caller = thread::current().id();
        let arrived = AtomicUsize::new(0);
        pool.run(2, &|_| {
            meet(&arrived, 2);
            f(thread::current().id() == caller);
        });
    }

    #[test]
    fn a_long_wait_does_not_count_on() {
        let mut spins = 0;
        for _ in 0..3 * SPINS {
            pause(&mut spins);
        }
        assert_eq!(spins, SPINS);
    }

    #[test]
    fn a_helper_that_sleeps_is_woken_when_one_before_it_never_started() {
        let pool = Pool::build(2, || {}, |me| me != 0);
        assert_eq!(pool.threads(), 2);
        for _ in 0..3 {
            thread::sleep(Duration::from_millis(20));
            with_a_helper(&pool, |_| {});
        }
    }

    #[test]
    fn a_failed_helper_reaches_the_caller_and_the_pool_lives() {
        let pool = Pool::new(1, || {});
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_a_helper(&pool, |caller| assert!(caller, "in the helper"))
        }));
        let message = result.unwrap_err();
        assert_eq!(
            message.downcast_ref::<&str>(),
            Some(&"a math thread failed")
        );
        // The helper is gone. The caller does all the work, more than once.
        for _ in 0..2 {
            let sum = AtomicUsize::new(0);
            pool.run(10, &|i| {
                sum.fetch_add(i, Relaxed);
            });
            assert_eq!(sum.load(Relaxed), 45);
        }
    }

    #[test]
    fn a_failed_caller_waits_for_its_helpers() {
        let pool = Pool::new(1, || {});
        let left = AtomicBool::new(false);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_a_helper(&pool, |caller| {
                assert!(!caller, "in the caller");
                thread::sleep(Duration::from_millis(30));
                left.store(true, SeqCst);
            })
        }));
        assert!(result.is_err());
        assert!(left.load(SeqCst), "run returned while a helper was inside");
        // Both threads still work.
        with_a_helper(&pool, |_| {});
    }

    #[test]
    fn a_piece_may_run_the_pool_again() {
        let pool = Pool::new(2, || {});
        let ran: Vec<_> = (0..8 * 8).map(|_| AtomicUsize::new(0)).collect();
        pool.run(8, &|i| {
            pool.run(8, &|j| {
                pool.run(1, &|_| {
                    ran[i * 8 + j].fetch_add(1, Relaxed);
                })
            })
        });
        assert!(ran.iter().all(|n| n.load(Relaxed) == 1));
    }
}
