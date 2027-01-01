//! A small fork-join pool. Tasks are claimed one at a time, so that a slow core takes fewer of
//! them, and idle workers go to sleep soon.

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, TryLockError};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

/// How long a worker stays awake for the next job. Jobs inside a request follow each other
/// within microseconds; between requests nothing should run.
const AWAKE: Duration = Duration::from_micros(200);

const TASK_BITS: u32 = 20;
const MAX_TASKS: usize = (1 << TASK_BITS) - 1;

/// The job number, its task count and the next task, in one word: a claim cannot mix two jobs.
const fn pack(job: u64, tasks: usize, next: usize) -> u64 {
    job << (2 * TASK_BITS) | (tasks as u64) << TASK_BITS | next as u64
}

const fn unpack(word: u64) -> (u64, usize, usize) {
    let mask = (1 << TASK_BITS) - 1;
    (
        word >> (2 * TASK_BITS),
        (word >> TASK_BITS & mask) as usize,
        (word & mask) as usize,
    )
}

type Job = *const (dyn Fn(usize) + Sync);

/// A pointer that tasks writing separate ranges may share.
pub(crate) struct SharedPtr<T>(pub *mut T);
impl<T> Clone for SharedPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SharedPtr<T> {}
// SAFETY: each task keeps to its own range.
unsafe impl<T> Send for SharedPtr<T> {}
unsafe impl<T> Sync for SharedPtr<T> {}
impl<T> SharedPtr<T> {
    pub(crate) fn get(self) -> *mut T {
        self.0
    }
}

struct Shared {
    word: AtomicU64,
    /// Written before `word` announces its job, read only after claiming one of its tasks.
    job: UnsafeCell<Option<Job>>,
    done: AtomicUsize,
    caller: UnsafeCell<Option<Thread>>,
    caller_sleeps: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    closing: AtomicBool,
    sleeping: Vec<AtomicBool>,
}

// SAFETY: `job` and `caller` are written by the one submitting thread while no task of the
// previous job is left, and published by the release of `word`.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

pub(crate) struct Pool {
    shared: Arc<Shared>,
    workers: Vec<(Thread, Option<JoinHandle<()>>)>,
    /// One job at a time. Holds the job number.
    submit: Mutex<u64>,
}

thread_local! {
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// Claim and run tasks of the current job until none are left.
fn work(shared: &Shared) {
    loop {
        let word = shared.word.load(Ordering::Acquire);
        let (_, tasks, next) = unpack(word);
        if next >= tasks {
            return;
        }
        if shared
            .word
            .compare_exchange_weak(word, word + 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            continue;
        }
        // SAFETY: a task of this job is claimed and not done, so the caller still waits and the
        // closure lives.
        let job = unsafe { *shared.job.get() };
        if let Some(job) = job {
            // SAFETY: see above.
            let run = AssertUnwindSafe(|| unsafe { (*job)(next) });
            if let Err(panic) = catch_unwind(run) {
                let mut slot = shared.panic.lock().unwrap_or_else(PoisonError::into_inner);
                if slot.is_none() {
                    *slot = Some(panic);
                } else {
                    // Dropping a payload may panic, before this task is counted.
                    std::mem::forget(panic);
                }
            }
        }
        // Once `done` is complete the caller may publish the next job.
        // SAFETY: the caller field does not change while a task of its job is not counted.
        let caller = unsafe { (*shared.caller.get()).clone() };
        if shared.done.fetch_add(1, Ordering::SeqCst) + 1 == tasks
            && shared.caller_sleeps.load(Ordering::SeqCst)
            && let Some(caller) = caller
        {
            caller.unpark();
        }
    }
}

fn worker(shared: &Shared, index: usize) {
    INSIDE.set(true);
    let mut idle_since = Instant::now();
    let mut spins = 0u32;
    while !shared.closing.load(Ordering::Acquire) {
        let (_, tasks, next) = unpack(shared.word.load(Ordering::Acquire));
        if next < tasks {
            work(shared);
            idle_since = Instant::now();
            continue;
        }
        spins = spins.wrapping_add(1);
        if !spins.is_multiple_of(64) || idle_since.elapsed() < AWAKE {
            std::hint::spin_loop();
            continue;
        }
        shared.sleeping[index].store(true, Ordering::SeqCst);
        // A job published before the flag was set is seen here, a later one unparks.
        let (_, tasks, next) = unpack(shared.word.load(Ordering::SeqCst));
        if next >= tasks && !shared.closing.load(Ordering::SeqCst) {
            thread::park();
        }
        shared.sleeping[index].store(false, Ordering::SeqCst);
        idle_since = Instant::now();
    }
}

impl Pool {
    /// A pool of `threads` threads, the caller of [`Pool::run`] being one of them. A thread the
    /// system refuses to start is done without.
    pub(crate) fn new(threads: usize) -> Self {
        let extra = threads.clamp(1, crate::engine::MAX_THREADS) - 1;
        let shared = Arc::new(Shared {
            word: AtomicU64::new(0),
            job: UnsafeCell::new(None),
            done: AtomicUsize::new(0),
            caller: UnsafeCell::new(None),
            caller_sleeps: AtomicBool::new(false),
            panic: Mutex::new(None),
            closing: AtomicBool::new(false),
            sleeping: (0..extra).map(|_| AtomicBool::new(false)).collect(),
        });
        let workers = (0..extra)
            .map_while(|index| {
                let shared = shared.clone();
                thread::Builder::new()
                    .name("clef-cpu".into())
                    .spawn(move || worker(&shared, index))
                    .ok()
                    .map(|handle| (handle.thread().clone(), Some(handle)))
            })
            .collect();
        Self {
            shared,
            workers,
            submit: Mutex::new(0),
        }
    }

    pub(crate) fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Call `task` for ranges that together cover `0..count`, several for each thread.
    pub(crate) fn split(&self, count: usize, task: impl Fn(Range<usize>) + Sync) {
        if count == 0 {
            return;
        }
        let per_task = count.div_ceil(self.threads() * 8);
        self.run(count.div_ceil(per_task), |i| {
            task(i * per_task..((i + 1) * per_task).min(count));
        });
    }

    /// Call `task` for every `row` values of `data`, with the number of the row.
    pub(crate) fn rows<T: Send>(
        &self,
        data: &mut [T],
        row: usize,
        task: impl Fn(usize, &mut [T]) + Sync,
    ) {
        assert!(row > 0 && data.len().is_multiple_of(row));
        let count = data.len() / row;
        let start = SharedPtr(data.as_mut_ptr());
        self.split(count, |range| {
            for i in range {
                // SAFETY: every row is in `data` and belongs to one task.
                let part = unsafe { std::slice::from_raw_parts_mut(start.get().add(i * row), row) };
                task(i, part);
            }
        });
    }

    /// Call `task` once for every number below `tasks`, on as many threads as there are. Runs on
    /// the calling thread alone when the pool is busy.
    pub(crate) fn run(&self, tasks: usize, task: impl Fn(usize) + Sync) {
        let serial = || (0..tasks).for_each(&task);
        if tasks <= 1 || tasks > MAX_TASKS || self.workers.is_empty() || INSIDE.get() {
            return serial();
        }
        let mut number = match self.submit.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return serial(),
        };
        let shared = &*self.shared;
        let job: &(dyn Fn(usize) + Sync) = &task;
        // SAFETY: only the lifetime is erased. This function does not return before every task
        // is done, and no worker touches the closure without a task.
        let job: Job = unsafe { std::mem::transmute(job) };
        *number += 1;
        // SAFETY: all tasks of the previous job are done, so no worker reads these.
        unsafe {
            *shared.job.get() = Some(job);
            *shared.caller.get() = Some(thread::current());
        }
        shared.done.store(0, Ordering::SeqCst);
        shared.caller_sleeps.store(false, Ordering::SeqCst);
        shared.word.store(pack(*number, tasks, 0), Ordering::SeqCst);
        let mut wake = tasks - 1;
        for (sleeping, (thread, _)) in shared.sleeping.iter().zip(&self.workers) {
            if wake == 0 {
                break;
            }
            if sleeping.load(Ordering::SeqCst) {
                thread.unpark();
            }
            wake -= 1;
        }
        INSIDE.set(true);
        work(shared);
        INSIDE.set(false);
        let since = Instant::now();
        let mut spins = 0u32;
        while shared.done.load(Ordering::SeqCst) < tasks {
            spins = spins.wrapping_add(1);
            if !spins.is_multiple_of(64) || since.elapsed() < AWAKE {
                std::hint::spin_loop();
                continue;
            }
            shared.caller_sleeps.store(true, Ordering::SeqCst);
            if shared.done.load(Ordering::SeqCst) < tasks {
                thread::park_timeout(Duration::from_millis(1));
            }
        }
        let panic = shared.panic.lock().ok().and_then(|mut slot| slot.take());
        drop(number);
        if let Some(panic) = panic {
            // A bug in a task ends the engine thread, as it would without the pool.
            resume_unwind(panic);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.closing.store(true, Ordering::SeqCst);
        for (thread, handle) in &mut self.workers {
            thread.unpark();
            if let Some(handle) = handle.take() {
                let _ = handle.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_once() {
        for threads in [1, 2, 7] {
            let pool = Pool::new(threads);
            for tasks in [0, 1, 2, 5, 64, 1000] {
                for _ in 0..50 {
                    let ran: Vec<_> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
                    pool.run(tasks, |i| {
                        ran[i].fetch_add(1, Ordering::Relaxed);
                    });
                    assert!(ran.iter().all(|r| r.load(Ordering::Relaxed) == 1));
                }
            }
        }
    }

    /// Run `test` on a thread of its own: a pool that lost count would never return.
    fn in_time(test: impl FnOnce() + Send + 'static) {
        let (done, wait) = std::sync::mpsc::channel();
        let thread = thread::spawn(move || {
            test();
            done.send(()).unwrap();
        });
        let waited = wait.recv_timeout(Duration::from_secs(20));
        assert!(waited.is_ok(), "the test did not finish: {waited:?}");
        thread.join().unwrap();
    }

    fn on_worker() -> bool {
        thread::current().name() == Some("clef-cpu")
    }

    #[test]
    fn a_sleeping_worker_takes_part() {
        in_time(|| {
            let pool = Pool::new(2);
            for _ in 0..5 {
                thread::sleep(AWAKE * 10);
                // Neither task ends before the other has begun: two threads must be at them.
                let both = std::sync::Barrier::new(2);
                let workers = AtomicUsize::new(0);
                pool.run(2, |_| {
                    both.wait();
                    workers.fetch_add(usize::from(on_worker()), Ordering::Relaxed);
                });
                assert_eq!(workers.load(Ordering::Relaxed), 1);
            }
        });
    }

    #[test]
    fn a_second_caller_runs_its_own_tasks_meanwhile() {
        in_time(|| {
            use std::sync::mpsc::channel;
            let pool = Pool::new(2);
            let ((entered, inside), (release, released)) = (channel(), channel::<()>());
            let released = Mutex::new(released);
            let first = AtomicUsize::new(0);
            thread::scope(|scope| {
                scope.spawn(|| {
                    pool.run(2, |i| {
                        if i == 0 {
                            entered.send(()).unwrap();
                            released.lock().unwrap().recv().unwrap();
                        }
                        first.fetch_add(1, Ordering::Relaxed);
                    });
                });
                inside.recv().unwrap();
                let here = thread::current().id();
                let ran: Vec<_> = (0..4).map(|_| AtomicUsize::new(0)).collect();
                pool.run(4, |i| {
                    assert_eq!(thread::current().id(), here);
                    ran[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(ran.iter().all(|r| r.load(Ordering::Relaxed) == 1));
                release.send(()).unwrap();
            });
            assert_eq!(first.load(Ordering::Relaxed), 2);
        });
    }

    #[test]
    fn two_panics_at_once_still_count_their_tasks() {
        /// A panic payload that panics again when it is thrown away.
        struct Bomb;
        impl Drop for Bomb {
            fn drop(&mut self) {
                panic!("the payload was dropped");
            }
        }
        in_time(|| {
            let pool = Pool::new(2);
            let both = std::sync::Barrier::new(2);
            let caught = catch_unwind(AssertUnwindSafe(|| {
                pool.run(2, |_| {
                    both.wait();
                    if on_worker() {
                        // The caller's panic is kept first.
                        thread::sleep(Duration::from_millis(50));
                    }
                    std::panic::panic_any(Bomb);
                });
            }));
            assert!(caught.is_err_and(|payload| {
                let first = payload.is::<Bomb>();
                std::mem::forget(payload);
                first
            }));
            let total = AtomicUsize::new(0);
            pool.run(8, |_| {
                total.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(total.load(Ordering::Relaxed), 8);
        });
    }

    #[test]
    fn a_thread_count_no_machine_has_is_cut() {
        assert!(Pool::new(usize::MAX).threads() <= 256);
    }

    #[test]
    fn sleeping_workers_wake_and_nested_jobs_run_inline() {
        let pool = Pool::new(4);
        for _ in 0..5 {
            thread::sleep(AWAKE * 10);
            let total = AtomicUsize::new(0);
            pool.run(16, |_| {
                pool.run(3, |i| {
                    total.fetch_add(i + 1, Ordering::Relaxed);
                });
            });
            assert_eq!(total.load(Ordering::Relaxed), 16 * 6);
        }
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_pool_stays_usable() {
        let pool = Pool::new(3);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            pool.run(8, |i| assert!(i != 5, "task five"))
        }));
        assert!(caught.is_err());
        let total = AtomicUsize::new(0);
        pool.run(8, |_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 8);
    }
}
