//! The CPU backend: kernels for each instruction set, picked at run time, on a pool of threads.

pub(crate) mod dense;
pub(crate) mod int;
pub(crate) mod level;
pub(crate) mod ops;
pub(crate) mod pool;
pub(crate) mod simd;
mod threads;

use std::sync::{Arc, Mutex, PoisonError, Weak};

pub(crate) use level::Level;
pub(crate) use pool::{Pool, SharedPtr};

/// The pool that open models share, and the number of threads asked for. Only its users keep
/// it, so its threads end with the last of them.
type Cache = Mutex<(Weak<Pool>, Option<usize>)>;
static POOL: Cache = Mutex::new((Weak::new(), None));

/// Use this many threads from the next model on; `None` for one for each core.
pub(crate) fn set_threads(threads: Option<usize>) {
    let mut pool = POOL.lock().unwrap_or_else(PoisonError::into_inner);
    if pool.1 != threads {
        *pool = (Weak::new(), threads);
    }
}

fn pool() -> Arc<Pool> {
    shared(&POOL)
}

/// The pool `cache` knows, made if there is none.
fn shared(cache: &Cache) -> Arc<Pool> {
    let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(pool) = cache.0.upgrade() {
        return pool;
    }
    let pool = Arc::new(Pool::new(cache.1.unwrap_or_else(threads::cores)));
    cache.0 = Arc::downgrade(&pool);
    pool
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_threads_end_with_the_last_user_of_the_pool() {
        let cache = Cache::default();
        let pool = shared(&cache);
        assert!(Arc::ptr_eq(&pool, &shared(&cache)));
        let watch = Arc::downgrade(&pool);
        drop(pool);
        assert!(watch.upgrade().is_none());
        assert!(shared(&cache).threads() >= 1);
    }
}

/// What the other backends call a device.
#[derive(Clone)]
pub(crate) struct Device {
    pub level: Level,
    pub pool: Arc<Pool>,
}

impl Device {
    pub(crate) fn new() -> Result<Self, String> {
        Ok(Self {
            level: Level::detect(),
            pool: pool(),
        })
    }

    /// Norms and filters, decoded to FP32.
    pub(crate) fn pack_plain(&self, bytes: &[u8]) -> Result<Packed, String> {
        Ok(Packed(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        ))
    }
}

/// Values of one layer.
pub(crate) struct Packed(pub Vec<f32>);

/// The recurrent states of the linear attention layers.
pub(crate) type Snapshot = Vec<Box<[f32]>>;
