//! Keep the CPU and Metal busy on different recordings. Each worker holds at
//! most one pending result. Only the caller writes output, in argument order.
use std::{path::Path, sync::mpsc, thread};

pub fn run<T: Send>(
    mut paths: &[String],
    jobs: usize,
    read: impl Fn(&str) -> Result<T, String> + Sync,
    mut emit: impl FnMut(&str, T),
) -> Result<(), String> {
    while let Some(path) = paths.first() {
        // A pipe's writer may wait for earlier output. Never read ahead across
        // pipes, devices or missing paths, even on the worker that runs first.
        let n = if jobs > 1 {
            paths.iter().take_while(|p| Path::new(p).is_file()).count()
        } else {
            0
        };
        if n < 2 {
            emit(path, read(path)?);
            paths = &paths[1..];
            continue;
        }
        let (batch, rest) = paths.split_at(n);
        thread::scope(|scope| {
            let read = &read;
            let workers = jobs.min(n);
            let mut outputs = Vec::with_capacity(workers);
            for offset in 0..workers {
                // A rendezvous limits read-ahead to the worker count. On an
                // error, dropping all receivers releases any blocked senders.
                let (tx, rx) = mpsc::sync_channel(0);
                thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        for path in batch.iter().skip(offset).step_by(workers) {
                            let result = read(path);
                            let failed = result.is_err();
                            if tx.send(result).is_err() || failed {
                                break;
                            }
                        }
                    })
                    .map_err(|e| format!("Cannot start WAV worker: {e}"))?;
                outputs.push(rx);
            }
            for (index, path) in batch.iter().enumerate() {
                let item = outputs[index % workers]
                    .recv()
                    .map_err(|_| "WAV worker stopped")??;
                emit(path, item);
            }
            Ok::<_, String>(())
        })?;
        paths = rest;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn overlapping_reads_preserve_order_and_stop_at_first_error() {
        let paths = [
            "Cargo.toml",
            "Cargo.lock",
            "README.md",
            "build.rs",
            "src/main.rs",
        ]
        .map(String::from);
        let mut emitted = Vec::new();
        let error = run(
            &paths,
            3,
            |path| match path {
                "README.md" => Err("bad WAV".to_string()),
                "build.rs" => Err("later failure".to_string()),
                _ => Ok(path.to_owned()),
            },
            |path, value| {
                assert_eq!(path, value);
                emitted.push(value);
            },
        );
        assert_eq!(error.unwrap_err(), "bad WAV");
        assert_eq!(emitted, paths[..2]);
    }

    #[test]
    fn non_file_is_an_ordering_boundary() {
        let paths = ["Cargo.toml", "Cargo.lock", "src", "build.rs", "README.md"].map(String::from);
        let emitted = AtomicUsize::new(0);
        run(
            &paths,
            3,
            |path| {
                let count = emitted.load(Ordering::SeqCst);
                match path {
                    "src" => assert_eq!(count, 2),
                    "build.rs" | "README.md" => assert!(count >= 3),
                    _ => {}
                }
                Ok(path.to_owned())
            },
            |_, result| {
                let i = emitted.fetch_add(1, Ordering::SeqCst);
                assert_eq!(result, paths[i]);
            },
        )
        .unwrap();
        assert_eq!(emitted.load(Ordering::SeqCst), paths.len());
    }

    #[test]
    fn single_worker_never_reads_ahead() {
        let paths = ["Cargo.toml", "Cargo.lock", "build.rs"].map(String::from);
        let emitted = AtomicUsize::new(0);
        run(
            &paths,
            1,
            |path| {
                assert_eq!(path, paths[emitted.load(Ordering::SeqCst)]);
                Ok(())
            },
            |_, ()| {
                emitted.fetch_add(1, Ordering::SeqCst);
            },
        )
        .unwrap();
        assert_eq!(emitted.load(Ordering::SeqCst), paths.len());
    }
}
