use crate::codec::{Codec, FRAMES};
use std::{
    io,
    sync::mpsc::{SyncSender, sync_channel},
    thread,
};

pub type Frame = [usize; 16];
#[derive(Default)]
pub struct Batch {
    pub codes: [Frame; FRAMES],
    pub count: usize,
    pub first: bool,
}
pub struct Queue {
    tx: SyncSender<Batch>,
    batch: Batch,
}
impl Queue {
    pub fn push(&mut self, frame: Frame, end: bool) -> io::Result<()> {
        self.batch.codes[self.batch.count] = frame;
        self.batch.count += 1;
        let full = self.batch.count == if self.batch.first { 2 } else { FRAMES };
        if full || end {
            self.tx
                .send(std::mem::take(&mut self.batch))
                .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "Decoder disconnected"))?;
            self.batch.first = end;
        }
        Ok(())
    }
}
// One owner per stage. The bounded channel limits work in flight if playback stalls.
// Dropping either end unblocks the other, including on errors and unwinding.
pub fn stream(
    codec: &mut Codec<'_>,
    generate: impl FnOnce(&mut Queue) -> io::Result<()>,
    mut emit: impl FnMut(&[f32]) -> io::Result<()> + Send,
) -> io::Result<()> {
    let (tx, rx) = sync_channel::<Batch>(2);
    thread::scope(|scope| {
        let decoder = thread::Builder::new()
            .name("vieneu-moss".into())
            .spawn_scoped(scope, move || {
                let mut started = false;
                for batch in rx {
                    if batch.first {
                        codec.reset();
                        if started {
                            emit(&[0.; 7200])?;
                        }
                        started = true;
                    }
                    #[cfg(test)]
                    crate::check::begin();
                    let wav = codec.decode(&batch.codes[..batch.count]);
                    #[cfg(test)]
                    crate::check::end();
                    if !wav.iter().all(|s| s.is_finite()) {
                        return Err(io::Error::other("Invalid codec output"));
                    }
                    emit(wav)?;
                }
                Ok(())
            })?;
        let result = generate(&mut Queue {
            tx,
            batch: Batch {
                first: true,
                ..Batch::default()
            },
        });
        decoder
            .join()
            .map_err(|_| io::Error::other("Decoder panicked"))??;
        result
    })
}
