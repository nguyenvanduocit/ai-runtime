use crate::{
    codec::{Codec, FRAMES},
    profile::{Profile, Stage},
};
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
pub struct Queue<'a> {
    tx: SyncSender<Batch>,
    batch: Batch,
    profile: &'a Profile,
}
impl Queue<'_> {
    pub fn push(&mut self, frame: Frame, end: bool) -> io::Result<()> {
        self.batch.codes[self.batch.count] = frame;
        self.batch.count += 1;
        let full = self.batch.count == if self.batch.first { 2 } else { FRAMES };
        if full || end {
            self.profile.queued(self.batch.count);
            let batch = std::mem::take(&mut self.batch);
            self.profile.time(Stage::Blocked, || {
                self.tx
                    .send(batch)
                    .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "Decoder disconnected"))
            })?;
            self.batch.first = end;
        }
        Ok(())
    }
}
// One owner per stage. The bounded channel limits work in flight if playback stalls.
// Dropping either end unblocks the other, including on errors and unwinding.
pub fn stream(
    codec: &mut Codec<'_>,
    profile: &Profile,
    generate: impl FnOnce(&mut Queue<'_>) -> io::Result<()>,
    mut emit: impl FnMut(&[f32]) -> io::Result<()> + Send,
) -> io::Result<()> {
    let (tx, rx) = sync_channel::<Batch>(2);
    thread::scope(|scope| {
        let decoder = thread::Builder::new()
            .name("vieneu-moss".into())
            .spawn_scoped(scope, move || {
                let mut started = false;
                while let Ok(batch) = profile.time(Stage::Idle, || rx.recv()) {
                    if batch.first {
                        codec.reset();
                        if started {
                            profile.time(Stage::Emit, || emit(&[0.; 7200]))?;
                        }
                        started = true;
                    }
                    #[cfg(test)]
                    crate::check::begin();
                    let wav =
                        profile.time(Stage::Decode, || codec.decode(&batch.codes[..batch.count]));
                    #[cfg(test)]
                    crate::check::end();
                    if !wav.iter().all(|s| s.is_finite()) {
                        return Err(io::Error::other("Invalid codec output"));
                    }
                    profile.time(Stage::Emit, || emit(wav))?;
                    profile.delivered();
                    profile.add(Stage::CoreMl, codec.take_coreml());
                }
                Ok(())
            })?;
        let mut queue = Queue {
            tx,
            profile,
            batch: Batch {
                first: true,
                ..Batch::default()
            },
        };
        let result = profile.time(Stage::Generator, || generate(&mut queue));
        // Close the channel so the decoder can finish before the join.
        drop(queue);
        decoder
            .join()
            .map_err(|_| io::Error::other("Decoder panicked"))??;
        result
    })
}
