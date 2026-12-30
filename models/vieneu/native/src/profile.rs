//! Optional stage clock for one request. The generator and the decoder run on
//! separate threads, so each has its own stages and the two overlap in time.
use serde_json::{Map, Value};
use std::{
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
pub enum Stage {
    // Generator thread.
    Text,
    Prompt,
    Backbone,
    Acoustic,
    Sample,
    /// The decoder is behind and the queue is full.
    Blocked,
    /// Whole generator, including work outside the stages above.
    Generator,
    // Decoder thread.
    /// The generator is behind and the queue is empty.
    Idle,
    Decode,
    /// Core ML calls, a part of Decode.
    CoreMl,
    Emit,
}
const NAMES: [&str; 11] = [
    "text",
    "prompt",
    "backbone",
    "acoustic",
    "sample",
    "blocked",
    "generator",
    "idle",
    "decode",
    "coreml",
    "emit",
];
pub struct Profile {
    start: Option<Instant>,
    spent: [AtomicU64; NAMES.len()],
    frames: AtomicU64,
    first_codes: AtomicU64,
    first_audio: AtomicU64,
}
impl Profile {
    pub fn new(enabled: bool) -> Self {
        Self {
            start: enabled.then(Instant::now),
            spent: Default::default(),
            frames: AtomicU64::new(0),
            first_codes: AtomicU64::new(0),
            first_audio: AtomicU64::new(0),
        }
    }
    /// Runs `f`, and reads the clock only when profiling is on.
    pub fn time<T>(&self, stage: Stage, f: impl FnOnce() -> T) -> T {
        if self.start.is_none() {
            return f();
        }
        let begin = Instant::now();
        let result = f();
        self.add(stage, begin.elapsed());
        result
    }
    pub fn add(&self, stage: Stage, spent: Duration) {
        self.spent[stage as usize].fetch_add(spent.as_nanos() as u64, Relaxed);
    }
    /// Counts frames handed to the decoder and marks the first handover.
    pub fn queued(&self, frames: usize) {
        self.frames.fetch_add(frames as u64, Relaxed);
        self.mark(&self.first_codes);
    }
    pub fn delivered(&self) {
        self.mark(&self.first_audio);
    }
    fn mark(&self, slot: &AtomicU64) {
        if let Some(start) = self.start {
            let now = start.elapsed().as_nanos() as u64;
            let _ = slot.compare_exchange(0, now, Relaxed, Relaxed);
        }
    }
    /// Milliseconds per stage, or nothing when profiling is off.
    pub fn report(&self) -> Option<Value> {
        let total = self.start?.elapsed();
        let ms = |ns: u64| Value::from((ns as f64 / 1e3).round() / 1e3);
        let mut out = Map::new();
        out.insert("frames".into(), self.frames.load(Relaxed).into());
        out.insert("total_ms".into(), ms(total.as_nanos() as u64));
        out.insert("first_codes_ms".into(), ms(self.first_codes.load(Relaxed)));
        out.insert("first_audio_ms".into(), ms(self.first_audio.load(Relaxed)));
        for (name, spent) in NAMES.iter().zip(&self.spent) {
            out.insert(format!("{name}_ms"), ms(spent.load(Relaxed)));
        }
        Some(out.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stages_accumulate_only_when_enabled() {
        let nap = || std::thread::sleep(Duration::from_millis(2));
        let off = Profile::new(false);
        off.time(Stage::Text, nap);
        off.delivered();
        assert!(off.report().is_none());
        assert_eq!(off.spent[Stage::Text as usize].load(Relaxed), 0);

        let on = Profile::new(true);
        on.time(Stage::Emit, nap);
        on.time(Stage::Emit, nap);
        on.queued(2);
        on.queued(6);
        on.delivered();
        let r = on.report().unwrap();
        assert_eq!(r["frames"], 8);
        assert!(r["emit_ms"].as_f64().unwrap() >= 4.);
        assert_eq!(r["text_ms"], 0.);
        assert!(r["first_codes_ms"].as_f64() <= r["first_audio_ms"].as_f64());
        assert!(r["first_audio_ms"].as_f64() <= r["total_ms"].as_f64());
    }
}
