// Lookup-based speculative decoding. A matching prefix is only a proposal.
// Sampling always uses the full model, and only committed rows consume RNG draws.
use crate::pipeline::Frame;

#[derive(Default, Debug)]
pub struct Stats {
    pub accepted: usize,
    pub rejected: usize,
}
pub struct Draft {
    last: Vec<Frame>,
    pub current: Vec<Frame>,
    voice: String,
    pub stats: Stats,
}
impl Draft {
    pub fn new() -> Self {
        Self {
            last: Vec::with_capacity(300),
            current: Vec::with_capacity(300),
            voice: String::new(),
            stats: Stats::default(),
        }
    }
    pub fn begin(&mut self, voice: &str) {
        std::mem::swap(&mut self.last, &mut self.current);
        self.current.clear();
        if self.voice != voice {
            self.last.clear();
            self.voice.clear();
            self.voice.push_str(voice);
        }
        self.stats = Stats::default();
    }
    pub fn propose(&self, codes: &Frame, reference: &[Frame]) -> Option<Frame> {
        let matches = |f: &&Frame| f[..2] == codes[..2];
        self.last
            .get(self.current.len())
            .filter(matches)
            .or_else(|| self.current.iter().rev().find(matches))
            .or_else(|| self.last.iter().find(matches))
            .or_else(|| reference.iter().find(matches))
            .copied()
    }
}
// Row zero uses the true preceding code. Later rows use tentative codes.
impl Stats {
    pub fn verify(
        &mut self,
        codes: &mut Frame,
        start: usize,
        inputs: &[usize],
        mut sample: impl FnMut(usize, usize) -> std::io::Result<usize>,
    ) -> std::io::Result<usize> {
        let n = inputs.len();
        for row in 0..n {
            let ch = start + row;
            codes[ch] = sample(row, ch)?;
            if row + 1 < n {
                if codes[ch] != inputs[row + 1] {
                    self.rejected += 1;
                    return Ok(row + 1);
                }
                self.accepted += 1;
            }
        }
        Ok(n)
    }
}
