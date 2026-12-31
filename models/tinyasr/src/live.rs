use crate::{Error, decimate::Decimator, floats};
use tinyasr::{Models, Session, Transcription, Word};

/// What changed in live text.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Final words, after all earlier ones.
    Commit(Vec<Word>),
    /// All final words so far, in place of the earlier ones.
    Replace(Vec<Word>),
    /// The words that can still change, in place of the previous ones.
    Partial(Vec<Word>),
}

#[derive(Clone, Debug)]
pub struct LiveOptions {
    /// Samples per second of the audio: 16000 or 48000.
    pub rate: u32,
    /// Send [`Event::Partial`] while a sentence is being spoken. Without previews only whole
    /// sentences arrive, for much less work.
    pub previews: bool,
}
impl Default for LiveOptions {
    fn default() -> Self {
        Self {
            rate: crate::SAMPLE_RATE,
            previews: true,
        }
    }
}

enum Pass<'a> {
    Previews(Box<Session<'a>>),
    /// The same endpointing and full-context beam as for a recording.
    Sentences(Box<Transcription<'a>>),
}
impl Pass<'_> {
    fn push(&mut self, samples: &[f32], out: &mut Vec<Event>) {
        match self {
            Self::Previews(session) => publish(session.push(samples), out),
            Self::Sentences(pass) => {
                pass.push(samples);
                sentences(pass, out);
            }
        }
    }
}
fn sentences(pass: &mut Transcription<'_>, out: &mut Vec<Event>) {
    out.extend(pass.filter(|words| !words.is_empty()).map(Event::Commit));
}
fn publish(events: Vec<tinyasr::Event>, out: &mut Vec<Event>) {
    use tinyasr::Event as Raw;
    out.extend(events.into_iter().filter_map(|event| match event {
        Raw::Commit(words) => Some(Event::Commit(words)),
        Raw::Replace(words) => Some(Event::Replace(words)),
        Raw::Partial { mut open, tail } => {
            open.extend(tail);
            Some(Event::Partial(open))
        }
        Raw::Eou { .. } => None,
    }));
}

/// One live conversation, from [`crate::TinyAsr::live`]. It finds the ends of sentences itself.
/// A call to `push` does the recognition before it returns, so keep it off the thread that
/// records.
pub struct Live<'a> {
    pass: Pass<'a>,
    down: Option<Decimator>,
}
impl<'a> Live<'a> {
    pub(crate) fn new(
        models: &'a Models,
        beam: usize,
        options: &LiveOptions,
    ) -> Result<Self, Error> {
        let down = match options.rate {
            16000 => None,
            48000 => Some(Decimator::new()),
            rate => return Err(format!("live audio of {rate} Hz: use 16000 or 48000").into()),
        };
        let pass = if options.previews {
            let settings = tinyasr::Options {
                low_cpu: beam == 1,
                beam,
                ..tinyasr::Options::default()
            };
            Pass::Previews(Box::new(Session::new(models, "vi", settings)?))
        } else {
            Pass::Sentences(Box::new(Transcription::new(models, "vi", beam)?))
        };
        Ok(Self { pass, down })
    }

    /// Adds samples between -1 and 1, any number of them, and returns what changed.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<Event>, Error> {
        if !samples.iter().all(|v| v.is_finite()) {
            return Err("the audio has a sample that is not a number".into());
        }
        let mut out = Vec::new();
        self.feed(samples, &mut out);
        Ok(out)
    }

    /// Adds 16-bit samples.
    pub fn push_i16(&mut self, samples: &[i16]) -> Result<Vec<Event>, Error> {
        let mut out = Vec::new();
        floats(samples, |block| self.feed(block, &mut out));
        Ok(out)
    }

    fn feed(&mut self, samples: &[f32], out: &mut Vec<Event>) {
        let Self { pass, down } = self;
        match down {
            Some(down) => down.push(samples, |x| pass.push(x, out)),
            None => pass.push(samples, out),
        }
    }

    /// Ends the audio and returns the last words.
    pub fn finish(self) -> Vec<Event> {
        let Self { mut pass, down } = self;
        let mut out = Vec::new();
        if let Some(down) = down {
            down.finish(|x| pass.push(x, &mut out));
        }
        match pass {
            Pass::Previews(mut session) => publish(session.finish(), &mut out),
            Pass::Sentences(mut rest) => {
                rest.finish();
                sentences(&mut rest, &mut out);
            }
        }
        out
    }
}
