use std::path::Path;
use tinyasr::{Session, Transcription};

/// Added to the log-probability of every token of a hinted name. On FLEURS a
/// larger bonus heard more names but also wrote names nobody had said.
const BONUS: f32 = 2.;

/// TinyASR drops phrases past this count without a word.
const LIMIT: usize = 64;

/// Names and terms the speaker is likely to say.
#[derive(Default)]
pub struct Hints(Vec<String>);

impl Hints {
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// One name per line. Windows editors may put a byte order mark first.
    fn parse(text: &str) -> Result<Self, String> {
        let lines = text.trim_start_matches('\u{feff}').lines().map(str::trim);
        let names: Vec<_> = lines.filter(|l| !l.is_empty()).map(str::to_owned).collect();
        match names.len() {
            0 => Err("no hints, expected one per line".into()),
            n if n > LIMIT => Err(format!("{n} hints, the limit is {LIMIT}")),
            _ => Ok(Self(names)),
        }
    }

    fn names(&self) -> Vec<&str> {
        self.0.iter().map(String::as_str).collect()
    }

    pub fn guide(&self, pass: &mut Transcription<'_>) {
        pass.set_context_phrases(&self.names(), BONUS);
    }

    pub fn guide_live(&self, session: &mut Session<'_>) {
        session.set_context_phrases(&self.names(), BONUS);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_one_name_per_line() {
        let hints = Hints::parse("\u{feff}Byzantine\r\n\r\n  Hải Đăng \n").unwrap();
        assert_eq!(hints.names(), ["Byzantine", "Hải Đăng"]);
    }

    #[test]
    fn rejects_empty_and_overlong_lists() {
        assert!(Hints::parse("\n \n").is_err());
        assert!(Hints::parse(&"Huế\n".repeat(LIMIT)).is_ok());
        assert!(Hints::parse(&"Huế\n".repeat(LIMIT + 1)).is_err());
    }
}
