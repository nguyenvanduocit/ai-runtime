use std::collections::BTreeMap;
use std::fmt;

use serde_json::{Map, Value, json};

use crate::clef;

/// Why there is no answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The request cannot be answered as it is.
    Request(String),
    /// The model did not load, or the GPU failed.
    Engine(String),
    /// The engine's thread has ended. Open the model again.
    Stopped,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Request(message) | Self::Engine(message) => f.write_str(message),
            Self::Stopped => f.write_str("inference engine stopped"),
        }
    }
}
impl std::error::Error for Error {}

/// What Clef should read, and the questions about it. Up to 64 questions with 1,024 options in
/// all are answered in one pass.
///
/// Requests with the same images and the same start of the text are faster after the first one.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    state: Value,
    questions: Vec<(String, Value)>,
    images: Vec<Vec<u8>>,
}
impl Request {
    /// `state` is text, or JSON such as the state of an app.
    pub fn new(state: impl Into<Value>) -> Self {
        Self {
            state: state.into(),
            questions: Vec::new(),
            images: Vec::new(),
        }
    }

    /// Adds a picture: the bytes of a PNG, JPEG or WebP file.
    pub fn image(mut self, file: impl Into<Vec<u8>>) -> Self {
        self.images.push(file.into());
        self
    }

    /// Asks a yes or no question. The answer is in [`Reply::noul`].
    pub fn noul(self, id: impl Into<String>, question: impl Into<String>) -> Self {
        self.question(id, "noul", question, Value::Null)
    }

    /// Asks which of the named options fits, each with a description. The answer is in
    /// [`Reply::choice`].
    pub fn choice<N: Into<String>, D: Into<String>>(
        self,
        id: impl Into<String>,
        question: impl Into<String>,
        options: impl IntoIterator<Item = (N, D)>,
    ) -> Self {
        let options: Map<_, _> = options
            .into_iter()
            .map(|(name, description)| (name.into(), description.into().into()))
            .collect();
        self.question(id, "choice", question, options.into())
    }

    /// Asks for a place on a scale, whose steps are described from low to high. The answer is in
    /// [`Reply::score`].
    pub fn score<D: Into<String>>(
        self,
        id: impl Into<String>,
        question: impl Into<String>,
        steps: impl IntoIterator<Item = D>,
    ) -> Self {
        let steps: Vec<Value> = steps.into_iter().map(|step| step.into().into()).collect();
        self.question(id, "score", question, steps.into())
    }

    fn question(
        mut self,
        id: impl Into<String>,
        kind: &str,
        question: impl Into<String>,
        criteria: Value,
    ) -> Self {
        let (id, question) = (id.into(), question.into());
        let question = json!({"type": kind, "instructions": question, "criteria": criteria});
        self.questions.push((id, question));
        self
    }

    pub(crate) fn prepare(&self) -> Result<clef::Request, String> {
        for (i, (id, _)) in self.questions.iter().enumerate() {
            if self.questions[..i].iter().any(|(earlier, _)| earlier == id) {
                return Err(format!("two questions have the id {id}"));
            }
        }
        clef::Request::new(
            clef::MODEL_NAME.into(),
            self.state.clone(),
            &self.questions,
            self.images.clone(),
        )
    }
}

/// The option that fits best.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub name: String,
    /// Its probability, from 0 to 1.
    pub confidence: f64,
    /// The probability of each option.
    pub probabilities: BTreeMap<String, f64>,
}

/// A place on a scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Score {
    /// From 0 for the first step to the number of steps minus one. It can be between two steps.
    pub score: f64,
    /// The probability of the likeliest step.
    pub confidence: f64,
    /// The probability of each step.
    pub probabilities: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
enum Answer {
    Noul(f64),
    Choice(Choice),
    Score(Score),
}

/// The answers to a [`Request`], under the ids of its questions.
#[derive(Clone, Debug, PartialEq)]
pub struct Reply {
    answers: BTreeMap<String, Answer>,
    /// Length of the request for the model.
    pub input_tokens: usize,
    /// How much of it was still known from earlier requests.
    pub cached_tokens: usize,
}
impl Reply {
    /// The probability of yes, from 0 to 1. `None` if there is no yes or no question with this id.
    pub fn noul(&self, id: &str) -> Option<f64> {
        match self.answers.get(id)? {
            Answer::Noul(yes) => Some(*yes),
            _ => None,
        }
    }

    pub fn choice(&self, id: &str) -> Option<&Choice> {
        match self.answers.get(id)? {
            Answer::Choice(choice) => Some(choice),
            _ => None,
        }
    }

    pub fn score(&self, id: &str) -> Option<&Score> {
        match self.answers.get(id)? {
            Answer::Score(score) => Some(score),
            _ => None,
        }
    }

    pub(crate) fn new(reply: &Value) -> Option<Self> {
        let answer = |a: &Value| {
            let number = |key: &str| a[key].as_f64();
            let probabilities = a["probabilities"].as_object();
            Some(match a["type"].as_str()? {
                "noul" => Answer::Noul(number("noul")?),
                "choice" => Answer::Choice(Choice {
                    name: a["choice"].as_str()?.to_owned(),
                    confidence: number("confidence")?,
                    probabilities: probabilities?
                        .iter()
                        .map(|(name, p)| Some((name.clone(), p.as_f64()?)))
                        .collect::<Option<_>>()?,
                }),
                "score" => Answer::Score(Score {
                    score: number("score")?,
                    confidence: number("confidence")?,
                    probabilities: (0..probabilities?.len())
                        .map(|step| a["probabilities"][step.to_string()].as_f64())
                        .collect::<Option<_>>()?,
                }),
                _ => return None,
            })
        };
        let tokens = |key: &str| usize::try_from(reply["usage"][key].as_u64()?).ok();
        Some(Self {
            answers: reply["answers"]
                .as_object()?
                .iter()
                .map(|(id, a)| Some((id.clone(), answer(a)?)))
                .collect::<Option<_>>()?,
            input_tokens: tokens("input_tokens")?,
            cached_tokens: tokens("cached_tokens")?,
        })
    }
}
