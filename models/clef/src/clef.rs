//! Cloudflare Clef decision models: a Qwen3.5 backbone plus a "joint schema head".
//!
//! A request is a `state` and a set of typed questions; the answer is a probability
//! for every allowed option, from one prefill. No tokens are generated.
//!
//! The backbone runs on the GPU as a Qwen3.5 model. The head's matrix math runs
//! there too (`clef_gpu`), following `joint_schema_model.py` of the release.

use std::{fmt, path::Path, sync::Arc};

use safetensors::{Dtype, SafeTensors};
use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

use crate::{
    Checkpoint, Decoder,
    clef_gpu::{Gpu, Run, Tensor},
    decoder::{Hidden, PromptSnapshot},
    vision::{ImageSpanKey, PromptMultimodal, decode_base64},
};

/// What clients and the menu bar app know the model by.
pub const MODEL_NAME: &str = "clef-flash";
const SYSTEM_PROMPT: &str = "Read the complete state and schema. Decide every field jointly. Each answer \
must be exactly one of that field's allowed options.";
const HEAD_CONFIG: &str = "joint_head_config.json";
const HEAD_WEIGHTS: &str = "joint_head.safetensors";
/// Prompt limit of the reference implementation.
pub(crate) const MAX_LENGTH: usize = 16_384;
const MAX_QUESTIONS: usize = 64;
const MAX_OPTIONS: usize = 1024;
const LN_EPS: f32 = 1e-5;

// --------------------------------------------------------------------------- request

/// A JSON object that keeps the order of its keys: questions are numbered in the
/// prompt in the order the caller wrote them.
#[derive(Debug, Default)]
struct Ordered(Vec<(String, Value)>);

impl<'de> Deserialize<'de> for Ordered {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Ordered;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object of questions keyed by id")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Ordered, A::Error> {
                let mut out: Vec<(String, Value)> = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, Value>()? {
                    match out.iter_mut().find(|(existing, _)| *existing == k) {
                        Some(slot) => slot.1 = v,
                        None => out.push((k, v)),
                    }
                }
                Ok(Ordered(out))
            }
        }
        deserializer.deserialize_map(V)
    }
}

#[derive(serde::Deserialize)]
struct RawRequest {
    model: Option<String>,
    #[serde(default, deserialize_with = "present")]
    state: Option<Value>,
    #[serde(default)]
    questions: Ordered,
    #[serde(default)]
    images: Vec<String>,
}

/// `"state": null` is a state; only a missing key is not.
fn present<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(d).map(Some)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Noul,
    Choice,
    Score,
}

#[derive(Debug)]
struct Question {
    id: String,
    kind: Kind,
    instructions: String,
    /// `(option id, description)` in the order they are scored.
    options: Vec<(String, Value)>,
}

#[derive(Debug)]
pub struct Request {
    model: String,
    state: Value,
    questions: Vec<Question>,
    /// Image files.
    pub images: Vec<Vec<u8>>,
}

impl Request {
    pub fn parse(body: &[u8]) -> Result<Self, String> {
        let raw: RawRequest =
            serde_json::from_slice(body).map_err(|e| format!("invalid request: {e}"))?;
        let (Some(model), Some(state)) = (raw.model, raw.state) else {
            return Err("model and state are required".into());
        };
        let images = raw.images.iter().map(|image| image_bytes(image));
        let images = images.collect::<Result<_, _>>()?;
        Self::new(model, state, &raw.questions.0, images)
    }

    pub fn new(
        model: String,
        state: Value,
        questions: &[(String, Value)],
        images: Vec<Vec<u8>>,
    ) -> Result<Self, String> {
        if questions.is_empty() {
            return Err("at least one question is required".into());
        }
        if questions.len() > MAX_QUESTIONS {
            return Err(format!("at most {MAX_QUESTIONS} questions per request"));
        }
        let questions = questions
            .iter()
            .map(|(id, q)| Question::parse(id.clone(), q))
            .collect::<Result<Vec<_>, _>>()?;
        if questions.iter().map(|q| q.options.len()).sum::<usize>() > MAX_OPTIONS {
            return Err(format!("at most {MAX_OPTIONS} options per request"));
        }
        Ok(Self {
            model,
            state,
            questions,
            images,
        })
    }
}

/// A data URL or bare base64. Nothing here reads files or fetches URLs, so a leading `/`
/// is base64 (every JPEG starts with `/9j/`), not a path.
fn image_bytes(image: &str) -> Result<Vec<u8>, String> {
    let image = image.trim();
    if ["file://", "http://", "https://"]
        .iter()
        .any(|scheme| image.starts_with(scheme))
    {
        return Err(
            "images must be base64 or a data:image/... URL; files and links are not read".into(),
        );
    }
    let payload = if image.starts_with("data:") {
        image
            .split_once(',')
            .ok_or("malformed data: image URL (missing comma separator)")?
            .1
    } else {
        image
    };
    decode_base64(payload)
}

impl Question {
    fn parse(id: String, q: &Value) -> Result<Self, String> {
        let kind = match q.get("type").and_then(Value::as_str) {
            Some("noul") => Kind::Noul,
            Some("choice") => Kind::Choice,
            Some("score") => Kind::Score,
            _ => return Err(format!("{id}: type must be noul, choice, or score")),
        };
        let instructions = match q.get("instructions") {
            None | Some(Value::Null) => id.clone(),
            Some(Value::String(s)) if s.is_empty() => id.clone(),
            Some(v) => render(v),
        };
        let criteria = q.get("criteria");
        let options = match kind {
            Kind::Noul => {
                let given = criteria.and_then(Value::as_object);
                [
                    ("true", "The proposition is true or the answer is yes."),
                    ("false", "The proposition is false or the answer is no."),
                ]
                .into_iter()
                .map(|(key, text)| {
                    let value = given
                        .and_then(|m| m.get(key))
                        .cloned()
                        .unwrap_or_else(|| text.into());
                    (key.to_owned(), value)
                })
                .collect()
            }
            Kind::Choice => criteria
                .and_then(Value::as_object)
                .map(|m| {
                    sorted(m)
                        .into_iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default(),
            Kind::Score => criteria
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .enumerate()
                        .map(|(i, v)| (i.to_string(), v.clone()))
                        .collect()
                })
                .unwrap_or_default(),
        };
        if options.is_empty() {
            return Err(format!(
                "{id}: criteria must be a non-empty {}",
                if kind == Kind::Score {
                    "array"
                } else {
                    "object"
                }
            ));
        }
        Ok(Self {
            id,
            kind,
            instructions,
            options,
        })
    }

    fn type_name(&self) -> &'static str {
        match self.kind {
            Kind::Noul => "noul",
            Kind::Choice => "choice",
            Kind::Score => "score",
        }
    }
}

/// Python's `json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=True)`;
/// strings are passed through. The prompt has to match the training one exactly.
fn render(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => {
            let mut out = String::new();
            write_json(other, &mut out);
            out
        }
    }
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Number(n) if n.is_f64() => out.push_str(&python_float(n.as_f64().unwrap_or(0.0))),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => write_object(map, out),
        other => out.push_str(&other.to_string()),
    }
}

/// In the order the model was trained with. serde_json has it too, unless another crate in the
/// program turns on its `preserve_order`.
fn sorted(map: &Map<String, Value>) -> Vec<(&String, &Value)> {
    let mut entries: Vec<_> = map.iter().collect();
    entries.sort_unstable_by_key(|&(key, _)| key);
    entries
}

fn write_object(map: &Map<String, Value>, out: &mut String) {
    out.push('{');
    for (i, (k, v)) in sorted(map).into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&Value::String(k.clone()).to_string());
        out.push(':');
        write_json(v, out);
    }
    out.push('}');
}

fn python_float(f: f64) -> String {
    let sci = format!("{f:e}");
    let Some((mantissa, exp)) = sci.split_once('e') else {
        return sci;
    };
    let exp: i32 = exp.parse().unwrap_or(0);
    if f != 0.0 && !(-4..16).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        return format!("{mantissa}e{sign}{:02}", exp.abs());
    }
    let fixed = f.to_string();
    if fixed.contains('.') {
        fixed
    } else {
        format!("{fixed}.0")
    }
}

// --------------------------------------------------------------------------- encoding

struct Spans {
    question: (usize, usize),
    options: Vec<(usize, usize)>,
}

/// The token ids of one request and where each question and option sits in them.
pub struct Encoded {
    pub ids: Vec<u32>,
    /// Where image placeholder tokens start (directly after the system prompt).
    pub media_offset: usize,
    /// One past the image placeholder block; `media_offset` without images.
    pub media_end: usize,
    /// One past the last token of the state: everything before it does not depend on the questions.
    pub state_end: usize,
    spans: Vec<Spans>,
}

/// `media` is the already tokenized image placeholder block (empty for text).
/// Unlike the reference server, an over-long state is an error, never silently cut.
pub fn encode(tokenizer: &Tokenizer, request: &Request, media: &[u32]) -> Result<Encoded, String> {
    let tok = |text: &str| -> Result<Vec<u32>, String> {
        tokenizer
            .encode_fast(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| format!("tokenizer: {e}"))
    };
    let mut schema = tok("\n\nSCHEMA FIELDS:\n")?;
    let mut spans = Vec::with_capacity(request.questions.len());
    for (index, q) in request.questions.iter().enumerate() {
        schema.extend(tok(&format!(
            "\nFIELD {}\nID: {}\nTYPE: {}\nINSTRUCTION: ",
            index + 1,
            q.id,
            q.type_name()
        ))?);
        let start = schema.len();
        schema.extend(tok(&q.instructions)?);
        let question = (start, schema.len());
        schema.extend(tok("\nALLOWED OPTIONS:\n")?);
        let mut options = Vec::with_capacity(q.options.len());
        for (oi, (id, description)) in q.options.iter().enumerate() {
            schema.extend(tok(&format!("OPTION {}: ", oi + 1))?);
            let start = schema.len();
            let mut semantics = Map::new();
            semantics.insert("option_id".into(), id.clone().into());
            if !description.is_null() {
                semantics.insert("description".into(), description.clone());
            }
            let mut text = String::new();
            write_object(&semantics, &mut text);
            schema.extend(tok(&text)?);
            options.push((start, schema.len()));
            schema.extend(tok("\n")?);
        }
        schema.extend(tok("END FIELD\n")?);
        if question.0 == question.1 {
            return Err(format!("{}: instructions produced no tokens", q.id));
        }
        spans.push(Spans { question, options });
    }

    let mut ids = tok(&format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"
    ))?;
    let media_offset = ids.len();
    ids.extend_from_slice(media);
    let media_end = ids.len();
    let suffix =
        tok("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:")?;
    let state = tok(&render(&request.state))?;
    let total = ids.len() + state.len() + schema.len() + suffix.len();
    if total > MAX_LENGTH {
        return Err(format!(
            "request needs {total} tokens; maximum is {MAX_LENGTH}"
        ));
    }
    ids.extend(state);
    let offset = ids.len();
    let state_end = offset;
    for s in &mut spans {
        s.question = (s.question.0 + offset, s.question.1 + offset);
        for o in &mut s.options {
            *o = (o.0 + offset, o.1 + offset);
        }
    }
    ids.extend(schema);
    ids.extend(suffix);
    Ok(Encoded {
        ids,
        media_offset,
        media_end,
        state_end,
        spans,
    })
}

// --------------------------------------------------------------------------- tensors

/// `weight` is `out x in`, as PyTorch stores it.
struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    fn apply(&self, run: &mut Run, x: &Tensor) -> Result<Tensor, String> {
        run.gemm(x, &self.weight, true, self.bias.as_ref())
    }
    fn outputs(&self) -> usize {
        self.weight.rows
    }
}

struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
}

impl LayerNorm {
    fn apply(&self, run: &mut Run, x: &Tensor) -> Result<Tensor, String> {
        run.layer_norm(x, &self.weight, &self.bias, LN_EPS)
    }
}

/// `torch.nn.MultiheadAttention`, batch size one, no mask.
struct Attention {
    in_weight: Tensor,
    in_bias: Tensor,
    out: Linear,
    heads: usize,
}

impl Attention {
    fn apply(
        &self,
        gpu: &Gpu,
        run: &mut Run,
        queries: &Tensor,
        memory: &Tensor,
    ) -> Result<Tensor, String> {
        // The checkpoint already stacks Q, K and V in that order. Project
        // shared inputs together and take strided views without repacking.
        let width = self.in_weight.cols;
        let project = |run: &mut Run, x: &Tensor, start, len| {
            let w = self.in_weight.slice_rows(start, len);
            let b = self.in_bias.slice_cols(start, len);
            run.gemm(x, &w, true, Some(&b))
        };
        let (q, kv) = if std::ptr::eq(queries, memory) {
            let qkv = project(run, queries, 0, 3 * width)?;
            (qkv.slice_cols(0, width), qkv.slice_cols(width, 2 * width))
        } else {
            (
                project(run, queries, 0, width)?,
                project(run, memory, width, 2 * width)?,
            )
        };
        let dim = width / self.heads;
        let out = gpu.zeros(q.rows, width)?;
        #[cfg(backend = "cuda")]
        if dim == 64 && kv.rows > 0 {
            run.attention64(&q, &kv, &out);
            return self.out.apply(run, &out);
        }
        let k = kv.slice_cols(0, width);
        let v = kv.slice_cols(width, width);
        for head in 0..self.heads {
            let off = head * dim;
            let scores = run.gemm(&q.slice_cols(off, dim), &k.slice_cols(off, dim), true, None)?;
            run.softmax(&scores, (dim as f32).sqrt().recip());
            run.gemm_into(
                &scores,
                &v.slice_cols(off, dim),
                false,
                None,
                &out.slice_cols(off, dim),
            );
        }
        self.out.apply(run, &out)
    }
}

struct EvidenceLayer {
    query_norm: LayerNorm,
    memory_norm: LayerNorm,
    attention: Attention,
    ff_norm: LayerNorm,
    ff1: Linear,
    ff2: Linear,
}

impl EvidenceLayer {
    /// Updates `queries` in place.
    fn apply(
        &self,
        gpu: &Gpu,
        run: &mut Run,
        queries: &Tensor,
        memory: &Tensor,
    ) -> Result<(), String> {
        let normed = self.query_norm.apply(run, queries)?;
        let memory = self.memory_norm.apply(run, memory)?;
        let routed = self.attention.apply(gpu, run, &normed, &memory)?;
        run.add(queries, &routed);
        let normed = self.ff_norm.apply(run, queries)?;
        let hidden = self.ff1.apply(run, &normed)?;
        run.gelu(&hidden);
        let ff = self.ff2.apply(run, &hidden)?;
        run.add(queries, &ff);
        Ok(())
    }
}

/// `torch.nn.TransformerDecoderLayer(norm_first=True, activation="gelu")`.
struct DecoderLayer {
    self_attn: Attention,
    cross_attn: Attention,
    linear1: Linear,
    linear2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
}

impl DecoderLayer {
    /// Updates `x` in place.
    fn apply(&self, gpu: &Gpu, run: &mut Run, x: &Tensor, memory: &Tensor) -> Result<(), String> {
        let h = self.norm1.apply(run, x)?;
        let own = self.self_attn.apply(gpu, run, &h, &h)?;
        run.add(x, &own);
        let h = self.norm2.apply(run, x)?;
        let cross = self.cross_attn.apply(gpu, run, &h, memory)?;
        run.add(x, &cross);
        let h = self.norm3.apply(run, x)?;
        let hidden = self.linear1.apply(run, &h)?;
        run.gelu(&hidden);
        let ff = self.linear2.apply(run, &hidden)?;
        run.add(x, &ff);
        Ok(())
    }
}

// --------------------------------------------------------------------------- loading

#[derive(serde::Deserialize)]
struct HeadConfig {
    hidden_size: usize,
    width: usize,
    routing_layers: usize,
    layers: usize,
    heads: usize,
    feedforward: usize,
}

struct Weights<'a> {
    file: SafeTensors<'a>,
    gpu: Gpu,
}

impl Weights<'_> {
    /// The bytes of a tensor; every one of the head is BF16.
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<&[u8], String> {
        let t = self
            .file
            .tensor(name)
            .map_err(|e| format!("{HEAD_WEIGHTS}: {name}: {e}"))?;
        if t.shape() != shape || t.dtype() != Dtype::BF16 {
            return Err(format!(
                "{HEAD_WEIGHTS}: {name}: {:?} {:?}, expected BF16 {shape:?}",
                t.dtype(),
                t.shape()
            ));
        }
        Ok(t.data())
    }
    fn matrix(
        &self,
        name: &str,
        shape: &[usize],
        rows: usize,
        cols: usize,
    ) -> Result<Tensor, String> {
        self.gpu.weights(rows, cols, self.tensor(name, shape)?)
    }
    fn mat(&self, name: &str, rows: usize, cols: usize) -> Result<Tensor, String> {
        self.matrix(name, &[rows, cols], rows, cols)
    }
    fn vector(&self, name: &str, width: usize) -> Result<Tensor, String> {
        self.matrix(name, &[width], 1, width)
    }
    fn linear(
        &self,
        name: &str,
        inputs: usize,
        outputs: usize,
        bias: bool,
    ) -> Result<Linear, String> {
        Ok(Linear {
            weight: self.mat(&format!("{name}.weight"), outputs, inputs)?,
            bias: bias
                .then(|| self.vector(&format!("{name}.bias"), outputs))
                .transpose()?,
        })
    }
    fn norm(&self, name: &str, width: usize) -> Result<LayerNorm, String> {
        Ok(LayerNorm {
            weight: self.vector(&format!("{name}.weight"), width)?,
            bias: self.vector(&format!("{name}.bias"), width)?,
        })
    }
    fn attention(&self, name: &str, width: usize, heads: usize) -> Result<Attention, String> {
        Ok(Attention {
            in_weight: self.mat(&format!("{name}.in_proj_weight"), 3 * width, width)?,
            in_bias: self.vector(&format!("{name}.in_proj_bias"), 3 * width)?,
            out: self.linear(&format!("{name}.out_proj"), width, width, true)?,
            heads,
        })
    }
    fn scalar(&self, name: &str) -> Result<f32, String> {
        match self.tensor(name, &[])? {
            &[a, b] => Ok(half::bf16::from_le_bytes([a, b]).to_f32()),
            _ => Err(format!("{HEAD_WEIGHTS}: {name}: not a scalar")),
        }
    }
}

pub struct JointHead {
    gpu: Gpu,
    pub hidden_size: usize,
    hidden_norm: LayerNorm,
    memory_projection: Linear,
    question_projection: Linear,
    option_question_projection: Linear,
    global_projection: Linear,
    option_context_projection: Linear,
    option_lexical_projection: Linear,
    type_embedding: Tensor,
    evidence: Vec<EvidenceLayer>,
    option_summary_norm: LayerNorm,
    layers: Vec<DecoderLayer>,
    field_norm: LayerNorm,
    option_norm: LayerNorm,
    scorer1: Linear,
    scorer2: Linear,
    prior_logit_scale: f32,
    joint_logit_scale: f32,
    residual_gate: f32,
}

impl JointHead {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let config = std::fs::read(model_dir.join(HEAD_CONFIG))
            .map_err(|e| format!("{HEAD_CONFIG}: {e}"))?;
        let c: HeadConfig =
            serde_json::from_slice(&config).map_err(|e| format!("{HEAD_CONFIG}: {e}"))?;
        if c.heads == 0
            || c.width == 0
            || !c.width.is_multiple_of(c.heads)
            || c.layers > 64
            || c.routing_layers > 64
        {
            return Err(format!(
                "{HEAD_CONFIG}: invalid width, heads or layer counts"
            ));
        }
        let bytes = std::fs::read(model_dir.join(HEAD_WEIGHTS))
            .map_err(|e| format!("{HEAD_WEIGHTS}: {e}"))?;
        let gpu = Gpu::new()?;
        let file = SafeTensors::deserialize(&bytes).map_err(|e| format!("{HEAD_WEIGHTS}: {e}"))?;
        let w = Weights {
            file,
            gpu: gpu.clone(),
        };
        let (h, d, ff) = (c.hidden_size, c.width, c.feedforward);
        let projection = |name: &str| w.linear(name, h, d, false);
        Ok(Self {
            gpu,
            hidden_size: h,
            hidden_norm: w.norm("hidden_norm", h)?,
            memory_projection: projection("memory_projection")?,
            question_projection: projection("question_projection")?,
            option_question_projection: projection("option_question_projection")?,
            global_projection: projection("global_projection")?,
            option_context_projection: projection("option_context_projection")?,
            option_lexical_projection: projection("option_lexical_projection")?,
            type_embedding: w.mat("type_embedding.weight", 3, d)?,
            evidence: (0..c.routing_layers)
                .map(|i| {
                    let p = format!("evidence_layers.{i}");
                    Ok(EvidenceLayer {
                        query_norm: w.norm(&format!("{p}.query_norm"), d)?,
                        memory_norm: w.norm(&format!("{p}.memory_norm"), d)?,
                        attention: w.attention(&format!("{p}.attention"), d, c.heads)?,
                        ff_norm: w.norm(&format!("{p}.feedforward_norm"), d)?,
                        ff1: w.linear(&format!("{p}.feedforward.0"), d, ff, true)?,
                        ff2: w.linear(&format!("{p}.feedforward.3"), ff, d, true)?,
                    })
                })
                .collect::<Result<_, String>>()?,
            option_summary_norm: w.norm("option_summary_norm", d)?,
            layers: (0..c.layers)
                .map(|i| {
                    let p = format!("layers.{i}");
                    Ok(DecoderLayer {
                        self_attn: w.attention(&format!("{p}.self_attn"), d, c.heads)?,
                        cross_attn: w.attention(&format!("{p}.multihead_attn"), d, c.heads)?,
                        linear1: w.linear(&format!("{p}.linear1"), d, ff, true)?,
                        linear2: w.linear(&format!("{p}.linear2"), ff, d, true)?,
                        norm1: w.norm(&format!("{p}.norm1"), d)?,
                        norm2: w.norm(&format!("{p}.norm2"), d)?,
                        norm3: w.norm(&format!("{p}.norm3"), d)?,
                    })
                })
                .collect::<Result<_, String>>()?,
            field_norm: w.norm("field_norm", d)?,
            option_norm: w.norm("option_norm", d)?,
            scorer1: w.linear("residual_scorer.0", d * 4, d, true)?,
            scorer2: w.linear("residual_scorer.3", d, 1, true)?,
            prior_logit_scale: w.scalar("prior_logit_scale")?,
            joint_logit_scale: w.scalar("joint_logit_scale")?,
            residual_gate: w.scalar("residual_gate")?,
        })
    }

    #[cfg(backend = "cuda")]
    fn upload(&self, hidden: &Hidden) -> Result<Tensor, String> {
        if self.hidden_size == 0
            || hidden.len() == 0
            || !hidden.len().is_multiple_of(self.hidden_size)
        {
            return Err("backbone hidden states do not match the head".into());
        }
        // They are on the GPU already.
        Ok(Tensor::of_states(hidden, self.hidden_size))
    }

    #[cfg(not(backend = "cuda"))]
    fn upload(&self, hidden: &[f32]) -> Result<Tensor, String> {
        if self.hidden_size == 0
            || hidden.is_empty()
            || !hidden.len().is_multiple_of(self.hidden_size)
        {
            return Err("backbone hidden states do not match the head".into());
        }
        self.gpu
            .floats(hidden.len() / self.hidden_size, self.hidden_size, hidden)
    }

    /// What the head keeps of backbone rows it will only attend over: their projection,
    /// `width` values per token instead of `hidden_size`, after those of `earlier`.
    fn remember(&self, earlier: Option<&Tensor>, hidden: Hidden) -> Result<Tensor, String> {
        let raw = self.upload(&hidden)?;
        let skip = earlier.map_or(0, |m| m.rows);
        let memory = self
            .gpu
            .zeros(skip + raw.rows, self.memory_projection.outputs())?;
        if let Some(earlier) = earlier {
            memory.copy_from(earlier)?;
        }
        let mut run = self.gpu.run()?;
        let h = self.hidden_norm.apply(&mut run, &raw)?;
        let new = memory.slice_rows(skip, raw.rows);
        run.gemm_into(&h, &self.memory_projection.weight, true, None, &new);
        run.finish()?;
        Ok(memory)
    }

    /// `earlier` is [`Self::remember`] of the first rows, `hidden` the raw states of the rest,
    /// which must cover every question and option. Also returns what [`Self::remember`] would of
    /// all of them.
    fn score(
        &self,
        encoded: &Encoded,
        request: &Request,
        earlier: Option<&Tensor>,
        hidden: Hidden,
        mut output_row: impl FnMut(u32) -> Result<Vec<f32>, String>,
    ) -> Result<(Vec<Vec<f32>>, Tensor), String> {
        let (len, skip) = (encoded.ids.len(), earlier.map_or(0, |m| m.rows));
        if skip >= len || hidden.len() != (len - skip) * self.hidden_size {
            return Err("backbone hidden states do not match the head".into());
        }
        if encoded
            .spans
            .iter()
            .any(|s| s.question.0 < skip || s.options.iter().any(|o| o.0 < skip))
        {
            return Err("questions must follow the remembered rows".into());
        }
        let width = self.memory_projection.outputs();
        let raw = self.upload(&hidden)?;
        let memory = self.gpu.zeros(len, width)?;
        if let Some(earlier) = earlier {
            memory.copy_from(earlier)?;
        }
        // Spans are prompt positions; rows of `h` start at `skip`.
        let local = |(start, end): (usize, usize)| (start - skip, end - skip);

        // Questions come first, followed by contiguous groups of options.
        // Keep the same option order for projections, scoring and readback.
        let count = encoded.spans.len();
        let total: usize = encoded.spans.iter().map(|s| s.options.len()).sum();
        let mut spans = Vec::with_capacity(count + total);
        spans.extend(encoded.spans.iter().map(|s| local(s.question)));
        let mut groups = Vec::with_capacity(count);
        let mut words = vec![0.0f32; total * self.hidden_size];
        for field in &encoded.spans {
            groups.push((spans.len() - count, field.options.len()));
            for &(start, end) in &field.options {
                let offset = (spans.len() - count) * self.hidden_size;
                let dst = &mut words[offset..offset + self.hidden_size];
                for &id in &encoded.ids[start..end] {
                    let row = output_row(id)?;
                    if row.len() != self.hidden_size {
                        return Err("output embedding width does not match the head".into());
                    }
                    for (o, v) in dst.iter_mut().zip(&row) {
                        *o += v / (end - start) as f32;
                    }
                }
                spans.push(local((start, end)));
            }
        }
        let lexical = self.gpu.floats(total, self.hidden_size, &words)?;
        drop(words);
        let summaries = self.gpu.zeros(count, width)?;

        // Everything from here to `finish` is one command buffer.
        let gpu = &self.gpu;
        let mut run = gpu.run()?;
        let h = self.hidden_norm.apply(&mut run, &raw)?;
        let tail = memory.slice_rows(skip, len - skip);
        run.gemm_into(&h, &self.memory_projection.weight, true, None, &tail);
        let global = h.row(len - skip - 1);
        let global_field = self.global_projection.apply(&mut run, &global)?;

        let vectors = run.span_means(&h, &spans)?;
        let question_vectors = vectors.slice_rows(0, count);
        let context = vectors.slice_rows(count, total);
        let routed = self.option_context_projection.apply(&mut run, &context)?;
        let words = self.option_lexical_projection.apply(&mut run, &lexical)?;
        run.add(&routed, &words);
        let questions = self
            .option_question_projection
            .apply(&mut run, &question_vectors)?;
        for (i, &(start, rows)) in groups.iter().enumerate() {
            run.add(&routed.slice_rows(start, rows), &questions.row(i));
        }
        for layer in &self.evidence {
            layer.apply(gpu, &mut run, &routed, &memory)?;
        }

        let base = self
            .question_projection
            .apply(&mut run, &question_vectors)?;
        for (i, &(start, rows)) in groups.iter().enumerate() {
            let options = routed.slice_rows(start, rows);
            let weights = run.gemm(&base.row(i), &options, true, None)?;
            run.softmax(&weights, (width as f32).sqrt().recip());
            run.gemm_into(&weights, &options, false, None, &summaries.row(i));
        }
        let fields = self.option_summary_norm.apply(&mut run, &summaries)?;
        run.add(&fields, &base);
        run.add(&fields, &global_field);
        for (i, q) in request.questions.iter().enumerate() {
            let kind = match q.kind {
                Kind::Noul => 0,
                Kind::Choice => 1,
                Kind::Score => 2,
            };
            run.add(&fields.row(i), &self.type_embedding.row(kind));
        }
        for layer in &self.layers {
            layer.apply(gpu, &mut run, &fields, &memory)?;
        }
        let fields = self.field_norm.apply(&mut run, &fields)?;

        let scales = [
            self.prior_logit_scale.min(100.0f32.ln()).exp(),
            self.joint_logit_scale.min(100.0f32.ln()).exp(),
            1.0 / (1.0 + (-self.residual_gate).exp()),
        ];
        let options = self.option_norm.apply(&mut run, &routed)?;
        let features = gpu.zeros(total, width * 4)?;
        for (i, &(start, rows)) in groups.iter().enumerate() {
            run.features_into(
                &fields.row(i),
                &options.slice_rows(start, rows),
                &features.slice_rows(start, rows),
            );
        }
        let hidden = self.scorer1.apply(&mut run, &features)?;
        run.gelu(&hidden);
        let residual = self.scorer2.apply(&mut run, &hidden)?;
        let logits = gpu.zeros(total, 1)?;
        for (i, &(start, rows)) in groups.iter().enumerate() {
            run.logits_into(
                &lexical.slice_rows(start, rows),
                &question_vectors.row(i),
                &global,
                &fields.row(i),
                &options.slice_rows(start, rows),
                &residual.slice_rows(start, rows),
                scales,
                &logits.slice_rows(start, rows),
            );
        }
        run.finish()?;
        let scores = logits.read()?;
        let scores = groups
            .into_iter()
            .map(|(start, rows)| scores[start..start + rows].to_vec())
            .collect();
        Ok((scores, memory))
    }
}

// --------------------------------------------------------------------------- decision

/// The last state tokens kept back from the memo: text appended to a state can change how
/// its old end is split into tokens.
const HELD_BACK: usize = 4;

/// A long state is also kept at this many places on the way, so that a change in the middle
/// of it rereads only what follows. Each costs a copy of the recurrent states, about 50 MB.
const STOPS: usize = 4;
/// Places in a state are multiples of what the backbone reads in one pass.
const STOP: usize = 512;
/// Raw backbone states are held for at most about this many state tokens at a time.
const AT_ONCE: usize = 4 * STOP;

/// What was read for the last request, kept so that the next one reads only what differs:
/// more questions about the same images and state, the same state changed from some point on,
/// another state about the same images, or, always, the system prompt.
pub struct Memo<'a> {
    decoder: Decoder<'a>,
    /// Content and place of each image; placeholder tokens alone do not tell images apart.
    images: Vec<ImageSpanKey>,
    /// Prompt tokens up to [`HELD_BACK`] before the end of the state.
    prefix: Vec<u32>,
    /// Where the decoder can be rewound to, shortest first: after the system prompt, after the
    /// images, at up to [`STOPS`] places in the state, and after `prefix`.
    points: Vec<PromptSnapshot>,
    /// [`JointHead::remember`] of the rows of `prefix`.
    memory: Option<Tensor>,
}

/// Run the backbone once and score every option, reusing and replacing `memo`.
pub fn decide<'a>(
    head: &JointHead,
    checkpoint: &'a Checkpoint,
    request: &Request,
    encoded: &Encoded,
    multimodal: Option<Arc<PromptMultimodal>>,
    memo: &mut Option<Memo<'a>>,
) -> Result<Value, String> {
    let images = multimodal.as_ref().map(|m| m.keys()).unwrap_or_default();
    // Text after the images cannot change their tokens, so they are never held back.
    let keep = encoded
        .state_end
        .saturating_sub(HELD_BACK)
        .max(encoded.media_end);
    let prefix = &encoded.ids[..keep];
    // Anything that fails from here on leaves no memo behind.
    let reused = memo.take().and_then(|mut m| {
        // The longest point up to which both prompts agree. Reading on from it overwrites
        // what the decoder had after it, so the later points go.
        let same_images = m.images == images;
        let at = m.points.iter().rposition(|p| {
            (same_images || p.pos <= encoded.media_offset)
                && prefix.get(..p.pos) == m.prefix.get(..p.pos)
        })?;
        m.points.truncate(at + 1);
        let point = m.points.last()?;
        let cached = point.pos;
        if !m.decoder.restore_prompt_snapshot(point) {
            return None;
        }
        let memory = m.memory.map(|rows| rows.slice_rows(0, cached));
        Some((m.decoder, m.points, memory, cached))
    });
    let (mut decoder, mut points, mut memory, cached) = match reused {
        Some(reused) => reused,
        None => (checkpoint.decoder()?, Vec::new(), None, 0),
    };
    decoder.set_multimodal(multimodal);

    let mut read = cached;
    let apart = STOP * keep.div_ceil(STOP * (STOPS + 1));
    let fixed = [encoded.media_offset, encoded.media_end];
    let mut ends: Vec<_> = (apart..keep)
        .step_by(apart)
        .filter(|&at| at > encoded.media_end)
        .chain(fixed)
        .chain([keep])
        .collect();
    ends.sort_unstable();
    ends.dedup();
    ends.retain(|&end| end > cached);
    // The end of a long state is read together with the questions, the rest before them.
    while keep - read > AT_ONCE {
        let (rows, taken) = decoder.hidden_states(&prefix[read..read + AT_ONCE], &ends)?;
        memory = Some(head.remember(memory.as_ref(), rows)?);
        points.extend(taken);
        read += AT_ONCE;
    }
    let (hidden, taken) = decoder.hidden_states(&encoded.ids[read..], &ends)?;
    points.extend(taken);
    points.retain(|p| p.pos == keep || fixed.contains(&p.pos) || p.pos.is_multiple_of(apart));
    let (logits, memory) = head.score(encoded, request, memory.as_ref(), hidden, |t| {
        decoder.output_row(t)
    })?;
    let answer = response(request, encoded, logits, cached)?;
    // The image features are in the decoder's state by now.
    decoder.set_multimodal(None);
    *memo = (!points.is_empty()).then(|| Memo {
        decoder,
        images,
        prefix: prefix.to_vec(),
        points,
        memory: Some(memory.slice_rows(0, keep)),
    });
    Ok(answer)
}

// --------------------------------------------------------------------------- response

/// Over the few logits of one question, for the response.
fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

fn round4(v: f32) -> f64 {
    (f64::from(v) * 10_000.0).round() / 10_000.0
}

/// The Jev/SystemOne `/v1/systemone` response body.
fn response(
    request: &Request,
    encoded: &Encoded,
    logits: Vec<Vec<f32>>,
    cached_tokens: usize,
) -> Result<Value, String> {
    let mut answers = Map::new();
    for (q, mut p) in request.questions.iter().zip(logits) {
        softmax(&mut p);
        if p.iter().any(|v| !v.is_finite()) {
            return Err("non-finite logit in the decision head".into());
        }
        let best = (1..p.len()).fold(0, |best, i| if p[i] > p[best] { i } else { best });
        let probabilities: Map<String, Value> = q
            .options
            .iter()
            .zip(&p)
            .map(|((id, _), &v)| (id.clone(), round4(v).into()))
            .collect();
        let answer = match q.kind {
            Kind::Noul => json!({"type": "noul", "noul": round4(p[0])}),
            Kind::Choice => json!({
                "type": "choice",
                "choice": q.options[best].0,
                "confidence": round4(p[best]),
                "probabilities": probabilities,
            }),
            Kind::Score => {
                let score: f32 = p.iter().enumerate().map(|(i, v)| i as f32 * v).sum();
                let legend: Map<String, Value> = q
                    .options
                    .iter()
                    .map(|(id, d)| (id.clone(), d.clone()))
                    .collect();
                json!({
                    "type": "score",
                    "score": round4(score),
                    "confidence": round4(p[best]),
                    "legend": legend,
                    "probabilities": probabilities,
                })
            }
        };
        answers.insert(q.id.clone(), answer);
    }
    Ok(json!({
        "model": request.model,
        "answers": answers,
        "usage": {"input_tokens": encoded.ids.len(), "output_tokens": 0, "cached_tokens": cached_tokens},
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_like_python_json_dumps() {
        let v: Value = serde_json::from_str(
            r#"{"b": [1, 1250.0, 1e-7, 1e16, -0.5, 100000.0, true, null], "a": "đ \"x\"\n"}"#,
        )
        .unwrap();
        assert_eq!(
            render(&v),
            "{\"a\":\"đ \\\"x\\\"\\n\",\"b\":[1,1250.0,1e-07,1e+16,-0.5,100000.0,true,null]}"
        );
        assert_eq!(render(&Value::String("as is".into())), "as is");
    }

    #[test]
    fn keeps_question_order_and_orders_options_like_the_reference() {
        let r = Request::parse(
            br#"{"model":"m","state":null,"questions":{
                "z":{"type":"choice","criteria":{"b":"B","a":"A"}},
                "a":{"type":"noul","instructions":""},
                "s":{"type":"score","criteria":["low","high"]}}}"#,
        )
        .unwrap();
        let ids: Vec<_> = r.questions.iter().map(|q| q.id.as_str()).collect();
        assert_eq!(ids, ["z", "a", "s"]);
        let options = |i: usize| {
            r.questions[i]
                .options
                .iter()
                .map(|o| o.0.as_str())
                .collect::<Vec<_>>()
        };
        assert_eq!(options(0), ["a", "b"]);
        assert_eq!(options(1), ["true", "false"]);
        assert_eq!(options(2), ["0", "1"]);
        assert_eq!(r.questions[1].instructions, "a");
    }

    #[test]
    fn rejects_bad_requests() {
        for body in [
            r#"{"state":1,"questions":{"q":{"type":"noul"}}}"#,
            r#"{"model":"m","questions":{"q":{"type":"noul"}}}"#,
            r#"{"model":"m","state":1,"questions":{}}"#,
            r#"{"model":"m","state":1,"questions":{"q":{"type":"yes"}}}"#,
            r#"{"model":"m","state":1,"questions":{"q":{"type":"choice"}}}"#,
            r#"{"model":"m","state":1,"questions":{"q":{"type":"score","criteria":[]}}}"#,
        ] {
            assert!(Request::parse(body.as_bytes()).is_err(), "{body}");
        }
    }
}
