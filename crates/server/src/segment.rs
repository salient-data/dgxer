//! Segment-wise encoding of a rendered Qwen3.8 chat prompt: the control tokens the chat template emits become
//! their special ids, and the text of the request (user, system and tool-result text, tool definitions) is
//! encoded as plain text (assistant messages, the model's own earlier output, are left to the template), so a literal `<|im_start|>` or `<think>` a user typed is not a live
//! control token.
//!
//! The template is rendered by a template engine that knows nothing about tokens, so the request's strings are
//! marked before it renders and the rendered text is cut at the marks afterwards. A string that holds a control
//! token's spelling is wrapped as `OPEN core CLOSE` (leading and trailing whitespace stay outside, where the
//! template's own trimming reaches it), and each spelling inside the core is replaced by `PH index PH_END`, so the
//! template does not act on it either (the template splits an assistant message at a literal `</think>`; inside a
//! marked string it is text). A string with no control spelling is left alone, so a request without any renders
//! and encodes exactly as it did before.

use serde_json::Value as Json;

use crate::tokenizer::Tokenizer;

/// The marks for one request and the control-token spellings they stand for.
pub struct Masker {
    open: char,
    close: char,
    ph: char,
    ph_end: char,
    controls: Vec<String>,
    re: regex::Regex,
}

impl Masker {
    /// A masker for `inputs` (the messages and tools about to be rendered), or `None` when no string in them holds
    /// a control spelling and nothing needs marking. `controls` are the tokenizer's added-token spellings.
    pub fn new(controls: &[String], inputs: &[&Json]) -> Option<Self> {
        let mut controls: Vec<String> = controls.iter().filter(|c| !c.trim().is_empty()).cloned().collect();
        controls.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        controls.dedup();
        if controls.is_empty() {
            return None;
        }
        let re = regex::Regex::new(&controls.iter().map(|c| regex::escape(c)).collect::<Vec<_>>().join("|")).ok()?;
        if !inputs.iter().any(|j| has_control(j, &re)) {
            return None;
        }
        // Four consecutive private-use characters that no input string holds.
        let all: String = inputs.iter().map(|j| j.to_string()).collect();
        let base = (0xE000u32..0xF8FC).step_by(4).find(|b| (0..4).all(|k| !all.contains(char::from_u32(b + k).unwrap())))?;
        let ch = |k: u32| char::from_u32(base + k).unwrap();
        Some(Self { open: ch(0), close: ch(1), ph: ch(2), ph_end: ch(3), controls, re })
    }

    /// `v` with every string that holds a control spelling marked. Object keys are left as they are.
    pub fn mask(&self, v: &Json) -> Json {
        match v {
            Json::String(s) => Json::String(self.mask_str(s)),
            Json::Array(a) => Json::Array(a.iter().map(|x| self.mask(x)).collect()),
            Json::Object(o) => Json::Object(o.iter().map(|(k, x)| (k.clone(), self.mask(x))).collect()),
            other => other.clone(),
        }
    }

    /// [`mask`](Self::mask) of a message list, except that assistant messages are left as sent: they are the
    /// model's own earlier output, and the template must still see a literal `</think>` in them.
    pub fn mask_messages(&self, msgs: &Json) -> Json {
        match msgs {
            Json::Array(a) => Json::Array(a.iter().map(|m| if is_assistant(m) { m.clone() } else { self.mask(m) }).collect()),
            other => self.mask(other),
        }
    }

    fn mask_str(&self, s: &str) -> String {
        if !self.re.is_match(s) {
            return s.to_string();
        }
        let core = s.trim();
        let start = s.len() - s.trim_start().len();
        let end = start + core.len();
        let mut out = String::with_capacity(s.len() + 16);
        out.push_str(&s[..start]);
        out.push(self.open);
        let mut at = 0;
        for m in self.re.find_iter(core) {
            out.push_str(&core[at..m.start()]);
            let idx = self.controls.iter().position(|c| c == m.as_str()).unwrap();
            out.push(self.ph);
            out.push_str(&idx.to_string());
            out.push(self.ph_end);
            at = m.end();
        }
        out.push_str(&core[at..]);
        out.push(self.close);
        out.push_str(&s[end..]);
        out
    }

    /// `run` with each placeholder replaced by the spelling it stands for.
    fn unmask_run(&self, run: &str) -> String {
        let mut out = String::with_capacity(run.len());
        let mut rest = run;
        while let Some(i) = rest.find(self.ph) {
            out.push_str(&rest[..i]);
            let after = &rest[i + self.ph.len_utf8()..];
            let Some(j) = after.find(self.ph_end) else {
                out.push_str(after);
                return out;
            };
            match after[..j].parse::<usize>().ok().and_then(|n| self.controls.get(n)) {
                Some(c) => out.push_str(c),
                None => out.push_str(&after[..j]),
            }
            rest = &after[j + self.ph_end.len_utf8()..];
        }
        out.push_str(rest);
        out
    }

    /// The rendered `text` cut into `(is_request_text, text)` pieces. The marks are removed; the request text is
    /// restored to its original spellings.
    pub fn split(&self, text: &str) -> Vec<(bool, String)> {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some(i) = rest.find(self.open) {
            if i > 0 {
                out.push((false, rest[..i].to_string()));
            }
            let after = &rest[i + self.open.len_utf8()..];
            let (run, tail) = match after.find(self.close) {
                Some(j) => (&after[..j], &after[j + self.close.len_utf8()..]),
                None => (after, ""),
            };
            if !run.is_empty() {
                out.push((true, self.unmask_run(run)));
            }
            rest = tail;
        }
        if !rest.is_empty() {
            out.push((false, rest.to_string()));
        }
        out
    }
}

fn is_assistant(m: &Json) -> bool {
    m.get("role").and_then(Json::as_str) == Some("assistant")
}

/// `msgs` without its assistant messages: the part of a message list that [`Masker::mask_messages`] marks.
pub fn non_assistant(msgs: &Json) -> Json {
    match msgs {
        Json::Array(a) => Json::Array(a.iter().filter(|m| !is_assistant(m)).cloned().collect()),
        other => other.clone(),
    }
}

fn has_control(v: &Json, re: &regex::Regex) -> bool {
    match v {
        Json::String(s) => re.is_match(s),
        Json::Array(a) => a.iter().any(|x| has_control(x, re)),
        Json::Object(o) => o.values().any(|x| has_control(x, re)),
        _ => false,
    }
}

impl Tokenizer {
    /// [`encode`](Self::encode) of a prompt rendered from marked input ([`Masker`]): the template's own text is
    /// encoded with control tokens recognized, each marked string on its own as plain text.
    pub fn encode_masked(&self, text: &str, mask: &Masker) -> anyhow::Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 1);
        for (plain, piece) in mask.split(text) {
            if plain {
                ids.extend(self.encode_plain(&piece)?);
            } else {
                ids.extend(self.encode(&piece));
            }
        }
        Ok(ids)
    }
}
