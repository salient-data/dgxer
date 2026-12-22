//! Segment-wise encoding of a rendered Qwen3.8 chat prompt: the control tokens the chat template emits become
//! their special ids, and the text of the request (every message, tool calls and tool definitions) is encoded as plain
//! text, so a literal `<|im_start|>` or `<think>` in it is not a live control token. One exception: an assistant
//! message without a reasoning field may hold its think block inline, whose tags stay live ([`Masker::mask_messages`]).
//!
//! The template is rendered by a template engine that knows nothing about tokens, so the request's strings are
//! marked before it renders and the rendered text is cut at the marks afterwards. A string that holds a control
//! token's spelling is wrapped as `OPEN core CLOSE` (leading and trailing whitespace stay outside, where the
//! template's own trimming reaches it), and each spelling inside the core is replaced by `PH index PH_END`, so the
//! template does not act on it either. A string with no control spelling is left alone, so a request without any renders
//! and encodes exactly as it did before.

use serde_json::Value as Json;

use crate::tokenizer::Tokenizer;

const THINK: &str = "<think>";
const THINK_END: &str = "</think>";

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

    /// `v` with every string that holds a control spelling marked. Object keys are left as they are: for messages,
    /// whose keys the template reads and never prints. The keys it prints are those of tool definitions
    /// ([`mask_tools`](Self::mask_tools)) and of tool-call arguments ([`mask_messages`](Self::mask_messages)).
    pub fn mask(&self, v: &Json) -> Json {
        self.mask_value(v, false)
    }

    /// [`mask`](Self::mask) of the tool definitions, their keys included: the template prints a definition as JSON, so
    /// the name of a parameter is text of the request. No key that the template reads holds a control spelling.
    pub fn mask_tools(&self, tools: &Json) -> Json {
        self.mask_value(tools, true)
    }

    fn mask_value(&self, v: &Json, keys: bool) -> Json {
        match v {
            Json::String(s) => Json::String(self.mask_str(s)),
            Json::Array(a) => Json::Array(a.iter().map(|x| self.mask_value(x, keys)).collect()),
            Json::Object(o) => {
                Json::Object(o.iter().map(|(k, x)| (if keys { self.mask_str(k) } else { k.clone() }, self.mask_value(x, keys))).collect())
            }
            other => other.clone(),
        }
    }

    /// [`mask`](Self::mask) of a message list. In an assistant message also the names of tool-call arguments are
    /// marked (the template prints them), and an inline think block keeps its tags: the template prints the content as
    /// it is, so a client that sends the model's thinking back inside the content, without a reasoning field, needs
    /// them as control tokens. There a leading `<think>` and the first `</think>` stay as sent, and the text around
    /// them is marked like any other. With a reasoning field the content holds no think block: all of it is text.
    pub fn mask_messages(&self, msgs: &Json) -> Json {
        match msgs {
            Json::Array(a) => Json::Array(a.iter().map(|m| if is_assistant(m) { self.mask_assistant(m) } else { self.mask(m) }).collect()),
            other => self.mask(other),
        }
    }

    fn mask_assistant(&self, m: &Json) -> Json {
        let Json::Object(o) = m else { return self.mask(m) };
        let inline = !o.get("reasoning_content").and_then(Json::as_str).is_some_and(|r| !r.trim().is_empty());
        let field = |k: &str, v: &Json| match (k, v) {
            ("content", Json::String(s)) if inline => Json::String(self.mask_around_think(s)),
            // The template prints the parts one after the other: a think block is in the first.
            ("content", Json::Array(parts)) if inline => Json::Array(
                parts
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let mut out = self.mask(p);
                        if let (0, Some(t)) = (i, p.get("text").and_then(Json::as_str)) {
                            out["text"] = Json::String(self.mask_around_think(t));
                        }
                        out
                    })
                    .collect(),
            ),
            ("tool_calls", Json::Array(calls)) => Json::Array(calls.iter().map(|c| self.mask_call(c)).collect()),
            _ => self.mask(v),
        };
        Json::Object(o.iter().map(|(k, v)| (k.clone(), field(k, v))).collect())
    }

    /// A tool call, in both shapes the template reads: `{function: {name, arguments}}` and `{name, arguments}`.
    fn mask_call(&self, call: &Json) -> Json {
        let Json::Object(o) = call else { return self.mask(call) };
        Json::Object(
            o.iter()
                .map(|(k, v)| {
                    let v = match k.as_str() {
                        "function" => self.mask_call(v),
                        "arguments" => self.mask_value(v, true),
                        _ => self.mask(v),
                    };
                    (k.clone(), v)
                })
                .collect(),
        )
    }

    /// [`mask_str`](Self::mask_str) of assistant content that may start with a think block: its tags stay live.
    fn mask_around_think(&self, s: &str) -> String {
        let start = s.len() - s.trim_start().len();
        let open = start + if s[start..].starts_with(THINK) { THINK.len() } else { 0 };
        match s[open..].find(THINK_END) {
            Some(i) => {
                let (close, rest) = (open + i, open + i + THINK_END.len());
                format!("{}{}{THINK_END}{}", &s[..open], self.mask_str(&s[open..close]), self.mask_str(&s[rest..]))
            }
            None => format!("{}{}", &s[..open], self.mask_str(&s[open..])),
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

fn has_control(v: &Json, re: &regex::Regex) -> bool {
    match v {
        Json::String(s) => re.is_match(s),
        Json::Array(a) => a.iter().any(|x| has_control(x, re)),
        Json::Object(o) => o.iter().any(|(k, x)| re.is_match(k) || has_control(x, re)),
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
