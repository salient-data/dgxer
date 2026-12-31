//! Muse Glimmer's grammar phases. Compiled only with `DGX_MODEL=muse`, as a child of `grammar`.
//!
//! The model always reasons, in a message of its own. A constrained reply is, in this order: the header of a message to
//! `self` (forced), free reasoning up to the thinking cap, `<|eom|>`, `<|start|>` and the answer's header (forced), and
//! the answer. With a cap of 0 there is no message to `self` and the first header is forced. The headers of forced tool
//! calls are part of their Lark grammar, since the name is the model's choice.
//!
//! Turning thinking off (`enable_thinking: false`) is Muse's lowest strength, not a reply without reasoning: the cap
//! decides alone whether there is a message to `self`.

use std::collections::VecDeque;

use anyhow::{Context, bail};
use llguidance::toktrie::SimpleVob;
use serde_json::Value as Json;

use super::{GrammarCompiler, GrammarMatcher, GrammarSpec, Thinking, bounded_blanks, lark_string, limits, schema_types};
use crate::encoder_muse::{esc_attr, esc_header};
use crate::tokenizer::{MODEL_VOCAB, Tokenizer};

/// The protocol tokens that the phases name, and the tokenizer for the headers.
pub(super) struct Marks {
    start: u32,
    message: u32,
    eom: u32,
    hf: tokenizers::Tokenizer,
}

impl Marks {
    pub(super) fn new(tok: &Tokenizer) -> anyhow::Result<Self> {
        let id = |s: &str| tok.token_to_id(s).with_context(|| format!("tokenizer has no {s}"));
        Ok(Self { start: id("<|start|>")?, message: id("<|message|>")?, eom: id("<|eom|>")?, hf: tok.hf().clone() })
    }

    /// The ids of a header's text, which is one segment between two protocol tokens, as the encoder writes it.
    fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        Ok(self.hf.encode(text, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec())
    }

    /// The forced start of the message to `self` before a constrained answer: the prompt ends in `<|start|>assistant`.
    /// The one place that says what this message looks like: a real model may want another form.
    fn forced_self_message(&self) -> anyhow::Result<Vec<u32>> {
        let mut ids = self.encode(" to=self")?;
        ids.push(self.message);
        Ok(ids)
    }
}

/// What a matcher forces around the thinking, and what a thinking cap without a grammar waits for.
#[derive(Default)]
pub(super) struct Turn {
    /// Forced now, in order.
    force: VecDeque<u32>,
    /// Forced after the `<|eom|>` that ends the thinking.
    then: Vec<u32>,
    watch: Option<Watch>,
}

/// A cap without a grammar forces nothing: it counts only if the reply's first tokens are the header of a message to
/// `self`.
struct Watch {
    header: Vec<u32>,
    seen: usize,
    eom: u32,
    budget: u32,
}

impl Turn {
    pub(super) fn forcing(&self) -> bool {
        !self.force.is_empty()
    }
}

impl GrammarMatcher {
    /// The mask of a forced token: that token alone.
    pub(super) fn forced_mask(&self) -> Option<SimpleVob> {
        self.turn.force.front().map(|&id| {
            let mut v = SimpleVob::alloc(MODEL_VOCAB as usize);
            v.allow_token(id);
            v
        })
    }

    /// Takes a token that is neither the thinking's nor the grammar's: a forced one, or one of a watched header. False:
    /// it is neither.
    pub(super) fn consume_turn(&mut self, token: u32) -> anyhow::Result<bool> {
        if let Some(&id) = self.turn.force.front() {
            anyhow::ensure!(token == id, "token {token} where {id} is forced");
            self.turn.force.pop_front();
            return Ok(true);
        }
        let Some(w) = &mut self.turn.watch else { return Ok(false) };
        if w.header.get(w.seen) != Some(&token) {
            self.turn.watch = None;
            return Ok(true);
        }
        w.seen += 1;
        if w.seen == w.header.len() {
            self.think = Some(Thinking { end: w.eom, call: w.eom, left: w.budget, no_end: Vec::new() });
            self.turn.watch = None;
        }
        Ok(true)
    }

    /// The thinking has ended: what follows it is forced now.
    pub(super) fn thinking_ended(&mut self) {
        self.turn.force.extend(std::mem::take(&mut self.turn.then));
    }
}

/// The tools of a forced call, and whether more calls than one may follow. None: the spec is not one of tool calls.
fn forced_tools(spec: &GrammarSpec) -> Option<(Vec<(String, Json)>, bool)> {
    match spec {
        GrammarSpec::NamedTool { name, parameters } => Some((vec![(name.clone(), parameters.clone())], false)),
        GrammarSpec::AnyTools(t) => Some((t.clone(), true)),
        GrammarSpec::OneOfTools(t) => Some((t.clone(), false)),
        _ => None,
    }
}

impl GrammarCompiler {
    /// A grammar from the reply's first token on: forced tool calls with their headers, any other spec as the text
    /// alone (`/v1/completions` returns raw text).
    pub fn compile(&self, spec: &GrammarSpec) -> anyhow::Result<GrammarMatcher> {
        match forced_tools(spec) {
            Some((tools, many)) => self.compile_calls(spec, &tools, many, " to="),
            None => self.compile_inner(spec, false),
        }
    }

    /// The Lark of forced calls, the first of which has the header `first_prefix` and its name.
    fn compile_calls(&self, spec: &GrammarSpec, tools: &[(String, Json)], many: bool, first_prefix: &str) -> anyhow::Result<GrammarMatcher> {
        // The limits are those of the tools' schemas, which the Lark below is made from.
        limits::check(spec).map_err(|e| anyhow::anyhow!(e))?;
        if tools.is_empty() {
            bail!("tool_choice required with no tools");
        }
        let marks = [self.muse.start, self.muse.message, self.muse.eom];
        let lark = calls_lark(tools, many, first_prefix, marks);
        self.compile_unchecked(&GrammarSpec::Lark(lark), false)
    }

    /// A constrained reply of a chat request (see the module's head). `budget` is the thinking cap; `no_end` are the
    /// request's stop token ids, not allowed while thinking.
    pub fn compile_after_thinking(&self, spec: &GrammarSpec, budget: u32, mut no_end: Vec<u32>) -> anyhow::Result<GrammarMatcher> {
        let marks = &self.muse;
        let prefix = if budget == 0 { " to=" } else { "assistant to=" };
        // `rest`: the forced tokens of the answer's header, after `<|start|>` when there was thinking.
        let (mut m, rest) = match forced_tools(spec) {
            Some((tools, many)) => (self.compile_calls(spec, &tools, many, prefix)?, Vec::new()),
            None => {
                let mut header = marks.encode(&format!("{prefix}user"))?;
                header.push(marks.message);
                (self.compile_inner(spec, false)?, header)
            }
        };
        if budget == 0 {
            m.turn.force = rest.into();
            return Ok(m);
        }
        m.turn.force = marks.forced_self_message()?.into();
        m.turn.then = [marks.start].into_iter().chain(rest).collect();
        // A message of its own cannot begin inside the thinking; `<|eom|>` alone ends it.
        no_end.extend([marks.message, marks.start]);
        m.think = Some(Thinking { end: marks.eom, call: marks.eom, left: budget, no_end });
        Ok(m)
    }

    /// No grammar, only a thinking cap: nothing is forced. A reply that begins with a message to `self` may write
    /// `budget` tokens in it, and then only `<|eom|>`.
    pub fn think_cap_only(&self, budget: u32) -> Option<GrammarMatcher> {
        let header = self.muse.forced_self_message().ok()?;
        let mut m = GrammarMatcher::unconstrained();
        m.turn.watch = Some(Watch { header, seen: 0, eom: self.muse.eom, budget });
        Some(m)
    }
}

/// Lark for forced calls as Muse writes them, one call to a message:
/// header `<|message|>` `<atem:function_calls>\n<atem:invoke name="N">\n<atem:parameter name="K">V</atem:parameter>\n...
/// </atem:invoke>\n</atem:function_calls>`, and with `many`, `<|eom|><|start|>` and the next message. The first header is
/// `first_prefix` and the name, a later one `assistant to=` and the name; `marks` are the ids of start, message and eom.
/// Names are escaped as the encoder writes them. Parameters are in schema order, required ones mandatory. String values
/// are any text without `</atem:parameter>` (string enums: one of the values); other types use llguidance's `%json` for
/// that property's schema, which the parser reads back.
fn calls_lark(tools: &[(String, Json)], many: bool, first_prefix: &str, marks: [u32; 3]) -> String {
    let [start, message, eom] = marks;
    let alternatives = |prefix: &str| {
        let each = tools.iter().enumerate().map(|(i, (name, _))| format!("{} <[{message}]> call{i}", lark_string(&format!("{prefix}{}", esc_header(name)))));
        each.collect::<Vec<_>>().join(" | ")
    };
    let mut rules = vec![if many { format!("start: first (<[{eom}]> <[{start}]> next)*") } else { "start: first".to_string() }];
    rules.push(format!("first: {}", alternatives(first_prefix)));
    if many {
        rules.push(format!("next: {}", alternatives("assistant to=")));
    }
    let closer = lark_string("</atem:parameter>\n");
    for (ti, (name, params)) in tools.iter().enumerate() {
        let props = params.get("properties").and_then(Json::as_object).cloned().unwrap_or_default();
        let required: Vec<&str> = params.get("required").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_str).collect()).unwrap_or_default();
        let mut seq = Vec::new();
        for (pi, (k, schema)) in props.iter().enumerate() {
            // A string value and its closing tag are one lexeme, so the lexer cannot end the value early or swallow
            // the closer.
            let enum_strs: Option<Vec<&str>> = schema.get("enum").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_str).collect());
            let all_str_enum = enum_strs.as_ref().is_some_and(|e| !e.is_empty() && e.len() == schema["enum"].as_array().map_or(0, Vec::len));
            let types = schema_types(schema);
            let value = if all_str_enum {
                let alts: Vec<String> = enum_strs.unwrap_or_default().iter().map(|e| lark_string(e)).collect();
                format!("({}) {closer}", alts.join(" | "))
            } else if types.is_empty() || types.iter().any(|t| t == "string") {
                "STRBODY".to_string()
            } else {
                format!("%json {} {closer}", serde_json::to_string(&bounded_blanks(schema)).unwrap_or_else(|_| "{}".into()))
            };
            let rule = format!("p{ti}_{pi}");
            rules.push(format!("{rule}: {} {value}", lark_string(&format!("<atem:parameter name=\"{}\">", esc_attr(k)))));
            seq.push(if required.contains(&k.as_str()) { rule } else { format!("{rule}?") });
        }
        rules.push(format!(
            "call{ti}: {} {} {}",
            lark_string(&format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(name))),
            seq.join(" "),
            lark_string("</atem:invoke>\n</atem:function_calls>")
        ));
    }
    rules.push(r"STRBODY: /(?s:.)*<\/atem:parameter>\n/ & ~/(?s:.)*<\/atem:parameter>(?s:.)*<\/atem:parameter>(?s:.)*/".to_string());
    rules.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn the_calls_grammar_has_escaped_names_in_schema_order() {
        let params = json!({"type": "object", "properties": {"z": {"type": "string"}, "a&b": {"type": "integer"}}, "required": ["z"]});
        let tools = vec![("f\"<x".to_string(), params)];
        let one = calls_lark(&tools, false, " to=", [1, 2, 3]);
        assert!(one.starts_with(&format!("start: first\nfirst: {} <[2]> call0\np0_0: ", lark_string(" to=f\"<x"))), "{one}");
        assert!(one.contains(&format!("p0_0: {} STRBODY\n", lark_string("<atem:parameter name=\"z\">"))), "{one}");
        assert!(one.contains(&format!("p0_1: {} %json ", lark_string("<atem:parameter name=\"a&amp;b\">"))), "{one}");
        let call = format!("call0: {} p0_0 p0_1? {}", lark_string("<atem:function_calls>\n<atem:invoke name=\"f&quot;&lt;x\">\n"), lark_string("</atem:invoke>\n</atem:function_calls>"));
        assert!(one.contains(&call), "{one}");
        let many = calls_lark(&tools, true, "assistant to=", [1, 2, 3]);
        let header = format!("{} <[2]> call0", lark_string("assistant to=f\"<x"));
        assert!(many.starts_with(&format!("start: first (<[3]> <[1]> next)*\nfirst: {header}\nnext: {header}\n")), "{many}");
    }

    /// A call block as the encoder writes it.
    fn block(name: &str, parameters: &[(&str, &str)]) -> String {
        let parameters: String = parameters.iter().map(|(k, v)| format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n")).collect();
        format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n{parameters}</atem:invoke>\n</atem:function_calls>")
    }

    fn checkpoint() -> Option<(Tokenizer, GrammarCompiler)> {
        let dir = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists())?;
        let tok = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
        let grammars = GrammarCompiler::new(&tok).unwrap();
        Some((tok, grammars))
    }

    /// No other message begins and the reply does not end inside the thinking; and a grammar that accepts nothing at
    /// all does not end the reply before its header.
    #[test]
    fn the_thinking_ends_only_at_its_eom() {
        let Some((tok, grammars)) = checkpoint() else { return eprintln!("no checkpoint; skipped") };
        let id = |s: &str| tok.token_to_id(s).unwrap();
        let mut m = grammars.compile_after_thinking(&GrammarSpec::JsonObject, 50, vec![tok.im_end]).unwrap();
        for t in tok.encode(" to=self<|message|>plan") {
            m.consume(t).unwrap();
        }
        let mask = m.mask().unwrap();
        assert!(mask.is_allowed(id("<|eom|>")));
        for banned in ["<|start|>", "<|message|>", "<|eot|>"] {
            assert!(!mask.is_allowed(id(banned)), "{banned}");
        }
        let mut empty = grammars.compile_after_thinking(&GrammarSpec::Regex("a*".into()), 0, Vec::new()).unwrap();
        assert!(!empty.is_accepting(), "the header is still to come");
    }

    /// Every token of a reply as the template writes it is allowed where it stands, and the reply may end there.
    #[test]
    fn a_reply_as_the_template_writes_it_passes_the_phases() {
        let Some((tok, grammars)) = checkpoint() else { return eprintln!("no checkpoint; skipped") };
        let weather = json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]});
        let read = json!({"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]});
        let named = GrammarSpec::NamedTool { name: "get_weather".into(), parameters: weather.clone() };
        let any = GrammarSpec::AnyTools(vec![("get_weather".into(), weather), ("read_file".into(), read)]);
        let first = block("get_weather", &[("city", "Oslo"), ("days", "3")]);
        let second = block("read_file", &[("path", "a.txt")]);
        let thought = " to=self<|message|>plan<|eom|><|start|>assistant";
        let cases = [
            (&named, 0, format!(" to=get_weather<|message|>{first}<|eot|>")),
            (&named, 50, format!("{thought} to=get_weather<|message|>{first}<|eot|>")),
            (&any, 0, format!(" to=read_file<|message|>{second}<|eot|>")),
            (&any, 50, format!("{thought} to=get_weather<|message|>{first}<|eom|><|start|>assistant to=read_file<|message|>{second}<|eot|>")),
            (&GrammarSpec::JsonObject, 0, " to=user<|message|>{\"n\": 1}<|eot|>".to_string()),
            (&GrammarSpec::JsonObject, 50, format!("{thought} to=user<|message|>{{\"n\": 1}}<|eot|>")),
        ];
        for (spec, budget, reply) in cases {
            let mut m = grammars.compile_after_thinking(spec, budget, vec![tok.im_end]).unwrap();
            let ids = tok.encode(&reply);
            let (end, body) = ids.split_last().unwrap();
            for (i, &id) in body.iter().enumerate() {
                assert!(m.mask().unwrap().is_allowed(id), "{reply:?}, cap {budget}: token {i} ({:?}) is not allowed", tok.decode(&[id]));
                m.consume(id).unwrap();
            }
            assert!(m.mask().unwrap().is_allowed(*end) && m.is_accepting(), "{reply:?}, cap {budget}: cannot end");
        }
    }
}
