//! Structured output: llguidance grammars compiled to per-step token masks.
//!
//! The token trie is built from the checkpoint tokenizer directly (`crate::vocab_env`).
//! Masks are `vocab`-wide bitsets (248,320 bits, the logits width); the engine
//! uploads them and applies them in `sample_accept`.

use std::sync::Arc;

use anyhow::{Context, bail};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::SimpleVob;
use llguidance::{Matcher, ParserFactory};
use serde_json::Value as Json;

use crate::tokenizer::{MODEL_VOCAB, Tokenizer};

/// Compiles grammars for one tokenizer; shared by all requests.
pub struct GrammarCompiler {
    factory: Arc<ParserFactory>,
    pub tool_call_start: u32,
    pub tool_call_end: u32,
}

/// What a request constrains its output to.
#[derive(Debug, Clone)]
pub enum GrammarSpec {
    JsonSchema(Json),
    /// `response_format: {"type": "json_object"}`.
    JsonObject,
    Regex(String),
    /// llguidance Lark syntax.
    Lark(String),
    /// One of these strings.
    Choice(Vec<String>),
    /// `tool_choice` naming a function: exactly one Qwen3-Coder XML call to it.
    NamedTool { name: String, parameters: Json },
    /// `tool_choice: "required"`: one or more XML calls to any of these
    /// `(name, parameters)`.
    AnyTools(Vec<(String, Json)>),
    /// `tool_choice: "required"` with `parallel_tool_calls: false`: exactly
    /// one XML call to any of these `(name, parameters)`.
    OneOfTools(Vec<(String, Json)>),
}

impl GrammarCompiler {
    pub fn new(tok: &Tokenizer) -> anyhow::Result<Self> {
        let env = crate::vocab_env::tokenizer_env(tok)?;
        let mut factory = ParserFactory::new_simple(&env)?;
        factory.quiet();
        let id = |s: &str| tok.token_to_id(s).with_context(|| format!("tokenizer has no {s}"));
        Ok(Self { factory: Arc::new(factory), tool_call_start: id("<tool_call>")?, tool_call_end: id("</tool_call>")? })
    }

    pub fn compile(&self, spec: &GrammarSpec) -> anyhow::Result<GrammarMatcher> {
        let g = match spec {
            GrammarSpec::JsonSchema(s) => TopLevelGrammar::from_json_schema(s.clone()),
            GrammarSpec::JsonObject => TopLevelGrammar::from_json_schema(serde_json::json!({"type": "object"})),
            GrammarSpec::Regex(r) => TopLevelGrammar::from_regex(r),
            GrammarSpec::Lark(l) => TopLevelGrammar::from_lark(l.clone()),
            GrammarSpec::Choice(c) => {
                if c.is_empty() {
                    bail!("empty choice list");
                }
                let alts: Vec<String> = c.iter().map(|s| lark_string(s)).collect();
                TopLevelGrammar::from_lark(format!("start: {}", alts.join(" | ")))
            }
            GrammarSpec::NamedTool { name, parameters } => {
                TopLevelGrammar::from_lark(self.tool_calls_lark(&[(name.clone(), parameters.clone())], false))
            }
            GrammarSpec::AnyTools(tools) => {
                if tools.is_empty() {
                    bail!("tool_choice required with no tools");
                }
                TopLevelGrammar::from_lark(self.tool_calls_lark(tools, true))
            }
            GrammarSpec::OneOfTools(tools) => {
                if tools.is_empty() {
                    bail!("tool_choice required with no tools");
                }
                TopLevelGrammar::from_lark(self.tool_calls_lark(tools, false))
            }
        };
        let parser = self.factory.create_parser(g)?;
        let m = Matcher::new(Ok(parser));
        if let Some(e) = m.get_error() {
            bail!("grammar: {e}");
        }
        Ok(GrammarMatcher { m: Some(m), ban: Vec::new(), ban_left: 0 })
    }

    /// Lark for Qwen3-Coder XML tool calls, as the chat template describes
    /// them: `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n
    /// </function>\n</tool_call>`. `<tool_call>`/`</tool_call>` are forced as
    /// their single token ids, which the output parser requires. Required
    /// parameters are mandatory and in schema order, optional ones may be
    /// omitted. String values are any text without `</parameter>` (string
    /// enums: one of the values); other types use llguidance's `%json` for
    /// that property's schema, which the parser's type coercion reads back.
    pub fn tool_calls_lark(&self, tools: &[(String, Json)], many: bool) -> String {
        let mut rules = Vec::new();
        let mut calls = Vec::new();
        for (ti, (name, params)) in tools.iter().enumerate() {
            let props = params.get("properties").and_then(Json::as_object).cloned().unwrap_or_default();
            let required: Vec<&str> = params.get("required").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_str).collect()).unwrap_or_default();
            let mut seq = Vec::new();
            for (pi, (k, schema)) in props.iter().enumerate() {
                // Values are written as the chat template writes them: strings
                // raw, everything else as JSON. A string value and its closing
                // tag are one lexeme, so the lexer cannot end the value early
                // or swallow the closer.
                let closer = "\"\\n</parameter>\\n\"";
                let enum_strs: Option<Vec<&str>> = schema.get("enum").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_str).collect());
                let all_str_enum = enum_strs.as_ref().is_some_and(|e| !e.is_empty() && e.len() == schema["enum"].as_array().map_or(0, Vec::len));
                let types = schema_types(schema);
                let value = if all_str_enum {
                    let alts: Vec<String> = enum_strs.unwrap().iter().map(|e| lark_string(e)).collect();
                    format!("({}) {closer}", alts.join(" | "))
                } else if types.is_empty() || types.iter().any(|t| t == "string") {
                    "STRBODY".to_string()
                } else {
                    format!("%json {} {closer}", serde_json::to_string(schema).unwrap_or_else(|_| "{}".into()))
                };
                let rule = format!("p{ti}_{pi}");
                rules.push(format!("{rule}: {} {value}", lark_string(&format!("<parameter={k}>\n"))));
                seq.push(if required.contains(&k.as_str()) { rule } else { format!("{rule}?") });
            }
            let call = format!("call{ti}");
            rules.push(format!(
                "{call}: <[{}]> {} {} \"</function>\\n\" <[{}]>",
                self.tool_call_start,
                lark_string(&format!("\n<function={name}>\n")),
                seq.join(" "),
                self.tool_call_end
            ));
            calls.push(call);
        }
        let one = calls.join(" | ");
        let start = if many { format!("start: ({one}) (\"\\n\" ({one}))*") } else { format!("start: {one}") };
        format!(
            "{start}\n{}\nSTRBODY: /(?s:.)*\\n<\\/parameter>\\n/ & ~/(?s:.)*<\\/parameter>(?s:.)*<\\/parameter>(?s:.)*/\n",
            rules.join("\n")
        )
    }
}

/// The `type` names a property schema allows (`type` string or list,
/// `anyOf`/`oneOf` members); empty when unspecified.
fn schema_types(schema: &Json) -> Vec<String> {
    let mut out = Vec::new();
    match schema.get("type") {
        Some(Json::String(t)) => out.push(t.clone()),
        Some(Json::Array(a)) => out.extend(a.iter().filter_map(Json::as_str).map(str::to_string)),
        _ => {}
    }
    for k in ["anyOf", "oneOf"] {
        if let Some(Json::Array(a)) = schema.get(k) {
            for s in a {
                out.extend(schema_types(s));
            }
        }
    }
    out
}

fn lark_string(s: &str) -> String {
    serde_json::to_string(s).unwrap()
}

/// Per-request token-mask state: a compiled grammar, a ban on some tokens
/// for the first tokens of the completion (`min_tokens`), or both.
pub struct GrammarMatcher {
    /// None: no grammar (every token allowed, apart from the ban).
    m: Option<Matcher>,
    /// Tokens disallowed while `ban_left` > 0 (the stop token ids, for `min_tokens`).
    ban: Vec<u32>,
    /// Tokens still to consume before the ban lifts.
    ban_left: u32,
}

impl GrammarMatcher {
    /// No grammar: every token is allowed; with [`ban_until`](Self::ban_until), a
    /// mask for `min_tokens` alone.
    pub fn unconstrained() -> Self {
        Self { m: None, ban: Vec::new(), ban_left: 0 }
    }

    /// Disallows `ids` until `n` more tokens have been consumed (`min_tokens`:
    /// `ids` are the request's stop token ids). The engine calls
    /// [`consume`](Self::consume) for every token but a stop token, and a
    /// banned stop token cannot come before the ban lifts, so the ban covers
    /// exactly the first `n` tokens.
    pub fn ban_until(mut self, ids: Vec<u32>, n: u32) -> Self {
        self.ban = ids;
        self.ban_left = n;
        self
    }

    /// Tokens allowed next (EOS when the grammar accepts), minus the banned ones.
    pub fn mask(&mut self) -> anyhow::Result<SimpleVob> {
        let mut v = match self.m.as_mut() {
            Some(m) => m.compute_mask_or_eos()?,
            None => SimpleVob::alloc_ones(MODEL_VOCAB as usize),
        };
        if self.ban_left > 0 {
            for &t in &self.ban {
                if (t as usize) < v.len() {
                    v.disallow_token(t);
                }
            }
        }
        Ok(v)
    }

    pub fn consume(&mut self, token: u32) -> anyhow::Result<()> {
        self.ban_left = self.ban_left.saturating_sub(1);
        match self.m.as_mut() {
            Some(m) => m.consume_token(token),
            None => Ok(()),
        }
    }

    pub fn is_accepting(&mut self) -> bool {
        self.m.as_mut().is_none_or(|m| m.is_accepting().unwrap_or(false))
    }

    pub fn is_stopped(&self) -> bool {
        self.m.as_ref().is_some_and(|m| m.is_stopped())
    }

    pub fn error(&self) -> Option<String> {
        self.m.as_ref().and_then(|m| m.get_error())
    }
}
