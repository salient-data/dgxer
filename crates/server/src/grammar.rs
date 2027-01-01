//! Structured output: llguidance grammars compiled to per-step token masks.
//!
//! The token trie is built from the checkpoint tokenizer directly (`crate::vocab_env`).
//! Masks are `vocab`-wide bitsets (248,320 bits, the logits width); the engine
//! uploads them and applies them in `sample_accept`.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{Context, bail};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::SimpleVob;
use llguidance::{Matcher, ParserFactory};
use serde_json::Value as Json;

use crate::engine::EngineEvent;
use crate::work::{self, size, spend};
use crate::tokenizer::{MODEL_VOCAB, Tokenizer};

#[cfg(dgx_muse)]
mod muse;

/// Compiles grammars for one tokenizer; shared by all requests.
pub struct GrammarCompiler {
    factory: Arc<ParserFactory>,
    pub tool_call_start: u32,
    pub tool_call_end: u32,
    /// `</think>`'s id, if the tokenizer has it as one token: a constrained
    /// answer can then follow thinking ([`compile_after_thinking`](Self::compile_after_thinking)).
    pub think_end: Option<u32>,
    /// The reader of this model's calls, for [`reads_back`](Self::reads_back). None: the tokenizer lacks a marker.
    #[cfg(not(dgx_muse))]
    reader: Option<crate::parser::Qwen3Grammar>,
    #[cfg(dgx_muse)]
    reader: Option<crate::parser_muse::MuseGrammar>,
    #[cfg(dgx_muse)]
    muse: muse::Marks,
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
        #[cfg(not(dgx_muse))]
        let id = |s: &str| tok.token_to_id(s).with_context(|| format!("tokenizer has no {s}"));
        Ok(Self {
            factory: Arc::new(factory),
            #[cfg(not(dgx_muse))]
            tool_call_start: id("<tool_call>")?,
            #[cfg(not(dgx_muse))]
            tool_call_end: id("</tool_call>")?,
            #[cfg(not(dgx_muse))]
            think_end: tok.token_to_id("</think>"),
            // Muse has no token for a call's ends or for the end of thinking: its phases are its own ([`muse`]).
            #[cfg(dgx_muse)]
            tool_call_start: u32::MAX,
            #[cfg(dgx_muse)]
            tool_call_end: u32::MAX,
            #[cfg(dgx_muse)]
            think_end: None,
            #[cfg(not(dgx_muse))]
            reader: crate::parser::Qwen3Grammar::new(tok).ok(),
            #[cfg(dgx_muse)]
            reader: crate::parser_muse::MuseGrammar::new(tok).ok(),
            #[cfg(dgx_muse)]
            muse: muse::Marks::new(tok)?,
        })
    }

    #[cfg(not(dgx_muse))]
    pub fn compile(&self, spec: &GrammarSpec) -> anyhow::Result<GrammarMatcher> {
        self.compile_inner(spec, false)
    }

    /// A constrained answer that follows thinking: the matcher starts in its
    /// thinking phase, where every token but `no_end` (the request's stop token
    /// ids) is allowed, and applies the grammar from the token after
    /// `</think>`. After `budget` thinking tokens only `</think>` is allowed.
    ///
    /// - A forced tool call (NamedTool, AnyTools, OneOfTools): a `<tool_call>`
    ///   also ends thinking, as the response parser reads one, and the grammar
    ///   accepts the blank line that the model writes after `</think>`.
    /// - Any other spec (JSON, regex, choice, Lark): the text after `</think>`
    ///   is exactly what the grammar describes, with no blank line before it.
    ///   `<tool_call>` is not allowed while thinking: the response parser would
    ///   end the thinking there, and the grammar has no such token.
    ///
    /// Without a `</think>` token this is [`compile`](Self::compile).
    #[cfg(not(dgx_muse))]
    pub fn compile_after_thinking(&self, spec: &GrammarSpec, budget: u32, mut no_end: Vec<u32>) -> anyhow::Result<GrammarMatcher> {
        let Some(end) = self.think_end else {
            return self.compile(spec);
        };
        let tool = matches!(spec, GrammarSpec::NamedTool { .. } | GrammarSpec::AnyTools(_) | GrammarSpec::OneOfTools(_));
        let mut m = self.compile_inner(spec, tool)?;
        let call = if tool { self.tool_call_start } else { end };
        if !tool {
            no_end.push(self.tool_call_start);
        }
        m.think = Some(Thinking { end, call, left: budget, no_end });
        Ok(m)
    }

    /// No grammar, only a thinking cap: after `budget` tokens of thinking only
    /// `</think>` is allowed, then every token is. None without a `</think>`
    /// token.
    #[cfg(not(dgx_muse))]
    pub fn think_cap_only(&self, budget: u32) -> Option<GrammarMatcher> {
        let end = self.think_end?;
        Some(GrammarMatcher { m: None, ban: Vec::new(), ban_left: 0, think: Some(Thinking { end, call: end, left: budget, no_end: Vec::new() }) })
    }

    fn compile_inner(&self, spec: &GrammarSpec, lead_ws: bool) -> anyhow::Result<GrammarMatcher> {
        // Refuse a grammar whose lowering could recurse deep enough to overflow a stack (an abort, which no
        // handler can catch) before llguidance sees it; the caller turns the error into an HTTP 400.
        self.checked(spec, || self.grammar(spec, lead_ws))
    }

    /// The matcher of `grammar`, made once `spec` passes its checks.
    fn checked(&self, spec: &GrammarSpec, grammar: impl FnOnce() -> anyhow::Result<TopLevelGrammar>) -> anyhow::Result<GrammarMatcher> {
        self.matcher(self.counted(spec, grammar)?)
    }

    /// `grammar`, made once `spec` passes its checks. All of it is one count of work, over all tools of the request.
    fn counted(&self, spec: &GrammarSpec, grammar: impl FnOnce() -> anyhow::Result<TopLevelGrammar>) -> anyhow::Result<TopLevelGrammar> {
        let count = || work::no_longer_than(limits::CHECK_TIME, || work::within(limits::MAX_WORK, || {
            limits::check(spec).map_err(|e| anyhow::anyhow!(e))?;
            self.reads_back(spec)?;
            if work::spent() {
                bail!("the count is spent");
            }
            limits::log_not_enforced(spec);
            grammar()
        }));
        let (made, late) = off_worker(count);
        made.unwrap_or_else(|| {
            let why = if late { format!("took longer than {:?} of processor time", limits::CHECK_TIME) } else { format!("took more than {} steps", limits::MAX_WORK) };
            eprintln!("dgx-server: warning: the check of the schemas of a request {why}: HTTP 400");
            bail!("the parameters schemas of the tools have too many options and references, or too many long names and listed texts: send fewer tools, or schemas with fewer and shorter ones")
        })
    }

    /// All of [`compile`](Self::compile) but the library's own work: for the tests that measure what a check costs.
    #[doc(hidden)]
    pub fn check(&self, spec: &GrammarSpec) -> anyhow::Result<()> {
        self.counted(spec, || self.grammar(spec, false)).map(|_| ())
    }

    /// Refuses a forced call with a listed text that the reader would not give back as it is, because the text holds the
    /// markup of a call. The call is written and read for each such text, alone and beside the parameters that it names.
    fn reads_back(&self, spec: &GrammarSpec) -> anyhow::Result<()> {
        let one;
        let tools = match spec {
            GrammarSpec::NamedTool { name, parameters } => {
                one = [(name.clone(), parameters.clone())];
                &one[..]
            }
            GrammarSpec::AnyTools(t) | GrammarSpec::OneOfTools(t) => t,
            _ => return Ok(()),
        };
        let Some(reader) = &self.reader else { return Ok(()) };
        // Markup is all that a reader changes, and no markup is without one of these.
        let doubtful = |t: &str| t.contains(['<', '&']);
        let mut left = MAX_DOUBTFUL;
        for (name, params) in tools {
            let names: Vec<&str> = own(params).map(|(k, _)| k.as_str()).collect();
            for (key, schema) in own(params) {
                let ValueForm::OneOf(texts) = value_form(schema, params) else { continue };
                for text in texts.iter().filter(|t| doubtful(t)) {
                    if left == 0 {
                        bail!("the tools list more than {MAX_DOUBTFUL} texts with '<' or '&'");
                    }
                    left -= 1;
                    // Only the markup of a parameter can name one. Names that the text does not hold change nothing. One
                    // always stays, since none means any.
                    let names = if text.contains("parameter") { &names[..] } else { &[] };
                    if !spend(names.len() * (1 + text.len() / 64)) {
                        return Ok(());
                    }
                    let known: Vec<&str> = std::iter::once(key.as_str()).chain(names.iter().copied().filter(|k| k != key && text.contains(k))).collect();
                    let beside: Vec<_> = std::iter::once((key.as_str(), text.as_str())).chain(known[1..].iter().map(|k| (*k, "x"))).collect();
                    // What is written and read for one call.
                    let bytes = text.len() + name.len() + known.iter().map(|k| 32 + k.len()).sum::<usize>();
                    let work = 100 + bytes / 8;
                    let alone = (beside.len() > 1).then_some(&beside[..1]);
                    for call in alone.into_iter().chain([&beside[..]]) {
                        if !spend(work) {
                            return Ok(());
                        }
                        if self.read_call(reader, name, call, &known) != Some(own_texts(call)) {
                            bail!("tool {name:?}'s parameter {key:?} lists {text:?}, which holds the markup of a call and would not reach the program as it is: take it out of the list, or describe the value in words");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The parameters that the reader finds in a written call of `name` with these parameters, all of them as texts.
    #[cfg(not(dgx_muse))]
    fn read_call(&self, reader: &crate::parser::Qwen3Grammar, name: &str, call: &[(&str, &str)], known: &[&str]) -> Option<Vec<(String, String)>> {
        let mut p = crate::parser::StreamParser::new(text_tool(name, known));
        let body: String = call.iter().map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n")).collect();
        p.push_token(reader, self.tool_call_start, "");
        p.push_text(reader, &format!("\n<function={name}>\n{body}</function>\n"));
        p.push_token(reader, self.tool_call_end, "");
        p.finish(reader, "");
        texts_of(p.result())
    }

    /// [`compile_inner`](Self::compile_inner) without the limits (tests measure what they guard against).
    #[cfg(test)]
    fn compile_unchecked(&self, spec: &GrammarSpec, lead_ws: bool) -> anyhow::Result<GrammarMatcher> {
        self.matcher(self.grammar(spec, lead_ws)?)
    }

    fn grammar(&self, spec: &GrammarSpec, lead_ws: bool) -> anyhow::Result<TopLevelGrammar> {
        Ok(match spec {
            GrammarSpec::JsonSchema(s) => TopLevelGrammar::from_json_schema(bounded_blanks(s)),
            GrammarSpec::JsonObject => TopLevelGrammar::from_json_schema(bounded_blanks(&serde_json::json!({"type": "object"}))),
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
                TopLevelGrammar::from_lark(lead(self.tool_calls_lark(&[(name.clone(), parameters.clone())], false), lead_ws))
            }
            GrammarSpec::AnyTools(tools) => {
                if tools.is_empty() {
                    bail!("tool_choice required with no tools");
                }
                TopLevelGrammar::from_lark(lead(self.tool_calls_lark(tools, true), lead_ws))
            }
            GrammarSpec::OneOfTools(tools) => {
                if tools.is_empty() {
                    bail!("tool_choice required with no tools");
                }
                TopLevelGrammar::from_lark(lead(self.tool_calls_lark(tools, false), lead_ws))
            }
        })
    }

    fn matcher(&self, g: TopLevelGrammar) -> anyhow::Result<GrammarMatcher> {
        // llguidance lowers a grammar recursively (one set of frames per rule in a reference chain), so the
        // compile runs on its own thread with a stack the limits above cannot exhaust (limits::COMPILE_STACK), never
        // on the caller's (a tokio worker's 2 MiB).
        let factory = self.factory.clone();
        let made = on_compile_thread(move || Ok(Matcher::new(Ok(factory.create_parser(g)?))));
        let m = made.map_err(|e| if e.is::<CompilerFailed>() || !is_panic(&e.to_string()) { e } else { anyhow::anyhow!(told(e.to_string())) })?;
        if let Some(e) = m.get_error() {
            bail!("grammar: {}", told(e));
        }
        Ok(GrammarMatcher {
            m: Some(m),
            ban: Vec::new(),
            ban_left: 0,
            think: None,
            #[cfg(dgx_muse)]
            turn: Default::default(),
        })
    }

    /// Lark for Qwen3-Coder XML tool calls, as the chat template describes
    /// them: `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n
    /// </function>\n</tool_call>`. `<tool_call>`/`</tool_call>` are forced as
    /// their single token ids, which the output parser requires. Required
    /// parameters are mandatory and in schema order, optional ones may be
    /// omitted. A value is any text without `</parameter>`, one of a list of
    /// texts, or llguidance's `%json` ([`ValueForm`]), which the parser's type
    /// coercion reads back.
    /// Only the schema's own `properties` are parameters ([`own`]).
    pub fn tool_calls_lark(&self, tools: &[(String, Json)], many: bool) -> String {
        let mut rules = Vec::new();
        let mut calls = Vec::new();
        for (ti, (name, params)) in tools.iter().enumerate() {
            let required = crate::parser::required_names(params);
            let mut seq = Vec::new();
            for (pi, (k, schema)) in own(params).enumerate() {
                // Values are written as the chat template writes them: strings
                // raw, everything else as JSON. A string value and its closing
                // tag are one lexeme, so the lexer cannot end the value early
                // or swallow the closer.
                let value = value_rule(schema, params, &format!("{ti}_{pi}"), "\"\\n</parameter>\\n\"");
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

/// The grammar compiler panicked on its thread (llguidance turns its own assertion failures into errors, so this is a
/// panic outside them): a server fault for this request only, HTTP 500, not a bad request.
#[derive(Debug)]
pub struct CompilerFailed;

impl std::fmt::Display for CompilerFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("grammar compiler failed")
    }
}

impl std::error::Error for CompilerFailed {}

/// Grammar compiles that may run at once: one near-cap compile peaks at about 0.75 GB, so N hostile requests
/// at once cannot multiply that peak. Later compiles wait in arrival order.
pub const COMPILE_SLOTS: usize = 2;

/// The longest a compile waits for a slot: `DGX_QUEUE_TIMEOUT_S` (the engine's admission wait) when set above 0, else
/// [`COMPILE_WAIT_S`]. It is a separate bound of the same length: the engine's admission wait starts after the compile.
pub const COMPILE_WAIT_S: f64 = 30.0;

fn compile_wait() -> std::time::Duration {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let s = *V.get_or_init(|| {
        std::env::var("DGX_QUEUE_TIMEOUT_S").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|s| s.is_finite() && *s > 0.0).unwrap_or(COMPILE_WAIT_S)
    });
    std::time::Duration::from_secs_f64(s)
}

/// No compile slot came free within [`compile_wait`]: HTTP 503 with Retry-After.
#[derive(Debug)]
pub struct CompileBusy {
    pub(crate) waited: std::time::Duration,
}

impl std::fmt::Display for CompileBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the grammar compiler is busy: no compile slot came free in {:.0} s; retry later", self.waited.as_secs_f64())
    }
}

impl std::error::Error for CompileBusy {}

/// The compile slots: tickets in arrival order (`next` is the next ticket to hand out, `serving` the oldest ticket not
/// yet admitted) and the compiles running.
struct Slots {
    next: u64,
    serving: u64,
    running: usize,
}

static SLOTS: std::sync::Mutex<Slots> = std::sync::Mutex::new(Slots { next: 0, serving: 0, running: 0 });
static SLOT_FREED: std::sync::Condvar = std::sync::Condvar::new();

/// Holds a compile slot; frees it on drop (a panic included).
struct SlotGuard;

impl Drop for SlotGuard {
    fn drop(&mut self) {
        let mut s = SLOTS.lock().unwrap_or_else(|p| p.into_inner());
        s.running -= 1;
        SLOT_FREED.notify_all();
    }
}

/// Waits, in arrival order, for one of the [`COMPILE_SLOTS`]; [`CompileBusy`] after [`compile_wait`]. A ticket that
/// times out is skipped, so the ones behind it keep their order.
fn take_slot() -> anyhow::Result<SlotGuard> {
    let t0 = std::time::Instant::now();
    let deadline = t0 + compile_wait();
    let mut s = SLOTS.lock().unwrap_or_else(|p| p.into_inner());
    let me = s.next;
    s.next += 1;
    loop {
        // tickets ahead of mine that gave up are passed over (lock order: SLOTS, then TIMED_OUT)
        {
            let mut gone = TIMED_OUT.lock().unwrap_or_else(|p| p.into_inner());
            while gone.remove(&s.serving) {
                s.serving += 1;
            }
        }
        if s.serving == me && s.running < COMPILE_SLOTS {
            s.serving += 1;
            s.running += 1;
            SLOT_FREED.notify_all();
            return Ok(SlotGuard);
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            if s.serving == me {
                s.serving += 1; // give my turn to the next ticket
            } else {
                TIMED_OUT.lock().unwrap_or_else(|p| p.into_inner()).insert(me);
            }
            SLOT_FREED.notify_all();
            return Err(anyhow::Error::new(CompileBusy { waited: t0.elapsed() }));
        }
        s = SLOT_FREED.wait_timeout(s, deadline - now).unwrap_or_else(|p| p.into_inner()).0;
    }
}

/// Tickets that timed out before their turn (see [`take_slot`]).
static TIMED_OUT: std::sync::Mutex<std::collections::BTreeSet<u64>> = std::sync::Mutex::new(std::collections::BTreeSet::new());

/// The longest a request waits for its compile once it holds a slot: past it the request gets [`CompileTimeout`] (HTTP
/// 503) at once. The compile thread runs on to its end and keeps its slot until then, so compiles never use more than
/// [`COMPILE_SLOTS`] cores.
pub const COMPILE_WALL_S: f64 = 10.0;

/// A compile ran past [`COMPILE_WALL_S`]: HTTP 503.
#[derive(Debug)]
pub struct CompileTimeout {
    pub(crate) after: std::time::Duration,
}

impl std::fmt::Display for CompileTimeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the grammar did not compile within {:.0} s; simplify it, or retry later", self.after.as_secs_f64())
    }
}

impl std::error::Error for CompileTimeout {}

/// Runs `f` (which may block for seconds) without holding a tokio worker: on a multi-thread runtime's worker,
/// `block_in_place` hands the worker's other tasks to another thread first (the handlers call
/// [`GrammarCompiler::compile`] synchronously, and a blocked worker serves no `/health` or other request). Elsewhere
/// (a plain thread, a blocking-pool thread, a current-thread runtime, where `block_in_place` would panic) `f` runs as is.
pub(crate) fn off_worker<T>(f: impl FnOnce() -> T) -> T {
    match tokio::runtime::Handle::try_current() {
        Ok(h) if h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => tokio::task::block_in_place(f),
        _ => f(),
    }
}

/// Runs `f` on its own thread with [`limits::COMPILE_STACK`] bytes of stack, never on the caller's (a tokio worker's
/// 2 MiB), holding one of the [`COMPILE_SLOTS`] until `f` ends; the caller waits off its tokio worker ([`off_worker`]),
/// at most [`COMPILE_WALL_S`] for `f` ([`CompileTimeout`]). A panic in `f` becomes [`CompilerFailed`].
fn on_compile_thread<T: Send + 'static>(f: impl FnOnce() -> anyhow::Result<T> + Send + 'static) -> anyhow::Result<T> {
    on_compile_thread_within(std::time::Duration::from_secs_f64(COMPILE_WALL_S), f)
}

/// The compile thread's stack: [`limits::COMPILE_STACK`]. Only this crate's unit tests can make it smaller, for the
/// headroom sweep (`measure_unchecked` with DGX174_RAW_STACK_MIB); a server build never reads the variable.
fn compile_stack() -> usize {
    #[cfg(test)]
    if let Some(mib) = std::env::var("DGX174_RAW_STACK_MIB").ok().and_then(|v| v.parse::<usize>().ok()) {
        return mib << 20;
    }
    limits::COMPILE_STACK
}

fn on_compile_thread_within<T: Send + 'static>(
    wall: std::time::Duration,
    f: impl FnOnce() -> anyhow::Result<T> + Send + 'static,
) -> anyhow::Result<T> {
    off_worker(move || {
        // the slot frees when both this caller and the compile thread have let go of it: after the join below when the
        // compile ends in time, at the thread's end when the caller gave up (CompileTimeout)
        let slot = std::sync::Arc::new(take_slot()?);
        let held = slot.clone();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let h = std::thread::Builder::new()
            .name("grammar-compile".into())
            .stack_size(compile_stack())
            .spawn(move || {
                let _held = held;
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
                let _ = tx.send(r); // the caller may have given up (CompileTimeout)
            })
            .context("starting the grammar compile thread")?;
        let r = rx.recv_timeout(wall);
        if !matches!(r, Err(std::sync::mpsc::RecvTimeoutError::Timeout)) {
            // the thread is ending: wait for it to exit, so its memory is back before the slot frees and the next
            // compile starts (freeing the slot inside the thread let 8 parallel compiles peak 0.4 GB higher)
            let _ = h.join();
        }
        drop(slot);
        match r {
            Ok(Ok(r)) => r,
            Ok(Err(_)) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(anyhow::Error::new(CompilerFailed)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err(anyhow::Error::new(CompileTimeout { after: wall })),
        }
    })
}

/// Pre-compile limits on request grammars (v1.1).
///
/// llguidance 1.9.1 lowers a Lark grammar recursively: each rule a chain of references reaches adds a set of stack
/// frames (lark/compiler.rs do_rule -> do_rule_core -> do_expansions -> do_expr -> do_atom -> do_rule), and its own
/// max_grammar_size check runs inside that recursion, so a long chain (`r0: "w0" r1?`, `r1: "w1" r2?`, ...) overflows
/// the stack and aborts the process before any limit fires. [`check`] measures each grammar without recursion and
/// refuses one over a limit with a message saying how to fix it; the compile itself runs on a thread with
/// [`COMPILE_STACK`] bytes of stack, so every grammar under [`LARK_MAX_CHAIN`] fits with room to spare. The size limits
/// only stop memory and time bombs: they are generous, so large but shallow grammars still compile.
pub mod limits {
    use std::borrow::Cow;
    use std::collections::HashMap;

    use serde_json::Value as Json;

    use super::{GrammarSpec, ValueForm, own};

    /// The grammar compile thread's stack. A debug build's frames are larger: about 15.1 KB for each rule of a chain,
    /// against 3.1 to 3.4 KB in release (measured with `measure_unchecked`, kind `chain1`). 64 MiB then holds 4,412
    /// rules, fewer than [`LARK_MAX_CHAIN`] allows, so a debug build takes 256 MiB. The system commits only what is used.
    pub const COMPILE_STACK: usize = if cfg!(debug_assertions) { 256 << 20 } else { 64 << 20 };
    // Sized 12-17 on llguidance 1.9.1 (tests/grammar_limits.rs `measure`, CPU, the Qwen4 tokenizer): on a 64 MiB
    // stack a 20,000-rule chain compiled in 936 ms and 25,000 aborted; 5,000 compiled in 137 ms. 20,000 flat rules
    // compiled in 407 ms (80,000 hit llguidance's u16 symbol assert after 4.1 s); 1 MiB of Lark in 21 ms; a 256 KiB
    // object schema in 477 ms (1 MiB: 4.6 s, then the same assert); a 64 KiB regex alternation in 19 ms.
    /// The heaviest rule-reference chain a Lark grammar may have, each rule weighing 1 plus its group nesting
    /// ([`lark_chain`]): a quarter of the longest plain chain measured to compile on [`COMPILE_STACK`] (20,000; 22,000
    /// aborted). Rules of 25 nested groups compiled at 1,250 (32,500 weighted) and aborted at 1,500, so a group level
    /// costs less stack than a rule level and the weighting is conservative.
    pub const LARK_MAX_CHAIN: usize = 5_000;
    /// Rules and terminals a Lark grammar may define.
    pub const LARK_MAX_RULES: usize = 20_000;
    /// A Lark grammar's source size.
    pub const LARK_MAX_BYTES: usize = 1 << 20;
    /// JSON schema size (serialized): the schema, or all of a tool call's parameter schemas together.
    pub const JSON_MAX_BYTES: usize = 256 << 10;
    /// A JSON schema's nesting (objects and arrays), per schema.
    pub const JSON_MAX_DEPTH: usize = 64;
    /// A JSON schema's `$ref` chain ([`json_ref_depth`]: nesting levels summed along a chain of `$ref` hops). Measured
    /// 12-18 on the release profile, unchecked, on the 64 MiB compile thread: bare `{"$ref": next}` hops (1 level each)
    /// compiled at 16,000 and aborted at 32,000; `anyOf [null, $ref]` hops (3 levels each) compiled at 8,000 (24,000
    /// levels) and aborted at 16,000. The limit is a quarter of the lowest count that compiled (16,000). The other hop
    /// forms compiled at four times the limit's hops on 64 MiB (items 8,000, an object property 5,400, allOf 5,400,
    /// anyOf 5,400) and at the limit on 16 MiB (`measure_unchecked` with DGX174_RAW_STACK_MIB, release profile).
    /// In a debug build on 64 MiB, bare, items and allOf hops abort at the limit; all five forms compile there on 256 MiB.
    pub const JSON_MAX_REF_DEPTH: usize = 4_000;
    /// A regex's size, and a choice list's (all strings together).
    pub const TEXT_MAX_BYTES: usize = 64 << 10;
    /// A JSON schema's expansion ([`json_expansion`]): llguidance intersects the siblings of an anyOf/oneOf/allOf
    /// with each option and clones them per option (json/schema.rs:300-311). Measured 12-17 with
    /// `{"prefixItems": [true x M], "anyOf": [true x M]}` (expansion about 2 M^2): 243 B x M^2 over the baseline,
    /// so this cap holds one compile to about 0.5 GB (M = 1,414 peaked 1.02 GB with a 0.5 GB baseline).
    pub const JSON_MAX_EXPANSION: u64 = 4_000_000;
    /// The work ([`crate::work`]) for all tools of a request, from these checks to the text of the grammar.
    pub const MAX_WORK: u64 = 4_000_000;

    /// The last stop of the same work: so much processor time, for work that no step stands for. [`MAX_WORK`] steps take up
    /// to 0.54 s on a fast core of a DGX Spark and 1.2 s on a slow one, so the count ends first, and the same request always
    /// gets the same answer.
    pub const CHECK_TIME: std::time::Duration = std::time::Duration::from_millis(2_500);

    /// What one step of [`crate::written_out`] counts of [`MAX_WORK`], where a definition is joined with something and where
    /// it only stands beside. A step takes llguidance up to 8 us: 40,000 steps are at most about 0.3 s, and two requests at a
    /// time are checked.
    const JOINED_STEP: u64 = 100;
    const BESIDE_STEP: u64 = 40;

    /// Ok, or the reason the grammar is refused (one sentence ending in how to fix it).
    pub fn check(spec: &GrammarSpec) -> Result<(), String> {
        match spec {
            GrammarSpec::Lark(l) => lark(l),
            GrammarSpec::JsonSchema(s) => json(format_args!("the JSON schema"), s),
            GrammarSpec::JsonObject => Ok(()),
            GrammarSpec::Regex(r) => text("the regex", r.len()),
            GrammarSpec::Choice(c) => text("the choice list", c.iter().map(String::len).sum()),
            GrammarSpec::NamedTool { name, parameters } => {
                tool(name, parameters)?;
                brought_in(std::iter::once((name, parameters)))
            }
            GrammarSpec::AnyTools(t) | GrammarSpec::OneOfTools(t) => {
                t.iter().try_for_each(|(n, p)| tool(n, p))?;
                let n: usize = t.iter().map(|(_, p)| serde_json::to_string(p).map_or(0, |s| s.len())).sum();
                if n > JSON_MAX_BYTES {
                    return Err(format!(
                        "the {} tools' parameter schemas are {n} bytes together; the limit is {JSON_MAX_BYTES}: send fewer tools or shorter schemas",
                        t.len()
                    ));
                }
                let x = t.iter().fold(0u64, |a, (_, p)| a.saturating_add(json_expansion(p)));
                if x > JSON_MAX_EXPANSION {
                    return Err(format!(
                        "the {} tools' parameter schemas expand to {x} schema nodes together when their anyOf/oneOf/allOf options are applied to their siblings; the limit is {JSON_MAX_EXPANSION}: send fewer tools, or fewer options beside large sibling keywords",
                        t.len()
                    ));
                }
                brought_in(t.iter().map(|(n, p)| (n, p)))
            }
        }
    }

    fn text(what: &str, n: usize) -> Result<(), String> {
        if n > TEXT_MAX_BYTES {
            return Err(format!("{what} is {n} bytes; the limit is {TEXT_MAX_BYTES}: shorten it"));
        }
        Ok(())
    }

    /// `what` is written only into a message: a tool may have thousands of parameters and a long name.
    fn json(what: std::fmt::Arguments, v: &Json) -> Result<(), String> {
        if !super::spend(super::size(v)) {
            return Ok(());
        }
        let n = serde_json::to_string(v).map_or(0, |s| s.len());
        if n > JSON_MAX_BYTES {
            return Err(format!("{what} is {n} bytes; the limit is {JSON_MAX_BYTES}: shorten it or split the work across requests"));
        }
        let d = json_depth(v);
        if d > JSON_MAX_DEPTH {
            return Err(format!("{what} nests {d} levels deep; the limit is {JSON_MAX_DEPTH}: flatten the nesting"));
        }
        ref_chain(what, v)?;
        let x = json_expansion(v);
        if x > JSON_MAX_EXPANSION {
            return Err(format!(
                "{what} expands to {x} schema nodes when its anyOf/oneOf/allOf options are applied to their siblings; the limit is {JSON_MAX_EXPANSION}: use fewer options beside large sibling keywords, or move those keywords into the options"
            ));
        }
        Ok(())
    }

    /// A tool's parameters schema. The tool-call grammar gives each property's schema its own `%json` (tool_calls_lark),
    /// so llguidance resolves a property's `$ref`s against that property's schema: each is also checked as a root.
    fn tool(name: &str, params: &Json) -> Result<(), String> {
        json(format_args!("tool {name:?}'s parameters schema"), params)?;
        for (k, s) in own(params) {
            ref_chain(format_args!("tool {name:?}'s parameter {k:?} schema"), s)?;
        }
        Ok(())
    }

    /// The parameters whose lists leave no value, such as one reference twice in `oneOf`, for each tool. A forced call takes
    /// them as free text.
    pub(super) fn no_value_fits(tools: &[(String, Json)]) -> Vec<String> {
        let free = |s: &Json, p: &Json| crate::parser::listed(s, p).is_some_and(|l| l.is_empty()) && matches!(super::value_form(s, p), ValueForm::Text);
        let mut names = Vec::new();
        for (n, p) in tools {
            let of: Vec<String> = own(p).filter(|(_, s)| free(s, p)).map(|(k, _)| format!("{k:?}")).collect();
            if !of.is_empty() {
                names.push(format!("{} of {n:?}", of.join(", ")));
            }
        }
        names
    }

    /// The tools whose parameters stand only behind a reference, in options, or under any name. A forced call follows none of
    /// these, so it comes without parameters.
    pub(super) fn without_parameters(tools: &[(String, Json)]) -> Vec<String> {
        let elsewhere = |p: &Json| {
            ["$ref", "allOf", "anyOf", "oneOf", "patternProperties"].iter().any(|k| p.get(k).is_some()) || p.get("additionalProperties").is_some_and(|a| a != &Json::Bool(false))
        };
        tools.iter().filter(|(_, p)| own(p).next().is_none() && elsewhere(p)).map(|(n, _)| format!("{n:?}")).collect()
    }

    /// One line in the server's log for the tools whose forced calls have no parameters ([`without_parameters`]). Another for parameters of a forced call that no value fits.
    pub(super) fn log_not_enforced(spec: &GrammarSpec) {
        let one;
        let tools = match spec {
            GrammarSpec::NamedTool { name, parameters } => {
                one = [(name.clone(), parameters.clone())];
                &one[..]
            }
            GrammarSpec::AnyTools(t) | GrammarSpec::OneOfTools(t) => t,
            _ => return,
        };
        let empty = without_parameters(tools);
        if !empty.is_empty() {
            eprintln!("dgx-server: warning: a forced call of these tools comes without parameters, as their schemas have no \"properties\" at the top: {}", empty.join(", "));
        }
        let free = no_value_fits(tools);
        if !free.is_empty() {
            eprintln!("dgx-server: warning: a forced call takes any text for parameters that no value fits: {}", free.join("; "));
        }
    }

    /// What the parameters of the tools bring into the grammar beyond their schemas: the values of a list, written out,
    /// and the definitions that stand beside a schema ([`super::with_definitions`]). Both count once for each parameter
    /// that uses them. A parameter with listed texts beside JSON is refused here.
    fn brought_in<'a>(tools: impl Iterator<Item = (&'a String, &'a Json)> + Clone) -> Result<(), String> {
        let mut nodes = tools.clone().fold(0u64, |a, (_, p)| a.saturating_add(json_expansion(p)));
        let mut bytes = 0;
        let fits = |bytes: usize, nodes: u64| match bytes > LARK_MAX_BYTES || nodes > JSON_MAX_EXPANSION {
            true => Err(format!(
                "the listed values and the definitions that the tools' parameters use are {bytes} bytes and expand to {nodes} schema nodes, counted once for each use; the limits are {LARK_MAX_BYTES} and {JSON_MAX_EXPANSION}: send fewer tools, shorter lists or shorter definitions"
            )),
            false => Ok(()),
        };
        for (name, params) in tools {
            for (k, schema) in own(params) {
                let form = super::value_form(schema, params);
                match &form {
                    // each text in quotes with a separator, and the rule's own words
                    ValueForm::OneOf(texts) => {
                        bytes += 64 + texts.iter().map(|t| super::lark_string(t).len() + 3).sum::<usize>();
                        fits(bytes, nodes)?;
                    }
                    ValueForm::Json(_) | ValueForm::Text => {}
                    ValueForm::TextsBesideJson => {
                        return Err(format!(
                            "tool {name:?} cannot be forced: its parameter {k:?} allows listed texts beside numbers, objects or arrays, and a call cannot be held to both. Give the parameter one kind of value, or leave the choice of the tool to the model"
                        ));
                    }
                }
                let ValueForm::Json(s) = &form else { continue };
                // The limits hold for the schema as llguidance gets it.
                let whole = super::with_null(s);
                let more = matches!(s, Cow::Owned(_)) || whole != super::without_notes(s);
                if !super::spend(written_out_work(&whole, more)) {
                    return Ok(());
                }
                if more {
                    json(format_args!("tool {name:?}'s parameter {k:?} schema with the definitions it refers to"), &whole)?;
                    bytes += serde_json::to_string(&whole).map_or(0, |s| s.len());
                    nodes = nodes.saturating_add(json_expansion(&whole));
                }
                fits(bytes, nodes)?;
            }
        }
        Ok(())
    }

    /// The work of llguidance for the JSON schema `s` of a parameter. Nothing where the tool's own schema says it all (`more`
    /// is false) and joins no definition: [`JSON_MAX_BYTES`] and [`JSON_MAX_EXPANSION`] hold for that.
    fn written_out_work(s: &Json, more: bool) -> usize {
        let (beside, joined) = crate::written_out::steps(s);
        (JOINED_STEP * joined + if more { BESIDE_STEP * beside } else { 0 }) as usize
    }

    fn ref_chain(what: std::fmt::Arguments, v: &Json) -> Result<(), String> {
        if !super::spend(super::size(v)) {
            return Ok(());
        }
        let r = json_ref_depth(v);
        if r > JSON_MAX_REF_DEPTH {
            return Err(format!(
                "{what} chains $ref definitions {r} levels deep, nesting counted; the limit is {JSON_MAX_REF_DEPTH}: inline short definitions or merge them, so fewer $ref hops follow one another"
            ));
        }
        Ok(())
    }

    /// The heaviest chain of `$ref` lowerings in the schema `v`. llguidance 1.9.1, built without its
    /// `referencing` feature, lowers each distinct `$ref` string once, recursively, where it first meets it
    /// (json/schema.rs define_ref), and resolves only `#`, `#/` and `#/a/b/...` against the root, a segment being an
    /// object key as written or an array index (json/context_simple/context.rs lookup_resource). Here each distinct
    /// resolvable `$ref` string is a node weighing its target's nesting ([`json_depth`]), the root is a node weighing
    /// its own, and a node has an edge to every `$ref` string inside its target. The result is the heaviest path from
    /// the root through the graph's strongly connected components, a component weighing all its nodes, so a cycle or
    /// a chain is never undercounted. Counted without recursion; each distinct target is scanned once. Each scan and each
    /// edge counts as work; once that is spent, the answer means nothing: who counts throws it away.
    pub fn json_ref_depth(v: &Json) -> usize {
        let mut ids: HashMap<&str, usize> = HashMap::new();
        let mut body: Vec<&Json> = vec![v];
        let mut scanned: HashMap<*const Json, (Vec<&str>, usize)> = HashMap::new();
        let mut w: Vec<usize> = Vec::new();
        let mut edges: Vec<Vec<usize>> = Vec::new();
        let mut i = 0;
        while i < body.len() {
            let t = body[i];
            let mut looked = 0;
            let (refs, depth) = scanned.entry(t as *const Json).or_insert_with(|| {
                let (mut out, mut st) = (Vec::new(), vec![t]);
                while let Some(x) = st.pop() {
                    looked += 1;
                    match x {
                        Json::Array(a) => st.extend(a.iter()),
                        Json::Object(o) => {
                            if let Some(Json::String(r)) = o.get("$ref") {
                                out.push(r.as_str());
                            }
                            st.extend(o.values());
                        }
                        _ => {}
                    }
                }
                (out, json_depth(t))
            });
            if !crate::work::spend(looked + refs.iter().map(|r| 1 + r.len() / 32).sum::<usize>()) {
                return 0;
            }
            w.push(*depth);
            let mut out = Vec::with_capacity(refs.len());
            for &mut r in refs {
                if let Some(&id) = ids.get(r) {
                    out.push(id);
                } else if let Some(target) = resolve_ref(v, r) {
                    ids.insert(r, body.len());
                    out.push(body.len());
                    body.push(target);
                }
            }
            edges.push(out);
            i += 1;
        }
        heaviest_path(&edges, &w)
    }

    /// `r` resolved against `root` as llguidance 1.9.1 resolves it without `referencing`; None where it errs.
    pub(crate) fn resolve_ref<'a>(root: &'a Json, r: &str) -> Option<&'a Json> {
        if r == "#" || r == "#/" {
            return Some(root);
        }
        let mut c = root;
        for seg in r.strip_prefix("#/")?.split('/') {
            c = match c {
                Json::Array(a) => a.get(seg.parse::<usize>().ok()?)?,
                _ => c.get(seg)?,
            };
        }
        Some(c)
    }

    /// The heaviest path from node 0 through the strongly connected components of `edges`, each component weighing
    /// the sum of its nodes' `w`. Kosaraju, without recursion: the second pass finds the components in topological
    /// order, so every edge between two components goes from a lower index to a higher one.
    fn heaviest_path(edges: &[Vec<usize>], w: &[usize]) -> usize {
        let n = edges.len();
        let (mut seen, mut order) = (vec![false; n], Vec::with_capacity(n));
        for s in 0..n {
            if seen[s] {
                continue;
            }
            seen[s] = true;
            let mut st = vec![(s, 0usize)];
            while let Some(top) = st.last_mut() {
                let (u, k) = *top;
                if k < edges[u].len() {
                    top.1 += 1;
                    let x = edges[u][k];
                    if !seen[x] {
                        seen[x] = true;
                        st.push((x, 0));
                    }
                } else {
                    order.push(u);
                    st.pop();
                }
            }
        }
        let mut rev = vec![Vec::new(); n];
        for (u, out) in edges.iter().enumerate() {
            for &x in out {
                rev[x].push(u);
            }
        }
        let (mut comp, mut members) = (vec![usize::MAX; n], Vec::<Vec<usize>>::new());
        for &s in order.iter().rev() {
            if comp[s] != usize::MAX {
                continue;
            }
            let c = members.len();
            comp[s] = c;
            let (mut m, mut st) = (Vec::new(), vec![s]);
            while let Some(u) = st.pop() {
                m.push(u);
                for &x in &rev[u] {
                    if comp[x] == usize::MAX {
                        comp[x] = c;
                        st.push(x);
                    }
                }
            }
            members.push(m);
        }
        let mut best = vec![0usize; members.len()];
        for c in (0..members.len()).rev() {
            let own = members[c].iter().fold(0usize, |a, &u| a.saturating_add(w[u]));
            let next = members[c].iter().flat_map(|&u| edges[u].iter()).filter(|&&x| comp[x] != c).map(|&x| best[comp[x]]).max().unwrap_or(0);
            best[c] = own.saturating_add(next);
        }
        if n == 0 { 0 } else { best[comp[0]] }
    }

    /// The schema nodes llguidance may build when it applies each anyOf/oneOf/allOf option to its siblings (an
    /// upper estimate). An object with combinators has `A` alternatives: the sum of its anyOf options' alternatives,
    /// times the same for oneOf, times the product over allOf members (an option without combinators is 1). Its cost
    /// is `A x (its nodes + the largest local definition if a $ref is under it + its children's cost)`, so widths
    /// multiply along a path; any other object or array costs its children's sum. Call after [`json_depth`] is
    /// bounded: the walk recurses once per level.
    pub fn json_expansion(v: &Json) -> u64 {
        let defs = ["$defs", "definitions"]
            .iter()
            .filter_map(|k| v.get(k).and_then(Json::as_object))
            .flat_map(|o| o.values())
            .map(json_nodes)
            .max()
            .unwrap_or(0);
        expansion_walk(v, defs).3
    }

    /// Every JSON value in `v`, counted without recursion.
    fn json_nodes(v: &Json) -> u64 {
        let (mut n, mut st) = (0u64, vec![v]);
        while let Some(v) = st.pop() {
            n += 1;
            match v {
                Json::Array(a) => st.extend(a.iter()),
                Json::Object(o) => st.extend(o.values()),
                _ => {}
            }
        }
        n
    }

    /// (alternatives, nodes, a $ref under it, cost) of `v`.
    fn expansion_walk(v: &Json, defs: u64) -> (u64, u64, bool, u64) {
        match v {
            Json::Array(a) => a.iter().fold((1, 1, false, 0), |(_, n, r, c), x| {
                let (_, xn, xr, xc) = expansion_walk(x, defs);
                (1, n.saturating_add(xn), r || xr, c.saturating_add(xc))
            }),
            Json::Object(o) => {
                let (mut nodes, mut has_ref, mut cost) = (1u64, o.contains_key("$ref"), 0u64);
                let (mut any, mut one, mut all) = (0u64, 0u64, 1u64);
                for (k, x) in o {
                    match (k.as_str(), x.as_array()) {
                        (key @ ("anyOf" | "oneOf" | "allOf"), Some(opts)) => {
                            nodes = nodes.saturating_add(1);
                            for opt in opts {
                                let (oa, on, or, oc) = expansion_walk(opt, defs);
                                nodes = nodes.saturating_add(on);
                                has_ref |= or;
                                cost = cost.saturating_add(oc);
                                match key {
                                    "anyOf" => any = any.saturating_add(oa),
                                    "oneOf" => one = one.saturating_add(oa),
                                    _ => all = all.saturating_mul(oa),
                                }
                            }
                        }
                        _ => {
                            let (_, xn, xr, xc) = expansion_walk(x, defs);
                            nodes = nodes.saturating_add(xn);
                            has_ref |= xr;
                            cost = cost.saturating_add(xc);
                        }
                    }
                }
                let alts = any.max(1).saturating_mul(one.max(1)).saturating_mul(all);
                if alts > 1 {
                    let size = nodes.saturating_add(if has_ref { defs } else { 0 });
                    cost = alts.saturating_mul(size.saturating_add(cost));
                }
                (alts, nodes, has_ref, cost)
            }
            _ => (1, 1, false, 0),
        }
    }

    /// Objects and arrays nested in `v` (`{"type": "integer"}` is 1, a scalar 0), counted without recursion.
    pub fn json_depth(v: &Json) -> usize {
        let (mut max, mut st) = (0, vec![(v, 1usize)]);
        while let Some((v, d)) = st.pop() {
            match v {
                Json::Array(a) => {
                    max = max.max(d);
                    st.extend(a.iter().map(|x| (x, d + 1)));
                }
                Json::Object(o) => {
                    max = max.max(d);
                    st.extend(o.values().map(|x| (x, d + 1)));
                }
                _ => {}
            }
        }
        max
    }

    fn lark(src: &str) -> Result<(), String> {
        if src.len() > LARK_MAX_BYTES {
            return Err(format!("the Lark grammar is {} bytes; the limit is {LARK_MAX_BYTES}: shorten it or split the work across requests", src.len()));
        }
        let defs = lark_defs(src);
        if defs.len() > LARK_MAX_RULES {
            return Err(format!(
                "the Lark grammar defines {} rules and terminals; the limit is {LARK_MAX_RULES}: merge rules (alternatives a | b, repetition x+ or x*) or split the grammar",
                defs.len()
            ));
        }
        let (d, from) = lark_chain(&defs);
        if d > LARK_MAX_CHAIN {
            return Err(format!(
                "the Lark grammar's rule-reference chain is {d} levels deep, nested groups counted (from {from}); the limit is {LARK_MAX_CHAIN}: flatten the chain with repetition (item+ or item*) instead of rules that each reference the next, and nest fewer groups"
            ));
        }
        // Each `%json` schema gets the JSON schema limits, and their expansions add up. Every `%json` in the text
        // counts, comments and strings included (fail closed); one that is not followed by JSON is the parser's to
        // refuse.
        let mut x = 0u64;
        for (k, _) in src.match_indices("%json") {
            if let Some(Ok(v)) = serde_json::Deserializer::from_str(&src[k + 5..]).into_iter::<Json>().next() {
                json(format_args!("a %json schema in the Lark grammar"), &v)?;
                x = x.saturating_add(json_expansion(&v));
            }
        }
        if x > JSON_MAX_EXPANSION {
            return Err(format!(
                "the Lark grammar's %json schemas expand to {x} schema nodes together when their anyOf/oneOf/allOf options are applied to their siblings; the limit is {JSON_MAX_EXPANSION}: use fewer or smaller %json schemas"
            ));
        }
        Ok(())
    }

    /// The end of the rule or terminal name starting at `i`, split as llguidance 1.9.1's Lark lexer splits names: a rule
    /// is `_?[a-z][_a-z0-9-]*`, a terminal `_?[A-Z][_A-Z0-9-]*` (so `r1Q` is the rule `r1`, then the terminal `Q`).
    fn name_end(b: &[u8], i: usize) -> Option<usize> {
        let mut j = i + usize::from(b.get(i) == Some(&b'_'));
        let lower = match b.get(j) {
            Some(c) if c.is_ascii_lowercase() => true,
            Some(c) if c.is_ascii_uppercase() => false,
            _ => return None,
        };
        j += 1;
        while let Some(&c) = b.get(j) {
            let case = if lower { c.is_ascii_lowercase() } else { c.is_ascii_uppercase() };
            if !(case || c.is_ascii_digit() || c == b'_' || c == b'-') {
                break;
            }
            j += 1;
        }
        Some(j)
    }

    /// A Lark source's definitions, in order: (name, the names its body mentions, its deepest group nesting).
    ///
    /// The nesting counts `(` and `[` groups and, on top of the group a `/regex/` sits in, the regex's own `(` groups:
    /// each level adds stack frames to the lowering as a rule reference does (measured: less than a reference).
    ///
    /// The scan mirrors llguidance 1.9.1's Lark lexer (lark/lexer.rs) and fails closed: it may see more definitions
    /// and references than the parser does, never fewer, for any grammar the parser accepts (only those reach the
    /// recursive lowering). An item starts a line, so the first name on a line (after `?` or `!`) is a definition,
    /// whatever header follows it (`.priority`, `::_`, `{params}`, `[attributes]`); every later name is a reference of
    /// the definition before it. `#` and `//` comments, JSON strings with their `i` flag, `/regex/` with its
    /// `[imslux]*` flags (the regex may span lines), `<special>`
    /// tokens and the JSON value after `%json`, `%regex` and `%llguidance` hold no names; a `%lark { ... }` block is
    /// scanned as Lark, its first definition allowed right after the brace. Duplicate names stay separate definitions
    /// here (each counts toward the rule limit); [`lark_chain`] merges them.
    pub fn lark_defs(src: &str) -> Vec<(String, Vec<String>, usize)> {
        let b = src.as_bytes();
        let (mut i, mut first, mut defs) = (0usize, true, Vec::<(String, Vec<String>, usize)>::new());
        // the group depth at this point of the current definition
        let mut depth = 0usize;
        let nest = |defs: &mut Vec<(String, Vec<String>, usize)>, d: usize| {
            if let Some(last) = defs.last_mut() {
                last.2 = last.2.max(d);
            }
        };
        let to_eol = |mut i: usize| {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            i
        };
        while i < b.len() {
            let c = b[i];
            match c {
                b'\n' => {
                    first = true;
                    i += 1;
                }
                b' ' | b'\t' | b'\r' => i += 1,
                b'?' | b'!' if first => i += 1,
                b'#' => i = to_eol(i),
                b'/' if b.get(i + 1) == Some(&b'/') => i = to_eol(i),
                b'/' => {
                    // `/(\\.|[^/\\])+/`: newlines included; its unescaped `(` groups nest on top of `depth`
                    i += 1;
                    let (mut rx, mut rx_max) = (0usize, 0usize);
                    while i < b.len() && b[i] != b'/' {
                        match b[i] {
                            b'\\' => i += 1,
                            b'(' => {
                                rx += 1;
                                rx_max = rx_max.max(rx);
                            }
                            b')' => rx = rx.saturating_sub(1),
                            _ => {}
                        }
                        i += 1;
                    }
                    i += 1;
                    // the regex's flags, `[imslux]*`, belong to the token: `/z/ir1` is `/z/i`, then the rule `r1`
                    while i < b.len() && matches!(b[i], b'i' | b'm' | b's' | b'l' | b'u' | b'x') {
                        i += 1;
                    }
                    nest(&mut defs, depth + rx_max);
                    first = false;
                }
                b'(' | b'[' => {
                    depth += 1;
                    nest(&mut defs, depth);
                    i += 1;
                    first = false;
                }
                b')' | b']' => {
                    depth = depth.saturating_sub(1);
                    i += 1;
                    first = false;
                }
                b'"' => {
                    // a JSON string, which cannot hold a raw newline
                    i += 1;
                    while i < b.len() && b[i] != b'"' && b[i] != b'\n' {
                        i += if b[i] == b'\\' { 2 } else { 1 };
                    }
                    // a closed string may carry the `i` flag (`"(...)*"(i|)`): `"w"ir1` is `"w"i`, then the rule `r1`
                    let closed = b.get(i) == Some(&b'"');
                    i += 1;
                    if closed && b.get(i) == Some(&b'i') {
                        i += 1;
                    }
                    first = false;
                }
                b'<' => {
                    // `<[^<>\s]+>`; anything else is a single byte
                    let mut j = i + 1;
                    while j < b.len() && !matches!(b[j], b'<' | b'>' | b' ' | b'\t' | b'\n' | b'\r') {
                        j += 1;
                    }
                    i = if b.get(j) == Some(&b'>') && j > i + 1 { j + 1 } else { i + 1 };
                    first = false;
                }
                b'%' => {
                    let s = i + 1;
                    i = s;
                    while i < b.len() && b[i].is_ascii_lowercase() {
                        i += 1;
                    }
                    match &src[s..i] {
                        "json" | "regex" | "llguidance" => {
                            // the JSON value that follows, measured as llguidance measures it
                            let mut it = serde_json::Deserializer::from_slice(&b[i..]).into_iter::<serde::de::IgnoredAny>();
                            // not JSON: the parser rejects the grammar; the scan goes on regardless
                            if let Some(Ok(_)) = it.next() {
                                i += it.byte_offset();
                            }
                            first = false;
                        }
                        "lark" => {
                            while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
                                i += 1;
                            }
                            if b.get(i) == Some(&b'{') {
                                i += 1;
                                first = true;
                            }
                        }
                        // `%override rule: ...`: the definition follows on this line
                        "override" => {}
                        _ => first = false,
                    }
                }
                c if c.is_ascii_digit() => {
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                    first = false;
                }
                _ => match name_end(b, i) {
                    Some(j) => {
                        let name = src[i..j].to_string();
                        if first {
                            defs.push((name, Vec::new(), 0));
                            depth = 0;
                        } else if let Some(d) = defs.last_mut() {
                            d.1.push(name);
                        }
                        i = j;
                        first = false;
                    }
                    None => {
                        i += 1;
                        first = false;
                    }
                },
            }
        }
        defs
    }

    /// An upper bound on the lowering's recursion depth, whatever order it visits rules in: llguidance lowers each
    /// rule and terminal once (later references reuse it), so its stack is a simple path through the reference graph.
    /// Each definition weighs 1 plus its group nesting (what one level of the path adds to the stack, at most), and
    /// the bound is the heaviest path through the graph's strongly connected components, each weighing the sum of its
    /// members (a path can visit every definition in a cycle). One node per name: definitions sharing a name are
    /// merged (the heaviest weight, their references united; llguidance lowers a name once), so the graph is never
    /// larger than the source's names and references. Returns (bound, a name the heaviest path starts from);
    /// iterative Tarjan, without recursion.
    pub fn lark_chain(defs: &[(String, Vec<String>, usize)]) -> (usize, String) {
        let mut idx: HashMap<&str, usize> = HashMap::new();
        let mut names: Vec<&str> = Vec::new();
        for (name, _, _) in defs {
            idx.entry(name.as_str()).or_insert_with(|| {
                names.push(name.as_str());
                names.len() - 1
            });
        }
        let n = names.len();
        let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut weight = vec![0usize; n];
        for (name, refs, nest) in defs {
            let k = idx[name.as_str()];
            edges[k].extend(refs.iter().filter_map(|m| idx.get(m.as_str()).copied()));
            weight[k] = weight[k].max(1 + nest);
        }
        for e in &mut edges {
            e.sort_unstable();
            e.dedup();
        }
        const NONE: usize = usize::MAX;
        let (mut index, mut low, mut on) = (vec![NONE; n], vec![0usize; n], vec![false; n]);
        let (mut comp, mut stack, mut ncomp, mut next) = (vec![NONE; n], Vec::new(), 0usize, 0usize);
        for r in 0..n {
            if index[r] != NONE {
                continue;
            }
            index[r] = next;
            low[r] = next;
            next += 1;
            stack.push(r);
            on[r] = true;
            let mut call = vec![(r, 0usize)];
            while let Some(&(v, e)) = call.last() {
                if e < edges[v].len() {
                    call.last_mut().unwrap().1 += 1;
                    let w = edges[v][e];
                    if index[w] == NONE {
                        index[w] = next;
                        low[w] = next;
                        next += 1;
                        stack.push(w);
                        on[w] = true;
                        call.push((w, 0));
                    } else if on[w] {
                        low[v] = low[v].min(index[w]);
                    }
                } else {
                    call.pop();
                    if let Some(&(p, _)) = call.last() {
                        low[p] = low[p].min(low[v]);
                    }
                    if low[v] == index[v] {
                        loop {
                            let w = stack.pop().unwrap();
                            on[w] = false;
                            comp[w] = ncomp;
                            if w == v {
                                break;
                            }
                        }
                        ncomp += 1;
                    }
                }
            }
        }
        // Tarjan numbers a component after every component it reaches, so successors come first.
        let mut members = vec![Vec::new(); ncomp];
        for v in 0..n {
            members[comp[v]].push(v);
        }
        let mut best = vec![0usize; ncomp];
        let (mut top, mut from) = (0usize, String::new());
        for c in 0..ncomp {
            let mut tail = 0;
            for &v in &members[c] {
                for &w in &edges[v] {
                    if comp[w] != c {
                        tail = tail.max(best[comp[w]]);
                    }
                }
            }
            best[c] = members[c].iter().map(|&v| weight[v]).sum::<usize>() + tail;
            if best[c] > top {
                top = best[c];
                from = names[members[c][0]].to_string();
            }
        }
        (top, from)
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

/// How a tool parameter's value is written in a forced call. A string is written as it is; every other value is JSON.
#[derive(Debug, PartialEq)]
enum ValueForm<'a> {
    /// Any text without the closing tag. Also for a string beside a type with free values (`anyOf` of an enum and an
    /// integer), so there the enum is not enforced.
    Text,
    /// One of these, written as the chat template writes them: strings raw, everything else as Python's JSON.
    OneOf(Vec<String>),
    /// JSON for this schema. Owned: the parameter's schema with the tool's definitions beside it.
    Json(Cow<'a, Json>),
    /// Listed texts beside numbers, objects or arrays, with a reference among them. The texts are written without quotes and
    /// everything else is JSON; no rule here holds a call to both, so [`limits::check`] refuses the request.
    TextsBesideJson,
}

/// The most listed texts of one request that [`GrammarCompiler::reads_back`] writes and reads.
const MAX_DOUBTFUL: usize = 20_000;

/// The `properties` of a tool's parameters schema: the parameters that a forced call can have.
pub(crate) fn own(parameters: &Json) -> impl Iterator<Item = (&String, &Json)> {
    parameters.get("properties").and_then(Json::as_object).into_iter().flatten()
}

fn own_texts(call: &[(&str, &str)]) -> Vec<(String, String)> {
    call.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

/// The reader's settings for one tool whose parameters are all free texts. Without `known` names it takes any.
fn text_tool(name: &str, known: &[&str]) -> crate::parser::ParseOptions {
    let properties: serde_json::Map<String, Json> = known.iter().map(|k| (k.to_string(), serde_json::json!({"type": "string"}))).collect();
    let tool = serde_json::json!({"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": properties}}});
    crate::parser::ParseOptions { tools: vec![tool], ..Default::default() }
}

/// The parameters of the one call that was read, when it is one.
fn texts_of(read: crate::parser::Parsed) -> Option<Vec<(String, String)>> {
    let [call] = &read.tool_calls?[..] else { return None };
    let arguments: serde_json::Map<String, Json> = serde_json::from_str(call.sent_arguments()).ok()?;
    arguments.into_iter().map(|(k, v)| Some((k, v.as_str()?.to_string()))).collect()
}

/// The form of a parameter with the schema `schema` in a tool whose `parameters` are `root`.
fn value_form<'a>(schema: &'a Json, root: &'a Json) -> ValueForm<'a> {
    let free = names_text(schema);
    // A list goes to llguidance as JSON when that says the same. It does not for a string, which JSON puts in quotes that
    // the template does not write and the parser keeps.
    if let Some(values) = crate::parser::listed(schema, root).filter(|l| !l.is_empty() && (free || l.iter().any(|v| v.is_string()))) {
        // Many references can bring the same long text: it is copied once.
        let mut seen = HashSet::new();
        let more = if free { other_spellings(&values, schema, root) } else { Vec::new() };
        let text = |v: &'a Json| v.as_str().map_or_else(|| Cow::Owned(crate::parser::written(v)), Cow::Borrowed);
        let texts = values.into_iter().map(text).chain(more.into_iter().map(Cow::Owned));
        return ValueForm::OneOf(texts.filter(|t| !seen.contains(t) && seen.insert(t.clone())).map(Cow::into_owned).collect());
    }
    // No value fits everything that stands beside the list: a list of texts holds by itself.
    if let Some(texts) = schema.get("enum").and_then(Json::as_array).and_then(|l| l.iter().map(|v| v.as_str().map(str::to_string)).collect::<Option<Vec<_>>>()).filter(|l| !l.is_empty()) {
        return ValueForm::OneOf(texts);
    }
    // Where any text is allowed, JSON would put it in quotes, which stay in the value. This text stands in no list.
    if free || crate::parser::allows(&Json::from("\u{1}"), schema, root) {
        return ValueForm::Text;
    }
    match with_definitions(schema, root) {
        None => ValueForm::Json(Cow::Borrowed(schema)),
        Some((_, true)) if crate::parser::allowed_kinds(schema, root) & crate::parser::STRING != 0 => ValueForm::TextsBesideJson,
        Some((whole, _)) => ValueForm::Json(Cow::Owned(whole)),
    }
}

/// The other spellings of null, true and false among `values` that the reader takes for these values. Where a schema names
/// no type, or text, models may write them so, and every text passed there before lists were enforced.
fn other_spellings(values: &[&Json], schema: &Json, root: &Json) -> Vec<String> {
    let of = |v: &Json| match v {
        // Muse's reader takes JSON's own spelling alone.
        _ if cfg!(dgx_muse) => &[][..],
        Json::Null => &["NULL", "Null"][..],
        Json::Bool(true) => &["True", "TRUE", "1"],
        Json::Bool(false) => &["False", "FALSE", "0"],
        _ => &[],
    };
    let read = |t: &&&str, v: &Json| crate::parser::reads_as(t, schema, root, v);
    values.iter().flat_map(|v| of(v).iter().filter(|t| read(t, v)).map(|t| t.to_string())).collect()
}

/// Whether `schema`, without its references, leaves a parameter's value free text: it names no type, or a string.
fn names_text(schema: &Json) -> bool {
    let types = schema_types(schema);
    types.is_empty() || types.iter().any(|t| t == "string")
}

/// The Lark of a parameter's value and its closing tag `closer` (a Lark string). `id` is the parameter's own; it names
/// the terminal of a list, whose definition follows on a line of its own. A list is one terminal together with the
/// closing tag for two reasons. As terminals of their own, `<` could not be chosen beside `<<`: the lexer takes the
/// longest match, so it reads the `<` of the closing tag as part of the value. And llguidance allows 2,000 items in a
/// parser row, of which each value would be one.
fn value_rule(schema: &Json, root: &Json, id: &str, closer: &str) -> String {
    match value_form(schema, root) {
        ValueForm::OneOf(texts) => {
            let any = texts.iter().map(|t| lark_string(t)).collect::<Vec<_>>().join(" | ");
            let list = format!("LIST{id}");
            format!("{list}\n{list}: ({any}) {closer}")
        }
        ValueForm::Json(s) if !spend(2 * size(&s)) => "STRBODY".to_string(),
        ValueForm::Json(s) => format!("%json {} {closer}", serde_json::to_string(&bounded_blanks(&with_null(&s))).unwrap_or_else(|_| "{}".into())),
        ValueForm::Text | ValueForm::TextsBesideJson => "STRBODY".to_string(),
    }
}

/// A copy of `schema` that also holds the definitions of `root` that it refers to: llguidance looks a reference up in the
/// schema that it is given. Each stands in its table (`$defs` or `definitions`) under the name as the reference writes
/// it, because llguidance does not resolve `~0` and `~1`. The flag: every reference leads to a definition. Only the places
/// that llguidance 1.9.1 compiles count (json/schema.rs compile_type, compile_array and compile_object). None when
/// nothing is missing, and when a name means one definition in `schema` and another in `root`.
fn with_definitions(schema: &Json, root: &Json) -> Option<(Json, bool)> {
    let table = |of: &'static str| schema.get(of).and_then(Json::as_object).into_iter().flatten().map(move |d| (of, d));
    if table("$defs").chain(table("definitions")).any(|(of, (name, own))| root.get(of).and_then(|t| t.get(name)).is_some_and(|t| t != own)) {
        return None;
    }
    let mut missing: Vec<(&str, &str, &Json)> = Vec::new();
    let (mut names, mut references, mut complete) = (HashSet::new(), HashSet::new(), true);
    let mut left = vec![schema];
    while let Some(s) = left.pop() {
        if !spend(1 + s.as_object().map_or(0, crate::parser::type_names)) {
            return None;
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            left.extend(s.get(key).and_then(Json::as_array).into_iter().flatten());
        }
        if !spend(s.get("$ref").and_then(Json::as_str).map_or(0, |r| r.len() / 32)) {
            return None;
        }
        let is = |kind: &str| match s.get("type") {
            Some(Json::Array(kinds)) => kinds.iter().any(|k| k == kind),
            Some(k) => k == kind,
            None => true,
        };
        if is("array") {
            match (s.get("items"), s.get("additionalItems")) {
                (Some(Json::Array(first)), rest) => left.extend(first.iter().chain(rest)),
                (items, Some(_)) => left.extend(items),
                (items, None) => left.extend(s.get("prefixItems").and_then(Json::as_array).into_iter().flatten().chain(items)),
            }
        }
        if is("object") {
            for key in ["properties", "patternProperties"] {
                left.extend(s.get(key).and_then(Json::as_object).into_iter().flat_map(|o| o.values()));
            }
            left.extend(s.get("additionalProperties"));
        }
        let Some(reference) = s.get("$ref").and_then(Json::as_str).filter(|r| references.insert(*r)) else { continue };
        let place = reference.strip_prefix("#/").and_then(|r| r.split_once('/')).filter(|(t, _)| matches!(*t, "$defs" | "definitions"));
        let target = place.and_then(|(table, path)| {
            let name = path.split('/').next().unwrap_or(path);
            if schema.get(table).and_then(|t| t.get(name)).is_some() {
                return limits::resolve_ref(schema, reference);
            }
            let definition = root.pointer(&format!("/{table}/{name}"))?;
            if names.insert((table, name)) {
                missing.push((table, name, definition));
            }
            root.pointer(&reference[1..])
        });
        complete &= target.is_some();
        left.extend(target);
    }
    if missing.is_empty() {
        return None;
    }
    if !spend(size(schema) + missing.iter().map(|(_, _, d)| size(d)).sum::<usize>()) {
        return None;
    }
    let mut whole = schema.clone();
    for (table, name, definition) in missing {
        if let Some(t) = whole.as_object_mut()?.entry(table).or_insert_with(|| serde_json::json!({})).as_object_mut() {
            t.insert(name.into(), definition.clone());
        }
    }
    Some((whole, complete))
}

/// Keywords of OpenAPI and JSON Schema that say nothing about a value and that llguidance does not know as such. Beside a
/// reference it would write the definition out again for each of the six types.
fn is_note(key: &str) -> bool {
    matches!(key, "nullable" | "deprecated" | "example" | "externalDocs" | "discriminator" | "xml") || (key.starts_with("x-") && key != "x-guidance")
}

/// The keys on the way to what the references in `schema` name. What stands directly in a table of schemas, as in
/// `#/$defs/NAME`, is no keyword and not among them.
fn on_a_way(schema: &Json) -> Keys<'_> {
    let (mut keys, mut rest) = (Keys::new(), vec![schema]);
    while let Some(v) = rest.pop() {
        match v {
            Json::Array(a) => rest.extend(a),
            Json::Object(o) => {
                if let Some(way) = o.get("$ref").and_then(Json::as_str).and_then(|r| r.strip_prefix("#/")) {
                    let mut table = false;
                    for key in way.split('/') {
                        if !table && is_note(key) {
                            keys.insert(key);
                        }
                        table = !table && matches!(key, "properties" | "patternProperties" | "$defs" | "definitions");
                    }
                }
                rest.extend(o.values());
            }
            _ => {}
        }
    }
    keys
}

/// A copy of `schema` without notes ([`is_note`]).
fn without_notes(schema: &Json) -> Json {
    fn change(schema: &Json, keep: &Keys) -> Json {
        match schema {
            Json::Object(s) => Json::Object(within(s, keep, change)),
            _ => schema.clone(),
        }
    }
    change(schema, &on_a_way(schema))
}

type Keys<'a> = std::collections::HashSet<&'a str>;

/// A copy of the schema `s` without the notes that are not in `keep`, with `change` done to each schema in it.
fn within(s: &serde_json::Map<String, Json>, keep: &Keys, change: fn(&Json, &Keys) -> Json) -> serde_json::Map<String, Json> {
    let change = |v: &Json| change(v, keep);
    let each = |(key, value): (&String, &Json)| {
        let value = match (key.as_str(), value) {
            ("properties" | "patternProperties" | "$defs" | "definitions", Json::Object(o)) => Json::Object(o.iter().map(|(k, v)| (k.clone(), change(v))).collect()),
            ("anyOf" | "oneOf" | "allOf" | "prefixItems" | "items", Json::Array(a)) => Json::Array(a.iter().map(&change).collect()),
            ("items" | "additionalItems" | "additionalProperties", _) => change(value),
            _ => value.clone(),
        };
        (key.clone(), value)
    };
    s.iter().filter(|(k, _)| !is_note(k) || keep.contains(k.as_str())).map(each).collect()
}

/// `schema` for llguidance: without notes, and with OpenAPI's `nullable: true` written as JSON Schema writes it, since
/// llguidance does not know the keyword: null among the types and in the list of values, or as a second option where the
/// schema names no type.
fn with_null(schema: &Json) -> Json {
    null_in(schema, &on_a_way(schema))
}

fn null_in(schema: &Json, keep: &Keys) -> Json {
    let Json::Object(s) = schema else { return schema.clone() };
    let mut out = within(s, keep, null_in);
    if s.get("nullable") != Some(&Json::Bool(true)) {
        return Json::Object(out);
    }
    let null = |l: &mut Vec<Json>, v: Json| if !l.contains(&v) { l.push(v) };
    let mut kinds = match out.get("type") {
        Some(Json::Array(kinds)) => kinds.clone(),
        Some(kind) => vec![kind.clone()],
        None => Vec::new(),
    };
    // `const` and the options of `anyOf` and its like hold beside the type, so null needs an option of its own
    if kinds.is_empty() || ["const", "anyOf", "oneOf", "allOf", "$ref"].iter().any(|k| out.contains_key(*k)) {
        let tables: Vec<(String, Json)> = ["$defs", "definitions"].iter().filter_map(|t| Some((t.to_string(), out.remove(*t)?))).collect();
        let mut whole = serde_json::Map::from_iter([("anyOf".to_string(), serde_json::json!([out, {"type": "null"}]))]);
        whole.extend(tables);
        return Json::Object(whole);
    }
    null(&mut kinds, Json::from("null"));
    out.insert("type".into(), Json::Array(kinds));
    if let Some(Json::Array(values)) = out.get_mut("enum") {
        null(values, Json::Null);
    }
    Json::Object(out)
}

/// The most blank characters in a row between two parts of constrained JSON: enough to indent the deepest schema that
/// `limits` accepts (64 levels) by two spaces. Without a limit, a model that starts to write line breaks where the grammar
/// allows them can go on until the token limit, and the reply never closes.
const MAX_BLANKS: usize = 130;

/// `schema` with the blank space between JSON parts limited to [`MAX_BLANKS`] characters, by llguidance's own option
/// (`x-guidance`). A schema that sets its blank space itself keeps its rule; a schema that is not an object (`true`) has no
/// place for the option, and `true` means `{}`.
fn bounded_blanks(schema: &Json) -> Json {
    let mut s = match schema {
        Json::Bool(true) => serde_json::json!({}),
        s => s.clone(),
    };
    if let Some(o) = s.as_object_mut()
        && let Some(g) = o.entry("x-guidance").or_insert_with(|| serde_json::json!({})).as_object_mut()
        && !g.contains_key("whitespace_pattern")
        && g.get("whitespace_flexible") != Some(&Json::Bool(false))
    {
        g.insert("whitespace_pattern".into(), Json::String(format!("[ \n\r\t]{{1,{MAX_BLANKS}}}")));
    }
    s
}

fn lark_string(s: &str) -> String {
    serde_json::to_string(s).unwrap()
}

/// A tool-call grammar that also accepts the blank line the model writes
/// after `</think>` before its first call (`lead_ws`); unchanged otherwise.
fn lead(lark: String, lead_ws: bool) -> String {
    if !lead_ws {
        return lark;
    }
    let (start, rest) = lark.split_once('\n').expect("tool_calls_lark starts with its start rule");
    let body = start.strip_prefix("start: ").expect("tool_calls_lark's first rule is start");
    format!("start: LEADWS? ({body})\nLEADWS: /[ \\n]{{1,16}}/\n{rest}")
}

/// The thinking phase before a constrained answer ([`GrammarCompiler::compile_after_thinking`]).
struct Thinking {
    /// `</think>`: ends thinking; the grammar applies from the next token.
    end: u32,
    /// `<tool_call>` before a forced call: also ends thinking, and is the grammar's first token. Else `end` again.
    call: u32,
    /// Thinking tokens left before only `</think>` is allowed.
    left: u32,
    /// Not allowed while thinking (the request's stop token ids): the request
    /// must reach its answer.
    no_end: Vec<u32>,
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
    /// Some while the thinking phase before the answer lasts; the grammar
    /// applies once it ends.
    think: Option<Thinking>,
    #[cfg(dgx_muse)]
    turn: muse::Turn,
}

impl GrammarMatcher {
    /// No grammar: every token is allowed; with [`ban_until`](Self::ban_until), a
    /// mask for `min_tokens` alone.
    pub fn unconstrained() -> Self {
        Self {
            m: None,
            ban: Vec::new(),
            ban_left: 0,
            think: None,
            #[cfg(dgx_muse)]
            turn: Default::default(),
        }
    }

    /// Whether the matcher is still in the thinking phase before its answer.
    pub fn thinking(&self) -> bool {
        self.think.is_some()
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
        #[cfg(dgx_muse)]
        {
            if let Some(v) = self.forced_mask() {
                return Ok(v);
            }
        }
        if let Some(t) = &self.think {
            if t.left == 0 {
                let mut v = SimpleVob::alloc(MODEL_VOCAB as usize);
                v.allow_token(t.end);
                return Ok(v);
            }
            let mut v = SimpleVob::alloc_ones(MODEL_VOCAB as usize);
            for &id in t.no_end.iter().chain(if self.ban_left > 0 { &self.ban[..] } else { &[] }) {
                if (id as usize) < v.len() {
                    v.disallow_token(id);
                }
            }
            return Ok(v);
        }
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
        #[cfg(dgx_muse)]
        {
            if self.consume_turn(token)? {
                return Ok(());
            }
        }
        if let Some(t) = self.think.as_mut() {
            if token == t.end {
                self.think = None;
                #[cfg(dgx_muse)]
                {
                    self.thinking_ended();
                }
                return Ok(());
            }
            if token != t.call {
                t.left = t.left.saturating_sub(1);
                return Ok(());
            }
            // `<tool_call>` ends thinking and starts the call.
            self.think = None;
        }
        match self.m.as_mut() {
            Some(m) => m.consume_token(token),
            None => Ok(()),
        }
    }

    pub fn is_accepting(&mut self) -> bool {
        #[cfg(dgx_muse)]
        {
            if self.turn.forcing() {
                return false;
            }
        }
        self.think.is_none() && self.m.as_mut().is_none_or(|m| m.is_accepting().unwrap_or(false))
    }

    pub fn is_stopped(&self) -> bool {
        self.think.is_none() && self.m.as_ref().is_some_and(|m| m.is_stopped())
    }

    pub fn error(&self) -> Option<String> {
        self.m.as_ref().and_then(|m| m.get_error())
    }
}

/// llguidance turns a failed assertion of its own into an error whose text holds a backtrace (panic_utils.rs).
fn is_panic(error: &str) -> bool {
    error.starts_with("panic: ") || error.starts_with("grammar: panic: ") || error.contains("\n<backtrace>\n")
}

/// What a client is told of an error of llguidance: the error itself, but one sentence for a panic, whose text goes to the
/// log.
fn told(error: String) -> String {
    if !is_panic(&error) {
        return error;
    }
    eprintln!("dgx-server: the grammar library failed: {error}");
    "the grammar library cannot work with this grammar: send fewer or simpler tools, schemas or rules".to_string()
}

/// The event for a request whose matcher failed while generating; `msg` is "grammar: " and the matcher's error.
/// A grammar over one of llguidance's run-time limits is the client's ([`EngineEvent::Grammar`], 400). Every other
/// failure, above all a token that the grammar does not allow although the mask should have kept it out, is the
/// server's ([`EngineEvent::Error`], 500). The matcher drops its typed stop reason when it fails, so this reads the
/// start of its text: llguidance is pinned to an exact version, and tests/grammar_limits.rs checks both kinds.
pub fn failure_event(msg: String) -> EngineEvent {
    let msg = told(msg);
    const LIMITS: [&str; 3] = ["Parser Error: Current row has ", "parser error: Too many items ", "lexer error: "];
    let own = msg.strip_prefix("grammar: ").unwrap_or(&msg);
    if LIMITS.iter().any(|l| own.starts_with(l)) { EngineEvent::Grammar(msg) } else { EngineEvent::Error(msg) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_on_the_compile_thread_is_compiler_failed() {
        let e = on_compile_thread(|| -> anyhow::Result<()> { panic!("planted panic (DGX-174 test)") }).unwrap_err();
        assert!(e.is::<CompilerFailed>(), "{e:#}");
        assert_eq!(e.to_string(), "grammar compiler failed");
        // an ordinary error passes through unchanged
        let e = on_compile_thread(|| -> anyhow::Result<()> { bail!("plain") }).unwrap_err();
        assert!(!e.is::<CompilerFailed>() && e.to_string() == "plain", "{e:#}");
    }

    /// A compile past the wall bound: the caller gets CompileTimeout at the bound, and the compile thread runs on.
    #[test]
    fn a_compile_past_the_wall_bound_is_compile_timeout() {
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let d = done.clone();
        let t = std::time::Instant::now();
        let e = on_compile_thread_within(std::time::Duration::from_millis(100), move || -> anyhow::Result<()> {
            std::thread::sleep(std::time::Duration::from_millis(600));
            d.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        })
        .unwrap_err();
        let waited = t.elapsed();
        assert!(e.is::<CompileTimeout>(), "{e:#}");
        assert!(waited < std::time::Duration::from_millis(400), "the caller waited {waited:?} (bound 100 ms)");
        assert!(!done.load(std::sync::atomic::Ordering::SeqCst), "the compile ended before the bound");
        std::thread::sleep(std::time::Duration::from_millis(800));
        assert!(done.load(std::sync::atomic::Ordering::SeqCst), "the compile thread did not run on to its end");
    }

    /// The 1 MiB object schema the sizing sweep measured (4.6 s, then llguidance's u16 symbol assertion), compiled
    /// with the limits bypassed: llguidance catches that panic itself, so it is an ordinary error (a 400), not
    /// [`CompilerFailed`], and the process lives. Needs DGX_TOKENIZER.
    /// DGX_TOKENIZER, else $DGX_CHECKPOINT/tokenizer.json.
    fn tokenizer_path() -> Option<std::path::PathBuf> {
        std::env::var_os("DGX_TOKENIZER")
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::var_os("DGX_CHECKPOINT").map(|c| std::path::PathBuf::from(c).join("tokenizer.json")))
            .filter(|p| p.is_file())
    }

    #[test]
    fn duplicate_names_do_not_multiply_the_graph() {
        // 2,000 definitions of `a` and 100,000 references to it: one node and one edge, not 2e8 edges
        let src = format!("start: {}\n{}", "a ".repeat(50_000), "a: a b\n".repeat(2_000) + "b: \"x\"\n" + &"start: a\n".repeat(10));
        let t = std::time::Instant::now();
        let defs = limits::lark_defs(&src);
        assert_eq!(defs.len(), 2_012);
        assert_eq!(limits::lark_chain(&defs), (3, "start".to_string()));
        assert!(t.elapsed().as_secs_f64() < 1.0, "{:?}", t.elapsed());
    }

    /// One rule of a chain whose reference sits inside `depth` nested groups, each with a literal so none collapses:
    /// the most stack per rule the Lark syntax allows (llguidance refuses nesting past 30).
    fn nested_rule(name: &str, next: Option<&str>, depth: usize) -> String {
        let inner = next.map_or("\"z\"".to_string(), |n| format!("\"z\" {n}?"));
        format!("{name}: {}{inner}{}", "(\"a\" ".repeat(depth), ")".repeat(depth))
    }

    /// Lark for the unchecked sweep: `kind` at `n` levels.
    fn raw_lark(kind: &str, n: usize) -> String {
        let rules: Vec<String> = match kind {
            // the K5 shape entered from r0
            "chain1" => (0..n).map(|i| format!("r{i}: \"w{i}\" r{}?", (i + 1) % n)).collect(),
            "tchain" => (0..n).map(|i| if i + 1 == n { format!("T{i}: \"w\"") } else { format!("T{i}: \"w\" T{}?", i + 1) }).collect(),
            "pchain" => (0..n).map(|i| nested_rule(&format!("r{i}"), (i + 1 < n).then(|| format!("r{}", i + 1)).as_deref(), 25)).collect(),
            "tpchain" => (0..n).map(|i| nested_rule(&format!("T{i}"), (i + 1 < n).then(|| format!("T{}", i + 1)).as_deref(), 25)).collect(),
            // terminals whose regex nests 100 groups, each referencing the next
            "rxchain" => (0..n)
                .map(|i| {
                    let rx = format!("/{}w{}/", "(".repeat(100), ")".repeat(100));
                    if i + 1 == n { format!("T{i}: {rx}") } else { format!("T{i}: {rx} T{}?", i + 1) }
                })
                .collect(),
            // a chain of rules: start names every rule (a flat alternation of n rules), each chaining to the next
            "k5" => return format!(
                "start: {}\n{}\n",
                (0..n).map(|i| format!("r{i}")).collect::<Vec<_>>().join(" | "),
                (0..n).map(|i| format!("r{i}: \"w{i}\" r{}?", (i + 1) % n)).collect::<Vec<_>>().join("\n")
            ),
            // a flat alternation of n literal rules, no chain
            "flat" => return format!(
                "start: {}\n{}\n",
                (0..n).map(|i| format!("r{i}")).collect::<Vec<_>>().join(" | "),
                (0..n).map(|i| format!("r{i}: \"word{i}\"")).collect::<Vec<_>>().join("\n")
            ),
            // every element optional: rK: "w"? rK+1?
            "optchain" => (0..n).map(|i| if i + 1 == n { format!("r{i}: \"w\"?") } else { format!("r{i}: \"w\"? r{}?", i + 1) }).collect(),
            // a flat alternation of n inline literals (a choice list's shape)
            "choice" => return format!("start: {}\n", (0..n).map(|i| format!("\"word{i}\"")).collect::<Vec<_>>().join(" | ")),
            // nested %lark grammars, n deep
            "larklark" => return format!("{}start: \"x\"\n{}", "start: %lark {\n".repeat(n), "}\n".repeat(n)),
            _ => panic!("unknown kind {kind}"),
        };
        let first = if kind.starts_with('t') || kind == "rxchain" { "T0" } else { "r0" };
        format!("start: {first}\n{}\n", rules.join("\n"))
    }

    /// `{"$defs": {d0..}, "$ref": "#/$defs/d0"}`, each dK `{"$ref": dK+1}` and the last an integer: the root weighs 3
    /// (root, $defs, a definition) and each definition 1.
    fn bare_ref_chain(n: usize) -> Json {
        let defs: serde_json::Map<String, Json> = (0..n)
            .map(|i| {
                let d = if i + 1 == n { serde_json::json!({"type": "integer"}) } else { serde_json::json!({"$ref": format!("#/$defs/d{}", i + 1)}) };
                (format!("d{i}"), d)
            })
            .collect();
        serde_json::json!({"$defs": defs, "$ref": "#/$defs/d0"})
    }

    #[test]
    fn ref_depth_sums_nesting_along_ref_hops_and_counts_a_cycle_once() {
        use limits::json_ref_depth as d;
        use serde_json::json;
        // no $ref: the nesting alone
        assert_eq!(d(&json!({"type": "array", "items": {"type": "integer"}})), 2);
        assert_eq!(d(&bare_ref_chain(10)), 13);
        // a self-reference and a two-definition cycle: each definition once
        assert_eq!(d(&json!({"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"})), 4);
        assert_eq!(d(&json!({"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"})), 5);
        // "#" lowers the root a second time (2 + 2)
        assert_eq!(d(&json!({"type": "array", "items": {"$ref": "#"}})), 4);
        // an array index is a segment; "#/prefixItems/1" weighs its target's 1
        assert_eq!(d(&json!({"prefixItems": [{"$ref": "#/prefixItems/1"}, {"type": "integer"}]})), 4);
        // what llguidance cannot resolve adds nothing: another document, an anchor, a missing key, a trailing slash
        for r in ["other.json#/x", "#a", "#/$defs/missing", "#/$defs/a/"] {
            assert_eq!(d(&json!({"$defs": {"a": {"type": "integer"}}, "$ref": r})), 3, "{r}");
        }
        // a cycle through many definitions counts all of them: a ring of 50 bare hops
        let ring: serde_json::Map<String, Json> = (0..50).map(|i| (format!("d{i}"), json!({"$ref": format!("#/$defs/d{}", (i + 1) % 50)}))).collect();
        assert_eq!(d(&json!({"$defs": ring, "$ref": "#/$defs/d0"})), 53);
        // far past any limit, without recursion (this test thread has the default stack)
        assert_eq!(d(&bare_ref_chain(200_000)), 200_003);
    }

    /// A parameter that is no list and refers to nothing outside itself is free text or its own JSON.
    #[test]
    fn a_parameter_that_no_value_fits_is_named() {
        use serde_json::json;
        let tool = |v: Json| [("t".to_string(), json!({"type": "object", "$defs": {"C": {"enum": ["red", "green"]}}, "properties": {"v": v}, "required": ["v"]}))];
        let c = json!({"$ref": "#/$defs/C"});
        assert_eq!(limits::no_value_fits(&tool(json!({"oneOf": [c, c]}))), ["\"v\" of \"t\""]);
        assert!(limits::no_value_fits(&tool(json!({"oneOf": [c, {"type": "null"}]}))).is_empty());
        assert!(limits::no_value_fits(&tool(json!({"type": "integer", "enum": ["a"]}))).is_empty());
    }

    /// The log names the tools whose forced calls come without the parameters that stand somewhere else in the schema.
    #[test]
    fn a_tool_that_gets_no_parameters_is_named() {
        use serde_json::json;
        let part = json!({"properties": {"id": {"type": "integer"}}});
        let tool = |name: &str, p: Json| (name.to_string(), p);
        let tools = [
            tool("parts", json!({"type": "object", "properties": {}, "allOf": [part]})), tool("free", json!({"additionalProperties": {"type": "string"}})),
            tool("own", json!({"properties": {"n": {}}, "anyOf": [part]})), tool("none", json!({"type": "object", "properties": {}, "additionalProperties": false})), tool("empty", json!({})),
        ];
        assert_eq!(limits::without_parameters(&tools), ["\"parts\"", "\"free\""]);
    }

    #[test]
    fn other_parameters_are_free_text_or_json() {
        use serde_json::json;
        let root = json!({"$defs": {"Item": {"type": "object"}, "A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}});
        let rule = |v: Json| value_rule(&v, &root, "0_0", "END");
        for free in [
            json!({}), json!(true), json!({"type": "string"}), json!({"type": ["string", "null"]}), json!({"anyOf": [{"enum": ["a"]}, {"type": "string"}]}),
            json!({"$ref": "#/$defs/Item"}), json!({"$ref": "#/$defs/A"}), json!({"$ref": "#/$defs/None"}), json!({"enum": []}),
            json!({"anyOf": [{"type": "integer"}, {"description": "any value"}]}),
        ] {
            assert_eq!(rule(free.clone()), "STRBODY", "{free}");
        }
        for own in [json!({"type": "integer"}), json!({"type": "integer", "enum": [1, 2]}), json!({"type": "boolean"}), json!({"type": "array", "items": {"$ref": "#/$defs/None"}})] {
            assert_eq!(rule(own.clone()), format!("%json {} END", bounded_blanks(&own)));
        }
        let own = json!({"$defs": {"C": {"enum": [5]}}, "type": "array", "items": {"$ref": "#/$defs/C"}});
        assert_eq!(rule(own.clone()), format!("%json {} END", bounded_blanks(&own)));
        assert_eq!(rule(json!({"type": "string", "enum": ["a", "b \"c\""]})), "LIST0_0\nLIST0_0: (\"a\" | \"b \\\"c\\\"\") END");
    }

    /// `nullable: true` adds null and nothing else, wherever a schema stands; a value or a name that looks like it stays.
    #[test]
    fn nullable_becomes_a_null_that_llguidance_knows() {
        use serde_json::json;
        for (schema, want) in [
            (json!({"type": "integer", "nullable": true}), json!({"type": ["integer", "null"]})),
            (json!({"type": ["integer", "null"], "enum": [1], "nullable": true}), json!({"type": ["integer", "null"], "enum": [1, null]})),
            (json!({"$defs": {"I": {"type": "integer"}}, "allOf": [{"$ref": "#/$defs/I"}], "nullable": true}), json!({"$defs": {"I": {"type": "integer"}}, "anyOf": [{"allOf": [{"$ref": "#/$defs/I"}]}, {"type": "null"}]})),
            (json!({"type": "array", "items": {"type": "integer", "nullable": true}}), json!({"type": "array", "items": {"type": ["integer", "null"]}})),
            (json!({"type": "object", "properties": {"nullable": {"type": "boolean", "nullable": false}}, "default": {"type": "x", "nullable": true}}), json!({"type": "object", "properties": {"nullable": {"type": "boolean"}}, "default": {"type": "x", "nullable": true}})),
            // Notes go, except where they are the name of a parameter; the library's own keyword stays.
            (json!({"$ref": "#/$defs/I", "deprecated": true, "x-order": 1, "x-guidance": {}}), json!({"$ref": "#/$defs/I", "x-guidance": {}})),
            (json!({"properties": {"x-order": {"type": "integer", "example": 5}}, "enum": [{"deprecated": true}]}), json!({"properties": {"x-order": {"type": "integer"}}, "enum": [{"deprecated": true}]})),
        ] {
            assert_eq!(with_null(&schema), want, "{schema}");
        }
    }

    #[test]
    fn a_parameter_gets_the_tools_definitions_it_refers_to() {
        use serde_json::json;
        let root = json!({"$defs": {"Color": {"type": "string", "enum": ["red"]}, "Item": {"type": "object", "properties": {"c": {"$ref": "#/$defs/Color"}}}, "A/B": {"type": "integer"}, "Unused": {"type": "null"}}});
        let r = |name: &str| json!({"$ref": format!("#/$defs/{name}")});
        let list = |items: Json| json!({"type": "array", "items": items});
        let whole = |v: Json| match value_form(&v, &root) {
            ValueForm::Json(Cow::Owned(whole)) => whole,
            other => panic!("{v}: {other:?}"),
        };
        // the definition, those that it refers to, and no other; a name as the reference writes it
        assert_eq!(whole(list(r("Item")))["$defs"], json!({"Color": root["$defs"]["Color"], "Item": root["$defs"]["Item"]}));
        assert_eq!(whole(list(r("A~1B")))["$defs"], json!({"A~1B": {"type": "integer"}}));
        // a class of texts beside null is a list; beside a number it is refused, because its texts are written without quotes
        assert_eq!(value_form(&json!({"anyOf": [r("Color"), {"type": "null"}]}), &root), ValueForm::OneOf(vec!["red".into(), "null".into()]));
        assert_eq!(value_form(&json!({"anyOf": [r("Color"), {"type": "number"}]}), &root), ValueForm::TextsBesideJson);
        // these stay as they are: nothing refers to the tool, a value only looks like a reference, no such definition, a name with two meanings
        for own in [
            json!({"type": "integer"}), list(json!({"const": r("Color")})), json!({"type": "array", "items": {"type": "integer"}, "default": [r("Color")]}), list(r("None")),
            json!({"$defs": {"Color": {"type": "integer"}}, "type": "array", "items": r("Color")}),
            // llguidance does not look at these places, so they compile as they are
            json!({"type": "integer", "items": r("Color")}), json!({"type": "array", "properties": {"a": r("Color")}}), json!({"type": "array", "prefixItems": [r("Color")], "additionalItems": false}),
            json!({"$defs": {"Own": {"properties": {"a": {"type": "integer"}, "b": r("Color")}}}, "type": "array", "items": {"$ref": "#/$defs/Own/properties/a"}}),
        ] {
            assert!(matches!(value_form(&own, &root), ValueForm::Json(Cow::Borrowed(s)) if *s == own), "{own}");
        }
    }

    #[test]
    fn the_ref_limit_refuses_one_over_and_checks_each_tool_property_as_a_root() {
        let k = limits::JSON_MAX_REF_DEPTH;
        assert!(limits::check(&GrammarSpec::JsonSchema(bare_ref_chain(k - 3))).is_ok());
        let e = limits::check(&GrammarSpec::JsonSchema(bare_ref_chain(k - 2))).unwrap_err();
        assert!(e.contains(&format!("chains $ref definitions {} levels deep, nesting counted; the limit is {k}", k + 1)), "{e}");
        // a property's own $defs: resolved against the property's schema, as its %json in the tool grammar is
        let params = serde_json::json!({"type": "object", "properties": {"p": bare_ref_chain(k - 2)}});
        let e = limits::check(&GrammarSpec::NamedTool { name: "t".into(), parameters: params.clone() }).unwrap_err();
        assert!(e.contains("tool \"t\"'s parameter \"p\" schema chains $ref definitions"), "{e}");
        let e = limits::check(&GrammarSpec::AnyTools(vec![("t".into(), params)])).unwrap_err();
        assert!(e.contains("parameter \"p\" schema chains"), "{e}");
    }

    /// The request grammar for the unchecked sweep: the JSON-schema and regex recursion shapes (AC 3), else
    /// [`raw_lark`]. JSON and regex sizes count levels, as in tests/grammar_limits.rs.
    fn raw_spec(kind: &str, n: usize) -> GrammarSpec {
        use serde_json::json;
        match kind {
            // arrays nested n deep around an integer
            "json_depth" => {
                let mut s = json!({"type": "integer"});
                for _ in 0..n {
                    s = json!({"type": "array", "items": s});
                }
                GrammarSpec::JsonSchema(s)
            }
            // objects nested n deep through one property each
            "json_objdepth" => {
                let mut s = json!({"type": "integer"});
                for _ in 0..n {
                    s = json!({"type": "object", "properties": {"a": s}, "required": ["a"]});
                }
                GrammarSpec::JsonSchema(s)
            }
            // $defs chained n deep through $ref, each level may stop with null
            "json_ref_chain" | "json_bare_ref" => {
                let bare = kind == "json_bare_ref";
                let defs: serde_json::Map<String, Json> = (0..n)
                    .map(|i| {
                        let next = if i + 1 == n { json!({"type": "integer"}) } else { json!({"$ref": format!("#/$defs/d{}", i + 1)}) };
                        (format!("d{i}"), if bare { next } else { json!({"anyOf": [{"type": "null"}, next]}) })
                    })
                    .collect();
                GrammarSpec::JsonSchema(json!({"$defs": defs, "$ref": "#/$defs/d0"}))
            }
            // $defs chained n deep through other hop forms: an array's items, an object property, an allOf member
            "json_ref_items" | "json_ref_prop" | "json_ref_allof" => {
                let defs: serde_json::Map<String, Json> = (0..n)
                    .map(|i| {
                        if i + 1 == n {
                            return (format!("d{i}"), json!({"type": "integer"}));
                        }
                        let r = json!({"$ref": format!("#/$defs/d{}", i + 1)});
                        let d = match kind {
                            "json_ref_items" => json!({"type": "array", "items": r}),
                            "json_ref_prop" => json!({"type": "object", "properties": {"a": r}}),
                            _ => json!({"allOf": [r]}),
                        };
                        (format!("d{i}"), d)
                    })
                    .collect();
                GrammarSpec::JsonSchema(json!({"$defs": defs, "$ref": "#/$defs/d0"}))
            }
            // n nested regex groups around one literal
            "regex_nest" => GrammarSpec::Regex(format!("{}a{}", "(".repeat(n), ")".repeat(n))),
            // n nested optional groups: (a(a(...)?)?)?
            "regex_optnest" => GrammarSpec::Regex(format!("{}{}", "(a".repeat(n), ")?".repeat(n))),
            _ => GrammarSpec::Lark(raw_lark(kind, n)),
        }
    }

    fn spec_bytes(s: &GrammarSpec) -> usize {
        match s {
            GrammarSpec::Lark(l) | GrammarSpec::Regex(l) => l.len(),
            GrammarSpec::JsonSchema(j) => j.to_string().len(),
            _ => 0,
        }
    }

    /// The sizing sweep without the limits, so it finds where llguidance aborts on the compile thread (64 MiB, or
    /// DGX174_RAW_STACK_MIB for the headroom check): DGX174_RAW lists `kind:n` cases; each runs in a child (this test
    /// binary, DGX174_RAW_CHILD set) and prints one "DGX174 RAW" line, or the parent reports the child's abort. Needs a
    /// tokenizer.
    #[test]
    #[ignore = "sizing sweep without the limits: set DGX174_RAW"]
    fn measure_unchecked() {
        let Some(path) = tokenizer_path() else {
            eprintln!("measure_unchecked: no tokenizer; skipped");
            return;
        };
        if let Ok(case) = std::env::var("DGX174_RAW_CHILD") {
            let (kind, n) = case.split_once(':').unwrap();
            let spec = raw_spec(kind, n.parse().unwrap());
            let bytes = spec_bytes(&spec);
            let gc = GrammarCompiler::new(&Tokenizer::from_file(&path).unwrap()).unwrap();
            let t = std::time::Instant::now();
            let r = gc.compile_unchecked(&spec, false);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let checked = limits::check(&spec).err().unwrap_or_else(|| "within the limits".into());
            let stack = compile_stack() >> 20;
            match r {
                Ok(mut m) => {
                    // which step fails, as the worker would meet it: mask k (publish) or consume k (after sampling)
                    let im_end = Tokenizer::from_file(&path).unwrap().im_end;
                    let mut steps = Vec::new();
                    for k in 0..4 {
                        match m.mask() {
                            Err(e) => {
                                steps.push(format!("mask {k} ERROR {e:#}"));
                                break;
                            }
                            Ok(v) => {
                                let Some(t) = v.iter().find(|&t| t != im_end) else {
                                    steps.push(format!("mask {k}: {} allowed, only the end", v.num_set()));
                                    break;
                                };
                                steps.push(format!("mask {k}: {} allowed", v.num_set()));
                                if let Err(e) = m.consume(t) {
                                    steps.push(format!("consume {k} (token {t}) ERROR {e:#}"));
                                    break;
                                }
                            }
                        }
                    }
                    println!("DGX174 RAW {case} ({bytes} bytes, stack {stack} MiB): compiled in {ms:.1} ms; {} | check: {checked}", steps.join("; "));
                }
                Err(e) => println!("DGX174 RAW {case} ({bytes} bytes, stack {stack} MiB): error in {ms:.1} ms: {e:#} | check: {checked}"),
            }
            return;
        }
        let exe = std::env::current_exe().unwrap();
        for case in std::env::var("DGX174_RAW").unwrap_or_default().split(',').filter(|c| !c.is_empty()) {
            let o = std::process::Command::new(&exe)
                .args(["--exact", "grammar::tests::measure_unchecked", "--include-ignored", "--nocapture", "--test-threads", "1"])
                .env("DGX174_RAW_CHILD", case)
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr);
            match text.lines().find_map(|l| l.find("DGX174 RAW").map(|k| l[k..].to_string())) {
                Some(l) if o.status.success() => println!("{}", l.chars().take(400).collect::<String>()),
                _ => println!("DGX174 RAW {case}: no report; child {} (stack overflow: {})", o.status, text.contains("overflowed its stack")),
            }
        }
    }

    #[test]
    fn an_uncapped_1_mib_schema_is_an_error_not_a_crash() {
        let Some(path) = tokenizer_path() else {
            eprintln!("an_uncapped_1_mib_schema_is_an_error_not_a_crash: no tokenizer; skipped");
            return;
        };
        let gc = GrammarCompiler::new(&Tokenizer::from_file(&path).unwrap()).unwrap();
        let props: serde_json::Map<String, Json> = (0..(1usize << 20) / 96)
            .map(|i| (format!("p{i}"), serde_json::json!({"type": "string", "description": format!("property {i} {}", "d".repeat(48))})))
            .collect();
        let spec = GrammarSpec::JsonSchema(serde_json::json!({"type": "object", "properties": props}));
        assert!(limits::check(&spec).is_err(), "the schema must be over the limit");
        let e = gc.compile_unchecked(&spec, false).err().expect("llguidance refuses it");
        println!("uncapped 1 MiB schema: {e:#}");
        assert!(!e.is::<CompilerFailed>(), "{e:#}");
    }

    /// llguidance's lexer ends a regex with its flags, `/(\\.|[^/\\])+/[imslux]*`, and a string with an optional `i`
    /// (lark/lexer.rs:224-226), so `/z/ir1?` is the regex `/z/i`, then the rule `r1`. The adversarial review (12-17)
    /// hid every chain edge this way: the scan read `ir1` as one name.
    #[test]
    fn regex_and_string_flags_do_not_hide_references() {
        let refs = |src: &str, name: &str| -> Vec<String> {
            limits::lark_defs(src).into_iter().find(|d| d.0 == name).map(|d| d.1).unwrap_or_default()
        };
        for (src, want) in [
            ("start: r0\nr0: /z/ir1?\nr1: \"w\"\n", "r1"),
            ("start: r0\nr0: /z/imsluxr1?\nr1: \"w\"\n", "r1"),
            ("start: r0\nr0: \"w\"ir1?\nr1: \"w\"\n", "r1"),
            ("start: r0\nr0: /z/item\ntem: \"w\"\n", "tem"),
            ("start: r0\nr0: \"w\" ir1\nir1: \"w\"\n", "ir1"),
        ] {
            let got = refs(src, "r0");
            assert!(got.iter().any(|r| r == want), "{src:?}: r0 references {got:?}, want {want:?} among them");
        }
        // The review's kill: 1,350 rules in 28 groups, each reference glued to a flag, aborted the 64 MiB compile
        // thread (f1350, 12-17). Its weighted chain is 1,350 x 29; it must be refused before any compile.
        let rules: Vec<String> = (0..1350)
            .map(|k| {
                let body = if k + 1 < 1350 { format!("/z/ir{}?", k + 1) } else { "/z/i".to_string() };
                format!("r{k}: {}{body}{}", "(".repeat(28), ")".repeat(28))
            })
            .collect();
        let e = limits::check(&GrammarSpec::Lark(format!("start: r0\n{}\n", rules.join("\n")))).err().expect("refused");
        assert!(e.to_string().contains("levels deep"), "{e}");
    }

    /// What the tools of recorded requests cost of [`limits::MAX_WORK`]: DGX_TOOL_LISTS, a file with one JSON list of
    /// parameters schemas on each line. Prints the cost of each list and its time.
    #[test]
    #[ignore = "a measurement: set DGX_TOOL_LISTS"]
    fn measure_the_work_of_tool_lists() {
        let gc = GrammarCompiler::new(&Tokenizer::from_file(&tokenizer_path().expect("a tokenizer")).unwrap()).unwrap();
        let file = std::env::var("DGX_TOOL_LISTS").expect("DGX_TOOL_LISTS");
        let mut most = (0, 0);
        for (i, line) in std::fs::read_to_string(file).unwrap().lines().enumerate() {
            let list: Vec<Json> = serde_json::from_str(line).unwrap();
            let bytes = line.len();
            let spec = GrammarSpec::OneOfTools(list.into_iter().enumerate().map(|(i, p)| (format!("t{i}"), p)).collect());
            let (t0, mut word) = (std::time::Instant::now(), String::new());
            let cost = work::cost(|| {
                let done = limits::check(&spec).map_err(|e| anyhow::anyhow!(e)).and_then(|()| gc.reads_back(&spec)).map(|()| limits::log_not_enforced(&spec));
                word = done.and_then(|()| gc.grammar(&spec, false)).map_or_else(|e| e.to_string().chars().take(60).collect(), |_| "ok".into());
            });
            most = most.max((cost, i));
            println!("list {i}: {bytes} bytes, {cost} steps, {:.1} ms, {word}", t0.elapsed().as_secs_f64() * 1e3);
        }
        println!("most: {} steps, list {}; the limit is {}", most.0, most.1, limits::MAX_WORK);
    }

    /// Peak memory of 8 compiles of a near-cap schema (expansion just under [`limits::JSON_MAX_EXPANSION`]), run at
    /// once (`par`) or one after another (`seq`), each in a child process (VmHWM never falls). Without compile slots
    /// (12-17): `par` 6.1 GB over the baseline, `seq` 0.75 GB (glibc returns a finished compile's memory).
    #[test]
    fn concurrent_compiles_share_the_compile_slots() {
        const NAME: &str = "grammar::tests::concurrent_compiles_share_the_compile_slots";
        let Some(path) = tokenizer_path() else {
            eprintln!("concurrent_compiles_share_the_compile_slots: no tokenizer; skipped");
            return;
        };
        let hwm = || -> u64 {
            let s = std::fs::read_to_string("/proc/self/status").unwrap();
            s.lines().find_map(|l| l.strip_prefix("VmHWM:")).and_then(|v| v.split_whitespace().next()?.parse().ok()).unwrap()
        };
        if let Ok(mode) = std::env::var("DGX174_PEAK_CHILD") {
            let gc = GrammarCompiler::new(&Tokenizer::from_file(&path).unwrap()).unwrap();
            let spec = GrammarSpec::JsonSchema(serde_json::json!({"type": "array", "prefixItems": vec![true; 1400], "anyOf": vec![true; 1400]}));
            assert!(limits::check(&spec).is_ok(), "the near-cap schema must pass the limits");
            let base = hwm();
            let t = std::time::Instant::now();
            if mode == "par" {
                std::thread::scope(|s| {
                    for _ in 0..8 {
                        s.spawn(|| gc.compile(&spec).err().map(|e| e.to_string()));
                    }
                });
            } else {
                for _ in 0..8 {
                    let _ = gc.compile(&spec);
                }
            }
            println!("DGX174 PEAK {mode} base {base} kB peak {} kB in {:.1} s", hwm(), t.elapsed().as_secs_f64());
            return;
        }
        let mut extra = std::collections::HashMap::new();
        for mode in ["seq", "par"] {
            let o = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
                .env("DGX174_PEAK_CHILD", mode)
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&o.stdout);
            let l = text.lines().find_map(|l| l.find("DGX174 PEAK").map(|k| l[k..].to_string())).expect("the child reports");
            println!("{l}");
            let n: Vec<u64> = l.split_whitespace().filter_map(|w| w.parse().ok()).collect();
            extra.insert(mode, n[1] - n[0]);
        }
        // Peak <= the compile slots x 1 GB over the baseline (one compile measured 0.75 GB)
        let want = COMPILE_SLOTS as u64 * 1_000_000;
        assert!(extra["par"] <= want, "8 concurrent near-cap compiles took {} kB over the baseline (one at a time: {} kB); want at most {want} kB", extra["par"], extra["seq"]);
    }

    /// llguidance intersects a schema's siblings with each anyOf/oneOf option, cloning them per option
    /// (json/schema.rs:300-311); its 50,000 budget counts the intersections, not what each clones. The review's
    /// `{"prefixItems": [true x M], "anyOf": [true x M]}` (12-17) peaked at 243 B x M^2 over the baseline: 12.4 GB at
    /// M = 7,000 (84 KB) and past a 16 GiB cap at 9,000 (108 KB), under the 256 KiB byte limit.
    #[test]
    fn a_schema_that_expands_per_option_is_refused_before_compile() {
        let bomb = |m: usize| serde_json::json!({"type": "array", "prefixItems": vec![true; m], "anyOf": vec![true; m]});
        let refused = |s: &GrammarSpec| limits::check(s).err().map(|e| e.to_string());
        let e = refused(&GrammarSpec::JsonSchema(bomb(9000))).expect("the 9,000 bomb is refused");
        assert!(e.contains("expands to") && e.contains("the limit is"), "{e}");
        // the same schema inside a Lark grammar, and spread over two tools of half the cost each
        let lark = format!("start: %json {}\n", bomb(9000));
        assert!(refused(&GrammarSpec::Lark(lark)).is_some_and(|e| e.contains("expands to")));
        let tools = vec![("a".to_string(), bomb(1100)), ("b".to_string(), bomb(1100))];
        assert!(refused(&GrammarSpec::AnyTools(tools)).is_some_and(|e| e.contains("expand to")));
        // ordinary schemas pass: nullable fields, and options nested three deep
        let props: serde_json::Map<String, Json> =
            (0..200).map(|i| (format!("p{i}"), serde_json::json!({"anyOf": [{"type": "string"}, {"type": "null"}], "description": "d"}))).collect();
        assert_eq!(refused(&GrammarSpec::JsonSchema(serde_json::json!({"type": "object", "properties": props}))), None);
        let leaf = serde_json::json!({"anyOf": [{"type": "integer"}, {"type": "string"}, {"type": "null"}], "description": "x"});
        let mid = serde_json::json!({"anyOf": [leaf.clone(), leaf.clone(), leaf], "title": "m"});
        let top = serde_json::json!({"type": "object", "properties": {"a": {"anyOf": [mid.clone(), mid.clone(), mid], "title": "t"}}});
        assert_eq!(refused(&GrammarSpec::JsonSchema(top)), None);
        assert_eq!(refused(&GrammarSpec::JsonSchema(bomb(1000))), None);
    }
}
