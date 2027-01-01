//! Output parser for Qwen3 generations.
//!
//! A generation is one token stream that can hold three kinds of output:
//! reasoning (text written while the model thinks), the visible answer, and
//! XML-style tool calls such as
//!
//! ```text
//! <tool_call>
//! <function=read_file>
//! <parameter=path>
//! src/main.py
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! The parser works in two layers.
//!
//! 1. A tag scanner cuts decoded text into plain text and *active tags*
//!    (`<function=`, `</function>`, `<parameter=`, `</parameter>`, `>`). Text
//!    that may still grow into a tag is held back until more text arrives.
//!    Spellings of special tokens inside decoded text are consumed whole and
//!    stay plain text, so the `>` that ends them never acts as a tag.
//! 2. A mode machine routes plain text by the current mode (thinking, answer,
//!    call wrapper, function name, call body, gap after a call) and changes
//!    mode on active tags and on the four marker token ids (`<think>`,
//!    `</think>`, `<tool_call>`, `</tool_call>`). Every other special token
//!    id is dropped. Function tags are text in two places: inside a parameter
//!    value that is still open, and, outside `<tool_call>`, when the name is
//!    not the name of an offered tool, or when the tag does not start a line
//!    of the answer or stands in a ``` block. The private `BodyReader` says
//!    where a parameter value ends.
//!
//! The streaming form ([`StreamParser`]) releases reasoning at once and answer
//! text up to its last non-whitespace character; tool calls are released only
//! by [`StreamParser::finish`]. The batch form ([`parse`]) drives the same
//! machine and returns what the stream would return after `finish`.
//!
//! Argument bodies become JSON objects of strings (the private
//! `read_parameter_body`), and the private `assign_schema_kinds` then gives
//! each value the kind the tool's JSON schema declares. All JSON text follows Python `json` conventions through
//! `crate::pyjson`.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use crate::grammar::{limits::MAX_WORK, off_worker};
use crate::pyjson::{self, Py};
use crate::tokenizer::{Detokenizer, Tokenizer};
use crate::work::{self, size, spend, spent};

// ------------------------------------------------------------------ public data

/// Per-request parser settings.
#[derive(Debug, Clone, Default)]
pub struct ParseOptions {
    /// Start in thinking mode: text is reasoning until `</think>`.
    pub thinking: bool,
    /// The request's function-tool list. It types the arguments, and it says which names can open a call outside
    /// `<tool_call>`; an empty list allows every name there, at any place in the answer.
    pub tools: Vec<Value>,
    /// Consume call markup but report no tool calls; all answer text is content.
    pub suppress_tool_calls: bool,
    /// The request offers no tools, so nothing in the output can be a call: call markup is text like any other, in the
    /// thinking and in the answer, and `<tool_call>` does not end the thinking.
    pub no_tools: bool,
}

/// One tool call: the function name and its arguments as JSON text.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    pub arguments: String,
    /// The call's `</function>` was not read: the output ended inside the call, or another call began in it.
    pub cut: bool,
}

impl ParsedCall {
    /// The arguments as a reply carries them. Those of a cut call are open JSON, without the closing brace, so that the
    /// arguments themselves say that the call is not complete.
    pub fn sent_arguments(&self) -> &str {
        if !self.cut {
            return &self.arguments;
        }
        self.arguments.trim_end().strip_suffix('}').unwrap_or("{")
    }
}

/// The complete parse of a generation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Parsed {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Option<Vec<ParsedCall>>,
}

/// What one streaming call released.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Delta {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedCall>,
}

// ------------------------------------------------------------------ grammar

/// Marker token strings, in the order the grammar stores their ids.
const MARKER_TEXT: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Marker {
    ThinkOpen,
    ThinkClose,
    CallOpen,
    CallClose,
}

impl Marker {
    const ALL: [Marker; 4] = [Marker::ThinkOpen, Marker::ThinkClose, Marker::CallOpen, Marker::CallClose];

    fn text(self) -> &'static str {
        MARKER_TEXT[self as usize]
    }
}

/// Tags that act on the mode machine when they appear in decoded text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tag {
    FunctionOpen,
    FunctionClose,
    ParameterOpen,
    ParameterClose,
    NameEnd,
}

impl Tag {
    const ALL: [Tag; 5] = [Tag::FunctionOpen, Tag::FunctionClose, Tag::ParameterOpen, Tag::ParameterClose, Tag::NameEnd];

    fn text(self) -> &'static str {
        match self {
            Tag::FunctionOpen => "<function=",
            Tag::FunctionClose => "</function>",
            Tag::ParameterOpen => "<parameter=",
            Tag::ParameterClose => "</parameter>",
            Tag::NameEnd => ">",
        }
    }
}

/// How a token id enters the parser when it is not ordinary text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdInput {
    Marker(Marker),
    /// Any other special token: produces nothing.
    Silent,
}

/// A piece of scanned text: a byte range of plain text, or an active tag.
enum Piece {
    Plain(Range<usize>),
    Tag(Tag),
}

/// Token facts the parser needs, read once from the tokenizer and shared by
/// every request.
pub struct Qwen3Grammar {
    /// Ids of the marker tokens, indexed by `Marker as usize`.
    marker_ids: [u32; 4],
    /// Special token ids other than the markers.
    silent_ids: HashSet<u32>,
    /// Every string the scanner consumes as a unit, with the active tag it
    /// stands for (`None`: the spelling of a special token, kept as text).
    /// Active tags come first, so they win a tie in length.
    tag_set: Vec<(String, Option<Tag>)>,
    /// First characters of the `tag_set` strings.
    tag_starts: Vec<char>,
    /// Byte length of the longest `tag_set` string.
    longest_tag: usize,
}

impl Qwen3Grammar {
    pub fn new(tok: &Tokenizer) -> anyhow::Result<Self> {
        let mut marker_ids = [0u32; 4];
        for (slot, text) in marker_ids.iter_mut().zip(MARKER_TEXT) {
            *slot = tok.token_to_id(text).ok_or_else(|| anyhow::anyhow!("tokenizer has no {text}"))?;
        }
        let specials = tok.special_ids().iter().map(|&id| (id, tok.id_to_token(id).unwrap_or_default()));
        Ok(Self::build(marker_ids, specials))
    }

    /// Builds the grammar from the marker ids and the tokenizer's special
    /// tokens as `(id, string)` pairs.
    fn build(marker_ids: [u32; 4], specials: impl IntoIterator<Item = (u32, String)>) -> Self {
        let mut tag_set: Vec<(String, Option<Tag>)> = Tag::ALL.iter().map(|&t| (t.text().to_string(), Some(t))).collect();
        fn add_inert(tag_set: &mut Vec<(String, Option<Tag>)>, s: &str) {
            // An empty string would match everywhere; a duplicate adds nothing.
            if !s.is_empty() && !tag_set.iter().any(|(t, _)| t == s) {
                tag_set.push((s.to_string(), None));
            }
        }
        for text in MARKER_TEXT {
            add_inert(&mut tag_set, text);
        }
        let mut silent_ids = HashSet::new();
        for (id, text) in specials {
            if MARKER_TEXT.contains(&text.as_str()) {
                continue;
            }
            silent_ids.insert(id);
            add_inert(&mut tag_set, &text);
        }
        let mut tag_starts: Vec<char> = Vec::new();
        for c in tag_set.iter().filter_map(|(t, _)| t.chars().next()) {
            if !tag_starts.contains(&c) {
                tag_starts.push(c);
            }
        }
        let longest_tag = tag_set.iter().map(|(t, _)| t.len()).max().unwrap_or(0);
        Qwen3Grammar { marker_ids, silent_ids, tag_set, tag_starts, longest_tag }
    }

    /// `</think>`: the last token of the thinking part.
    pub fn is_think_close(&self, id: u32) -> bool {
        self.marker_ids[Marker::ThinkClose as usize] == id
    }

    /// `<tool_call>`: it also ends thinking that `</think>` did not close.
    pub fn is_call_open(&self, id: u32) -> bool {
        self.marker_ids[Marker::CallOpen as usize] == id
    }

    /// `</tool_call>`.
    pub fn is_call_close(&self, id: u32) -> bool {
        self.marker_ids[Marker::CallClose as usize] == id
    }

    /// A token whose text is the spelling of a marker or of a special token such as the end token, not text of the reply.
    /// With `no_tools` the call markers are text like any other ([`Stops::no_tools`](crate::api)).
    pub fn is_marker(&self, id: u32, no_tools: bool) -> bool {
        match self.classify(id) {
            Some(IdInput::Marker(Marker::CallOpen | Marker::CallClose)) => !no_tools,
            Some(_) => true,
            None => false,
        }
    }

    /// `None` for an ordinary token, whose decoded text is the input.
    fn classify(&self, id: u32) -> Option<IdInput> {
        if let Some(i) = self.marker_ids.iter().position(|&m| m == id) {
            return Some(IdInput::Marker(Marker::ALL[i]));
        }
        self.silent_ids.contains(&id).then_some(IdInput::Silent)
    }

    /// True when `rest` is a proper prefix of some tag-set string, so more
    /// text could still turn it into a tag.
    fn may_grow(&self, rest: &str) -> bool {
        rest.len() < self.longest_tag && self.tag_set.iter().any(|(t, _)| t.len() > rest.len() && t.starts_with(rest))
    }

    /// The longest tag-set string at the start of `rest`.
    fn tag_at(&self, rest: &str) -> Option<(usize, Option<Tag>)> {
        let mut best: Option<(usize, Option<Tag>)> = None;
        for (t, kind) in &self.tag_set {
            if rest.starts_with(t.as_str()) && best.is_none_or(|(len, _)| t.len() > len) {
                best = Some((t.len(), *kind));
            }
        }
        best
    }

    /// Classifies `buf` left to right. Returns the pieces and the number of
    /// bytes consumed; the rest must wait for more text. With `flushing`,
    /// nothing waits.
    fn scan(&self, buf: &str, flushing: bool) -> (Vec<Piece>, usize) {
        let mut pieces = Vec::new();
        let mut plain_from = 0;
        let mut i = 0;
        while let Some(c) = buf[i..].chars().next() {
            if !self.tag_starts.contains(&c) {
                i += c.len_utf8();
                continue;
            }
            let rest = &buf[i..];
            if !flushing && self.may_grow(rest) {
                break;
            }
            match self.tag_at(rest) {
                None => i += c.len_utf8(),
                // The spelling of a special token: plain text, consumed whole.
                Some((len, None)) => i += len,
                Some((len, Some(tag))) => {
                    if plain_from < i {
                        pieces.push(Piece::Plain(plain_from..i));
                    }
                    pieces.push(Piece::Tag(tag));
                    i += len;
                    plain_from = i;
                }
            }
        }
        if plain_from < i {
            pieces.push(Piece::Plain(plain_from..i));
        }
        (pieces, i)
    }
}

// ------------------------------------------------------------------ stream parser

/// Where plain text goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Reasoning.
    Thinking,
    /// Answer text.
    Answer,
    /// After `<tool_call>`, before `<function=`: discarded.
    Wrapper,
    /// After a `<function=` outside `<tool_call>`, while its name can still become the name of an offered tool.
    BareName,
    /// After `<function=`, before its `>`: the call's name text.
    Name,
    /// After the name's `>`: the call's body text.
    Body,
    /// After `</function>`: discarded.
    Gap,
}

/// One tool call as written so far.
#[derive(Default)]
struct CallRecord {
    name: String,
    body: String,
    /// The reading of `body` so far, for [`value_is_open`](Self::value_is_open).
    reader: BodyReader,
    /// The place of its tool among the offered ones, once looked up: in the body, the name is complete.
    tool: Option<Option<usize>>,
    /// Its `</function>` was read.
    closed: bool,
}

impl CallRecord {
    /// True when the body ends inside a parameter value, by the rules of [`BodyReader`]; `tools` are the offered tools.
    /// Every byte is read about once, however often this is asked. Ask only where a tag starts: a tag's `<` cannot
    /// continue an unfinished parameter tag before it.
    fn value_is_open(&mut self, tools: &[Value]) -> bool {
        let tool = *self.tool.get_or_insert_with(|| tool_named(tools, pyjson::py_strip(&self.name)));
        let known = tool.and_then(|i| properties_of(&tools[i])).map(|(_, properties)| properties);
        match self.reader.advance(&self.body, known, false) {
            Tail::Outside => false,
            Tail::Open => true,
            // The last `</parameter>` can close the value or a parameter that the value quotes. If it closed the value,
            // `take_unread_close` finds the end of the call later.
            Tail::Closed => self.reader.open.is_some_and(|value| value.quoted > 0),
        }
    }

    /// The body ends with a `</function>` that was taken for text of an open value, and the input ends there or a call
    /// marker follows: it was the end of the call. Cuts it off and returns true.
    fn take_unread_close(&mut self, tools: &[Value]) -> bool {
        let kept = pyjson::py_strip_end(&self.body).strip_suffix(Tag::FunctionClose.text()).map(str::len);
        match kept {
            Some(len) if self.value_is_open(tools) => {
                self.body.truncate(len);
                // The call is over: `read_parameter_body` reads the body again from its start.
                self.reader = BodyReader::default();
                true
            }
            _ => false,
        }
    }
}

/// Incremental parser for one generation.
pub struct StreamParser {
    opt: ParseOptions,
    mode: Mode,
    /// Scanned text that may still become a tag.
    pending: String,
    reasoning: String,
    /// Reasoning routed during the current call, released in its delta.
    new_reasoning: String,
    /// Answer text routed before the first call opened (all answer text when
    /// calls are suppressed).
    lead: String,
    /// Answer text routed after the first call opened.
    trailing: String,
    /// A call has opened (with or without a kept record).
    call_opened: bool,
    /// Calls in order; read, but not reported, when calls are suppressed.
    records: Vec<CallRecord>,
    /// The names of the offered tools.
    tool_names: Vec<String>,
    /// Between `<tool_call>` and `</tool_call>`.
    wrapped: bool,
    /// In [`Mode::BareName`]: the text after `<function=`, and the mode before it.
    bare: String,
    bare_from: Mode,
    /// The answer's lines before this byte are read for [`bare_call_can_start`](Self::bare_call_can_start), and whether
    /// they leave a ``` block open.
    lines_read: usize,
    in_block: bool,
    /// Bytes of `lead` already released as content.
    released: usize,
    /// A `<tool_call>` opened while the model was thinking, and no `</think>` came since. The model may have forgotten it, or
    /// it still thinks; the call counts in both cases.
    in_thought: bool,
    /// That `</think>` came: the text since then is the answer, although a call stands before it.
    answer_after_call: bool,
    finished: bool,
}

impl StreamParser {
    pub fn new(opt: ParseOptions) -> Self {
        let mode = if opt.thinking { Mode::Thinking } else { Mode::Answer };
        let tool_names = opt.tools.iter().filter_map(|t| t.get("function")?.get("name")?.as_str()).map(str::to_string).collect();
        StreamParser {
            opt,
            mode,
            pending: String::new(),
            reasoning: String::new(),
            new_reasoning: String::new(),
            lead: String::new(),
            trailing: String::new(),
            call_opened: false,
            records: Vec::new(),
            tool_names,
            wrapped: false,
            bare: String::new(),
            bare_from: Mode::Answer,
            lines_read: 0,
            in_block: false,
            released: 0,
            in_thought: false,
            answer_after_call: false,
            finished: false,
        }
    }

    /// True while plain text is routed as reasoning: the next token is sampled at a reasoning position, so its
    /// own text and its top alternatives are reasoning text.
    pub fn in_reasoning(&self) -> bool {
        self.mode == Mode::Thinking
    }

    /// True while the next token's text is no text of the answer: the model is reasoning, or it called a tool while it was
    /// reasoning and no `</think>` came since. That text is reasoning when the `</think>` comes, and is dropped otherwise.
    /// Where calls are not reported, the text behind one is the answer.
    pub fn in_hidden_text(&self) -> bool {
        self.in_reasoning() || (self.in_thought && !self.opt.suppress_tool_calls && !self.in_call())
    }

    /// True while a tool call is open: after `<tool_call>` or `<function=`, before `</function>`. After
    /// [`finish`](Self::finish) it says whether the output ended inside a call, so that its last call is cut short.
    pub fn in_call(&self) -> bool {
        matches!(self.mode, Mode::Wrapper | Mode::BareName | Mode::Name | Mode::Body)
    }

    /// Adds one generated token. `text` is the detokenizer's output for it;
    /// it is ignored for marker and other special tokens, which act by id.
    pub fn push(&mut self, g: &Qwen3Grammar, tok: &Tokenizer, id: u32, text: &str) -> Delta {
        let _ = tok;
        self.push_token(g, id, text)
    }

    /// Adds text that has no token of its own (text cut short by a stop string).
    pub fn push_text(&mut self, g: &Qwen3Grammar, text: &str) -> Delta {
        if self.finished {
            return Delta::default();
        }
        self.feed(g, text, false);
        self.stream_delta()
    }

    /// Everything parsed so far. After [`finish`](Self::finish) this is the
    /// complete result; before it, held-back text is not yet included.
    pub fn result(&self) -> Parsed {
        let reasoning = non_empty(self.reasoning.clone());
        if self.opt.suppress_tool_calls {
            return Parsed { reasoning, content: non_empty(self.lead.clone()), tool_calls: None };
        }
        let names: Vec<&str> = self.records.iter().map(final_name).collect();
        let mut answer = if names.iter().any(|n| !n.is_empty()) {
            self.lead.clone()
        } else {
            format!("{}{}", self.lead, self.trailing)
        };
        if !self.records.is_empty() && !answer.is_empty() && answer.chars().all(pyjson::is_py_space) {
            answer.clear();
        }
        let calls: Vec<ParsedCall> = self
            .records
            .iter()
            .zip(&names)
            .filter_map(|(r, name)| build_call(name, &r.body, !r.closed, &self.opt.tools))
            .collect();
        if calls.is_empty() {
            Parsed { reasoning, content: non_empty(answer), tool_calls: None }
        } else {
            Parsed { reasoning, content: non_empty(pyjson::py_strip(&answer).to_string()), tool_calls: Some(calls) }
        }
    }

    /// `content` of [`result`](Self::result) with the spaces back that its first line began with: beside a call the text loses
    /// them, and the pieces of a stream keep them.
    #[cfg(not(dgx_muse))]
    pub(crate) fn indented(&self, content: &str) -> String {
        let text = self.lead.trim_start_matches('\n');
        let spaces = &text[..text.len() - text.trim_start_matches(pyjson::is_py_space).len()];
        if content.starts_with(pyjson::is_py_space) { content.to_string() } else { format!("{spaces}{content}") }
    }

    /// Adds `tail_text` and ends the input. The delta carries the rest of the
    /// content and all tool calls, without a call whose name was still open.
    /// Calls after this one return empty deltas.
    pub fn finish(&mut self, g: &Qwen3Grammar, tail_text: &str) -> Delta {
        if self.finished {
            return Delta::default();
        }
        self.feed(g, tail_text, true);
        if self.mode == Mode::Name {
            // The name's `>` never came, so the name may be cut short, and a cut name can be another tool's full name.
            self.records.pop();
        }
        // In `BareName` the text is the start of a tool's name, so it is a call cut short too, and is dropped.
        self.end_at_unread_close();
        self.finished = true;
        let r = self.result();
        let full = r.content.unwrap_or_default();
        let mut sent = &self.lead[..self.released];
        if !full.starts_with(sent) {
            // Beside calls the content has no blanks at its start; those that a stream sent before the call stay sent.
            sent = pyjson::py_strip_start(sent);
        }
        let content = (full.len() > sent.len() && full.starts_with(sent)).then(|| full[sent.len()..].to_string());
        Delta { reasoning: self.take_new_reasoning(), content, tool_calls: r.tool_calls.unwrap_or_default() }
    }

    pub(crate) fn push_token(&mut self, g: &Qwen3Grammar, id: u32, text: &str) -> Delta {
        if self.finished {
            return Delta::default();
        }
        match g.classify(id) {
            Some(input) => {
                self.feed(g, "", true);
                if let IdInput::Marker(m) = input {
                    self.on_marker(m);
                }
            }
            None => self.feed(g, text, false),
        }
        self.stream_delta()
    }

    /// Appends `text` to the held-back text and routes what the scanner
    /// classifies.
    fn feed(&mut self, g: &Qwen3Grammar, text: &str, flushing: bool) {
        let mut buf = std::mem::take(&mut self.pending);
        buf.push_str(text);
        let (pieces, used) = g.scan(&buf, flushing);
        for piece in pieces {
            if !work::in_time() {
                break;
            }
            match piece {
                Piece::Plain(range) => self.route(&buf[range]),
                Piece::Tag(tag) => self.on_tag(tag),
            }
        }
        buf.replace_range(..used, "");
        self.pending = buf;
    }

    fn route(&mut self, text: &str) {
        match self.mode {
            Mode::Thinking => {
                self.reasoning.push_str(text);
                self.new_reasoning.push_str(text);
            }
            Mode::Answer => {
                if self.in_lead() {
                    self.lead.push_str(text);
                } else {
                    self.trailing.push_str(text);
                }
            }
            Mode::BareName => {
                self.bare.push_str(text);
                let name = pyjson::py_strip(&self.bare);
                if !self.tool_names.iter().any(|t| t == name || t.starts_with(pyjson::py_strip_start(&self.bare))) {
                    self.bare_is_text();
                }
            }
            Mode::Name => {
                if let Some(r) = self.records.last_mut() {
                    r.name.push_str(text);
                }
            }
            Mode::Body => {
                if let Some(r) = self.records.last_mut() {
                    r.body.push_str(text);
                }
            }
            Mode::Wrapper | Mode::Gap => {}
        }
    }

    /// Text of the answer belongs to `lead`, the content of the reply, and not to `trailing`.
    fn in_lead(&self) -> bool {
        self.opt.suppress_tool_calls || !self.call_opened || self.answer_after_call
    }

    fn open_call(&mut self, next: Mode) {
        if self.in_lead() && !self.opt.suppress_tool_calls {
            // The answer goes on in `trailing`.
            (self.lines_read, self.in_block) = (0, false);
        }
        self.call_opened = true;
        self.answer_after_call = false;
        self.records.push(CallRecord::default());
        self.mode = next;
    }

    /// The `<function=` outside `<tool_call>` names no offered tool: it and the text after it are text of the mode before.
    fn bare_is_text(&mut self) {
        let text = format!("{}{}", Tag::FunctionOpen.text(), std::mem::take(&mut self.bare));
        self.mode = self.bare_from;
        self.route(&text);
    }

    /// A `<function=` at the end of the answer so far can open a call: only blanks stand before it on its line, and no
    /// ``` block is open. An answer that quotes the markup, for example from a file or a web page, then makes no call.
    /// Every line is read once, however often this is asked.
    fn bare_call_can_start(&mut self) -> bool {
        let answer = if self.in_lead() { &self.lead } else { &self.trailing };
        while let Some(n) = answer[self.lines_read..].find('\n') {
            // A block opens with ``` and its language, and ends with a line of ``` alone. ```text``` in one line is neither.
            if let Some(rest) = answer[self.lines_read..self.lines_read + n].trim().strip_prefix("```") {
                let rest = rest.trim_start_matches('`');
                self.in_block = if self.in_block { !rest.is_empty() } else { !rest.contains('`') };
            }
            self.lines_read += n + 1;
        }
        !self.in_block && answer[self.lines_read..].chars().all(|c| c == ' ' || c == '\t')
    }

    /// The current position is inside a parameter value of an open call.
    fn value_is_open(&mut self) -> bool {
        let tools = &self.opt.tools;
        self.mode == Mode::Body && self.records.last_mut().is_some_and(|r| r.value_is_open(tools))
    }

    /// Ends the open call when its text ends with a `</function>` that stands in an open value.
    fn end_at_unread_close(&mut self) {
        let tools = &self.opt.tools;
        if self.mode == Mode::Body && self.records.last_mut().is_some_and(|r| r.take_unread_close(tools)) {
            self.close_call();
        }
    }

    /// The open call's `</function>` was read.
    fn close_call(&mut self) {
        if let Some(r) = self.records.last_mut() {
            r.closed = true;
        }
        self.mode = Mode::Gap;
    }

    fn on_marker(&mut self, m: Marker) {
        use Mode::*;
        if self.mode == BareName {
            self.bare_is_text();
        }
        if self.opt.no_tools && matches!(m, Marker::CallOpen | Marker::CallClose) {
            return self.route(m.text());
        }
        // A call marker right after a `</function>` that was taken for text of an open value: the call ended there.
        if matches!(m, Marker::CallOpen | Marker::CallClose) {
            self.end_at_unread_close();
        }
        if (m, self.mode) == (Marker::ThinkClose, Answer) && self.in_thought && !self.opt.suppress_tool_calls {
            // The text since the call was thinking, and the answer begins here.
            self.in_thought = false;
            let text = std::mem::take(&mut self.trailing);
            self.reasoning.push_str(&text);
            self.new_reasoning.push_str(&text);
            self.answer_after_call = true;
            (self.lines_read, self.in_block) = (0, false);
        }
        if (m, self.mode) == (Marker::CallOpen, Thinking) {
            self.in_thought = true;
        }
        match (m, self.mode) {
            (Marker::ThinkOpen, Thinking) => {}
            (Marker::ThinkClose, Thinking) => self.mode = Answer,
            (Marker::ThinkClose, Answer) => {}
            (Marker::CallOpen, Thinking | Answer | Name | Gap) => {
                self.wrapped = true;
                self.open_call(Wrapper);
            }
            (Marker::CallClose, Wrapper | Name | Gap) => {
                self.wrapped = false;
                self.mode = Answer;
            }
            _ => self.route(m.text()),
        }
    }

    fn on_tag(&mut self, tag: Tag) {
        use Mode::*;
        if self.mode == BareName {
            if tag == Tag::NameEnd && self.tool_names.iter().any(|t| t == pyjson::py_strip(&self.bare)) {
                self.open_call(Body);
                if let Some(r) = self.records.last_mut() {
                    r.name = std::mem::take(&mut self.bare);
                }
                return;
            }
            self.bare_is_text();
        }
        match (tag, self.mode) {
            (Tag::FunctionOpen, Wrapper) => self.mode = Name,
            (Tag::FunctionOpen, Answer) if self.opt.no_tools => self.route(tag.text()),
            // A function tag inside a parameter value, for example in source code that the call writes, is part of it.
            (Tag::FunctionOpen | Tag::FunctionClose, Body) if self.value_is_open() => self.route(tag.text()),
            // Outside `<tool_call>` the markup is a call only at the start of a line and with the name of an offered tool;
            // an answer can quote it.
            (Tag::FunctionOpen, Answer) if !self.tool_names.is_empty() && !self.bare_call_can_start() => self.route(tag.text()),
            (Tag::FunctionOpen, Answer | Body | Gap) if !self.wrapped && !self.tool_names.is_empty() => {
                self.bare_from = self.mode;
                self.bare.clear();
                self.mode = BareName;
            }
            (Tag::FunctionOpen, Answer | Name | Body | Gap) => self.open_call(Name),
            (Tag::FunctionClose, Name | Body) => self.close_call(),
            (Tag::NameEnd, Name) => self.mode = Body,
            _ => self.route(tag.text()),
        }
    }

    fn take_new_reasoning(&mut self) -> Option<String> {
        non_empty(std::mem::take(&mut self.new_reasoning))
    }

    /// The delta of `push` and `push_text`: new reasoning, and answer text up
    /// to its last non-whitespace character while no call has opened.
    fn stream_delta(&mut self) -> Delta {
        let reasoning = self.take_new_reasoning();
        let mut content = None;
        if self.in_lead() {
            let cut = self
                .lead
                .char_indices()
                .rev()
                .find(|&(_, c)| !pyjson::is_py_space(c))
                .map_or(0, |(i, c)| i + c.len_utf8());
            if cut > self.released {
                content = Some(self.lead[self.released..cut].to_string());
                self.released = cut;
            }
        }
        Delta { reasoning, content, tool_calls: Vec::new() }
    }
}

fn non_empty(s: String) -> Option<String> {
    (!s.is_empty()).then_some(s)
}

// ------------------------------------------------------------------ batch parse

/// Parses a whole generation. Equal to a [`StreamParser`] fed the same tokens
/// and then finished, except where a character is split across tokens.
pub fn parse(g: &Qwen3Grammar, tok: &Tokenizer, ids: &[u32], opt: &ParseOptions) -> Parsed {
    parse_runs(
        g,
        ids,
        opt,
        |run| tok.decode(run),
        |run| {
            let mut detok = Detokenizer::new();
            run.iter().map(|&id| detok.push(tok, id)).collect()
        },
    )
}

/// Splits `ids` into special-token inputs and runs of ordinary tokens. A run
/// followed by a special token is decoded whole by `decode_run`; the final
/// run is decoded by `stream_run`, which drops an unfinished last character.
fn parse_runs(
    g: &Qwen3Grammar,
    ids: &[u32],
    opt: &ParseOptions,
    decode_run: impl Fn(&[u32]) -> String,
    stream_run: impl Fn(&[u32]) -> String,
) -> Parsed {
    let mut sp = StreamParser::new(opt.clone());
    let mut run_start = 0;
    for (i, &id) in ids.iter().enumerate() {
        if g.classify(id).is_some() {
            if run_start < i {
                sp.push_text(g, &decode_run(&ids[run_start..i]));
            }
            sp.push_token(g, id, "");
            run_start = i + 1;
        }
    }
    if run_start < ids.len() {
        sp.push_text(g, &stream_run(&ids[run_start..]));
    }
    sp.finish(g, "");
    sp.result()
}

// ------------------------------------------------------------------ calls from records

/// A `"name": "<value>"` member inside a call body.
static NAME_MEMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#""name"\s*:\s*"([^"]*)""#).expect("valid pattern"));

/// The call's name text, or failing that the first `"name": "..."` value in
/// its body.
fn final_name(r: &CallRecord) -> &str {
    if !r.name.is_empty() {
        return &r.name;
    }
    NAME_MEMBER.captures(&r.body).and_then(|c| c.get(1)).map_or("", |m| m.as_str())
}

/// Turns one record into a call, or `None` when it yields no name.
fn build_call(final_name: &str, body: &str, cut: bool, tools: &[Value]) -> Option<ParsedCall> {
    let mut name = pyjson::py_strip(final_name).to_string();
    let body_trimmed = pyjson::py_strip(body);
    let arguments = if name.is_empty() && !body_trimmed.is_empty() {
        // No usable name in the markup: the body may be a JSON call object.
        let Some(Py::Dict(members)) = pyjson::loads(body_trimmed) else {
            return None;
        };
        let position = |key: &str| members.iter().position(|(k, _)| k == key);
        if let Some(Py::Str(s)) = position("name").map(|i| &members[i].1) {
            name = s.clone();
        }
        let picked = position("arguments").or_else(|| position("parameters"));
        match picked {
            Some(i) => match members.into_iter().nth(i).map(|(_, v)| v) {
                Some(Py::Str(s)) => s,
                Some(v) => v.dumps(),
                None => return None,
            },
            None => Py::Dict(members.into_iter().filter(|(k, _)| k != "name").collect()).dumps(),
        }
    } else if !body_trimmed.is_empty() {
        read_parameter_body(body, tool_properties(tools, &name).map(|(_, properties)| properties))
    } else {
        "{}".to_string()
    };
    if name.is_empty() {
        return None;
    }
    let arguments = assign_schema_kinds(&arguments, &name, tools);
    Some(ParsedCall { name, arguments, cut })
}

// ------------------------------------------------------------------ parameter bodies

// A call body holds parameters written as XML-style tags:
//
//   open tag     `<` ws `parameter` ws `=` ws NAME `>`
//   close tag    `<` ws `/` ws `parameter` ws `>`
//   open prefix  `<` ws `parameter` ws `=`   (the start of an open tag)
//
// "ws" is a run, possibly empty, of Unicode White_Space characters
// (`char::is_whitespace`). NAME is everything after the ws up to the first
// `>`; it may be empty and may hold `<` or newlines.

/// Reads the parameters of a call body into a JSON object whose values are
/// all strings, written in Python `json.dumps` style. `known` are the
/// properties of the tool's schema, when it has any.
///
/// [`BodyReader`] says where a value ends. A value with no such end stops at
/// its last close tag; without a close tag it is lost. One leading and then one
/// trailing `\n` are removed from each value. A repeated name keeps its first
/// value. With no parameters the result is `{}`.
fn read_parameter_body(raw: &str, known: Option<&Map<String, Value>>) -> String {
    let mut reader = BodyReader::default();
    let tail = reader.advance(raw, known, true);
    if let Some(value) = reader.open {
        let end = if tail == Tail::Closed { Some(reader.at) } else { value.last_close };
        reader.read.extend(end.map(|end| (value.name, (value.start, end))));
    }
    let mut members: Vec<(String, Py)> = Vec::new();
    let mut names = HashSet::new();
    for ((name_start, name_end), (start, end)) in reader.read {
        let name = &raw[name_start..name_end];
        if names.insert(name) {
            members.push((name.to_string(), Py::Str(drop_one_newline_each_end(&raw[start..end]).to_string())));
        }
    }
    Py::Dict(members).dumps()
}

/// A byte range of the body, as (start, end).
type Span = (usize, usize);

/// A parameter whose value has not ended yet.
#[derive(Clone, Copy)]
struct OpenValue {
    name: Span,
    /// Where the value starts.
    start: usize,
    /// Open tags in the value that were taken for text and that no close tag in the value has answered.
    quoted: usize,
    /// The last close tag that was taken for text.
    last_close: Option<usize>,
}

/// Where the text that a [`BodyReader`] has seen ends.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tail {
    /// Outside a parameter value.
    Outside,
    /// In a parameter value.
    Open,
    /// Right after a close tag, with nothing but white space after it. The reader's `at` is the tag's start.
    Closed,
}

/// Finds the parameters of a call body from left to right. The body can grow between two calls of
/// [`advance`](Self::advance).
///
/// A value can hold text that looks like a parameter tag, for example when the call writes a file about this markup.
/// So a tag in a value counts by what follows it:
///
/// 1. A close tag ends the value when, after white space, the body ends, an open tag follows, or a second close tag
///    follows. Before any other text it is part of the value.
/// 2. While the value holds an open tag that was taken for text, a close tag answers that one. Then it ends the value
///    only at the end of the body or before an open tag that rule 3 accepts.
/// 3. An open tag in the value, where the model left out the close tag, starts the next parameter only at the start of
///    a line, with a name that the tool's schema has and that this call has not used, and only when its own close tag is
///    the last thing in the body or stands before an open tag.
#[derive(Default)]
struct BodyReader {
    /// Everything before this byte is decided.
    at: usize,
    open: Option<OpenValue>,
    /// The complete parameters: name and value.
    read: Vec<(Span, Span)>,
    /// The names in `read`, so that a call with thousands of them is still read in linear time.
    used: HashSet<String>,
    /// The close tag that [`opens_behind_close`](Self::opens_behind_close) found last.
    close_ahead: Option<CloseAhead>,
    /// No close tag lies between the last search's start and this byte.
    looked: usize,
    /// The tag at `at` waits for the first close tag at or after this byte, and for what follows it.
    waits_from: Option<usize>,
    /// The open tag outside a value that has no `>` yet.
    unfinished: Option<Unfinished>,
}

/// An open tag that waits for its `>`, with what is read of it, so that later text alone is searched.
struct Unfinished {
    start: usize,
    /// Where its name starts, or the end of the text so far.
    name: usize,
    /// No `>` lies between `name` and this byte.
    looked: usize,
}

/// A close tag that many open tags before it ask for, with what stands behind it, so that no blank is read once for each of them.
struct CloseAhead {
    at: usize,
    /// The first byte behind the tag that is not blank, or the end of the text so far.
    behind: usize,
    /// Whether an open tag starts there, and the length of the text that said so.
    opens: Option<(usize, bool)>,
}

impl BodyReader {
    /// Reads on to the end of `raw`, or to a tag that only later text can decide. With `last`, no more text comes.
    fn advance(&mut self, raw: &str, known: Option<&Map<String, Value>>, last: bool) -> Tail {
        // Nothing but that close tag can decide the tag at `at`, so the tag is not read again for each piece of text.
        if let Some(from) = self.waits_from.take_if(|_| !last)
            && self.opens_behind_close(raw, from).is_none()
        {
            self.waits_from = Some(from);
            return Tail::Open;
        }
        loop {
            if !work::in_time() {
                return Tail::Outside;
            }
            let Some(mut value) = self.open else {
                let tag = self.unfinished.take().or_else(|| next_open_prefix(raw, self.at).map(|(start, end)| Unfinished { start, name: end, looked: end }));
                let Some(Unfinished { start, name, looked }) = tag else {
                    self.at = raw.len();
                    return Tail::Outside;
                };
                let name_start = skip_white_space(raw, name);
                let looked = looked.max(name_start);
                let Some(name_len) = raw[looked..].find('>').map(|i| looked + i - name_start) else {
                    self.at = start;
                    self.unfinished = Some(Unfinished { start, name: name_start, looked: raw.len() });
                    return Tail::Outside;
                };
                let name = (name_start, name_start + name_len);
                self.at = name.1 + 1;
                self.open = Some(OpenValue { name, start: self.at, quoted: 0, last_close: None });
                continue;
            };
            let Some(at) = raw[self.at..].find('<').map(|i| self.at + i) else {
                self.at = raw.len();
                return Tail::Open;
            };
            let (ends, resume) = if let Some(close_end) = close_tag_end(raw, at) {
                let next = skip_white_space(raw, close_end);
                if next == raw.len() {
                    self.at = at;
                    return Tail::Closed;
                }
                let ends = if value.quoted == 0 {
                    open_prefix_end(raw, next).is_some() || close_tag_end(raw, next).is_some()
                } else {
                    match self.starts_next(raw, next, value, known, last) {
                        Some(yes) => yes,
                        None => {
                            self.at = at;
                            return Tail::Open;
                        }
                    }
                };
                if !ends {
                    value.quoted = value.quoted.saturating_sub(1);
                    value.last_close = Some(at);
                }
                (ends, close_end)
            } else if let Some(prefix_end) = open_prefix_end(raw, at) {
                let starts = if raw[..at].ends_with('\n') { self.starts_next(raw, at, value, known, last) } else { Some(false) };
                let Some(ends) = starts else {
                    self.at = at;
                    return Tail::Open;
                };
                if !ends && tag_name(raw, prefix_end).is_some() {
                    value.quoted += 1;
                }
                (ends, if ends { at } else { prefix_end })
            } else {
                (false, at + 1)
            };
            self.at = resume;
            if ends {
                self.used.insert(raw[value.name.0..value.name.1].to_string());
                self.read.push((value.name, (value.start, at)));
                self.open = None;
            } else {
                self.open = Some(value);
            }
        }
    }

    /// Rule 3 for the text at byte `at`, inside `value`, without its condition on the line. `None`: more text decides.
    fn starts_next(&mut self, raw: &str, at: usize, value: OpenValue, known: Option<&Map<String, Value>>, last: bool) -> Option<bool> {
        let Some((from, to)) = open_prefix_end(raw, at).and_then(|end| tag_name(raw, end)) else {
            return Some(false);
        };
        let name = &raw[from..to];
        if known.is_some_and(|k| !k.contains_key(name)) || &raw[value.name.0..value.name.1] == name || self.used.contains(name) {
            return Some(false);
        }
        let opens = self.opens_behind_close(raw, to + 1).or(last.then_some(true));
        self.waits_from = opens.is_none().then_some(to + 1);
        opens
    }

    /// Whether an open tag stands behind the first close tag at or after byte `from`, which never moves back from one call to the next.
    /// `None`: there is no close tag yet, or only blanks behind it.
    fn opens_behind_close(&mut self, raw: &str, from: usize) -> Option<bool> {
        if self.close_ahead.as_ref().is_none_or(|close| close.at < from) {
            let start = from.max(self.looked);
            self.close_ahead = raw[start..].match_indices('<').find_map(|(i, _)| close_tag_end(raw, start + i).map(|behind| CloseAhead { at: start + i, behind, opens: None }));
            if self.close_ahead.is_none() {
                self.looked = raw.len();
            }
        }
        let close = self.close_ahead.as_mut()?;
        if close.opens.is_none_or(|(length, _)| length != raw.len()) {
            close.behind = skip_white_space(raw, close.behind);
            close.opens = (close.behind < raw.len()).then(|| (raw.len(), open_prefix_end(raw, close.behind).is_some()));
        }
        close.opens.map(|(_, yes)| yes)
    }
}

/// The name in an open tag whose prefix ends at byte `prefix_end`, when the tag is complete on its line.
fn tag_name(raw: &str, prefix_end: usize) -> Option<Span> {
    let start = skip_white_space(raw, prefix_end);
    let end = start + raw[start..].find(['>', '<', '\n'])?;
    raw[end..].starts_with('>').then_some((start, end))
}

/// The first open prefix starting at or after byte `from`, as
/// (start, offset just after its `=`).
fn next_open_prefix(raw: &str, from: usize) -> Option<(usize, usize)> {
    raw[from..]
        .match_indices('<')
        .map(|(i, _)| from + i)
        .find_map(|at| open_prefix_end(raw, at).map(|end| (at, end)))
}

/// When an open prefix starts at byte `at`, the offset just after its `=`.
fn open_prefix_end(raw: &str, at: usize) -> Option<usize> {
    let i = literal_end(raw, at, "<")?;
    let i = literal_end(raw, skip_white_space(raw, i), "parameter")?;
    literal_end(raw, skip_white_space(raw, i), "=")
}

/// When a close tag starts at byte `at`, the offset just after its `>`.
fn close_tag_end(raw: &str, at: usize) -> Option<usize> {
    let i = literal_end(raw, at, "<")?;
    let i = literal_end(raw, skip_white_space(raw, i), "/")?;
    let i = literal_end(raw, skip_white_space(raw, i), "parameter")?;
    literal_end(raw, skip_white_space(raw, i), ">")
}

/// `at + word.len()` when `raw` holds `word` at byte `at`.
fn literal_end(raw: &str, at: usize, word: &str) -> Option<usize> {
    raw[at..].starts_with(word).then_some(at + word.len())
}

/// The first byte offset at or after `at` that does not hold a Unicode
/// White_Space character (the end of `raw` if there is none).
fn skip_white_space(raw: &str, at: usize) -> usize {
    raw[at..].char_indices().find(|&(_, c)| !c.is_whitespace()).map_or(raw.len(), |(i, _)| at + i)
}

/// Removes exactly one leading `\n`, if present, and then exactly one
/// trailing `\n`, if present.
fn drop_one_newline_each_end(v: &str) -> &str {
    let v = v.strip_prefix('\n').unwrap_or(v);
    v.strip_suffix('\n').unwrap_or(v)
}

// ------------------------------------------------------------------ argument typing

// Value kinds a schema allows, as bits. `OTHER` stands for any kind name
// outside the seven; it is never examined but makes the set non-empty.
pub(crate) const NULL: u8 = 1;
const INTEGER: u8 = 1 << 1;
const NUMBER: u8 = 1 << 2;
const BOOLEAN: u8 = 1 << 3;
const OBJECT: u8 = 1 << 4;
const ARRAY: u8 = 1 << 5;
pub(crate) const STRING: u8 = 1 << 6;
const OTHER: u8 = 1 << 7;

/// Gives argument values the kinds that tool `name`'s parameter schema
/// declares. Returns `args_json` unchanged, byte for byte, unless some value
/// changes; otherwise the whole object is written again.
///
/// Only one path rewrites the text. It needs a non-empty `name`, a governing
/// entry with property schemas, an `args_json` that parses as an object, and
/// at least one changed member. Every other case passes `args_json` through.
/// An empty `tools` list has no governing entry.
fn assign_schema_kinds(args_json: &str, name: &str, tools: &[Value]) -> String {
    let governing = (!name.is_empty()).then(|| tool_properties(tools, name)).flatten();
    let rewritten = governing.and_then(|(root, properties)| {
        let Some(Py::Dict(members)) = pyjson::loads(args_json) else { return None };
        by_schema(name, args_json.len(), |once| {
            let mut typed = members.clone();
            coerce_members(&mut typed, properties, root, once).then_some(typed)
        })
    });
    rewritten.map_or_else(|| args_json.to_string(), |members| Py::Dict(members).dumps())
}

/// A call of the tool `name`, whose values are `length` bytes long, with the types that `read` gives them by all that the
/// tool's schema says. The limit is that of a forced call's grammar, which looks at the same schema more often. When it is
/// reached, `read` gets a [`KindsOnce`] and reads the whole call as v1.13 did, by the kinds of values alone.
pub(crate) fn by_schema<T>(name: &str, length: usize, read: impl Fn(Option<&KindsOnce>) -> T) -> T {
    off_worker(|| {
        work::within(MAX_WORK + 200 * length as u64, || read(None)).unwrap_or_else(|| {
            eprintln!("dgx-server: warning: the lists, options and references of the tool {name:?} take too much work for a call: its values get their types without a look at the listed values");
            read(Some(&KindsOnce::default()))
        })
    })
}

/// Coerces, in place, each member whose schema in `properties` is an object.
/// Visits every member, and returns whether any of them changed. `once`: see [`by_schema`].
fn coerce_members(members: &mut [(String, Py)], properties: &Map<String, Value>, root: &Value, once: Option<&KindsOnce>) -> bool {
    members.iter_mut().fold(false, |changed, (key, value)| match properties.get(key.as_str()) {
        Some(schema @ Value::Object(_)) => coerce(value, schema, root, once) | changed,
        _ => changed,
    })
}

/// The names that a schema lists in `required`.
pub(crate) fn required_names(schema: &Value) -> HashSet<&str> {
    schema.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect()
}

/// `function.parameters` of the first function entry named `name`, the root
/// of its references, and the `properties` there, when they are a non-empty
/// object.
pub(crate) fn tool_properties<'a>(tools: &'a [Value], name: &str) -> Option<(&'a Value, &'a Map<String, Value>)> {
    properties_of(&tools[tool_named(tools, name)?])
}

/// The place of the first function entry named `name`.
fn tool_named(tools: &[Value], name: &str) -> Option<usize> {
    tools.iter().position(|t| {
        let is_function = match t.get("type") {
            Some(Value::String(kind)) => kind == "function",
            _ => true,
        };
        is_function && t.get("function").is_some_and(|f| f.get("name").and_then(Value::as_str) == Some(name))
    })
}

/// [`tool_properties`] of this entry.
fn properties_of(entry: &Value) -> Option<(&Value, &Map<String, Value>)> {
    let root = entry.get("function")?.get("parameters")?;
    match follow(root, root).get("properties")? {
        Value::Object(props) if !props.is_empty() => Some((root, props)),
        _ => None,
    }
}

/// The most references that are followed for one value, so that references
/// that lead back to themselves end.
const MAX_REFERENCES: usize = 64;

/// The schema that a local reference of `schema` names: `#` or `#/a/b` in the
/// tool's `parameters`. `None` without a reference, and for one that leads
/// outside or to nothing.
pub(crate) fn referenced<'a>(schema: &'a Value, root: &'a Value) -> Option<&'a Value> {
    let path = schema.get("$ref")?.as_str()?.strip_prefix('#')?;
    if spend(1 + path.len() / 16) { root.pointer(path) } else { None }
}

/// `schema`, or the end of its chain of local references.
pub(crate) fn follow<'a>(schema: &'a Value, root: &'a Value) -> &'a Value {
    let mut at = schema;
    for _ in 0..MAX_REFERENCES {
        match referenced(at, root) {
            Some(next) => at = next,
            None => break,
        }
    }
    at
}

/// Coerces `value` in place against an object `schema` of the tool whose
/// `parameters` are `root`. Returns whether it changed. `once`: see [`by_schema`].
fn coerce(value: &mut Py, schema: &Value, root: &Value, once: Option<&KindsOnce>) -> bool {
    let read = |text: &str| match once {
        None => read_text(text, schema, root, read_as),
        Some(once) => read_as(text, once.of(schema, root)),
    };
    match value {
        Py::Str(text) => match read(text) {
            Some(typed) => {
                *value = typed;
                true
            }
            None => false,
        },
        Py::Dict(members) => {
            let Some(Value::Object(props)) = follow(schema, root).get("properties") else {
                return false;
            };
            let mut changed = false;
            for (key, member) in members.iter_mut() {
                if let Some(sub @ Value::Object(_)) = props.get(key.as_str()) {
                    changed |= coerce(member, sub, root, once);
                }
            }
            changed
        }
        Py::List(elems) => {
            let Some(items @ Value::Object(_)) = follow(schema, root).get("items") else {
                return false;
            };
            let mut changed = false;
            for elem in elems.iter_mut() {
                changed |= coerce(elem, items, root, once);
            }
            changed
        }
        Py::Null | Py::Bool(_) | Py::Int(_) | Py::Float(_) => {
            let text = value.dumps();
            if once.is_none() && serde_json::from_str(&text).is_ok_and(|v| allows(&v, schema, root)) {
                return false;
            }
            let typed = read(&text).unwrap_or(Py::Str(text));
            if same_scalar(value, &typed) {
                false
            } else {
                *value = typed;
                true
            }
        }
    }
}

/// Null with null, equal booleans, integers with the same digits and floats
/// with equal values are the same; nothing else is.
fn same_scalar(a: &Py, b: &Py) -> bool {
    match (a, b) {
        (Py::Null, Py::Null) => true,
        (Py::Bool(x), Py::Bool(y)) => x == y,
        (Py::Int(x), Py::Int(y)) => x == y,
        (Py::Float(x), Py::Float(y)) => x == y,
        _ => false,
    }
}

/// The kinds a property schema allows, from `type`, `nullable`, `enum`, the `anyOf`/`oneOf`/`allOf` combinators and the
/// schemas that local references (`$ref`) name in `root`. A schema that names no kind allows strings, but not inside one
/// that names a kind: `{"type": "object", "anyOf": [{"required": ["a"]}]}` is an object. A `const` that is a number, a
/// boolean, a list or an object allows this one value and not its kind, so it adds none: beside a string, `1` is not true
/// because `true` is allowed. When such constants are all there is, the kinds are empty.
pub(crate) fn allowed_kinds(schema: &Value, root: &Value) -> u8 {
    kinds_within(schema, root, &mut { MAX_REFERENCES }, false)
}

/// [`allowed_kinds`] with at most `references` more references to follow. `named`: the schema around it names a kind.
fn kinds_within(schema: &Value, root: &Value, references: &mut usize, named: bool) -> u8 {
    let Value::Object(s) = schema else {
        return if named { 0 } else { STRING };
    };
    // The caller may ask for many values of one schema, so nothing is looked at behind a spent count.
    if spent() {
        return STRING;
    }
    let array = |k: &str| s.get(k).and_then(Value::as_array).map_or(0, Vec::len);
    let name = |t: &Value| 1 + t.as_str().map_or(0, |t| t.len() / 32);
    let named_types = match s.get("type") {
        Some(Value::Array(all)) => all.iter().map(name).sum(),
        one => one.map_or(0, name),
    };
    if !spend(1 + array("enum") + named_types + options_of(s)) {
        return STRING;
    }
    let mut kinds = own_kinds(s);
    match s.get("const") {
        Some(Value::String(_)) => kinds |= STRING,
        Some(Value::Null) => kinds |= NULL,
        _ => {}
    }
    let named = named || kinds != 0 || s.contains_key("const");
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(subs)) = s.get(key) {
            for sub in subs {
                kinds |= kinds_within(sub, root, references, named);
            }
        }
    }
    if let Some(target) = referenced(schema, root).filter(|_| *references > 0) {
        *references -= 1;
        kinds |= kinds_within(target, root, references, named);
    }
    if kinds != 0 && s.get("nullable") == Some(&Value::Bool(true)) {
        kinds |= NULL;
    }
    if kinds == 0 && !named { STRING } else { kinds }
}

/// The kinds that `type` and `enum` of the schema `s` name.
fn own_kinds(s: &Map<String, Value>) -> u8 {
    let types = match s.get("type") {
        Some(Value::Array(ts)) => &ts[..],
        Some(t) => std::slice::from_ref(t),
        None => &[],
    };
    let listed = s.get("enum").and_then(Value::as_array).into_iter().flatten().map(|v| match v {
        Value::Null => NULL,
        Value::Bool(_) => BOOLEAN,
        Value::Number(n) if n.as_i64().is_some() || n.as_u64().is_some() => INTEGER,
        Value::Number(_) => NUMBER,
        Value::String(_) => STRING,
        Value::Array(_) => ARRAY,
        Value::Object(_) => OBJECT,
    });
    types.iter().filter_map(Value::as_str).map(kind_named).chain(listed).fold(0, |all, k| all | k)
}

/// [`allowed_kinds`] as v1.13 found them: without `nullable` and `const`, and with strings in every option that names no kind.
/// `known`: what a reference led to so far.
fn kinds_before(schema: &Value, root: &Value, references: &mut usize, known: &mut Known) -> u8 {
    let Value::Object(s) = schema else { return STRING };
    let mut kinds = own_kinds(s);
    for sub in ["anyOf", "oneOf", "allOf"].iter().filter_map(|k| s.get(*k)?.as_array()).flatten() {
        kinds |= kinds_before(sub, root, references, known);
    }
    if *references > 0 && let Some(target) = referenced(schema, root) {
        *references -= 1;
        let place = (std::ptr::from_ref(target), *references);
        let (found, left) = known.get(&place).copied().unwrap_or_else(|| {
            let found = (kinds_before(target, root, references, known), *references);
            known.insert(place, found);
            found
        });
        kinds |= found;
        *references = left;
    }
    if kinds == 0 { STRING } else { kinds }
}

/// How many options the schema `s` has in its combinators. Who visits them counts them first: some end at once.
fn options_of(s: &Map<String, Value>) -> usize {
    ["anyOf", "oneOf", "allOf"].iter().filter_map(|k| s.get(*k)?.as_array()).map(Vec::len).sum()
}

/// What [`kinds_before`] found behind a reference: the kinds, and how many references are left then. Both depend on the
/// schema there and on how many were left before.
type Known = HashMap<(*const Value, usize), (u8, usize)>;

/// [`kinds_before`] of the schemas that the values of one call have, each found once, however many values share it, and each
/// definition once, however many schemas refer to it. The schemas must stay where they are as long as this is used.
#[derive(Default)]
pub(crate) struct KindsOnce(RefCell<(HashMap<*const Value, u8>, Known)>);

impl KindsOnce {
    pub(crate) fn of(&self, schema: &Value, root: &Value) -> u8 {
        let (all, known) = &mut *self.0.borrow_mut();
        *all.entry(std::ptr::from_ref(schema)).or_insert_with(|| kinds_before(schema, root, &mut { MAX_REFERENCES }, known))
    }
}

/// Maps a schema type name, after strip and lowercase, through the alias table.
fn kind_named(name: &str) -> u8 {
    let name = pyjson::py_strip(name);
    // No name of the table is longer, so a long one is not copied.
    if name.len() > 8 {
        return OTHER;
    }
    match name.to_lowercase().as_str() {
        "null" => NULL,
        "integer" | "int" | "int32" | "int64" | "uint" | "uint32" | "uint64" | "long" | "short" | "unsigned" => INTEGER,
        "number" | "float" | "float32" | "float64" | "double" => NUMBER,
        "boolean" | "bool" => BOOLEAN,
        "object" | "dict" => OBJECT,
        "array" | "arr" | "list" | "sequence" => ARRAY,
        "string" | "str" | "text" | "varchar" | "char" | "enum" => STRING,
        _ => OTHER,
    }
}

/// A parameter's text as a value of its schema, or `None` where the text itself is the value.
///
/// A text that stands in a list of values is that value; when a string and another value are written alike, the first of
/// them. Where the schema allows any text, `beside` reads it: each model has its own rule for a string beside other kinds.
/// A text that the schema does not allow as a string is the value that an `enum` or `const` in one of its options writes
/// that way, goes by the other kinds ([`read_as`]), or is a string in JSON quotes: with
/// `{"anyOf": [{"type": "integer"}, {"const": "auto"}]}`, `"auto"` is the string without them.
pub(crate) fn read_text(v: &str, schema: &Value, root: &Value, beside: impl Fn(&str, u8) -> Option<Py>) -> Option<Py> {
    let kinds = allowed_kinds(schema, root);
    if let Some(value) = listed(schema, root).and_then(|l| l.into_iter().find(|x| written(x) == v)) {
        return if value.is_string() { None } else { pyjson::loads(v) };
    }
    let fits = |value: &Py| serde_json::from_str(&value.dumps()).map_or(true, |x| allows(&x, schema, root));
    if kinds & STRING != 0 && allows(&Value::String(v.to_string()), schema, root) {
        // An option can name a kind that the schema around it forbids. Then the text is the value.
        return beside(v, kinds).filter(fits);
    }
    if literal(v, schema, root, 0).is_some_and(|x| allows(x, schema, root)) {
        return pyjson::loads(v);
    }
    if kinds & STRING == 0 {
        return read_as(v, kinds);
    }
    read_as(v, kinds & !STRING).filter(fits)
}

/// Whether `schema` allows the value `v`, by `type`, `nullable`, `enum`, `const`, the combinators and local references.
/// What stands inside an object or a list is not looked at: one with a wrong member is still the object that was meant.
/// Behind [`MAX_LIST_DEPTH`] references and options in a row it gives up ([`work::give_up`]).
pub(crate) fn allows(v: &Value, schema: &Value, root: &Value) -> bool {
    allows_within(v, schema, root, &mut Vec::new(), 0)
}

/// [`allows`] at `depth`, behind the references to `path`. A reference to a schema that is being looked at allows nothing
/// more. Once the work is spent, the answer means nothing: who counts throws it away.
fn allows_within(v: &Value, schema: &Value, root: &Value, path: &mut Vec<*const Value>, depth: usize) -> bool {
    let Value::Object(s) = schema else { return schema != &Value::Bool(false) };
    if depth >= MAX_LIST_DEPTH {
        work::give_up();
        return true;
    }
    if !visit(s) {
        return true;
    }
    if v.is_null() && s.get("nullable") == Some(&Value::Bool(true)) {
        return true;
    }
    let options = |k: &str| s.get(k).and_then(Value::as_array);
    let plain = has_type(v, s.get("type")) && options("enum").is_none_or(|e| e.iter().any(|x| equal(x, v))) && s.get("const").is_none_or(|c| equal(c, v));
    let mut within = |x: &Value| allows_within(v, x, root, path, depth + 1);
    let combined = plain
        && ["anyOf", "oneOf"].iter().all(|k| options(k).is_none_or(|o| o.iter().any(&mut within)))
        && options("allOf").is_none_or(|o| o.iter().all(&mut within));
    match referenced(schema, root).filter(|_| combined) {
        None => combined,
        Some(target) if path.contains(&std::ptr::from_ref(target)) => false,
        Some(target) => {
            path.push(target);
            let allowed = allows_within(v, target, root, path, depth + 1);
            path.pop();
            allowed
        }
    }
}

/// Counts one look at the schema `s`: itself, its options, its type names, and all that `enum` and `const` list. False: the
/// work is spent. Then nothing of it is looked at any more, not even for its size.
fn visit(s: &Map<String, Value>) -> bool {
    let values = || ["enum", "const"].iter().filter_map(|k| s.get(*k)).map(size).sum::<usize>();
    !work::spent() && spend(1 + options_of(s) + type_names(s) + values())
}

/// How many names the `type` of the schema `s` lists.
pub(crate) fn type_names(s: &Map<String, Value>) -> usize {
    s.get("type").and_then(Value::as_array).map_or(0, Vec::len)
}

/// Whether two values are the same in JSON Schema: `1` and `1.0` are, and the order of an object's members says nothing.
fn equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x == y || ((x.is_f64() || y.is_f64()) && x.as_f64() == y.as_f64()),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(x, y)| equal(x, y)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, x)| y.get(k).is_some_and(|y| equal(x, y))),
        _ => a == b,
    }
}

/// A text that two values share when they are [`equal`].
fn alike(v: &Value) -> String {
    match v {
        Value::Number(n) if n.is_f64() => n.as_f64().filter(|x| x.fract() == 0.0 && !rounded(v)).map_or_else(|| n.to_string(), |x| format!("{}", x as i64)),
        Value::Array(all) => format!("[{}]", all.iter().map(alike).collect::<Vec<_>>().join(",")),
        Value::Object(members) => {
            let mut all: Vec<_> = members.iter().map(|(k, v)| format!("{}:{}", Value::from(k.as_str()), alike(v))).collect();
            all.sort();
            format!("{{{}}}", all.join(","))
        }
        _ => v.to_string(),
    }
}

/// At least as many bytes as [`alike`] writes for `v`.
fn alike_bytes(v: &Value) -> usize {
    let text = |s: &str| 2 + s.len() + s.bytes().map(|b| if b < b' ' { 5 } else { usize::from(b == b'"' || b == b'\\') }).sum::<usize>();
    match v {
        Value::String(s) => text(s),
        Value::Array(all) => 2 + all.iter().map(|v| 1 + alike_bytes(v)).sum::<usize>(),
        Value::Object(members) => 2 + members.iter().map(|(k, v)| 2 + text(k) + alike_bytes(v)).sum::<usize>(),
        _ => 32,
    }
}

/// A value as the chat templates write it into a call: a string as it is, everything else as Python's JSON.
pub(crate) fn written(v: &Value) -> String {
    v.as_str().map_or_else(|| pyjson::dumps(v), str::to_string)
}

/// The most references and options on the way to a list of values.
const MAX_LIST_DEPTH: usize = 64;

/// The most schemas and values that [`listed`] reads: they are held in memory. The text that it makes of a value counts as
/// one more for each 64 bytes. Behind it, it gives up ([`work::give_up`]).
const MAX_LISTED: usize = 500_000;

/// What tells a value of a list from the others: whether it is a string, and its text ([`alike`] for all but strings, whose
/// text is not copied).
type Name<'a> = (bool, Cow<'a, str>);

/// A value of a list with its name.
type Entry<'a> = (Name<'a>, &'a Value);

/// All values that `schema` allows, when it is a list of values: `enum`, `const`, null and booleans, behind references
/// into `root` and in the options of `anyOf`, `oneOf` and `allOf`. What else stands beside the list rules out values. None
/// when the schema allows anything else. The grammar of a forced call and the reader of every call both use it, so that
/// they see the same list.
pub(crate) fn listed<'a>(schema: &'a Value, root: &'a Value) -> Option<Vec<&'a Value>> {
    let all = listed_within(schema, root, &mut Vec::new(), &mut { MAX_LISTED })?;
    Some(all.into_iter().map(|(_, v)| v).collect())
}

/// The steps of a look at the name of each of these values.
fn compared(values: &[Entry]) -> usize {
    values.iter().map(|((_, text), _)| 1 + text.len() / 32).sum()
}

/// [`listed`] behind the schemas of `path`, with `left` of [`MAX_LISTED`]. A reference to a schema that is being read adds
/// nothing, so references in a circle end.
fn listed_within<'a>(schema: &'a Value, root: &'a Value, path: &mut Vec<*const Value>, left: &mut usize) -> Option<Vec<Entry<'a>>> {
    static NULL: Value = Value::Null;
    static BOOLEANS: [Value; 2] = [Value::Bool(true), Value::Bool(false)];
    let s = schema.as_object().filter(|_| path.len() < MAX_LIST_DEPTH)?;
    let entry = |v: &'a Value| -> Entry<'a> { ((v.is_string(), v.as_str().map_or_else(|| Cow::Owned(alike(v)), Cow::Borrowed)), v) };
    let options = |k: &str| s.get(k).and_then(Value::as_array).filter(|o| !o.is_empty());
    if !visit(s) {
        return None;
    }
    // Counted before any text is made.
    let held = |v: &Value| 1 + if v.is_string() { 0 } else { alike_bytes(v) / 64 };
    let Some(rest) = left.checked_sub(1 + options("enum").into_iter().flatten().chain(s.get("const")).map(held).sum::<usize>()) else {
        work::give_up();
        return None;
    };
    *left = rest;
    // The lists that must all hold a value, and what stands beside them and is no list.
    let (mut lists, mut beside) = (Vec::new(), Vec::new());
    if let Some(values) = s.get("enum").and_then(Value::as_array) {
        // A whole number above 2^64 has lost its last digits here, so its text is not known.
        if values.iter().any(rounded) {
            return None;
        }
        lists.push(values.iter().map(entry).collect::<Vec<_>>());
    }
    if let Some(value) = s.get("const") {
        if rounded(value) {
            return None;
        }
        lists.push(vec![entry(value)]);
    }
    let inline = !lists.is_empty();
    let kinds: Vec<&str> = match s.get("type") {
        Some(Value::String(t)) => vec![t],
        Some(Value::Array(ts)) => ts.iter().map(|t| t.as_str().unwrap_or_default()).collect(),
        _ => Vec::new(),
    };
    if !kinds.is_empty() && kinds.iter().all(|t| *t == "null" || *t == "boolean") {
        // Each of the two names once, however often it stands there.
        let second = kinds.iter().find(|t| **t != kinds[0]);
        let of = |t: &str| if t == "null" { std::slice::from_ref(&NULL) } else { &BOOLEANS[..] };
        let mut values: Vec<_> = of(kinds[0]).iter().chain(second.into_iter().flat_map(|t| of(t))).map(entry).collect();
        if inline {
            values.push(entry(&NULL)); // see below
        }
        lists.push(values);
    }
    let mut inside = |x: &'a Value| {
        path.push(x);
        let values = listed_within(x, root, path, left);
        path.pop();
        values
    };
    // The values that come up from the options are moved here, and their names are compared.
    let brought = |all: &[Vec<Entry>]| spend(all.iter().map(|values| compared(values)).sum());
    for key in ["anyOf", "oneOf"] {
        let Some(each) = options(key) else { continue };
        match each.iter().map(&mut inside).collect::<Option<Vec<_>>>() {
            Some(all) if !brought(&all) => return None,
            None => beside.push((key, &each[..])),
            Some(all) if key == "anyOf" => lists.push(all.into_iter().flatten().collect()),
            Some(all) => {
                let mut held: HashMap<&Name, usize> = HashMap::new();
                for values in &all {
                    for name in values.iter().map(|(name, _)| name).collect::<HashSet<_>>() {
                        *held.entry(name).or_default() += 1;
                    }
                }
                let once: Vec<bool> = all.iter().flatten().map(|(name, _)| held[name] == 1).collect();
                lists.push(all.into_iter().flatten().zip(once).filter_map(|(value, once)| once.then_some(value)).collect());
            }
        }
    }
    for part in options("allOf").into_iter().flatten() {
        match inside(part) {
            Some(values) => lists.push(values),
            None => beside.push(("allOf", std::slice::from_ref(part))),
        }
    }
    if let Some(target) = referenced(schema, root) {
        if path.contains(&std::ptr::from_ref(target)) {
            lists.push(Vec::new());
        } else {
            path.push(target);
            let values = listed_within(target, root, path, left);
            path.pop();
            match values {
                Some(values) => lists.push(values),
                None => beside.push(("$ref", std::slice::from_ref(target))),
            }
        }
    }
    let mut lists = lists.into_iter();
    let mut values = lists.next()?;
    for other in lists {
        if !spend(compared(&values) + compared(&other)) {
            return None;
        }
        let names: HashSet<&Name> = other.iter().map(|(name, _)| name).collect();
        values.retain(|(name, _)| names.contains(name));
    }
    if !spend(values.len() * (1 + type_names(s))) {
        return None;
    }
    // A null in the schema's own list was put there on purpose, whatever its `type` says.
    values.retain(|(_, v)| (inline && v.is_null()) || (has_type(v, s.get("type")) && in_bounds(v, s)));
    for (key, parts) in beside {
        if !spend(values.len() * parts.len()) {
            return None;
        }
        values.retain(|(_, v)| {
            let mut held = parts.iter().filter(|p| !work::spent() && allows(v, p, root));
            held.next().is_some() && (key != "oneOf" || held.next().is_none())
        });
    }
    if s.get("nullable") == Some(&Value::Bool(true)) && !values.iter().any(|(_, v)| v.is_null()) {
        values.push(entry(&NULL));
    }
    Some(values)
}

/// A whole number that the JSON reader holds as a float, without its last digits.
fn rounded(v: &Value) -> bool {
    v.is_f64() && v.as_f64().is_some_and(|x| x.fract() == 0.0 && x.abs() >= 9_007_199_254_740_992.0)
}

/// The value written like `text` that is no string and stands in an `enum` or `const` of `schema` or of its options.
fn literal<'a>(text: &str, schema: &'a Value, root: &'a Value, depth: usize) -> Option<&'a Value> {
    let s = schema.as_object().filter(|s| depth < MAX_LIST_DEPTH && visit(s))?;
    let array = |k: &str| s.get(k).and_then(Value::as_array).into_iter().flatten();
    let own = array("enum").chain(s.get("const")).find(|v| !v.is_string() && written(v) == text);
    own.or_else(|| {
        let mut more = ["anyOf", "oneOf", "allOf"].into_iter().flat_map(array).chain(referenced(schema, root));
        more.find_map(|x| literal(text, x, root, depth + 1))
    })
}

/// Whether the `type` of a schema (a name, a list of names or none) allows the value `v`.
pub(crate) fn has_type(v: &Value, types: Option<&Value>) -> bool {
    let is = |t: &str| match t {
        "string" => v.is_string(),
        "null" => v.is_null(),
        "boolean" => v.is_boolean(),
        "integer" => v.is_i64() || v.is_u64() || v.as_f64().is_some_and(|x| x.fract() == 0.0),
        "number" => v.is_number(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        _ => true,
    };
    match types {
        Some(Value::String(t)) => is(t),
        Some(Value::Array(ts)) => ts.iter().filter_map(Value::as_str).any(is),
        _ => true,
    }
}

/// Whether `v` is no number or keeps to the bounds of the schema `s`, as far as a float shows it: a divisor counts only
/// between whole numbers that a float holds.
fn in_bounds(v: &Value, s: &Map<String, Value>) -> bool {
    const WHOLE: f64 = 9_007_199_254_740_992.0;
    let Some(x) = v.as_f64() else { return true };
    let bound = |k: &str| s.get(k).and_then(Value::as_f64);
    let exact = x.abs() < WHOLE;
    bound("minimum").is_none_or(|b| x >= b)
        && bound("maximum").is_none_or(|b| x <= b)
        && bound("exclusiveMinimum").is_none_or(|b| x > b || (x == b && !exact))
        && bound("exclusiveMaximum").is_none_or(|b| x < b || (x == b && !exact))
        && bound("multipleOf").is_none_or(|b| !exact || b < 1.0 || b >= WHOLE || x.fract() != 0.0 || b.fract() != 0.0 || x % b == 0.0)
}

/// Whether the text `v` of a parameter with the schema `schema` is read as `value`.
pub(crate) fn reads_as(v: &str, schema: &Value, root: &Value, value: &Value) -> bool {
    read_text(v, schema, root, read_as).is_some_and(|x| serde_json::from_str::<Value>(&x.dumps()).is_ok_and(|x| x == *value))
}

/// Reads text `v` as the first allowed kind it fits, in the order null,
/// integer, number, boolean, object/array, string. `None` means the value
/// stays a string. When no kind fits and strings are not allowed, any finite
/// JSON value is taken.
fn read_as(v: &str, kinds: u8) -> Option<Py> {
    if kinds & NULL != 0 && v.to_lowercase() == "null" {
        return Some(Py::Null);
    }
    if kinds & INTEGER != 0 {
        if let Some(digits) = pyjson::py_int(v) {
            return Some(Py::Int(digits));
        }
    }
    if kinds & NUMBER != 0 {
        // A whole number keeps every digit: a float holds only 53 bits, and clients put ids in number fields. A number
        // with a point or an exponent stays a float (1.0 is not 1).
        if let Some(digits) = pyjson::py_int(v) {
            return Some(Py::Int(digits));
        }
        if let Some(x) = pyjson::py_float(v).filter(|x| x.is_finite()) {
            return Some(Py::Float(x));
        }
    }
    if kinds & BOOLEAN != 0 {
        match pyjson::py_strip(v).to_lowercase().as_str() {
            "true" | "1" => return Some(Py::Bool(true)),
            "false" | "0" => return Some(Py::Bool(false)),
            _ => {}
        }
    }
    if kinds & (OBJECT | ARRAY) != 0 {
        if let Some(j) = finite_json(v) {
            return Some(j);
        }
    }
    if kinds & STRING != 0 {
        return None;
    }
    finite_json(v)
}

/// `v` parsed as JSON, when it parses and holds no NaN or infinity.
fn finite_json(v: &str) -> Option<Py> {
    pyjson::loads(v).filter(all_finite)
}

fn all_finite(v: &Py) -> bool {
    match v {
        Py::Float(x) => x.is_finite(),
        Py::List(elems) => elems.iter().all(all_finite),
        Py::Dict(members) => members.iter().all(|(_, m)| all_finite(m)),
        Py::Null | Py::Bool(_) | Py::Int(_) | Py::Str(_) => true,
    }
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Stand-in marker ids, in `MARKER_TEXT` order. The parser specification pins `</think>` =
    // 248069 and `<|im_end|>` = 248046; the other three marker ids are the
    // remaining ids the parser specification lists, in an assumed order.
    const MARKER_IDS: [u32; 4] = [248068, 248069, 248058, 248059];
    const IM_END: u32 = 248046;

    /// The checkpoint's 21 special tokens. Strings other than the three that
    /// the vectors name are placeholders.
    fn specials() -> Vec<(u32, String)> {
        (248044..=248057)
            .chain(248070..=248076)
            .map(|id| {
                let text = match id {
                    248044 => "<|endoftext|>".to_string(),
                    248045 => "<|im_start|>".to_string(),
                    248046 => "<|im_end|>".to_string(),
                    _ => format!("<|special_{id}|>"),
                };
                (id, text)
            })
            .collect()
    }

    fn grammar() -> Qwen3Grammar {
        Qwen3Grammar::build(MARKER_IDS, specials())
    }

    fn id_of(text: &str) -> u32 {
        if let Some(i) = MARKER_TEXT.iter().position(|m| *m == text) {
            return MARKER_IDS[i];
        }
        specials().into_iter().find(|(_, s)| s == text).map(|(id, _)| id).expect("known special token")
    }

    /// [`kinds_before`] without a memory: each definition is read for each reference to it.
    fn kinds_each_time(schema: &Value, root: &Value, references: &mut usize) -> u8 {
        let Value::Object(s) = schema else { return STRING };
        let mut kinds = own_kinds(s);
        for sub in ["anyOf", "oneOf", "allOf"].iter().filter_map(|k| s.get(*k)?.as_array()).flatten() {
            kinds |= kinds_each_time(sub, root, references);
        }
        if *references > 0 && let Some(target) = referenced(schema, root) {
            *references -= 1;
            kinds |= kinds_each_time(target, root, references);
        }
        if kinds == 0 { STRING } else { kinds }
    }

    /// The kinds behind references are the same whether a definition was read before or not, also where the references end:
    /// definitions that refer to one another and to themselves, each with a kind of its own, in every order.
    #[test]
    fn known_definitions_change_no_kinds() {
        let name = |i: usize| format!("#/$defs/D{}", i % 7);
        let to = |i: usize| json!({"$ref": name(i)});
        let kinds = ["null", "integer", "number", "boolean", "object", "array", "string"];
        let one = |i: usize| json!({"type": kinds[i], "anyOf": vec![to(i * i + 3); 1 + i % 3], "allOf": vec![to(5 * i + 1); i % 2], "$ref": name(i + 1)});
        let defs: Map<String, Value> = (0..7).map(|i| (format!("D{i}"), one(i))).collect();
        let wide: Vec<Value> = (0..40).map(|n| json!({"oneOf": (0..n).map(to).collect::<Vec<_>>(), "allOf": [{"anyOf": [to(n), {"enum": [1.5]}]}]})).collect();
        let reference = json!({"$ref": "#/$defs/E"});
        let few: Vec<Value> = (0..5).map(|n| json!({"allOf": vec![reference.clone(); 61 + n], "anyOf": [{"$ref": "#/$defs/F"}]})).collect();
        let mut root = json!({"$defs": defs, "properties": {}});
        root["$defs"]["E"] = json!({"type": "integer"});
        root["$defs"]["F"] = json!({"type": "boolean", "$ref": "#/$defs/G"});
        root["$defs"]["G"] = json!({"type": "null"});
        let all: Vec<Value> = wide.into_iter().chain(few).collect();
        let alone: Vec<u8> = all.iter().map(|s| kinds_each_time(s, &root, &mut { MAX_REFERENCES })).collect();
        for order in [all.iter().enumerate().collect::<Vec<_>>(), all.iter().enumerate().rev().collect()] {
            let once = KindsOnce::default();
            for (i, schema) in order {
                assert_eq!(once.of(schema, &root), alone[i], "{schema}");
            }
        }
        assert!(alone.iter().collect::<HashSet<_>>().len() > 2, "{alone:?}");
    }

    /// Every name of the table is found in any case and between blanks; a longer name is none of them.
    #[test]
    fn the_names_of_kinds() {
        let table: [(u8, &[&str]); 7] = [
            (NULL, &["null"]),
            (INTEGER, &["integer", "int", "int32", "int64", "uint", "uint32", "uint64", "long", "short", "unsigned"]),
            (NUMBER, &["number", "float", "float32", "float64", "double"]),
            (BOOLEAN, &["boolean", "bool"]),
            (OBJECT, &["object", "dict"]),
            (ARRAY, &["array", "arr", "list", "sequence"]),
            (STRING, &["string", "str", "text", "varchar", "char", "enum"]),
        ];
        for (kind, name) in table.iter().flat_map(|(kind, names)| names.iter().map(move |n| (*kind, *n))) {
            for written in [name.to_string(), name.to_uppercase(), format!(" \t{name}\n{}", " ".repeat(40))] {
                assert_eq!(kind_named(&written), kind, "{written:?}");
            }
            assert_eq!(kind_named(&format!("{name}{name}{name}")), OTHER);
        }
        assert_eq!([kind_named(""), kind_named("sequences"), kind_named("\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}")], [OTHER; 3]);
    }

    fn function_tool(name: &str, properties: Value) -> Value {
        json!({"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": properties}}})
    }

    #[derive(Clone, Copy)]
    enum Tools {
        Empty,
        Weather,
        Pv1,
        FInt,
    }

    impl Tools {
        fn list(self) -> Vec<Value> {
            match self {
                Tools::Empty => vec![],
                Tools::Weather => vec![
                    function_tool(
                        "get_weather",
                        json!({"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}),
                    ),
                    function_tool("read_file", json!({"path": {"type": "string"}, "max_lines": {"type": "integer"}})),
                ],
                Tools::Pv1 => ["list_files", "read_file", "search", "write_file", "run_tests"]
                    .iter()
                    .map(|n| function_tool(n, json!({"path": {"type": "string"}, "arg": {"type": "string"}})))
                    .collect(),
                Tools::FInt => vec![function_tool("f", json!({"x": {"type": "integer"}}))],
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Step {
        /// `push` of an ordinary token with this text.
        Text(&'static str),
        /// `push_text`.
        Cut(&'static str),
        /// `finish` with this tail.
        Finish(&'static str),
        /// `push` of a marker token.
        Marker(&'static str),
        /// `push` of another special token.
        Silent(&'static str),
    }

    struct Want {
        reasoning: Option<&'static str>,
        content: Option<&'static str>,
        calls: &'static [(&'static str, &'static str)],
    }

    struct StreamVector {
        id: &'static str,
        thinking: bool,
        tools: Tools,
        suppress: bool,
        steps: &'static [(Step, Option<Want>)],
        reasoning: Option<&'static str>,
        content: Option<&'static str>,
        calls: Option<&'static [(&'static str, &'static str)]>,
    }

    fn calls(list: &[(&str, &str)]) -> Vec<ParsedCall> {
        list.iter().map(|(n, a)| ParsedCall { name: n.to_string(), arguments: a.to_string(), cut: false }).collect()
    }

    /// The calls without the word on whether they are cut, which the specification's vectors do not have.
    fn unmarked(mut list: Vec<ParsedCall>) -> Vec<ParsedCall> {
        list.iter_mut().for_each(|c| c.cut = false);
        list
    }

    fn apply(sp: &mut StreamParser, g: &Qwen3Grammar, step: Step) -> Delta {
        match step {
            Step::Text(t) => sp.push_token(g, 0, t),
            Step::Cut(t) => sp.push_text(g, t),
            Step::Finish(t) => sp.finish(g, t),
            Step::Marker(m) | Step::Silent(m) => sp.push_token(g, id_of(m), "IGNORED"),
        }
    }

    // Groups R, C and S of the parser specification, section 8: every per-step delta that the
    // vector lists, the result, and the reassembly property of section 7.
    #[test]
    fn stream_vectors() {
        let g = grammar();
        let mut cut = Vec::new();
        for v in STREAM_VECTORS {
            let opt = ParseOptions { thinking: v.thinking, tools: v.tools.list(), suppress_tool_calls: v.suppress, ..Default::default() };
            let mut sp = StreamParser::new(opt);
            let (mut reasoning, mut content, mut released_calls) = (String::new(), String::new(), Vec::new());
            for (n, (step, want)) in v.steps.iter().enumerate() {
                let mut d = apply(&mut sp, &g, *step);
                cut.extend(d.tool_calls.iter().filter(|c| c.cut).map(|c| (v.id, c.name.clone())));
                d.tool_calls = unmarked(d.tool_calls);
                if let Some(w) = want {
                    let expected = Delta {
                        reasoning: w.reasoning.map(str::to_string),
                        content: w.content.map(str::to_string),
                        tool_calls: calls(w.calls),
                    };
                    assert_eq!(d, expected, "{} step {}", v.id, n + 1);
                }
                reasoning.push_str(d.reasoning.as_deref().unwrap_or(""));
                content.push_str(d.content.as_deref().unwrap_or(""));
                released_calls.extend(d.tool_calls);
            }
            let expected = Parsed {
                reasoning: v.reasoning.map(str::to_string),
                content: v.content.map(str::to_string),
                tool_calls: v.calls.map(calls),
            };
            let mut r = sp.result();
            r.tool_calls = r.tool_calls.map(unmarked);
            assert_eq!(r, expected, "{} result", v.id);
            assert_eq!(non_empty(reasoning), r.reasoning, "{} reassembled reasoning", v.id);
            assert_eq!(released_calls, r.tool_calls.clone().unwrap_or_default(), "{} reassembled calls", v.id);
            let full = r.content.unwrap_or_default();
            if r.tool_calls.is_some() {
                assert_eq!(pyjson::py_strip(&content), pyjson::py_strip(&full), "{} reassembled content", v.id);
            } else {
                assert_eq!(content, full, "{} reassembled content", v.id);
            }
        }
        // The calls whose `</function>` never comes.
        let cut: Vec<(&str, &str)> = cut.iter().map(|(id, name)| (*id, name.as_str())).collect();
        assert_eq!(cut, [("C11", "a"), ("C12", "f"), ("C13", "f"), ("C28", "a"), ("C29", "f"), ("C30", "f")]);
    }

    // Group T of the parser specification, section 8.
    #[test]
    fn type_vectors() {
        for &(id, args, schema, name, want) in TYPE_VECTORS {
            let schema: Value = serde_json::from_str(schema).expect("schema cell is JSON");
            let tools = match schema {
                Value::Array(list) => list,
                props => vec![function_tool("f", props)],
            };
            assert_eq!(assign_schema_kinds(args, name, &tools), want, "{id}");
        }
    }

    // Group A of the parser specification, section 8.
    #[test]
    fn converter_vectors() {
        for &(id, raw, want) in CONVERTER_VECTORS {
            assert_eq!(read_parameter_body(raw, None), want, "{id}");
        }
    }

    // Group P of the parser specification, section 8, with a stand-in byte-level vocabulary.
    // This checks how `parse` splits ids into runs and which decoder each run
    // gets; the real decoders are checked by the ignored test below.
    #[test]
    fn batch_split_vectors() {
        fn bytes_of(id: u32) -> &'static [u8] {
            match id {
                72790 => b"\xf0\x9f\x98",
                222 => b"\x80",
                64 => b"a",
                65 => b"b",
                27 => b"<",
                1628 => b"function",
                28 => b"=",
                69 => b"f",
                29 => b">",
                14 => b"/",
                198 => b"\n",
                _ => panic!("id {id} is not in the stand-in vocabulary"),
            }
        }
        let joined = |run: &[u32]| run.iter().flat_map(|&id| bytes_of(id).iter().copied()).collect::<Vec<u8>>();
        let decode_whole = |run: &[u32]| String::from_utf8_lossy(&joined(run)).into_owned();
        let decode_complete = |run: &[u32]| {
            let bytes = joined(run);
            let valid = match std::str::from_utf8(&bytes) {
                Ok(_) => bytes.len(),
                Err(e) => e.valid_up_to(),
            };
            String::from_utf8_lossy(&bytes[..valid]).into_owned()
        };
        let g = grammar();
        for (id, thinking, ids, want) in p_vectors() {
            let opt = ParseOptions { thinking, ..Default::default() };
            assert_eq!(parse_runs(&g, ids, &opt, decode_whole, decode_complete), want, "{id}");
        }
    }

    fn p_vectors() -> Vec<(&'static str, bool, &'static [u32], Parsed)> {
        let p = |reasoning: Option<&str>, content: Option<&str>, tool_calls: Option<Vec<ParsedCall>>| Parsed {
            reasoning: reasoning.map(str::to_string),
            content: content.map(str::to_string),
            tool_calls,
        };
        fn row(id: &'static str, thinking: bool, ids: &'static [u32], want: Parsed) -> (&'static str, bool, &'static [u32], Parsed) {
            (id, thinking, ids, want)
        }
        vec![
            row("P1", false, &[72790], p(None, None, None)),
            row("P2", false, &[72790, 222], p(None, Some("\u{1F600}"), None)),
            row("P3", false, &[72790, IM_END], p(None, Some("\u{FFFD}"), None)),
            row("P4", true, &[64, 248069, 65], p(Some("a"), Some("b"), None)),
            row("P5", false, &[64, IM_END, 72790], p(None, Some("a"), None)),
            row("P6", false, &[27, 1628, 28, 69, 29, 198, 27, 14, 1628, 29], p(None, None, Some(calls(&[("f", "{}")])))),
        ]
    }

    // Group P against the checkpoint tokenizer. `Tokenizer::from_file` is the
    // loader the parse-check binary uses.
    #[test]
    #[ignore = "needs DGX_CHECKPOINT set to the checkpoint directory"]
    fn batch_vectors_on_checkpoint() {
        let dir = std::path::PathBuf::from(std::env::var_os("DGX_CHECKPOINT").expect("DGX_CHECKPOINT"));
        let tok = Tokenizer::from_file(&dir.join("tokenizer.json")).expect("tokenizer loads");
        let g = Qwen3Grammar::new(&tok).expect("grammar builds");
        assert_eq!(g.marker_ids[Marker::ThinkClose as usize], 248069);
        let mut ids = g.marker_ids;
        ids.sort_unstable();
        assert_eq!(ids, [248058, 248059, 248068, 248069]);
        for (id, thinking, ids, want) in p_vectors() {
            let opt = ParseOptions { thinking, ..Default::default() };
            assert_eq!(parse(&g, &tok, ids, &opt), want, "{id}");
        }
    }

    #[test]
    fn grammar_classifies_ids() {
        let g = grammar();
        assert_eq!(g.classify(248068), Some(IdInput::Marker(Marker::ThinkOpen)));
        assert_eq!(g.classify(248059), Some(IdInput::Marker(Marker::CallClose)));
        assert_eq!(g.classify(IM_END), Some(IdInput::Silent));
        assert_eq!(g.classify(248076), Some(IdInput::Silent));
        assert_eq!(g.classify(0), None);
        assert_eq!(g.tag_set.len(), 5 + 4 + 21);
        // A marker string listed as special is not silent.
        let g = Qwen3Grammar::build(MARKER_IDS, vec![(248068, "<think>".to_string()), (7, String::new())]);
        assert_eq!(g.classify(248068), Some(IdInput::Marker(Marker::ThinkOpen)));
        assert_eq!(g.tag_set.len(), 5 + 4);
    }

    #[test]
    fn held_text_is_a_proper_tag_prefix() {
        let g = grammar();
        for (text, held) in [("ab<", "<"), ("a</", "</"), ("x<para", "<para"), ("<|im_", "<|im_"), ("</tool_cal", "</tool_cal"), ("a>", ""), ("a<b", "")] {
            let mut sp = StreamParser::new(ParseOptions::default());
            sp.push_text(&g, text);
            assert_eq!(sp.pending, held, "{text:?}");
        }
    }

    /// Without tools the markup of a call is text, in the thinking and in the answer, and the pieces are the whole reply.
    #[test]
    fn without_tools_call_markup_is_text() {
        let g = grammar();
        let call = [Step::Marker("<tool_call>"), Step::Text("\n<func"), Step::Text("tion=f>\n</function>\n"), Step::Marker("</tool_call>")];
        const TEXT: &str = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
        let mut steps = vec![Step::Text("a ")];
        steps.extend(call);
        steps.push(Step::Marker("</think>"));
        steps.push(Step::Text("b "));
        steps.extend(call);
        steps.extend([Step::Text(" c <func"), Step::Silent("<|im_end|>"), Step::Finish("")]);
        let mut sp = StreamParser::new(ParseOptions { thinking: true, no_tools: true, ..Default::default() });
        let (mut reasoning, mut content) = (String::new(), String::new());
        for step in steps {
            let d = apply(&mut sp, &g, step);
            assert!(d.tool_calls.is_empty());
            reasoning.push_str(d.reasoning.as_deref().unwrap_or(""));
            content.push_str(d.content.as_deref().unwrap_or(""));
        }
        assert_eq!((reasoning, content), (format!("a {TEXT}"), format!("b {TEXT} c <func")));
        let r = sp.result();
        assert_eq!((r.reasoning, r.content, r.tool_calls), (Some(format!("a {TEXT}")), Some(format!("b {TEXT} c <func")), None));
        assert!(!sp.in_call());
    }

    /// Feeds `text` whole and character by character, with and without the wrapper's marker ids, and wants one result.
    fn parsed(tools: Vec<Value>, wrapped: bool, text: &str) -> Parsed {
        let g = grammar();
        let run = |pieces: Vec<&str>| {
            let mut sp = StreamParser::new(ParseOptions { tools: tools.clone(), ..Default::default() });
            let (mut content, mut released) = (String::new(), Vec::new());
            let mut take = |d: Delta| {
                content.push_str(d.content.as_deref().unwrap_or(""));
                released.extend(d.tool_calls);
            };
            if wrapped {
                take(sp.push_token(&g, id_of("<tool_call>"), ""));
            }
            for p in pieces {
                take(sp.push_token(&g, 0, p));
            }
            if wrapped {
                take(sp.push_token(&g, id_of("</tool_call>"), ""));
            }
            take(sp.finish(&g, ""));
            let r = sp.result();
            assert_eq!(released, r.tool_calls.clone().unwrap_or_default(), "{text:?}: released calls");
            assert_eq!(pyjson::py_strip(&content), pyjson::py_strip(r.content.as_deref().unwrap_or("")), "{text:?}: released text");
            r
        };
        let whole = run(vec![text]);
        assert_eq!(run(text.split_inclusive(|_: char| true).collect()), whole, "{text:?}: one character at a time");
        whole
    }

    fn save_tool() -> Vec<Value> {
        vec![function_tool("save", json!({"path": {"type": "string"}, "text": {"type": "string"}}))]
    }

    /// A call that the model writes while it thinks counts, also when the model thinks on, closes the thinking and answers.
    /// Nothing of that is lost: the text up to the `</think>` is reasoning, and the text behind it is the answer.
    #[test]
    fn a_call_inside_the_thinking_counts_and_the_answer_after_it_stays() {
        let g = grammar();
        let call = "\n<function=save>\n<parameter=path>\na.txt\n</parameter>\n</function>\n";
        let run = |after: &[&str], one_by_one: bool| {
            let mut sp = StreamParser::new(ParseOptions { tools: save_tool(), thinking: true, ..Default::default() });
            let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
            for piece in ["I could call ", "<tool_call>", call, "</tool_call>"].iter().chain(after) {
                let deltas: Vec<Delta> = match *piece {
                    p @ ("<tool_call>" | "</tool_call>" | "</think>") => vec![sp.push_token(&g, id_of(p), "")],
                    p if one_by_one => p.split_inclusive(|_: char| true).map(|c| sp.push_token(&g, 0, c)).collect(),
                    p => vec![sp.push_token(&g, 0, p)],
                };
                for d in deltas {
                    reasoning.push_str(d.reasoning.as_deref().unwrap_or(""));
                    content.push_str(d.content.as_deref().unwrap_or(""));
                    calls.extend(d.tool_calls);
                }
            }
            let d = sp.finish(&g, "");
            reasoning.push_str(d.reasoning.as_deref().unwrap_or(""));
            content.push_str(d.content.as_deref().unwrap_or(""));
            calls.extend(d.tool_calls);
            let r = sp.result();
            assert_eq!((r.reasoning.unwrap_or_default(), r.content.unwrap_or_default(), r.tool_calls.unwrap_or_default().len()), (reasoning.clone(), content.clone(), calls.len()), "{after:?}: the stream is the whole reply");
            (reasoning, content, calls.len())
        };
        for one_by_one in [false, true] {
            let reply = |reasoning: &str, content: &str, calls: usize| (reasoning.to_string(), content.to_string(), calls);
            assert_eq!(run(&[" but no.", "</think>", "The answer."], one_by_one), reply("I could call  but no.", "The answer.", 1));
            // Another call after the answer counts too. Text behind that one is not returned, as behind every call.
            assert_eq!(run(&[" but no.", "</think>", "Now.", "<tool_call>", call, "</tool_call>", "Then."], one_by_one), reply("I could call  but no.", "Now.", 2));
            assert_eq!(run(&["</think>", "Now. ", "</think>", "Then."], one_by_one), reply("I could call ", "Now. Then.", 1));
            // Nothing follows, or no `</think>` came: as after every call.
            for after in [&[][..], &["</think>"], &["</think>", "\n\n"], &["Then."]] {
                assert_eq!(run(after, one_by_one), reply("I could call ", "", 1), "{after:?}");
            }
        }
    }

    /// The streamed content is the whole one, also when the answer begins with blank lines and a call follows.
    #[test]
    fn the_text_before_a_call_is_streamed_whole() {
        let g = grammar();
        let mut sp = StreamParser::new(ParseOptions { tools: save_tool(), ..Default::default() });
        let mut content = String::new();
        for (id, text) in [(0, "\n\nx"), (0, " <fun"), (id_of("<tool_call>"), ""), (0, "\n<function=save>\n</function>\n"), (id_of("</tool_call>"), "")] {
            content.push_str(sp.push_token(&g, id, text).content.as_deref().unwrap_or(""));
        }
        content.push_str(sp.finish(&g, "").content.as_deref().unwrap_or(""));
        assert_eq!((content.trim_start(), sp.result().content.as_deref()), ("x <fun", Some("x <fun")));
    }

    /// Function tags in a parameter value, for example in source code that the call writes, are part of the value.
    #[test]
    fn function_tags_inside_a_value_are_text() {
        for value in [
            "x = '</function>' + y",
            "see <function=foo> here",
            "<function=save>",
            "</function>",
            "a\n</function>\nb\n</function>\nc",
            "<function=foo>\n</function>\n<function=foo>\n</function>",
        ] {
            let text = format!("<function=save>\n<parameter=path>\na.txt\n</parameter>\n<parameter=text>\n{value}\n</parameter>\n</function>");
            let want = json!({"path": "a.txt", "text": value});
            for wrapped in [false, true] {
                let calls = parsed(save_tool(), wrapped, &text).tool_calls.unwrap_or_default();
                assert_eq!(calls.len(), 1, "{value:?} wrapped {wrapped}: {calls:?}");
                assert_eq!(calls[0].name, "save");
                assert_eq!(serde_json::from_str::<Value>(&calls[0].arguments).expect("JSON"), want, "wrapped {wrapped}");
            }
        }
    }

    /// Parameter tags in a parameter value, for example in a file about this markup, are part of the value, wherever the
    /// parameter stands in the call.
    #[test]
    fn parameter_tags_inside_a_value_are_text() {
        for value in [
            "A value ends with </parameter> in this format.",
            "one\n</parameter>\ntwo",
            "Docs:\n<parameter=path>\n/x\n</parameter>\nEnd",
            "Docs:\n<parameter=path>\n/x\n</parameter>",
            "in one line: <parameter=path>/x</parameter> here",
            "<parameter=other>\n1\n</parameter>\n<parameter=third>\n2\n</parameter>\nEnd",
            "write <parameter=NAME> before the value",
            "<parameter= and <parameter=\n",
            "Docs:\n<function=save>\n<parameter=path>\n/x\n</parameter>\n</function>\nEnd",
            "Docs:\n<function=save>\n<parameter=path>\n/x\n</parameter>\n</function>",
        ] {
            let want = json!({"path": "a.txt", "text": value});
            let path = "<parameter=path>\na.txt\n</parameter>\n";
            let text = format!("<parameter=text>\n{value}\n</parameter>\n");
            for (order, body) in [("path first", format!("{path}{text}")), ("text first", format!("{text}{path}"))] {
                for wrapped in [false, true] {
                    let calls = parsed(save_tool(), wrapped, &format!("<function=save>\n{body}</function>")).tool_calls.unwrap_or_default();
                    assert_eq!(calls.len(), 1, "{value:?}, {order}, wrapped {wrapped}: {calls:?}");
                    let got = serde_json::from_str::<Value>(&calls[0].arguments).expect("JSON");
                    assert_eq!(got, want, "{order}, wrapped {wrapped}");
                }
            }
        }
    }

    /// Markup that the model wrote with a fault still gives the parameters that it meant.
    #[test]
    fn faulty_parameter_markup_keeps_its_parameters() {
        for (what, body, want) in [
            ("no close tag before a known name", "<parameter=path>\na\n<parameter=text>\nb\n</parameter>\n", json!({"path": "a", "text": "b"})),
            ("two close tags", "<parameter=path>\na\n</parameter>\n</parameter>\n<parameter=text>\nb\n</parameter>\n", json!({"path": "a", "text": "b"})),
            ("a name that the schema does not have", "<parameter=path>\na\n</parameter>\n<parameter=why>\nb\n</parameter>\n", json!({"path": "a", "why": "b"})),
            ("a repeated name", "<parameter=path>\na\n</parameter>\n<parameter=path>\nb\n</parameter>\n", json!({"path": "a"})),
            // The value names an open tag that nothing closes.
            ("an open tag in a sentence", "<parameter=text>\nuse <parameter=x>\n</parameter>\n<parameter=path>\na\n</parameter>\n", json!({"text": "use <parameter=x>", "path": "a"})),
        ] {
            for wrapped in [false, true] {
                let calls = parsed(save_tool(), wrapped, &format!("<function=save>\n{body}</function>")).tool_calls.unwrap_or_default();
                assert_eq!(calls.len(), 1, "{what}, wrapped {wrapped}: {calls:?}");
                assert_eq!(serde_json::from_str::<Value>(&calls[0].arguments).expect("JSON"), want, "{what}, wrapped {wrapped}");
            }
        }
    }

    /// Many parameter tags in one value are read in one pass, whether or not they are answered.
    #[test]
    fn many_parameter_tags_in_a_value_are_fast() {
        let g = grammar();
        for piece in ["x</parameter>", "</parameter>\n", "\n<parameter=path>", "\n<parameter=", "<parameter=a>x</parameter>", "\n<parameter=path>x</function>"] {
            for tools in [save_tool(), Vec::new()] {
                let started = std::time::Instant::now();
                let mut sp = StreamParser::new(ParseOptions { tools, ..Default::default() });
                sp.push_text(&g, &format!("<function=save><parameter=text>{}</parameter></function>", piece.repeat(100_000)));
                assert_eq!(sp.finish(&g, "").tool_calls.len(), 1, "{piece:?}");
                assert!(started.elapsed().as_secs() < 20, "{piece:?}: {:?}", started.elapsed());
            }
        }
    }

    /// Without `</parameter>` the closing `</function>` stands in an open value. The call still ends there, and what
    /// follows is not part of it.
    #[test]
    fn a_missing_parameter_close_does_not_swallow_the_next_call() {
        let g = grammar();
        let mut sp = StreamParser::new(ParseOptions { tools: save_tool(), ..Default::default() });
        for step in [
            Step::Marker("<tool_call>"),
            Step::Text("\n<function=save>\n<parameter=path>\na\n</parameter>\n<parameter=text>\nb\n</function>\n"),
            Step::Marker("</tool_call>"),
            Step::Marker("<tool_call>"),
            Step::Text("\n<function=save>\n<parameter=path>\nc\n</parameter>\n</function>\n"),
            Step::Marker("</tool_call>"),
        ] {
            apply(&mut sp, &g, step);
        }
        let d = sp.finish(&g, "");
        assert_eq!(d.tool_calls, calls(&[("save", r#"{"path": "a"}"#), ("save", r#"{"path": "c"}"#)]));
        assert!(!sp.in_call());
        // The same at the end of the input, without a marker.
        let r = parsed(save_tool(), false, "<function=save>\n<parameter=path>\na\n</parameter>\n<parameter=text>\nb\n</function>");
        assert_eq!(r.tool_calls, Some(calls(&[("save", r#"{"path": "a"}"#)])));
    }

    /// An answer that quotes a call of an offered tool stays whole, and makes no call, inside a line and in a ``` block.
    #[test]
    fn a_quoted_call_of_an_offered_tool_is_text() {
        const CALL: &str = "<function=save>\n<parameter=path>\na\n</parameter>\n</function>";
        for text in [
            format!("The page says: {CALL}\nI did not run it."),
            format!("`{CALL}`"),
            format!("- {CALL}"),
            format!("The page holds this:\n```\n{CALL}\n```\nEnd."),
            format!("Two blocks:\n```xml\nx\n```\ntext\n  ```\n{CALL}\n  ```"),
            format!("A block without an end:\n```\n{CALL}"),
        ] {
            assert_eq!(parsed(save_tool(), false, &text), Parsed { reasoning: None, content: Some(text.clone()), tool_calls: None });
        }
        // At the start of a line, also with blanks before it or after a block that is closed, it is the model's call.
        let want = Some(calls(&[("save", r#"{"path": "a"}"#)]));
        for (lead, content) in [("", None), ("Saving.\n", Some("Saving.")), ("Saving.\n\n  \t", Some("Saving.")), ("```\nx\n```\n", Some("```\nx\n```")), ("```ls -l```\n", Some("```ls -l```"))] {
            let r = parsed(save_tool(), false, &format!("{lead}{CALL}"));
            assert_eq!((r.content.as_deref(), &r.tool_calls), (content, &want), "{lead:?}");
        }
    }

    /// Many quoted function tags in one answer are read in one pass.
    #[test]
    fn many_function_tags_in_an_answer_are_fast() {
        let text = "```\n<function=save>\n```\n<function=foo>\n".repeat(50_000);
        let started = std::time::Instant::now();
        let g = grammar();
        let mut sp = StreamParser::new(ParseOptions { tools: save_tool(), ..Default::default() });
        sp.push_text(&g, &text);
        assert_eq!(sp.finish(&g, "").tool_calls.len(), 0);
        assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
    }

    /// An answer that quotes call markup stays whole when the name is no offered tool; with an offered name at the start of
    /// a line it is a call.
    #[test]
    fn quoted_markup_with_an_unknown_name_is_text() {
        for text in [
            "The markup is `<function=foo>\n<parameter=a>\n1\n</parameter>\n</function>` in Qwen.",
            "Write `<function=` and then the name.",
            "Not a tool: <function=save_all></function>, nor <function= >, nor <function=sa>.",
            "<function=<function=foo>",
        ] {
            assert_eq!(parsed(save_tool(), false, text), Parsed { reasoning: None, content: Some(text.to_string()), tool_calls: None });
        }
        let r = parsed(save_tool(), false, "Saving.\n<function= save >\n<parameter=path>\na\n</parameter>\n</function>");
        assert_eq!((r.content.as_deref(), r.tool_calls), (Some("Saving."), Some(calls(&[("save", r#"{"path": "a"}"#)]))));
        // Inside the wrapper the model does call: an unknown name reaches the client, which can answer with an error.
        let r = parsed(save_tool(), true, "\n<function=foo>\n</function>\n");
        assert_eq!(r.tool_calls, Some(calls(&[("foo", "{}")])));
    }

    /// Many function tags in one value are read in one pass.
    #[test]
    fn many_function_tags_in_a_value_are_fast() {
        let value = "x</function>".repeat(200_000);
        let started = std::time::Instant::now();
        let g = grammar();
        let mut sp = StreamParser::new(ParseOptions { tools: save_tool(), ..Default::default() });
        sp.push_text(&g, &format!("<function=save><parameter=text>{value}</parameter></function>"));
        assert_eq!(sp.finish(&g, "").tool_calls.len(), 1);
        assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
    }

    /// A value that a schema lists is found however the schema and the model write it.
    #[test]
    fn a_listed_value_is_found_however_it_is_written() {
        for (schema, given, want) in [
            (json!({"enum": ["auto", 1.0]}), json!("1"), json!(1)),
            (json!({"enum": ["auto", 1.0]}), json!("1.0"), json!(1.0)),
            (json!({"enum": ["auto", 1.0]}), json!("2"), json!("2")),
            (json!({"allOf": [{"enum": [{"a": 1, "b": 2}, "x"]}, {"enum": [{"b": 2, "a": 1}]}]}), json!("{\"a\": 1, \"b\": 2}"), json!({"a": 1, "b": 2})),
            // A whole number fits both options. It stays a number, although `oneOf` asks for exactly one.
            (json!({"oneOf": [{"type": "integer"}, {"type": "number"}]}), json!("5"), json!(5)),
        ] {
            let tool = json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"p": schema}}}});
            let got = assign_schema_kinds(&json!({"p": given}).to_string(), "f", &[tool]);
            assert_eq!(serde_json::from_str::<Value>(&got).unwrap(), json!({"p": want}), "{schema}: {given}");
        }
    }

    /// Without room for the work, a whole call is read as v1.13 read it: no `nullable`, and a text in every option without a kind.
    #[test]
    fn a_call_behind_the_limit_is_read_as_before() {
        let heavy = json!({"allOf": vec![json!({"$ref": "#/$defs/L"}); 2_000]});
        let properties = json!({"h": heavy, "a": {"type": "string", "nullable": true}, "b": {"type": "integer"}, "c": {"enum": ["7", 7]}});
        let tool = |heavy: bool| {
            let mut properties = properties.clone();
            if !heavy {
                properties["h"] = json!({"type": "string"});
            }
            json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": properties, "$defs": {"L": {"enum": (0..4_000).collect::<Vec<_>>()}}}}})
        };
        let given = r#"{"h": "x", "a": "null", "b": "5", "c": "7"}"#;
        assert_eq!(assign_schema_kinds(given, "f", &[tool(false)]), r#"{"h": "x", "a": null, "b": 5, "c": "7"}"#);
        assert_eq!(assign_schema_kinds(given, "f", &[tool(true)]), r#"{"h": "x", "a": "null", "b": 5, "c": 7}"#);
    }

    /// Values whose schema is a local reference get the kinds of the schema that it names.
    #[test]
    fn references_give_values_their_kinds() {
        let tool = |properties: Value| {
            vec![json!({"type": "function", "function": {"name": "f", "parameters": {
                "type": "object",
                "$defs": {
                    "Point": {"type": "object", "properties": {"n": {"$ref": "#/$defs/Count"}, "next": {"$ref": "#/$defs/Point"}}},
                    "Count": {"type": "integer"},
                    "Color": {"enum": ["red", "blue"], "type": "string"},
                    "Alias": {"$ref": "#/$defs/Point"},
                    "A/B~C": {"type": "boolean"},
                    "Loop": {"$ref": "#/$defs/Loop"},
                    "Ring": {"anyOf": [{"$ref": "#/$defs/Ring"}, {"$ref": "#/$defs/Ring"}, {"$ref": "#/$defs/Ring"}]},
                },
                "properties": properties,
            }}})]
        };
        let of = |name: &str| json!({"$ref": format!("#/$defs/{name}")});
        for (schema, given, want) in [
            (of("Point"), r#"{"p": "{\"n\": 1}"}"#, r#"{"p": {"n": 1}}"#),
            (of("Alias"), r#"{"p": "{\"n\": 1}"}"#, r#"{"p": {"n": 1}}"#),
            (of("Count"), r#"{"p": "7"}"#, r#"{"p": 7}"#),
            (of("Color"), r#"{"p": "7"}"#, r#"{"p": "7"}"#),
            (of("A~1B~0C"), r#"{"p": "true"}"#, r#"{"p": true}"#),
            (json!({"anyOf": [of("Point"), {"type": "null"}]}), r#"{"p": "null"}"#, r#"{"p": null}"#),
            (json!({"allOf": [of("Point")], "description": "x"}), r#"{"p": "{\"n\": 1}"}"#, r#"{"p": {"n": 1}}"#),
            // A nested value of a call that came as JSON.
            (of("Point"), r#"{"p": {"next": {"n": "3"}}}"#, r#"{"p": {"next": {"n": 3}}}"#),
            (json!({"type": "array", "items": of("Count")}), r#"{"p": ["3"]}"#, r#"{"p": [3]}"#),
            // References that lead to nothing, outside, or around in a circle leave a string.
            (of("Missing"), r#"{"p": "7"}"#, r#"{"p": "7"}"#),
            (json!({"$ref": "https://example.com/s.json"}), r#"{"p": "7"}"#, r#"{"p": "7"}"#),
            (json!({"$ref": 3}), r#"{"p": "7"}"#, r#"{"p": "7"}"#),
            (of("Loop"), r#"{"p": "7"}"#, r#"{"p": "7"}"#),
            (of("Ring"), r#"{"p": "7"}"#, r#"{"p": "7"}"#),
        ] {
            assert_eq!(assign_schema_kinds(given, "f", &tool(json!({"p": schema}))), want, "{schema}");
        }
    }

    #[test]
    fn auto_traits() {
        fn send_sync<T: Send + Sync>() {}
        fn send<T: Send>() {}
        send_sync::<Qwen3Grammar>();
        send::<StreamParser>();
    }

    #[test]
    fn calls_after_finish_are_ignored() {
        let g = grammar();
        let mut sp = StreamParser::new(ParseOptions::default());
        sp.push_text(&g, "<function=f></function>");
        assert_eq!(sp.finish(&g, "").tool_calls.len(), 1);
        assert_eq!(sp.push_text(&g, "more"), Delta::default());
        assert_eq!(sp.finish(&g, ""), Delta::default());
        assert_eq!(sp.result().tool_calls.map(|c| c.len()), Some(1));
    }

    /// Input that ends inside a call's name leaves a shortened name, which can be another tool's full name. That call
    /// is dropped, whatever ended the input; the text and the complete calls before it stay, streamed or not.
    #[test]
    fn a_call_cut_inside_its_name_is_dropped() {
        const DONE: &str = "\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n";
        const OSLO: (&str, &str) = ("get_weather", r#"{"city": "Oslo"}"#);
        let open = Step::Marker("<tool_call>");
        type Case = (&'static str, Vec<Step>, Option<&'static str>, &'static [(&'static str, &'static str)]);
        let cases: Vec<Case> = vec![
            ("token limit", vec![Step::Text("I'll look.\n\n"), open, Step::Text("\n<function=read"), Step::Finish("")], Some("I'll look.\n\n"), &[]),
            ("the detokenizer's tail", vec![Step::Text("I'll look.\n\n"), open, Step::Text("\n<function=read"), Step::Finish("_f")], Some("I'll look.\n\n"), &[]),
            ("end token", vec![Step::Text("I'll look.\n\n"), open, Step::Text("\n<function=read"), Step::Silent("<|im_end|>"), Step::Finish("")], Some("I'll look.\n\n"), &[]),
            ("stop string", vec![Step::Text("I'll look.\n\n"), open, Step::Cut("\n<function=read"), Step::Finish("")], Some("I'll look.\n\n"), &[]),
            ("no text before it", vec![open, Step::Text("\n<function=read"), Step::Finish("")], None, &[]),
            ("no wrapper", vec![Step::Text("Hi\n<function=read"), Step::Finish("")], Some("Hi\n"), &[]),
            // In the middle of a line it is no call, so there is nothing to drop.
            ("quoted in a line", vec![Step::Text("Hi <function=read"), Step::Finish("")], Some("Hi <function=read"), &[]),
            ("after a complete call", vec![open, Step::Text(DONE), Step::Marker("</tool_call>"), open, Step::Text("\n<function=read"), Step::Finish("")], None, &[OSLO]),
            ("text and a complete call", vec![Step::Text("I'll look.\n\n"), open, Step::Text(DONE), Step::Text("<function=read"), Step::Finish("")], Some("I'll look."), &[OSLO]),
            // Not cut inside the name: the call stays.
            ("the name is complete", vec![open, Step::Text("\n<function=read_file>"), Step::Finish("")], None, &[("read_file", "{}")]),
        ];
        let g = grammar();
        for (what, steps, content, want) in cases {
            let mut sp = StreamParser::new(ParseOptions { tools: Tools::Weather.list(), ..Default::default() });
            let (mut text, mut released) = (String::new(), Vec::new());
            for step in steps {
                let d = apply(&mut sp, &g, step);
                text.push_str(d.content.as_deref().unwrap_or(""));
                released.extend(d.tool_calls);
            }
            let mut want = calls(want);
            want.iter_mut().for_each(|c| c.cut = what == "the name is complete");
            assert_eq!(released, want, "{what}: streamed calls");
            let r = sp.result();
            assert_eq!(r.tool_calls.unwrap_or_default(), want, "{what}: calls");
            assert_eq!(r.content.as_deref(), content, "{what}: content");
            assert_eq!(text, content.unwrap_or(""), "{what}: streamed content");
        }
    }

    // The parser specification, section 8 vectors, groups R, C, S, T and A.

    const STREAM_VECTORS: &[StreamVector] = &[
        StreamVector {
            id: "R1",
            thinking: true,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("12 times 13 is 156.\n"), Some(Want { reasoning: Some("12 times 13 is 156.\n"), content: None, calls: &[] })),
                (Step::Marker("</think>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("\n\n156"), Some(Want { reasoning: None, content: Some("\n\n156"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: Some("12 times 13 is 156.\n"),
            content: Some("\n\n156"),
            calls: None,
        },
        StreamVector {
            id: "R2",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("156"), Some(Want { reasoning: None, content: Some("156"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: None,
            content: Some("156"),
            calls: None,
        },
        StreamVector {
            id: "R3",
            thinking: true,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("abc"), Some(Want { reasoning: Some("abc"), content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: Some("abc"),
            content: None,
            calls: None,
        },
        StreamVector {
            id: "R4",
            thinking: true,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Marker("<think>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("x"), Some(Want { reasoning: Some("x"), content: None, calls: &[] })),
                (Step::Marker("</think>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("y"), Some(Want { reasoning: None, content: Some("y"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: Some("x"),
            content: Some("y"),
            calls: None,
        },
        StreamVector {
            id: "R5",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Marker("<think>"), Some(Want { reasoning: None, content: Some("<think>"), calls: &[] })),
                (Step::Text("x"), Some(Want { reasoning: None, content: Some("x"), calls: &[] })),
                (Step::Marker("</think>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("y"), Some(Want { reasoning: None, content: Some("y"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: None,
            content: Some("<think>xy"),
            calls: None,
        },
        StreamVector {
            id: "R6",
            thinking: true,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("a</think>b"), Some(Want { reasoning: Some("a</think>b"), content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: Some("a</think>b"),
            content: None,
            calls: None,
        },
        StreamVector {
            id: "R7",
            thinking: true,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("r"), Some(Want { reasoning: Some("r"), content: None, calls: &[] })),
                (Step::Marker("</think>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("c1"), Some(Want { reasoning: None, content: Some("c1"), calls: &[] })),
                (Step::Marker("</think>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("c2"), Some(Want { reasoning: None, content: Some("c2"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: Some("r"),
            content: Some("c1c2"),
            calls: None,
        },
        StreamVector {
            id: "R8",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("a"), Some(Want { reasoning: None, content: Some("a"), calls: &[] })),
                (Step::Silent("<|im_end|>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("b<|im_end|>c"), Some(Want { reasoning: None, content: Some("b<|im_end|>c"), calls: &[] })),
                (Step::Silent("<|endoftext|>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: None,
            content: Some("ab<|im_end|>c"),
            calls: None,
        },
        StreamVector {
            id: "R9",
            thinking: true,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("plan"), Some(Want { reasoning: Some("plan"), content: None, calls: &[] })),
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("\n<function=f>\n</function>\n"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[("f", "{}")] })),
            ],
            reasoning: Some("plan"),
            content: None,
            calls: Some(&[("f", "{}")]),
        },
        StreamVector {
            id: "R10",
            thinking: true,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f>\n<parameter=a>\n1\n</parameter>\n</function>"), Some(Want { reasoning: Some("<function=f>\n<parameter=a>\n1\n</parameter>\n</function>"), content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: Some("<function=f>\n<parameter=a>\n1\n</parameter>\n</function>"),
            content: None,
            calls: None,
        },
        StreamVector {
            id: "R11",
            thinking: true,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("a"), Some(Want { reasoning: Some("a"), content: None, calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: Some("</tool_call>"), content: None, calls: &[] })),
                (Step::Marker("</think>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("b"), Some(Want { reasoning: None, content: Some("b"), calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: None, content: Some("</tool_call>"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: Some("a</tool_call>"),
            content: Some("b</tool_call>"),
            calls: None,
        },
        StreamVector {
            id: "C1",
            thinking: false,
            tools: Tools::Weather,
            suppress: false,
            steps: &[
                (Step::Text("I'll read it.\n\n"), Some(Want { reasoning: None, content: Some("I'll read it."), calls: &[] })),
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[("read_file", "{\"path\": \"src/main.py\", \"max_lines\": 20}")] })),
            ],
            reasoning: None,
            content: Some("I'll read it."),
            calls: Some(&[("read_file", "{\"path\": \"src/main.py\", \"max_lines\": 20}")]),
        },
        StreamVector {
            id: "C2",
            thinking: false,
            tools: Tools::Weather,
            suppress: true,
            steps: &[
                (Step::Text("I'll read it.\n\n"), Some(Want { reasoning: None, content: Some("I'll read it."), calls: &[] })),
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: Some("\n\n"), calls: &[] })),
            ],
            reasoning: None,
            content: Some("I'll read it.\n\n"),
            calls: None,
        },
        StreamVector {
            id: "C3",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("I'll read it.\n\n"), None),
                (Step::Marker("<tool_call>"), None),
                (Step::Text("\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: Some("I'll read it."),
            calls: Some(&[("read_file", "{\"path\": \"src/main.py\", \"max_lines\": \"20\"}")]),
        },
        StreamVector {
            id: "C4",
            thinking: false,
            tools: Tools::Weather,
            suppress: false,
            steps: &[
                (Step::Marker("<tool_call>"), None),
                (Step::Text("\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Text("\n"), None),
                (Step::Marker("<tool_call>"), None),
                (Step::Text("\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("get_weather", "{\"city\": \"Oslo\"}"), ("read_file", "{\"path\": \"README.md\"}")]),
        },
        StreamVector {
            id: "C5",
            thinking: true,
            tools: Tools::Pv1,
            suppress: false,
            steps: &[
                (Step::Marker("<think>"), None),
                (Step::Text("\nRename in both files.\n"), None),
                (Step::Marker("</think>"), None),
                (Step::Text("\n\n"), None),
                (Step::Marker("<tool_call>"), None),
                (Step::Text("\n<function=edit_file>\n<parameter=path>\nconfig/defaults.py\n</parameter>\n<parameter=context>\nmax_conn = 16\n</parameter>\n<parameter=replacement>\nmax_connections = 16\n</parameter>\n</function>\n"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Text("\n"), None),
                (Step::Marker("<tool_call>"), None),
                (Step::Text("\n<function=edit_file>\n<parameter=path>\nconfig/prod.py\n</parameter>\n<parameter=context>\nmax_conn = 64\n</parameter>\n<parameter=replacement>\nmax_connections = 64\n</parameter>\n</function>\n"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: Some("\nRename in both files.\n"),
            content: None,
            calls: Some(&[("edit_file", "{\"path\": \"config/defaults.py\", \"context\": \"max_conn = 16\", \"replacement\": \"max_connections = 16\"}"), ("edit_file", "{\"path\": \"config/prod.py\", \"context\": \"max_conn = 64\", \"replacement\": \"max_connections = 64\"}")]),
        },
        StreamVector {
            id: "C6",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("Hi <function=f>\n<parameter=a>\n1\n</parameter>\n</function>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: Some("Hi"), calls: &[("f", "{\"a\": \"1\"}")] })),
            ],
            reasoning: None,
            content: Some("Hi"),
            calls: Some(&[("f", "{\"a\": \"1\"}")]),
        },
        StreamVector {
            id: "C7",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("junk\n<function=f>\n<parameter=a>\nv\n</parameter>\n</function>\n"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[("f", "{\"a\": \"v\"}")] })),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{\"a\": \"v\"}")]),
        },
        StreamVector {
            id: "C8",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("A "), Some(Want { reasoning: None, content: Some("A"), calls: &[] })),
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("{\"name\": \"f\", \"arguments\": {\"x\": 1}}"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text(" B"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: Some("  B"), calls: &[] })),
            ],
            reasoning: None,
            content: Some("A  B"),
            calls: None,
        },
        StreamVector {
            id: "C9",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("\n\n"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("{\"x\": 1}"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: None,
            content: None,
            calls: None,
        },
        StreamVector {
            id: "C10",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("\n\n"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: Some("\n\n"), calls: &[] })),
            ],
            reasoning: None,
            content: Some("\n\n"),
            calls: None,
        },
        StreamVector {
            id: "C11",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=a>\n<parameter=x>\n1\n</parameter>\n<function=b>\n</function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("a", "{\"x\": \"1\"}"), ("b", "{}")]),
        },
        StreamVector {
            id: "C12",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("\n<function=f>\n<parameter=p>\nv\n</parameter>\n"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[("f", "{\"p\": \"v\"}")] })),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{\"p\": \"v\"}")]),
        },
        StreamVector {
            id: "C13",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("\n<function=f>\n<parameter=p>\nv\n"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[("f", "{}")] })),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{}")]),
        },
        StreamVector {
            id: "C14",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f>\n<parameter=a>\n1\n<parameter=b>\n2\n</parameter>\n</function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{\"a\": \"1\", \"b\": \"2\"}")]),
        },
        StreamVector {
            id: "C15",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f><parameter=a>x</ parameter ><parameter=b>y</parameter><parameter=a>z</parameter></function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            // Differs from the parser specification: a repeated name keeps its first value.
            calls: Some(&[("f", "{\"a\": \"x\", \"b\": \"y\"}")]),
        },
        StreamVector {
            id: "C16",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f><parameter=a>\n\nl1\nl2\n\n</parameter></function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{\"a\": \"\\nl1\\nl2\\n\"}")]),
        },
        StreamVector {
            id: "C17",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f><parameter=  a b  >v</parameter></function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{\"a b  \": \"v\"}")]),
        },
        StreamVector {
            id: "C18",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f>\n</function>"), None),
                (Step::Text(" <function=g></function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{}"), ("g", "{}")]),
        },
        StreamVector {
            id: "C19",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function= f\n>\n</function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{}")]),
        },
        StreamVector {
            id: "C20",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("A"), None),
                (Step::Marker("<tool_call>"), None),
                (Step::Text("<function= >\n</function>"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Text("B"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: Some("A"),
            calls: None,
        },
        StreamVector {
            id: "C21",
            thinking: false,
            tools: Tools::Weather,
            suppress: false,
            steps: &[
                (Step::Text("I'll read it.\n\n"), None),
                (Step::Marker("<tool_call>"), None),
                (Step::Text("\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Text("\nDone."), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: Some("I'll read it."),
            calls: Some(&[("read_file", "{\"path\": \"src/main.py\", \"max_lines\": 20}")]),
        },
        StreamVector {
            id: "C22",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f></function>after"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{}")]),
        },
        StreamVector {
            id: "C23",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=>{\"name\": \"f\", \"arguments\": {\"x\": 1}}</function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{}")]),
        },
        StreamVector {
            id: "C24",
            thinking: false,
            tools: Tools::FInt,
            suppress: false,
            steps: &[
                (Step::Text("<function= >{\"name\": \"f\", \"arguments\": {\"x\": \"2\"}}</function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            // Differs from the parser specification: without the wrapper, a tag that names no offered tool is text.
            content: Some("<function= >{\"name\": \"f\", \"arguments\": {\"x\": \"2\"}}</function>"),
            calls: None,
        },
        StreamVector {
            id: "C25",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function= >{\"name\": \"f\", \"a\": 1, \"b\": [true]}</function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{\"a\": 1, \"b\": [true]}")]),
        },
        StreamVector {
            id: "C26",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function= >{\"name\": \"f\", \"parameters\": \"raw text\"}</function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "raw text")]),
        },
        StreamVector {
            id: "C27",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function= >hello</function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: None,
        },
        StreamVector {
            id: "C28",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=a"), None),
                (Step::Marker("<tool_call>"), None),
                (Step::Text("<function=b>\n</function>"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("a", "{}"), ("b", "{}")]),
        },
        StreamVector {
            id: "C29",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f>\n<parameter=a>\nx\n</parameter>\n"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Text("tail"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{\"a\": \"x\"}")]),
        },
        StreamVector {
            id: "C30",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Text("after"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{}")]),
        },
        StreamVector {
            id: "C31",
            thinking: false,
            tools: Tools::Weather,
            suppress: true,
            steps: &[
                (Step::Text("I'll read it.\n\n"), None),
                (Step::Marker("<tool_call>"), None),
                (Step::Text("\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Text("\nDone."), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: Some("I'll read it.\n\n\nDone."),
            calls: None,
        },
        StreamVector {
            id: "C32",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f\n<parameter=a>\n1\n</parameter>\n</function>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f\n<parameter=a", "{}")]),
        },
        StreamVector {
            id: "C33",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Marker("<tool_call>"), None),
                (Step::Marker("<tool_call>"), None),
                (Step::Text("<function=f></function>"), None),
                (Step::Marker("</tool_call>"), None),
                (Step::Finish(""), None),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{}")]),
        },
        StreamVector {
            id: "S1",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("Hel"), Some(Want { reasoning: None, content: Some("Hel"), calls: &[] })),
                (Step::Text("lo <"), Some(Want { reasoning: None, content: Some("lo"), calls: &[] })),
                (Step::Text("b>"), Some(Want { reasoning: None, content: Some(" <b>"), calls: &[] })),
                (Step::Text(" x\n"), Some(Want { reasoning: None, content: Some(" x"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: Some("\n"), calls: &[] })),
            ],
            reasoning: None,
            content: Some("Hello <b> x\n"),
            calls: None,
        },
        StreamVector {
            id: "S2",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("\n\n"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("156"), Some(Want { reasoning: None, content: Some("\n\n156"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: None,
            content: Some("\n\n156"),
            calls: None,
        },
        StreamVector {
            id: "S3",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("\n\nHi\n"), Some(Want { reasoning: None, content: Some("\n\nHi"), calls: &[] })),
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("\n<function=f>\n</function>\n"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[("f", "{}")] })),
            ],
            reasoning: None,
            content: Some("Hi"),
            calls: Some(&[("f", "{}")]),
        },
        StreamVector {
            id: "S4",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("a<"), Some(Want { reasoning: None, content: Some("a"), calls: &[] })),
                (Step::Silent("<|im_end|>"), Some(Want { reasoning: None, content: Some("<"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: None,
            content: Some("a<"),
            calls: None,
        },
        StreamVector {
            id: "S5",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("x <fun"), Some(Want { reasoning: None, content: Some("x"), calls: &[] })),
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("<function=f></function>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: Some(" <fun"), calls: &[("f", "{}")] })),
            ],
            reasoning: None,
            content: Some("x <fun"),
            calls: Some(&[("f", "{}")]),
        },
        StreamVector {
            id: "S6",
            thinking: true,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("a <"), Some(Want { reasoning: Some("a "), content: None, calls: &[] })),
                (Step::Text("b\n"), Some(Want { reasoning: Some("<b\n"), content: None, calls: &[] })),
                (Step::Marker("</think>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text(" c "), Some(Want { reasoning: None, content: Some(" c"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: Some(" "), calls: &[] })),
            ],
            reasoning: Some("a <b\n"),
            content: Some(" c "),
            calls: None,
        },
        StreamVector {
            id: "S7",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("ab"), Some(Want { reasoning: None, content: Some("ab"), calls: &[] })),
                (Step::Cut("c  "), Some(Want { reasoning: None, content: Some("c"), calls: &[] })),
                (Step::Finish("d"), Some(Want { reasoning: None, content: Some("  d"), calls: &[] })),
            ],
            reasoning: None,
            content: Some("abc  d"),
            calls: None,
        },
        StreamVector {
            id: "S8",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text("<function=f><para"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("meter=a>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("1</para"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("meter></function>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[("f", "{\"a\": \"1\"}")] })),
            ],
            reasoning: None,
            content: None,
            calls: Some(&[("f", "{\"a\": \"1\"}")]),
        },
        StreamVector {
            id: "S9",
            thinking: false,
            tools: Tools::Empty,
            suppress: true,
            steps: &[
                (Step::Text("Hi "), Some(Want { reasoning: None, content: Some("Hi"), calls: &[] })),
                (Step::Marker("<tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("<function=f></function>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Marker("</tool_call>"), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text(" there\n"), Some(Want { reasoning: None, content: Some("  there"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: Some("\n"), calls: &[] })),
            ],
            reasoning: None,
            content: Some("Hi  there\n"),
            calls: None,
        },
        StreamVector {
            id: "S10",
            thinking: false,
            tools: Tools::Empty,
            suppress: false,
            steps: &[
                (Step::Text(""), Some(Want { reasoning: None, content: None, calls: &[] })),
                (Step::Text("x"), Some(Want { reasoning: None, content: Some("x"), calls: &[] })),
                (Step::Finish(""), Some(Want { reasoning: None, content: None, calls: &[] })),
            ],
            reasoning: None,
            content: Some("x"),
            calls: None,
        },
    ];

    /// (id, args_json, schema or tools list, name, expected output)
    const TYPE_VECTORS: &[(&str, &str, &str, &str, &str)] = &[
        ("T1", "{\"x\": \"20\"}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\": 20}"),
        ("T2", "{\"x\": \" 1_000 \"}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\": 1000}"),
        ("T3", "{\"x\": \"+007\"}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\": 7}"),
        ("T4", "{\"x\": \"-0\"}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\": 0}"),
        ("T5", "{\"x\": \"1.0\"}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\": 1.0}"),
        ("T6", "{\"x\": \"abc\"}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\": \"abc\"}"),
        ("T7", "{\"x\":\"abc\"}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\":\"abc\"}"),
        ("T8", "{\"x\": \"1.5\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": 1.5}"),
        // T9 to T11 differ from the parser specification since v1.10: a number keeps the type that the model wrote.
        ("T9", "{\"x\": \"2.0\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": 2.0}"),
        ("T10", "{\"x\": \"1e3\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": 1000.0}"),
        ("T11", "{\"x\": \"1e20\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": 1e+20}"),
        ("T9a", "{\"x\": \"-1e-3\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": -0.001}"),
        ("T9b", "{\"x\": \"-0.0\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": -0.0}"),
        ("T9c", "{\"x\": 1.0}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": 1.0}"),
        ("T9d", "{\"x\": \"9007199254740993\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": 9007199254740993}"),
        ("T9e", "{\"x\": \"-12345678901234567890\"}", "{\"x\": {\"type\": [\"number\", \"null\"]}}", "f", "{\"x\": -12345678901234567890}"),
        ("T9f", "{\"x\": \"1e400\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": \"1e400\"}"),
        ("T12", "{\"x\": \"inf\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": \"inf\"}"),
        ("T13", "{\"x\": \"NaN\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": \"NaN\"}"),
        ("T14", "{\"x\": \"0.1\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": 0.1}"),
        ("T15", "{\"x\": \"True\"}", "{\"x\": {\"type\": \"boolean\"}}", "f", "{\"x\": true}"),
        ("T16", "{\"x\": \"1\"}", "{\"x\": {\"type\": \"boolean\"}}", "f", "{\"x\": true}"),
        ("T17", "{\"x\": \" false \"}", "{\"x\": {\"type\": \"boolean\"}}", "f", "{\"x\": false}"),
        ("T18", "{\"x\": \"yes\"}", "{\"x\": {\"type\": \"boolean\"}}", "f", "{\"x\": \"yes\"}"),
        ("T19", "{\"x\": \"NULL\"}", "{\"x\": {\"type\": \"null\"}}", "f", "{\"x\": null}"),
        ("T20", "{\"x\": \" null\"}", "{\"x\": {\"type\": \"null\"}}", "f", "{\"x\": null}"),
        ("T21", "{\"x\": \"{\\\"a\\\": 1}\"}", "{\"x\": {\"type\": \"object\"}}", "f", "{\"x\": {\"a\": 1}}"),
        ("T22", "{\"x\": \"5\"}", "{\"x\": {\"type\": \"object\"}}", "f", "{\"x\": 5}"),
        ("T23", "{\"x\": \"[1,2]\"}", "{\"x\": {\"type\": \"array\"}}", "f", "{\"x\": [1, 2]}"),
        ("T24", "{\"x\": \"[1, NaN]\"}", "{\"x\": {\"type\": \"array\"}}", "f", "{\"x\": \"[1, NaN]\"}"),
        ("T25", "{\"x\": \"5\"}", "{\"x\": {\"type\": \"string\"}}", "f", "{\"x\": \"5\"}"),
        ("T26", "{\"x\": \"abc\"}", "{\"x\": {\"type\": [\"integer\", \"string\"]}}", "f", "{\"x\": \"abc\"}"),
        ("T27", "{\"x\": \"5\"}", "{\"x\": {\"type\": [\"integer\", \"string\"]}}", "f", "{\"x\": 5}"),
        ("T28", "{\"x\": \"abc\"}", "{\"x\": {\"anyOf\": [{\"type\": \"integer\"}, {}]}}", "f", "{\"x\": \"abc\"}"),
        ("T29", "{\"x\": \"true\"}", "{\"x\": {\"anyOf\": [{\"type\": \"integer\"}, {\"type\": \"boolean\"}]}}", "f", "{\"x\": true}"),
        ("T30", "{\"x\": \"1\"}", "{\"x\": {\"enum\": [1, 2]}}", "f", "{\"x\": 1}"),
        ("T31", "{\"x\": \"1.5\"}", "{\"x\": {\"enum\": [1.5, 2.5]}}", "f", "{\"x\": 1.5}"),
        ("T32", "{\"x\": \"a\"}", "{\"x\": {\"enum\": [\"a\", \"b\"]}}", "f", "{\"x\": \"a\"}"),
        ("T33", "{\"x\": \"7\"}", "{\"x\": {\"type\": \" INT \"}}", "f", "{\"x\": 7}"),
        ("T34", "{\"x\": \"7\"}", "{\"x\": {\"type\": \"double\"}}", "f", "{\"x\": 7}"),
        ("T35", "{\"x\": \"[1]\"}", "{\"x\": {\"type\": \"list\"}}", "f", "{\"x\": [1]}"),
        ("T36", "{\"x\": \"7\"}", "{\"x\": {}}", "f", "{\"x\": \"7\"}"),
        ("T37", "{\"x\": \"7\"}", "{\"x\": {\"description\": \"no type\"}}", "f", "{\"x\": \"7\"}"),
        ("T38", "{\"x\": \"7\"}", "{\"x\": {\"type\": \"custom\"}}", "f", "{\"x\": 7}"),
        ("T39", "{\"x\": \"\\\"q\\\"\"}", "{\"x\": {\"type\": \"custom\"}}", "f", "{\"x\": \"q\"}"),
        ("T40", "{\"x\": 5}", "{\"x\": {\"type\": \"string\"}}", "f", "{\"x\": \"5\"}"),
        ("T41", "{\"x\": 1}", "{\"x\": {\"type\": \"boolean\"}}", "f", "{\"x\": true}"),
        ("T42", "{\"x\": true}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\": true}"),
        ("T43", "{\"x\": 2.0}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\": 2.0}"),
        ("T44", "{\"x\": 2}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": 2}"),
        ("T45", "{\"x\": null}", "{\"x\": {\"type\": \"string\"}}", "f", "{\"x\": \"null\"}"),
        ("T46", "{\"o\": {\"k\": \"5\", \"j\": \"x\"}}", "{\"o\": {\"type\": \"object\", \"properties\": {\"k\": {\"type\": \"integer\"}}}}", "f", "{\"o\": {\"k\": 5, \"j\": \"x\"}}"),
        ("T47", "{\"l\": [\"1\", \"2\", \"z\"]}", "{\"l\": {\"type\": \"array\", \"items\": {\"type\": \"integer\"}}}", "f", "{\"l\": [1, 2, \"z\"]}"),
        ("T48", "{\"l\": [\"1\"]}", "{\"l\": {\"type\": \"array\"}}", "f", "{\"l\": [\"1\"]}"),
        ("T49", "{\"x\": \"20\", \"y\": \"u\"}", "{\"x\": {\"type\": \"integer\"}, \"y\": {\"type\": \"string\"}}", "f", "{\"x\": 20, \"y\": \"u\"}"),
        ("T50", "{\"x\":\"20\",\"y\":\"u\"}", "{\"x\": {\"type\": \"integer\"}, \"y\": {\"type\": \"string\"}}", "f", "{\"x\": 20, \"y\": \"u\"}"),
        ("T51", "{\"x\": \"20\"}", "{\"x\": {\"type\": \"integer\"}}", "g", "{\"x\": \"20\"}"),
        ("T52", "{\"x\": \"20\"}", "[]", "f", "{\"x\": \"20\"}"),
        ("T53", "[\"20\"]", "{\"x\": {\"type\": \"integer\"}}", "f", "[\"20\"]"),
        ("T54", "not json", "{\"x\": {\"type\": \"integer\"}}", "f", "not json"),
        ("T55", "{\"x\": \"20\"}", "[{\"type\": \"custom\", \"function\": {\"name\": \"f\", \"parameters\": {\"properties\": {\"x\": {\"type\": \"integer\"}}}}}, {\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\", \"properties\": {\"x\": {\"type\": \"number\"}}}}}]", "f", "{\"x\": 20}"),
        ("T56", "{\"x\": \"20\"}", "[{\"function\": {\"name\": \"f\", \"parameters\": {\"properties\": {\"x\": {\"type\": \"integer\"}}}}}]", "f", "{\"x\": 20}"),
        ("T57", "{\"x\": \"20\"}", "[{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {}}}, {\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\", \"properties\": {\"x\": {\"type\": \"integer\"}}}}}]", "f", "{\"x\": \"20\"}"),
        ("T58", "{\"x\": \"20\"}", "[{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"properties\": {\"x\": \"integer\"}}}}]", "f", "{\"x\": \"20\"}"),
        ("T59", "{\"x\": \"1_0.5\"}", "{\"x\": {\"type\": \"number\"}}", "f", "{\"x\": 10.5}"),
        ("T60", "{\"x\": \"12345678901234567890123\"}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\": 12345678901234567890123}"),
        ("T61", "{\"x\": \"é\\n\"}", "{\"x\": {\"type\": \"integer\"}}", "f", "{\"x\": \"é\\n\"}"),
        ("T62", "{\"x\": \"0\"}", "{\"x\": {\"type\": [\"boolean\", \"integer\"]}}", "f", "{\"x\": 0}"),
        ("T63", "{\"x\": \"null\"}", "{\"x\": {\"type\": [\"null\", \"integer\"]}}", "f", "{\"x\": null}"),
        ("T64", "{\"x\": \"3\"}", "{\"x\": {\"allOf\": [{\"type\": \"integer\"}]}}", "f", "{\"x\": 3}"),
    ];

    /// (id, raw body, expected output)
    const CONVERTER_VECTORS: &[(&str, &str, &str)] = &[
        ("A1", "", "{}"),
        ("A2", "<parameter=a>1</parameter>", "{\"a\": \"1\"}"),
        ("A3", "\n<parameter=a>\n1\n</parameter>\n", "{\"a\": \"1\"}"),
        ("A4", "<parameter=a>1", "{}"),
        ("A5", "< parameter = a >1< / parameter >", "{\"a \": \"1\"}"),
        ("A6", "<parameter=a<parameter=b>v", "{}"),
        ("A7", "<parameter=a>\n\n</parameter>", "{\"a\": \"\"}"),
        ("A8", "<parameter=a>x</parameter><parameter=b>y", "{\"a\": \"x\"}"),
        ("A9", "<parameter=>v</parameter>", "{\"\": \"v\"}"),
        ("A10", "<parameter=a>\"q\"\\\t\u{1}</parameter>", "{\"a\": \"\\\"q\\\"\\\\\\t\\u0001\"}"),
        // Differs from the parser specification: a close tag before other text is part of the value.
        ("A11", "<parameter=k>1</parameter>junk<parameter=k>2</parameter>", "{\"k\": \"1</parameter>junk<parameter=k>2\"}"),
        ("A12", "<parameter=k>1</parameter>\n<parameter=k>2</parameter>", "{\"k\": \"1\"}"),
        ("A13", "<parameter=k>1</parameter>\n</parameter>\n", "{\"k\": \"1\"}"),
        ("A14", "<parameter=k>1</parameter> and no more", "{\"k\": \"1\"}"),
    ];

    /// What the grammar writes for a listed value is read as this value, and the list holds what the schema allows.
    #[test]
    fn a_listed_value_is_read_as_itself() {
        let root = json!({"$defs": {"Color": {"type": "string", "enum": ["red", "2"]}, "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}, {"const": "red"}]}}});
        for (schema, want) in [
            (json!({"enum": ["1", 2, null, true, 1.5, [1], {"a": null}]}), json!(["1", 2, null, true, 1.5, [1], {"a": null}])),
            (json!({"type": ["string", "null"], "enum": ["null", "red"]}), json!(["null", "red"])),
            (json!({"type": "string", "enum": ["red", null, 5]}), json!(["red", null])),
            (json!({"type": "string", "enum": ["red"], "nullable": true}), json!(["red", null])),
            (json!({"enum": ["red", "blue"], "const": "blue"}), json!(["blue"])),
            (json!({"oneOf": [{"enum": ["a", "b"]}, {"enum": ["b", 1]}]}), json!(["a", 1])),
            (json!({"anyOf": [{"$ref": "#/$defs/Color"}, {"type": ["boolean", "null"]}]}), json!(["red", "2", true, false, null])),
            (json!({"allOf": [{"$ref": "#/$defs/Loop"}]}), json!(["red"])),
            (json!({"const": 1}), json!([1])),
            // What stands beside a list rules out values: another list, a type behind a reference, the other options.
            (json!({"allOf": [{"enum": [1, 2, "2", "3"]}, {"enum": ["3", 2, 3]}]}), json!([2, "3"])),
            (json!({"allOf": [{"enum": [1]}, {"enum": [2]}]}), json!([])),
            (json!({"$ref": "#/$defs/Color", "enum": ["red", "blue"]}), json!(["red"])),
            (json!({"enum": ["a", 1, 2.5], "allOf": [{"type": ["integer", "string"]}]}), json!(["a", 1])),
            (json!({"enum": ["a", 1], "oneOf": [{"type": "string"}, {"type": ["string", "integer"]}]}), json!([1])),
            (json!({"$ref": "#/$defs/Color", "nullable": true}), json!(["red", "2", null])),
        ] {
            assert_eq!(listed(&schema, &root).map(|l| json!(l)), Some(want.clone()), "{schema}");
            for value in want.as_array().unwrap() {
                let text = written(value);
                let read = read_text(&text, &schema, &root, read_as).unwrap_or(Py::Str(text));
                assert_eq!(serde_json::from_str::<Value>(&read.dumps()).unwrap(), *value, "{schema}");
            }
        }
        for free in [json!({}), json!({"type": "string"}), json!({"type": ["boolean", "string"]}), json!({"anyOf": [{"const": 1}, {"type": "integer"}]}), json!({"enum": [1e20]})] {
            assert_eq!(listed(&free, &root), None, "{free}");
        }
    }

    /// Beside a list, a text goes by what the schema allows. Where it allows any text, everything is read as before.
    #[test]
    fn a_text_beside_a_list_is_read_by_the_schema() {
        let root = json!({"$defs": {"Color": {"type": "string", "enum": ["red"]}}});
        for (schema, text, want) in [
            (json!({"anyOf": [{"type": "integer"}, {"const": "auto"}]}), "\"auto\"", json!("auto")),
            (json!({"anyOf": [{"type": "integer"}, {"$ref": "#/$defs/Color"}]}), "007", json!(7)),
            (json!({"anyOf": [{"type": "integer"}, {"$ref": "#/$defs/Color"}]}), "blue", json!("blue")),
            (json!({"anyOf": [{"type": "string"}, {"const": 1}]}), "2", json!("2")),
            (json!({"type": "object", "anyOf": [{"required": ["a"]}]}), "{\"a\": 1}", json!({"a": 1})),
            (json!({"type": "integer", "nullable": true}), "null", json!(null)),
            (json!({"type": "string", "nullable": true}), "null", json!(null)),
            // the word "null" in a list is written like null: the entry of the list, the first one of two
            (json!({"type": ["string", "null"], "enum": ["null", "red"]}), "null", json!("null")),
            (json!({"enum": ["null", null]}), "null", json!("null")),
            (json!({"enum": [null, "null"]}), "null", json!(null)),
            (json!({"type": ["string", "integer"]}), "007", json!(7)),
            (json!({"type": ["string", "array"]}), "\"a b\"", json!("a b")),
        ] {
            let read = read_text(text, &schema, &root, read_as).unwrap_or(Py::Str(text.to_string()));
            assert_eq!(serde_json::from_str::<Value>(&read.dumps()).unwrap(), want, "{schema} {text}");
        }
    }

    /// An option allows null, and the schema around it only text: the word null is the text. Without that, it is null.
    #[test]
    fn a_null_that_the_schema_forbids_stays_a_text() {
        let options = json!([{"type": "string", "nullable": true}, {"const": 1}]);
        let read = |schema: Value| read_text("null", &schema, &schema, read_as).map(|p| p.dumps());
        assert_eq!(read(json!({"type": "string", "anyOf": options})), None);
        assert_eq!(read(json!({"anyOf": options})), Some("null".to_string()));
    }

    /// Behind the limit of work the kinds are the same as before it, also in a circle and behind a schema that was read before.
    #[test]
    fn the_kinds_read_once_are_the_kinds() {
        let root = json!({"$defs": {"Color": {"enum": ["red", null]}, "N": {"enum": [1, 2.5]}, "Any": {"description": "x"}, "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}, {"type": "boolean"}]},
            "A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"},
            "C": {"anyOf": [{"$ref": "#/$defs/D"}, {"type": "integer"}]}, "D": {"anyOf": [{"$ref": "#/$defs/C"}, {"type": "null"}]}}});
        let of = |name: &str| json!({"$ref": format!("#/$defs/{name}")});
        let all = json!([
            {}, true, {"type": "integer"}, {"type": ["string", "null"]}, {"const": 1}, {"const": "a"}, {"enum": [[], {}]}, {"type": "integer", "nullable": true}, {"nullable": true},
            of("Color"), of("N"), of("Any"), of("Loop"), of("A"), of("B"), of("C"), of("D"), of("None"), {"anyOf": [of("Color"), of("N")]}, {"type": "object", "anyOf": [of("Any"), {"required": ["a"]}]},
            {"allOf": [of("Color"), of("Color")], "type": "string"}, {"oneOf": [{"type": "integer"}, {}]}, {"anyOf": [true, {"const": 5}]},
        ]);
        let all = all.as_array().unwrap();
        let (there, back): (Vec<_>, Vec<_>) = (all.iter().collect(), all.iter().rev().collect());
        for order in [there, back] {
            let once = KindsOnce::default();
            for schema in order.iter().chain(&order) {
                assert_eq!(once.of(schema, &root), kinds_each_time(schema, &root, &mut { MAX_REFERENCES }), "{schema}");
            }
        }
        // These are v1.13's kinds, which know neither `nullable` nor `const`.
        let of = |schema: Value| kinds_each_time(&schema, &root, &mut { MAX_REFERENCES });
        assert_eq!([of(json!({"type": "integer", "nullable": true})), of(json!({"const": 1})), of(json!({"type": "object", "anyOf": [{}]}))], [INTEGER, STRING, OBJECT | STRING]);
    }

    /// The options of a schema stand inside one another as deep as a request's JSON can nest them, behind references in a
    /// row. Reading such a schema ends, on the stack of a tokio thread.
    #[test]
    fn deep_options_behind_references_fit_a_tokio_stack() {
        let chain = |links: usize, options: usize| {
            let next = |i: usize| (0..options).fold(json!({"$ref": format!("#/$defs/d{}", i + 1)}), |s, _| json!({"anyOf": [s]}));
            let mut defs: serde_json::Map<String, Value> = (0..links).map(|i| (format!("d{i}"), next(i))).collect();
            defs.insert(format!("d{links}"), json!({"enum": ["7", 8]}));
            json!({"$defs": defs, "properties": {"v": {"$ref": "#/$defs/d0"}}})
        };
        let read = |root: Value| {
            let texts = move || ["7", "8"].map(|v| read_text(v, &root["properties"]["v"], &root, read_as).map(|p| p.dumps()));
            std::thread::Builder::new().stack_size(2 << 20).spawn(texts).unwrap().join().unwrap()
        };
        // 31 references with an option each: the list is found, so 8 is a number and 7 the text
        assert_eq!(read(chain(30, 1)), [None, Some("8".to_string())]);
        // behind more than 64 the list is not found; the kinds are, up to 64 references
        assert_eq!(read(chain(63, 55)), [Some("7".to_string()), Some("8".to_string())]);
        assert_eq!(read(chain(200, 55)), [None, None]);
    }
}
