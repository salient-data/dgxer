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
//!    id is dropped.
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

use std::collections::HashSet;
use std::ops::Range;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use crate::pyjson::{self, Py};
use crate::tokenizer::{Detokenizer, Tokenizer};

// ------------------------------------------------------------------ public data

/// Per-request parser settings.
#[derive(Debug, Clone, Default)]
pub struct ParseOptions {
    /// Start in thinking mode: text is reasoning until `</think>`.
    pub thinking: bool,
    /// The request's function-tool list; used only to type arguments.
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
    /// Calls in order; always empty when calls are suppressed.
    records: Vec<CallRecord>,
    /// Bytes of `lead` already released as content.
    released: usize,
    finished: bool,
}

impl StreamParser {
    pub fn new(opt: ParseOptions) -> Self {
        let mode = if opt.thinking { Mode::Thinking } else { Mode::Answer };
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
            released: 0,
            finished: false,
        }
    }

    /// True while plain text is routed as reasoning: the next token is sampled at a reasoning position, so its
    /// own text and its top alternatives are reasoning text.
    pub fn in_reasoning(&self) -> bool {
        self.mode == Mode::Thinking
    }

    /// True while a tool call is open: after `<tool_call>` or `<function=`, before `</function>`. After
    /// [`finish`](Self::finish) it says whether the output ended inside a call, so that its last call is cut short.
    pub fn in_call(&self) -> bool {
        matches!(self.mode, Mode::Wrapper | Mode::Name | Mode::Body)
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
            .filter_map(|(r, name)| build_call(name, &r.body, &self.opt.tools))
            .collect();
        if calls.is_empty() {
            Parsed { reasoning, content: non_empty(answer), tool_calls: None }
        } else {
            Parsed { reasoning, content: non_empty(pyjson::py_strip(&answer).to_string()), tool_calls: Some(calls) }
        }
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
        self.finished = true;
        let r = self.result();
        let full = r.content.unwrap_or_default();
        let sent = &self.lead[..self.released];
        let content = (full.len() > sent.len() && full.starts_with(sent)).then(|| full[sent.len()..].to_string());
        Delta { reasoning: self.take_new_reasoning(), content, tool_calls: r.tool_calls.unwrap_or_default() }
    }

    fn push_token(&mut self, g: &Qwen3Grammar, id: u32, text: &str) -> Delta {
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
                if self.opt.suppress_tool_calls || !self.call_opened {
                    self.lead.push_str(text);
                } else {
                    self.trailing.push_str(text);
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

    fn open_call(&mut self, next: Mode) {
        self.call_opened = true;
        if !self.opt.suppress_tool_calls {
            self.records.push(CallRecord::default());
        }
        self.mode = next;
    }

    fn on_marker(&mut self, m: Marker) {
        use Mode::*;
        match (m, self.mode) {
            (Marker::CallOpen | Marker::CallClose, _) if self.opt.no_tools => self.route(m.text()),
            (Marker::ThinkOpen, Thinking) => {}
            (Marker::ThinkClose, Thinking) => self.mode = Answer,
            (Marker::ThinkClose, Answer) => {}
            (Marker::CallOpen, Thinking | Answer | Name | Gap) => self.open_call(Wrapper),
            (Marker::CallClose, Wrapper | Name | Gap) => self.mode = Answer,
            _ => self.route(m.text()),
        }
    }

    fn on_tag(&mut self, tag: Tag) {
        use Mode::*;
        match (tag, self.mode) {
            (Tag::FunctionOpen, Wrapper) => self.mode = Name,
            (Tag::FunctionOpen, Answer) if self.opt.no_tools => self.route(tag.text()),
            (Tag::FunctionOpen, Answer | Name | Body | Gap) => self.open_call(Name),
            (Tag::FunctionClose, Name | Body) => self.mode = Gap,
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
        if self.opt.suppress_tool_calls || !self.call_opened {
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
fn build_call(final_name: &str, body: &str, tools: &[Value]) -> Option<ParsedCall> {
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
        read_parameter_body(body)
    } else {
        "{}".to_string()
    };
    if name.is_empty() {
        return None;
    }
    let arguments = assign_schema_kinds(&arguments, &name, tools);
    Some(ParsedCall { name, arguments })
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
/// all strings, written in Python `json.dumps` style.
///
/// Reading goes from left to right with a cursor that starts at 0:
///
/// 1. The next parameter is the leftmost open tag at or after the cursor.
///    An open tag is an open prefix with some `>` after it, so when the
///    leftmost open prefix has no `>` after it, no open tag remains.
/// 2. Its value starts right after the tag's `>` and ends at the nearer
///    terminator: the first close tag or open prefix at or after the value
///    start. The two shapes never start at the same position.
/// 3. The cursor moves to the close tag's end, or to the open prefix's start
///    so that the prefix can begin the next parameter.
/// 4. The first open tag with no terminator after it ends the reading; its
///    value is lost.
///
/// One leading and then one trailing `\n` are removed from each value. A
/// repeated name keeps its first position and takes the later value. With no
/// parameters the result is `{}`.
fn read_parameter_body(raw: &str) -> String {
    let mut members: Vec<(String, Py)> = Vec::new();
    let mut cursor = 0;
    while let Some((_, prefix_end)) = next_open_prefix(raw, cursor) {
        let name_start = skip_white_space(raw, prefix_end);
        let Some(name_len) = raw[name_start..].find('>') else {
            break;
        };
        let name = &raw[name_start..name_start + name_len];
        let value_start = name_start + name_len + 1;
        let Some(end) = next_terminator(raw, value_start) else {
            break;
        };
        let value = Py::Str(drop_one_newline_each_end(&raw[value_start..end.value_end]).to_string());
        match members.iter_mut().find(|(k, _)| k == name) {
            Some((_, slot)) => *slot = value,
            None => members.push((name.to_string(), value)),
        }
        cursor = end.resume;
    }
    Py::Dict(members).dumps()
}

/// Where a parameter value stops, and where reading continues after it.
struct ValueEnd {
    /// Byte offset of the terminator's `<`; the value ends just before it.
    value_end: usize,
    /// Byte offset at which the search for the next open tag starts.
    resume: usize,
}

/// The first open prefix starting at or after byte `from`, as
/// (start, offset just after its `=`).
fn next_open_prefix(raw: &str, from: usize) -> Option<(usize, usize)> {
    raw[from..]
        .match_indices('<')
        .map(|(i, _)| from + i)
        .find_map(|at| open_prefix_end(raw, at).map(|end| (at, end)))
}

/// The first close tag or open prefix starting at or after byte `from`.
fn next_terminator(raw: &str, from: usize) -> Option<ValueEnd> {
    raw[from..].match_indices('<').map(|(i, _)| from + i).find_map(|at| {
        if let Some(close_end) = close_tag_end(raw, at) {
            Some(ValueEnd { value_end: at, resume: close_end })
        } else if open_prefix_end(raw, at).is_some() {
            Some(ValueEnd { value_end: at, resume: at })
        } else {
            None
        }
    })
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
const NULL: u8 = 1;
const INTEGER: u8 = 1 << 1;
const NUMBER: u8 = 1 << 2;
const BOOLEAN: u8 = 1 << 3;
const OBJECT: u8 = 1 << 4;
const ARRAY: u8 = 1 << 5;
const STRING: u8 = 1 << 6;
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
    let rewritten = governing.and_then(|properties| match pyjson::loads(args_json) {
        Some(Py::Dict(mut members)) => coerce_members(&mut members, properties).then(|| Py::Dict(members).dumps()),
        _ => None,
    });
    rewritten.unwrap_or_else(|| args_json.to_string())
}

/// Coerces, in place, each member whose schema in `properties` is an object.
/// Visits every member, and returns whether any of them changed.
fn coerce_members(members: &mut [(String, Py)], properties: &Map<String, Value>) -> bool {
    members.iter_mut().fold(false, |changed, (key, value)| match properties.get(key.as_str()) {
        Some(schema @ Value::Object(_)) => coerce(value, schema) | changed,
        _ => changed,
    })
}

/// `function.parameters.properties` of the first function entry named
/// `name`, when that is a non-empty object.
fn tool_properties<'a>(tools: &'a [Value], name: &str) -> Option<&'a Map<String, Value>> {
    let entry = tools.iter().find(|t| {
        let is_function = match t.get("type") {
            Some(Value::String(kind)) => kind == "function",
            _ => true,
        };
        is_function && t.get("function").is_some_and(|f| f.get("name").and_then(Value::as_str) == Some(name))
    })?;
    match entry.get("function")?.get("parameters")?.get("properties")? {
        Value::Object(props) if !props.is_empty() => Some(props),
        _ => None,
    }
}

/// Coerces `value` in place against an object `schema`. Returns whether it
/// changed.
fn coerce(value: &mut Py, schema: &Value) -> bool {
    match value {
        Py::Str(text) => match read_as(text, allowed_kinds(schema)) {
            Some(typed) => {
                *value = typed;
                true
            }
            None => false,
        },
        Py::Dict(members) => {
            let Some(Value::Object(props)) = schema.get("properties") else {
                return false;
            };
            let mut changed = false;
            for (key, member) in members.iter_mut() {
                if let Some(sub @ Value::Object(_)) = props.get(key.as_str()) {
                    changed |= coerce(member, sub);
                }
            }
            changed
        }
        Py::List(elems) => {
            let Some(items @ Value::Object(_)) = schema.get("items") else {
                return false;
            };
            let mut changed = false;
            for elem in elems.iter_mut() {
                changed |= coerce(elem, items);
            }
            changed
        }
        Py::Null | Py::Bool(_) | Py::Int(_) | Py::Float(_) => {
            let text = value.dumps();
            let typed = read_as(&text, allowed_kinds(schema)).unwrap_or(Py::Str(text));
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

/// The kinds a property schema allows, from `type`, `enum` and the
/// `anyOf`/`oneOf`/`allOf` combinators. Never empty: a schema that names no
/// kind allows strings.
fn allowed_kinds(schema: &Value) -> u8 {
    let Value::Object(s) = schema else {
        return STRING;
    };
    let mut kinds = 0;
    match s.get("type") {
        Some(Value::String(t)) => kinds |= kind_named(t),
        Some(Value::Array(ts)) => {
            for t in ts.iter().filter_map(Value::as_str) {
                kinds |= kind_named(t);
            }
        }
        _ => {}
    }
    if let Some(Value::Array(values)) = s.get("enum") {
        for v in values {
            kinds |= match v {
                Value::Null => NULL,
                Value::Bool(_) => BOOLEAN,
                Value::Number(n) if n.as_i64().is_some() || n.as_u64().is_some() => INTEGER,
                Value::Number(_) => NUMBER,
                Value::String(_) => STRING,
                Value::Array(_) => ARRAY,
                Value::Object(_) => OBJECT,
            };
        }
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(subs)) = s.get(key) {
            for sub in subs {
                kinds |= allowed_kinds(sub);
            }
        }
    }
    if kinds == 0 { STRING } else { kinds }
}

/// Maps a schema type name, after strip and lowercase, through the alias table.
fn kind_named(name: &str) -> u8 {
    match pyjson::py_strip(name).to_lowercase().as_str() {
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
        list.iter().map(|(n, a)| ParsedCall { name: n.to_string(), arguments: a.to_string() }).collect()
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
        for v in STREAM_VECTORS {
            let opt = ParseOptions { thinking: v.thinking, tools: v.tools.list(), suppress_tool_calls: v.suppress, ..Default::default() };
            let mut sp = StreamParser::new(opt);
            let (mut reasoning, mut content, mut released_calls) = (String::new(), String::new(), Vec::new());
            for (n, (step, want)) in v.steps.iter().enumerate() {
                let d = apply(&mut sp, &g, *step);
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
            let r = sp.result();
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
            assert_eq!(read_parameter_body(raw), want, "{id}");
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
            ("no wrapper", vec![Step::Text("Hi <function=read"), Step::Finish("")], Some("Hi "), &[]),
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
            assert_eq!(released, calls(want), "{what}: streamed calls");
            let r = sp.result();
            assert_eq!(r.tool_calls.unwrap_or_default(), calls(want), "{what}: calls");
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
            calls: Some(&[("f", "{\"a\": \"z\", \"b\": \"y\"}")]),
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
            content: None,
            calls: Some(&[("f", "{\"x\": 2}")]),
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
        ("A11", "<parameter=k>1</parameter>junk<parameter=k>2</parameter>", "{\"k\": \"2\"}"),
    ];
}
