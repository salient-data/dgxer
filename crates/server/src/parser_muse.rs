//! Output parser for Muse Glimmer 1.5 generations.
//!
//! A generation is a row of messages, `<|start|>` HEADER `<|message|>` BODY END, where END is `<|eom|>` (the same side
//! goes on) or `<|eot|>` (the turn ends). The prompt ends in `<|start|>assistant`, so the first header is only
//! ` to=NAME`. The recipient says what a body is: `self` reasoning, `commentary` and `user` content, `developer` nothing,
//! any other name a message with tool calls, written as text:
//!
//! ```text
//! <atem:function_calls>
//! <atem:invoke name="read_file">
//! <atem:parameter name="path">src/main.py</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls>
//! ```
//!
//! The protocol tokens act by id; their spellings in ordinary text are text. The parser holds back only the first header
//! and the end of a body that may still be ` to=NAME` before a `<|message|>`. Reasoning and content are never taken back
//! or trimmed. Tool calls are released by [`StreamParser::finish`]. A call body is read once, from left to right.
//!
//! Written by a Claude Sonnet subagent on 2026-12-28 from dgxer's own description of the template, the recorded template
//! outputs and Qwen's parser in `parser.rs`, without sight of another parser for this model.

use std::collections::HashSet;

use serde_json::Value;

use crate::parser::{allowed_kinds, by_schema, read_text, tool_properties, KindsOnce, Delta, ParseOptions, Parsed, ParsedCall, NULL, STRING};
use crate::pyjson::{self, Py};
use crate::tokenizer::Tokenizer;

const INVOKE: &str = "<atem:invoke name=\"";
const INVOKE_END: &str = "</atem:invoke>";
const PARAMETER: &str = "<atem:parameter name=\"";
const PARAMETER_END: &str = "</atem:parameter>";

/// The start of a header that the model writes inside a body, without `<|eom|><|start|>assistant`.
const INLINE: &str = " to=";

/// A first header, or ` to=NAME` in a body, of more bytes than this is text.
const LONGEST_HEADER: usize = 512;

/// Not a token of any tokenizer. The server's driver gives it to the reply's parser after the last piece when a stop
/// string ended the answer ([`StreamParser::stop_matched`]); the routes pass it on like any piece's id.
pub(crate) const STOP_MATCHED: u32 = u32::MAX;

// ------------------------------------------------------------------ grammar

/// Token facts the parser needs, read once from the tokenizer and shared by every request.
pub struct MuseGrammar {
    start: u32,
    message: u32,
    eom: u32,
    eot: u32,
    end_of_text: u32,
    /// All special tokens. Those that are not named above produce nothing.
    special: HashSet<u32>,
}

impl MuseGrammar {
    pub fn new(tok: &Tokenizer) -> anyhow::Result<Self> {
        let id = |name: &str| tok.token_to_id(name).ok_or_else(|| anyhow::anyhow!("tokenizer has no {name}"));
        Ok(Self {
            start: id("<|start|>")?,
            message: id("<|message|>")?,
            eom: id("<|eom|>")?,
            eot: id("<|eot|>")?,
            end_of_text: id("<|end_of_text|>")?,
            special: tok.special_ids().iter().copied().collect(),
        })
    }

    /// `ids` are those of start, message, eom, eot and end_of_text.
    #[cfg(test)]
    pub(crate) fn from_ids(ids: [u32; 5], special: impl IntoIterator<Item = u32>) -> Self {
        let [start, message, eom, eot, end_of_text] = ids;
        Self { start, message, eom, eot, end_of_text, special: special.into_iter().collect() }
    }
}

// ------------------------------------------------------------------ stream parser

/// Where the text of a body goes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dest {
    Reasoning,
    /// Content that is not the message to the user.
    Commentary,
    User,
    Dropped,
    Calls,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Before `<|message|>`, also between two messages.
    Header,
    Body(Dest),
    /// The answer is over.
    Done,
}

/// Where the text of the last token stands, for the server's stop strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Zone {
    /// No protocol token has come yet: the text may still be the first header, or an answer without one.
    Undecided,
    /// A header, a message to `developer`, or after the end: text that no reply shows.
    Header,
    Reasoning,
    /// The body of a commentary, user or tool message.
    Text,
}

/// Incremental parser for one generation.
pub struct StreamParser {
    opt: ParseOptions,
    state: State,
    /// No protocol token has come yet: the text is the first header, or an answer without any.
    first: bool,
    header: String,
    /// The end of the body so far that may still be ` to=NAME`.
    pending: String,
    reasoning: String,
    content: String,
    /// Bytes of `reasoning` and `content` that deltas have carried.
    sent_reasoning: usize,
    sent_content: usize,
    /// The body of the open tool message.
    tool: ToolBody,
    calls: Vec<ParsedCall>,
    /// The last tool message ended inside a call.
    cut: bool,
    finished: bool,
}

impl StreamParser {
    pub fn new(opt: ParseOptions) -> Self {
        StreamParser {
            opt,
            state: State::Header,
            first: true,
            header: String::new(),
            pending: String::new(),
            reasoning: String::new(),
            content: String::new(),
            sent_reasoning: 0,
            sent_content: 0,
            tool: ToolBody::default(),
            calls: Vec::new(),
            cut: false,
            finished: false,
        }
    }

    /// Where the parser stands after the last token.
    pub fn zone(&self) -> Zone {
        match self.state {
            State::Header if self.first => Zone::Undecided,
            State::Body(Dest::Reasoning) => Zone::Reasoning,
            State::Body(Dest::Commentary | Dest::User | Dest::Calls) => Zone::Text,
            State::Header | State::Body(Dest::Dropped) | State::Done => Zone::Header,
        }
    }

    /// True in the body of a tool message.
    pub fn in_tool_message(&self) -> bool {
        self.state == State::Body(Dest::Calls)
    }

    /// The calls that have ended, whole or cut.
    pub fn call_count(&self) -> usize {
        self.calls.len()
    }

    /// True while text is routed as reasoning.
    pub fn in_reasoning(&self) -> bool {
        self.state == State::Body(Dest::Reasoning)
    }

    /// True while text is routed to the body of a message to the user.
    pub fn in_content(&self) -> bool {
        self.state == State::Body(Dest::User)
    }

    /// True while a tool call is open: in a tool message, until `</atem:invoke>`. After [`finish`](Self::finish) it says
    /// whether the output ended inside a call.
    pub fn in_call(&self) -> bool {
        if self.finished {
            self.cut
        } else {
            self.state == State::Body(Dest::Calls) && self.tool.in_call()
        }
    }

    /// Adds one generated token. `text` is the detokenizer's output for it; it is ignored for special tokens, which act
    /// by id.
    pub fn push(&mut self, g: &MuseGrammar, tok: &Tokenizer, id: u32, text: &str) -> Delta {
        let _ = tok;
        self.push_token(g, id, text)
    }

    /// Adds text that has no token of its own (text cut short by a stop string).
    pub fn push_text(&mut self, _g: &MuseGrammar, text: &str) -> Delta {
        if self.finished {
            return Delta::default();
        }
        self.feed(text);
        self.delta()
    }

    /// Adds `tail_text` and ends the input. The delta carries the rest of the text and all tool calls. Calls after this
    /// one return empty deltas. A first header still waited for was cut: no end token came, and it is dropped, unless its
    /// text is an answer ([`is_an_answer`](Self::is_an_answer)).
    pub fn finish(&mut self, _g: &MuseGrammar, tail_text: &str) -> Delta {
        if self.finished {
            return Delta::default();
        }
        self.feed(tail_text);
        match self.state {
            // Before any protocol token the held text can still be a header ([`may_be_header`]): [`feed`](Self::feed)
            // made any other text content.
            State::Header if self.is_an_answer(&self.opt.tools) => self.end_header(),
            State::Header => self.header.clear(),
            State::Body(_) => self.end_message(false),
            State::Done => {}
        }
        self.finished = true;
        let mut delta = self.delta();
        delta.tool_calls = self.result().tool_calls.unwrap_or_default();
        delta
    }

    /// Everything parsed so far. After [`finish`](Self::finish) this is the complete result; before it, held-back text
    /// and an open call are not yet included.
    pub fn result(&self) -> Parsed {
        let some = |s: &String| (!s.is_empty()).then(|| s.clone());
        Parsed {
            reasoning: some(&self.reasoning),
            content: some(&self.content),
            tool_calls: (!self.opt.suppress_tool_calls && !self.calls.is_empty()).then(|| self.calls.clone()),
        }
    }

    /// `content` of [`result`](Self::result), which keeps its spaces here.
    #[cfg(dgx_muse)]
    pub(crate) fn indented(&self, content: &str) -> String {
        content.to_string()
    }

    /// [`push`](Self::push) without the tokenizer, which it does not read.
    pub(crate) fn push_token(&mut self, g: &MuseGrammar, id: u32, text: &str) -> Delta {
        if self.finished {
            return Delta::default();
        }
        if id == STOP_MATCHED {
            self.stop_matched();
        } else if id == g.start {
            self.on_start();
        } else if id == g.message {
            self.on_message();
        } else if id == g.eom {
            self.on_end(false);
        } else if id == g.eot || id == g.end_of_text {
            self.on_end(true);
        } else if !g.special.contains(&id) {
            self.feed(text);
        }
        self.delta()
    }

    /// A stop string ended the answer. The server matches one only in text that it knows to be no header, so a first
    /// header still waited for is the answer's text. In a later message this changes nothing.
    fn stop_matched(&mut self) {
        if self.first {
            self.end_header();
            self.first = false;
        }
    }

    fn delta(&mut self) -> Delta {
        Delta {
            reasoning: unsent(&self.reasoning, &mut self.sent_reasoning),
            content: unsent(&self.content, &mut self.sent_content),
            tool_calls: Vec::new(),
        }
    }

    fn feed(&mut self, text: &str) {
        match self.state {
            State::Header => {
                self.header.push_str(text);
                if self.first && (self.header.len() > LONGEST_HEADER || !may_be_header(&self.header)) {
                    // An answer without a header is a message to the user.
                    let answer = std::mem::take(&mut self.header);
                    self.first = false;
                    self.open("user");
                    self.body(Dest::User, &answer);
                }
            }
            State::Body(dest) => self.body(dest, text),
            State::Done => {}
        }
    }

    /// Routes body text, but for an end that may still be ` to=NAME`.
    fn body(&mut self, dest: Dest, text: &str) {
        let mut sure = String::new();
        for c in text.chars() {
            let n = self.pending.len();
            let grows = if n < INLINE.len() { c == char::from(INLINE.as_bytes()[n]) } else { n < LONGEST_HEADER && !c.is_whitespace() };
            if grows {
                self.pending.push(c);
                continue;
            }
            sure.push_str(&self.pending);
            self.pending.clear();
            if c == ' ' {
                self.pending.push(c);
            } else {
                sure.push(c);
            }
        }
        self.write(dest, &sure);
    }

    fn write(&mut self, dest: Dest, text: &str) {
        match dest {
            Dest::Reasoning => self.reasoning.push_str(text),
            Dest::Commentary | Dest::User => self.content.push_str(text),
            Dest::Dropped => {}
            Dest::Calls => {
                self.tool.text.push_str(text);
                self.tool.read(&self.opt.tools, &mut self.calls);
            }
        }
    }

    /// Starts the body of a message to `to`.
    fn open(&mut self, to: &str) {
        let dest = match to {
            "" | "self" => Dest::Reasoning,
            "commentary" => Dest::Commentary,
            "user" => Dest::User,
            "developer" => Dest::Dropped,
            _ if self.opt.no_tools => Dest::Commentary,
            _ => Dest::Calls,
        };
        self.cut = false;
        self.state = State::Body(dest);
    }

    /// Ends the open body. `complete`: a token ended it, not the end of the input.
    fn end_message(&mut self, complete: bool) {
        let State::Body(dest) = self.state else {
            return;
        };
        let tail = std::mem::take(&mut self.pending);
        self.write(dest, &tail);
        if dest != Dest::Calls {
            return;
        }
        let mut tool = std::mem::take(&mut self.tool);
        self.cut = if complete { tool.named_call_is_open() } else { tool.in_call() };
        if tool.named_call_is_open() {
            self.calls.push(tool.take_call(&self.opt.tools, true));
        } else if complete && !tool.found {
            // A complete message without a readable call is text.
            self.content.push_str(&tool.text);
        }
    }

    /// The input ends here, and the first header still waited for is no header: the name in `to=NAME` has white space in
    /// it, and no name in `tools`, the request's tools, begins like it. Only the end of the input asks this. Before it a
    /// `<|message|>` can still come, and then any name counts. The reply's parser and the server's stop strings
    /// (`Zones::tail`) both ask here, so that they agree on what the client reads.
    pub(crate) fn is_an_answer(&self, tools: &[Value]) -> bool {
        let name = self.header.split_once("to=").map_or("", |(_, name)| name.trim());
        let known = |t: &Value| t.get("function").and_then(|f| f.get("name")?.as_str()).is_some_and(|n| n.starts_with(name));
        self.first && name.contains(char::is_whitespace) && !tools.iter().any(known)
    }

    /// Ends a header that an end token cut off from its `<|message|>`. If it is the first, the answer has no header and
    /// its text is content.
    fn end_header(&mut self) {
        if self.first {
            self.content.push_str(&self.header);
        }
        self.header.clear();
    }

    fn on_start(&mut self) {
        match self.state {
            State::Header => {}
            State::Body(_) => self.end_message(true),
            State::Done => return,
        }
        self.header.clear();
        self.first = false;
        self.state = State::Header;
    }

    fn on_message(&mut self) {
        match self.state {
            State::Header => {
                let header = std::mem::take(&mut self.header);
                self.first = false;
                let (role, to) = header.split_once("to=").unwrap_or((header.as_str(), ""));
                if matches!(role.trim(), "" | "assistant") {
                    self.open(to.trim());
                } else {
                    // The model must not speak for others.
                    self.state = State::Done;
                }
            }
            // ` to=NAME` right before the token starts a new message. Any other `<|message|>` in a body is dropped.
            State::Body(_) if self.pending.len() > INLINE.len() => {
                let name = self.pending.split_off(INLINE.len());
                self.pending.clear();
                self.end_message(true);
                self.open(&name);
            }
            State::Body(_) | State::Done => {}
        }
    }

    /// `<|eom|>`, or with `turn_over` a token that ends the answer.
    fn on_end(&mut self, turn_over: bool) {
        match self.state {
            State::Header => self.end_header(),
            State::Body(_) => self.end_message(true),
            State::Done => return,
        }
        self.first = false;
        self.state = if turn_over { State::Done } else { State::Header };
    }
}

/// The part of `all` after byte `sent`, which moves to the end.
fn unsent(all: &str, sent: &mut usize) -> Option<String> {
    let new = (all.len() > *sent).then(|| all[*sent..].to_string());
    *sent = all.len();
    new
}

/// The text of the first header can still be one, `[assistant] [to=NAME]`, when more text follows. Once false, it stays
/// false for every longer text.
fn may_be_header(text: &str) -> bool {
    let text = text.trim_start();
    let rest = text.strip_prefix("assistant").map_or(text, str::trim_start);
    "assistant".starts_with(text) || "to=".starts_with(rest) || rest.starts_with("to=")
}

// ------------------------------------------------------------------ call bodies

/// What the reader of a call body looks for next. Positions are bytes of the body.
#[derive(Default, Clone, Copy)]
enum Expect {
    /// Outside a call: the next `<atem:invoke name="`.
    #[default]
    Invoke,
    /// The quote that ends the call's name, which starts at `from`.
    Name { from: usize },
    /// The next parameter, or the end of the call.
    Parameter,
    /// The quote that ends the parameter's name.
    Key { from: usize },
    /// The `>` of the parameter's open tag.
    KeyEnd,
    /// `</atem:parameter>`. `quoted` is the last one that was part of the value.
    Value { from: usize, quoted: Option<usize> },
    /// What follows the `</atem:parameter>` at `close`: it says whether the value ends there.
    After { from: usize, close: usize },
}

/// The body of one tool message, read as it grows.
#[derive(Default)]
struct ToolBody {
    text: String,
    /// Everything before this byte is read.
    at: usize,
    expect: Expect,
    /// The open call: its name, the current parameter's name, and the parameters so far.
    name: String,
    key: String,
    parameters: Vec<(String, String)>,
    /// The names in `parameters`, so that a call with thousands of them is still read in linear time.
    seen: HashSet<String>,
    /// A call with a complete name was found.
    found: bool,
}

impl ToolBody {
    fn in_call(&self) -> bool {
        !self.found || !matches!(self.expect, Expect::Invoke)
    }

    fn named_call_is_open(&self) -> bool {
        !matches!(self.expect, Expect::Invoke | Expect::Name { .. })
    }

    /// Reads on to the end of the text, or to a tag that only later text can complete. Each call that ends goes to
    /// `calls`.
    fn read(&mut self, tools: &[Value], calls: &mut Vec<ParsedCall>) {
        loop {
            if !crate::work::in_time() {
                return;
            }
            let rest = &self.text[self.at..];
            match self.expect {
                Expect::Invoke | Expect::Parameter => {
                    let Some(i) = rest.find('<') else {
                        self.at = self.text.len();
                        break;
                    };
                    self.at += i;
                    let rest = &self.text[self.at..];
                    let inside = matches!(self.expect, Expect::Parameter);
                    if rest.starts_with(INVOKE) {
                        // A call that begins inside another one cuts that one short.
                        if inside {
                            calls.push(self.take_call(tools, true));
                        }
                        self.at += INVOKE.len();
                        self.expect = Expect::Name { from: self.at };
                    } else if inside && rest.starts_with(INVOKE_END) {
                        calls.push(self.take_call(tools, false));
                        self.at += INVOKE_END.len();
                        self.expect = Expect::Invoke;
                    } else if inside && rest.starts_with(PARAMETER) {
                        self.at += PARAMETER.len();
                        self.expect = Expect::Key { from: self.at };
                    } else if INVOKE.starts_with(rest) || (inside && (INVOKE_END.starts_with(rest) || PARAMETER.starts_with(rest))) {
                        break;
                    } else {
                        self.at += 1;
                    }
                }
                Expect::Name { from } | Expect::Key { from } => {
                    let Some(i) = rest.find('"') else {
                        self.at = self.text.len();
                        break;
                    };
                    let word = unescape(&self.text[from..self.at + i]);
                    self.at += i + 1;
                    if matches!(self.expect, Expect::Key { .. }) {
                        self.key = word;
                        self.expect = Expect::KeyEnd;
                    } else if word.is_empty() {
                        self.expect = Expect::Invoke;
                    } else {
                        self.name = word;
                        self.found = true;
                        self.expect = Expect::Parameter;
                    }
                }
                Expect::KeyEnd => {
                    let Some(i) = rest.find('>') else {
                        self.at = self.text.len();
                        break;
                    };
                    self.at += i + 1;
                    self.expect = Expect::Value { from: self.at, quoted: None };
                }
                Expect::Value { from, .. } => {
                    let Some(i) = rest.find('<') else {
                        self.at = self.text.len();
                        break;
                    };
                    self.at += i;
                    let rest = &self.text[self.at..];
                    if rest.starts_with(PARAMETER_END) {
                        self.expect = Expect::After { from, close: self.at };
                        self.at += PARAMETER_END.len();
                    } else if PARAMETER_END.starts_with(rest) {
                        break;
                    } else {
                        self.at += 1;
                    }
                }
                Expect::After { from, close } => {
                    // The white space is passed once, however much of it there is.
                    self.at = self.text.len() - rest.trim_start().len();
                    let rest = &self.text[self.at..];
                    // A call that begins here also ends the value: the call around it was never closed.
                    if rest.starts_with(PARAMETER) || rest.starts_with(INVOKE_END) || rest.starts_with(INVOKE) {
                        self.add_parameter(from, close);
                        self.expect = Expect::Parameter;
                    } else if PARAMETER.starts_with(rest) || INVOKE_END.starts_with(rest) || INVOKE.starts_with(rest) {
                        break;
                    } else {
                        self.expect = Expect::Value { from, quoted: Some(close) };
                    }
                }
            }
        }
    }

    /// The current parameter's value is the text from `from` to `to`. A repeated name keeps its first value.
    fn add_parameter(&mut self, from: usize, to: usize) {
        if self.seen.insert(self.key.clone()) {
            self.parameters.push((self.key.clone(), self.text[from..to].to_string()));
        }
    }

    /// The open call as it stands. A value without a proper end stops at its last `</atem:parameter>`; without one it is
    /// lost, as in Qwen's parser.
    fn take_call(&mut self, tools: &[Value], cut: bool) -> ParsedCall {
        match self.expect {
            Expect::After { from, close } | Expect::Value { from, quoted: Some(close) } => self.add_parameter(from, close),
            _ => {}
        }
        self.seen.clear();
        let name = tool_name(tools, &self.name);
        let parameters = std::mem::take(&mut self.parameters);
        let members = match tool_properties(tools, &name) {
            Some((root, properties)) => {
                let length = parameters.iter().map(|(_, text)| text.len()).sum();
                by_schema(&name, length, |once| parameters.iter().map(|(key, text)| (key.clone(), typed(properties.get(key), root, text, once))).collect())
            }
            None => parameters.into_iter().map(|(key, text)| (key, Py::Str(text))).collect(),
        };
        ParsedCall { arguments: Py::Dict(members).dumps(), name, cut }
    }
}

/// Decodes the entities of a name in an attribute, once.
fn unescape(text: &str) -> String {
    const ENTITIES: [(&str, char); 7] =
        [("&amp;", '&'), ("&lt;", '<'), ("&gt;", '>'), ("&quot;", '"'), ("&#x27;", '\''), ("&#39;", '\''), ("&apos;", '\'')];
    let mut out = String::new();
    let mut rest = text;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let (c, len) = ENTITIES.iter().find(|(e, _)| rest.starts_with(e)).map_or(('&', 1), |&(e, c)| (c, e.len()));
        out.push(c);
        rest = &rest[len..];
    }
    out.push_str(rest);
    out
}

/// The tool that a written name stands for. The model also writes `NAME.something` for a tool `NAME`.
fn tool_name(tools: &[Value], written: &str) -> String {
    let names: Vec<&str> = tools.iter().filter_map(|t| t.get("function")?.get("name")?.as_str()).collect();
    if let Some((head, tail)) = written.split_once('.') {
        let longer = || names.iter().any(|n| n.strip_prefix(head).is_some_and(|r| r.starts_with('.')));
        if !names.contains(&written) && names.contains(&head) && (tail == head || !longer()) {
            return head.to_string();
        }
    }
    written.to_string()
}

/// A parameter's text as a value ([`read_text`]). A schema that allows any text keeps it, but `null` where it names null
/// too: the chat template writes a string and null alike. A schema without strings reads the text as JSON, and keeps it
/// when that fails. With `once` the kinds alone give the type, without a look at listed values.
fn typed(schema: Option<&Value>, root: &Value, text: &str, once: Option<&KindsOnce>) -> Py {
    let null = |text: &str, kinds: u8| (text == "null" && kinds & NULL != 0).then_some(Py::Null);
    let value = schema.and_then(|schema| {
        let kinds = once.map_or_else(|| allowed_kinds(schema, root), |o| o.of(schema, root));
        if kinds & STRING == 0 {
            return pyjson::loads(text).filter(Py::is_finite);
        }
        if once.is_some() { null(text, kinds) } else { read_text(text, schema, root, null) }
    });
    value.unwrap_or_else(|| Py::Str(text.to_string()))
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const TEXT: u32 = 0;
    const START: u32 = 1;
    const MESSAGE: u32 = 2;
    const EOM: u32 = 3;
    const EOT: u32 = 4;
    const END: u32 = 5;
    const OTHER: u32 = 6;

    const SPELLED: [(&str, u32); 5] =
        [("<|start|>", START), ("<|message|>", MESSAGE), ("<|eom|>", EOM), ("<|eot|>", EOT), ("<|end_of_text|>", END)];

    fn grammar() -> MuseGrammar {
        MuseGrammar::from_ids([START, MESSAGE, EOM, EOT, END], [START, MESSAGE, EOM, EOT, END, OTHER])
    }

    /// Cuts a sample into tokens: each protocol spelling is one token with its id, the rest is text.
    fn tokens(mut sample: &str) -> Vec<(u32, &str)> {
        let mut out = Vec::new();
        while let Some((at, spelling, id)) =
            SPELLED.iter().filter_map(|&(s, id)| sample.find(s).map(|at| (at, s, id))).min_by_key(|t| t.0)
        {
            if at > 0 {
                out.push((TEXT, &sample[..at]));
            }
            out.push((id, spelling));
            sample = &sample[at + spelling.len()..];
        }
        if !sample.is_empty() {
            out.push((TEXT, sample));
        }
        out
    }

    /// The result and `in_call` after `finish`; the joined deltas must equal the result.
    fn run(opt: &ParseOptions, tokens: &[(u32, &str)]) -> (Parsed, bool) {
        let g = grammar();
        let mut sp = StreamParser::new(opt.clone());
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        let mut take = |d: Delta| {
            reasoning.push_str(d.reasoning.as_deref().unwrap_or(""));
            content.push_str(d.content.as_deref().unwrap_or(""));
            calls.extend(d.tool_calls);
        };
        for &(id, text) in tokens {
            take(sp.push_token(&g, id, text));
        }
        take(sp.finish(&g, ""));
        let r = sp.result();
        assert_eq!(reasoning, r.reasoning.as_deref().unwrap_or(""), "{tokens:?}");
        assert_eq!(content, r.content.as_deref().unwrap_or(""), "{tokens:?}");
        assert_eq!(calls, r.tool_calls.clone().unwrap_or_default(), "{tokens:?}");
        (r, sp.in_call())
    }

    /// Wants one result from the unsplit sample, from every split of a text in two, and from one character per token.
    fn every_split(opt: &ParseOptions, sample: &str) -> (Parsed, bool) {
        let whole = tokens(sample);
        let want = run(opt, &whole);
        let mut fine = Vec::new();
        for (i, &(id, text)) in whole.iter().enumerate() {
            if id != TEXT {
                fine.push((id, text));
                continue;
            }
            for (k, c) in text.char_indices() {
                fine.push((TEXT, &text[k..k + c.len_utf8()]));
                let mut two = whole.clone();
                two.splice(i..=i, [(TEXT, &text[..k]), (TEXT, &text[k..])]);
                assert_eq!(run(opt, &two), want, "{sample:?}: token {i} split at byte {k}");
            }
        }
        assert_eq!(run(opt, &fine), want, "{sample:?}: one character at a time");
        want
    }

    fn answer(reasoning: &str, content: &str, calls: &[(&str, &str)]) -> Parsed {
        let some = |s: &str| (!s.is_empty()).then(|| s.to_string());
        let calls: Vec<ParsedCall> =
            calls.iter().map(|&(name, arguments)| ParsedCall { name: name.into(), arguments: arguments.into(), cut: false }).collect();
        Parsed { reasoning: some(reasoning), content: some(content), tool_calls: (!calls.is_empty()).then_some(calls) }
    }

    fn tool(name: &str, properties: Value) -> Value {
        json!({"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": properties}}})
    }

    fn options() -> ParseOptions {
        let tools = vec![
            tool("get_weather", json!({"city": {"type": "string"}, "days": {"type": "integer"}})),
            tool("Bash", json!({})),
            tool("files", json!({})),
            tool("files.read", json!({})),
        ];
        ParseOptions { tools, ..Default::default() }
    }

    /// A call block as the template writes it.
    fn block(name: &str, parameters: &[(&str, &str)]) -> String {
        let parameters: String =
            parameters.iter().map(|(k, v)| format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n")).collect();
        format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n{parameters}</atem:invoke>\n</atem:function_calls>")
    }

    /// The last message of a turn: one call.
    fn call(name: &str, parameters: &[(&str, &str)]) -> String {
        format!(" to={name}<|message|>{}<|eot|>", block(name, parameters))
    }

    fn full_answer() -> String {
        format!(
            " to=self<|message|>think<|eom|><|start|>assistant to=commentary<|message|>I will look.<|eom|><|start|>assistant{}",
            call("get_weather", &[("city", "Rome"), ("days", "3")])
        )
    }

    #[test]
    fn a_tool_call_answer_as_the_template_writes_it() {
        let want = answer("think", "I will look.", &[("get_weather", r#"{"city": "Rome", "days": 3}"#)]);
        assert_eq!(every_split(&options(), &full_answer()), (want, false));
    }

    #[test]
    fn the_recipient_decides_the_output() {
        let sample = "<|message|>r1<|eom|><|start|>assistant<|message|>r2<|eom|><|start|>assistant to=self<|message|>r3<|eom|>\
                      <|start|>assistant to=commentary<|message|>c<|eom|><|start|>assistant to=developer<|message|>d<|eom|>\
                      <|start|>assistant to=user<|message|>u<|eot|>";
        assert_eq!(every_split(&options(), sample), (answer("r1r2r3", "cu", &[]), false));
    }

    #[test]
    fn another_role_and_the_end_tokens_end_the_answer() {
        for (sample, want) in [
            (" to=user<|message|>a<|eom|><|start|>user<|message|>b<|eot|>", answer("", "a", &[])),
            (
                " to=self<|message|>r<|eom|><|start|>tool get_weather<|message|>x<|eom|><|start|>assistant to=user<|message|>y",
                answer("r", "", &[]),
            ),
            (" to=user<|message|>a<|eot|>b<|start|>assistant to=user<|message|>c", answer("", "a", &[])),
            (" to=user<|message|>a<|end_of_text|>b", answer("", "a", &[])),
        ] {
            assert_eq!(every_split(&options(), sample), (want, false), "{sample:?}");
        }
    }

    #[test]
    fn an_answer_without_a_header_is_content() {
        for text in ["Hello there.", "to the point ", "assistants help", "Grüße 🙂", ""] {
            assert_eq!(every_split(&options(), text), (answer("", text, &[]), false), "{text:?}");
        }
        // Text that can still be the first header: the answer with an end token, a cut header without one.
        for text in ["to", "assistant", " to=user", "assistant to=self", "\n\n"] {
            for end in ["<|eot|>", "<|eom|>", "<|end_of_text|>"] {
                assert_eq!(every_split(&options(), &format!("{text}{end}")).0, answer("", text, &[]), "{text:?} {end}");
            }
            assert_eq!(every_split(&options(), text), (answer("", "", &[]), false), "{text:?}");
        }
        // The longest first header that is waited for; one byte more is content.
        let long = |n: usize| format!("to={}", "a".repeat(n - 3));
        assert_eq!(every_split(&options(), &long(LONGEST_HEADER)), (answer("", "", &[]), false));
        assert_eq!(every_split(&options(), &long(LONGEST_HEADER + 1)), (answer("", &long(LONGEST_HEADER + 1), &[]), false));
        // A whole header may name anything, with white space at the name and in it.
        assert_eq!(every_split(&options(), "assistant to= user \n<|message|>hi<|eot|>").0, answer("", "hi", &[]));
        let spaced = [("my tool", "{\"a\": \"1\"}")];
        assert_eq!(every_split(&options(), &call("my tool", &[("a", "1")])).0, answer("", "", &spaced));
        // White space in the name: the end shows that it is no header.
        for text in ["to=1\nhello world", " to=x and more", "assistant to=5 apples", "to=1\nhello", "assistant to=5 or", "to= 1 2"] {
            assert_eq!(every_split(&options(), text), (answer("", text, &[]), false), "{text:?}");
            for end in ["<|eot|>", "<|eom|>", "<|end_of_text|>"] {
                assert_eq!(every_split(&options(), &format!("{text}{end}")).0, answer("", text, &[]), "{text:?} {end}");
            }
        }
        // It is one if the request offers a tool whose name begins so, and with its token it always is.
        let spaced = ParseOptions { tools: vec![tool("get weather now", json!({}))], ..ParseOptions::default() };
        for text in [" to=get weather now", " to=get weather", " to=get "] {
            assert_eq!(every_split(&spaced, text), (answer("", "", &[]), false), "{text:?}");
        }
        assert_eq!(every_split(&spaced, " to=get rain"), (answer("", " to=get rain", &[]), false));
        // It is given out as it arrives.
        let mut sp = StreamParser::new(options());
        assert_eq!(sp.push_token(&grammar(), TEXT, "Hel").content.as_deref(), Some("Hel"));
    }

    #[test]
    fn a_stop_string_makes_a_held_first_header_content() {
        let g = grammar();
        // The first header still waited for: the delta carries it, as a streamed reply needs.
        let mut sp = StreamParser::new(options());
        assert_eq!(sp.push_token(&g, TEXT, "to"), Delta::default());
        assert_eq!(sp.push_token(&g, STOP_MATCHED, "").content.as_deref(), Some("to"));
        assert_eq!(sp.finish(&g, ""), Delta::default());
        assert_eq!(sp.result(), answer("", "to", &[]));
        // A later message's header is left alone.
        let mut sp = StreamParser::new(options());
        for (id, text) in [(TEXT, " to=self"), (MESSAGE, ""), (TEXT, "r"), (EOM, ""), (START, ""), (TEXT, "assistant to=us"), (STOP_MATCHED, "")] {
            sp.push_token(&g, id, text);
        }
        sp.finish(&g, "");
        assert_eq!(sp.result(), answer("r", "", &[]));
    }

    #[test]
    fn a_header_inside_a_body_starts_a_message() {
        let sample = format!("Let me look.{}", call("get_weather", &[("city", "Rome")]));
        let want = answer("", "Let me look.", &[("get_weather", r#"{"city": "Rome"}"#)]);
        assert_eq!(every_split(&options(), &sample), (want, false));
        let sample = " to=self<|message|>hm to=user<|message|>yes<|eot|>";
        assert_eq!(every_split(&options(), sample), (answer("hm", "yes", &[]), false));
        // Without the token it is text.
        let sample = " to=user<|message|>set to=5 now  to to=<|eot|>";
        assert_eq!(every_split(&options(), sample), (answer("", "set to=5 now  to to=", &[]), false));
    }

    #[test]
    fn a_name_with_a_dot() {
        for (written, name) in [
            ("get_weather", "get_weather"),
            ("Bash.Bash", "Bash"),
            ("Bash.run", "Bash"),
            ("files.files", "files"),
            ("files.read", "files.read"),
            ("files.write", "files.write"),
            ("Nope.Nope", "Nope.Nope"),
        ] {
            assert_eq!(every_split(&options(), &call(written, &[])).0, answer("", "", &[(name, "{}")]), "{written}");
        }
    }

    #[test]
    fn values_take_their_type_from_the_schema() {
        let properties = json!({
            "s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"}, "b": {"type": "boolean"},
            "z": {"type": "null"}, "l": {"type": "array"}, "o": {"type": "object"}, "si": {"type": ["integer", "string"]},
            "bad": {"type": "integer"}, "sz": {"type": ["string", "null"]}, "zero": {"type": ["integer", "string"]},
            "one": {"enum": ["1", 2]}, "two": {"enum": ["1", 2]},
        });
        let opt = ParseOptions { tools: vec![tool("t", properties)], ..Default::default() };
        let parameters = [
            ("s", "5"), ("i", "5"), ("n", "3.0"), ("b", "true"), ("z", "null"), ("l", "[1, \"a\"]"), ("o", "{\"k\":1}"),
            ("si", "7"), ("bad", "seven"), ("x", "1"), ("sz", "null"), ("zero", "007"), ("one", "1"), ("two", "2"),
        ];
        let want = r#"{"s": "5", "i": 5, "n": 3.0, "b": true, "z": null, "l": [1, "a"], "o": {"k": 1}, "si": "7", "bad": "seven", "x": "1", "sz": null, "zero": "007", "one": "1", "two": 2}"#;
        assert_eq!(every_split(&opt, &call("t", &parameters)).0, answer("", "", &[("t", want)]));
    }

    /// Only the exact text `null` is null beside a string, and only where the schema allows null.
    #[test]
    fn null_beside_a_string_is_null_and_nothing_else_is_read() {
        let either = json!({"type": ["string", "null"]});
        let properties = json!({
            "a": either, "b": either, "c": either, "d": either, "e": {"anyOf": [{"$ref": "#/$defs/Color"}, {"type": "null"}]}, "f": {"type": "string"},
            "g": {"type": ["integer", "string", "null"]}, "h": {"type": ["integer", "string", "null"]}, "i": {"type": ["boolean", "string", "null"]},
        });
        let mut t = tool("t", properties);
        t["function"]["parameters"]["$defs"] = json!({"Color": {"type": "string", "enum": ["red"]}});
        let opt = ParseOptions { tools: vec![t], ..Default::default() };
        let parameters = [("a", "null"), ("b", "NULL"), ("c", " null"), ("d", "None"), ("e", "null"), ("f", "null"), ("g", "7"), ("h", "007"), ("i", "true")];
        let want = r#"{"a": null, "b": "NULL", "c": " null", "d": "None", "e": null, "f": "null", "g": "7", "h": "007", "i": "true"}"#;
        assert_eq!(every_split(&opt, &call("t", &parameters)).0, answer("", "", &[("t", want)]));
    }

    /// A schema that names no type allows null and does not name it: the word stays a text, as with the Qwen models.
    #[test]
    fn null_stays_a_text_where_the_schema_names_no_type() {
        let any = json!({"description": "x"});
        let properties = json!({
            "a": any, "b": {"$ref": "#/$defs/Any"}, "c": {"anyOf": [any, {"const": 1}]}, "d": {"anyOf": [{"type": "integer"}, any]},
            "e": {"type": "string", "nullable": true}, "f": {"allOf": [{"$ref": "#/$defs/Any"}], "nullable": true}, "g": {"type": ["string", "null"]},
        });
        let mut t = tool("t", properties);
        t["function"]["parameters"]["$defs"] = json!({"Any": any});
        let opt = ParseOptions { tools: vec![t], ..Default::default() };
        let want = r#"{"a": "null", "b": "null", "c": "null", "d": "null", "e": null, "f": null, "g": null}"#;
        assert_eq!(every_split(&opt, &call("t", &["a", "b", "c", "d", "e", "f", "g"].map(|k| (k, "null")))).0, answer("", "", &[("t", want)]));
    }

    #[test]
    fn values_are_not_trimmed_and_may_hold_the_close_tag() {
        for (value, json) in [
            (" \n a \n ", r#"{"city": " \n a \n "}"#),
            ("", r#"{"city": ""}"#),
            (
                "a</atem:parameter> b</atem:parameter>\n\n</atem:parameter>c",
                r#"{"city": "a</atem:parameter> b</atem:parameter>\n\n</atem:parameter>c"}"#,
            ),
        ] {
            let got = every_split(&options(), &call("get_weather", &[("city", value)]));
            assert_eq!(got, (answer("", "", &[("get_weather", json)]), false), "{value:?}");
        }
        let got = every_split(&options(), &call("get_weather", &[("city", "a"), ("city", "b")]));
        assert_eq!(got.0, answer("", "", &[("get_weather", r#"{"city": "a"}"#)]));
    }

    #[test]
    fn entities_in_names_are_decoded_once() {
        let sample = call("a&amp;quot;b", &[("&lt;k&gt;&#39;&#x27;&quot;&x", "&amp;")]);
        let want = answer("", "", &[("a&quot;b", r##"{"<k>''\"&x": "&amp;"}"##)]);
        assert_eq!(every_split(&options(), &sample).0, want);
    }

    #[test]
    fn several_calls() {
        let sample = format!(
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Rome</atem:parameter>\n</atem:invoke>\n<atem:invoke name=\"Bash\">\n</atem:invoke>\n\
             </atem:function_calls><|eom|><|start|>assistant{}",
            call("files", &[])
        );
        let want = answer("", "", &[("get_weather", r#"{"city": "Rome"}"#), ("Bash", "{}"), ("files", "{}")]);
        assert_eq!(every_split(&options(), &sample), (want, false));
    }

    #[test]
    fn a_call_that_was_never_closed_ends_where_the_next_one_begins() {
        let open = " to=get_weather<|message|><atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Rome</atem:parameter>\n";
        let sample = format!("{open}<atem:invoke name=\"Bash\">\n</atem:invoke><|eot|>");
        let mut want = answer("", "", &[("get_weather", r#"{"city": "Rome"}"#), ("Bash", "{}")]);
        if let Some(list) = &mut want.tool_calls {
            list[0].cut = true;
        }
        assert_eq!(every_split(&options(), &sample), (want, false));
    }

    #[test]
    fn a_complete_message_without_a_readable_call_is_content() {
        let open = " to=get_weather<|message|>no <atem:invoke name=\"get";
        let got = every_split(&options(), &format!("{open}<|eot|>"));
        assert_eq!(got, (answer("", "no <atem:invoke name=\"get", &[]), false));
        // The input ends inside it: a call without a complete name is dropped.
        assert_eq!(every_split(&options(), open), (answer("", "", &[]), true));
        let sample = " to=get_weather<|message|>no call<|eom|><|start|>assistant to=user<|message|>ok<|eot|>";
        assert_eq!(every_split(&options(), sample), (answer("", "no callok", &[]), false));
    }

    #[test]
    fn an_end_inside_a_call() {
        let head = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"";
        let city = r#"{"city": "Rome"}"#;
        let whole = [("get_weather", city)];
        let cases: Vec<(&str, &[(&str, &str)], bool)> = vec![
            ("", &[], true),
            ("get_wea", &[], true),
            ("get_weather\">\n", &[("get_weather", "{}")], true),
            ("get_weather\">\n<atem:parameter name=\"ci", &[("get_weather", "{}")], true),
            ("get_weather\">\n<atem:parameter name=\"city\">Ro", &[("get_weather", "{}")], true),
            ("get_weather\">\n<atem:parameter name=\"city\">Rome</atem:param", &[("get_weather", "{}")], true),
            ("get_weather\">\n<atem:parameter name=\"city\">Rome</atem:parameter>", &whole, true),
            ("get_weather\">\n<atem:parameter name=\"city\">Rome</atem:parameter>\n</atem:inv", &whole, true),
            (
                "get_weather\">\n<atem:parameter name=\"city\">a</atem:parameter> b</atem:parameter> c",
                &[("get_weather", r#"{"city": "a</atem:parameter> b"}"#)],
                true,
            ),
            ("get_weather\">\n<atem:parameter name=\"city\">Rome</atem:parameter>\n</atem:invoke>", &whole, false),
        ];
        for (tail, calls, cut) in cases {
            let mut want = answer("", "", calls);
            if let Some(list) = &mut want.tool_calls {
                list[0].cut = cut;
            }
            assert_eq!(every_split(&options(), &format!("{head}{tail}")), (want, cut), "{tail:?}");
        }
        // A message that a token ends inside a call gives a cut call too.
        let got = every_split(&options(), &format!("{head}Bash\"><|eot|>"));
        let mut want = answer("", "", &[("Bash", "{}")]);
        if let Some(list) = &mut want.tool_calls {
            list[0].cut = true;
        }
        assert_eq!(got, (want, true));
    }

    #[test]
    fn the_answer_can_end_anywhere() {
        let sample = full_answer();
        let whole = tokens(&sample);
        for (i, &(id, text)) in whole.iter().enumerate() {
            let ends: Vec<usize> = if id == TEXT { text.char_indices().map(|(k, _)| k).collect() } else { vec![0] };
            for k in ends {
                let mut part = whole[..i].to_vec();
                if id == TEXT {
                    part.push((TEXT, &text[..k]));
                }
                let (r, in_call) = run(&options(), &part);
                if let Some(calls) = r.tool_calls {
                    assert_eq!(calls[0].cut, in_call, "{part:?}");
                }
            }
        }
    }

    /// A list that is searched for each name needs about 5,000,000,000 comparisons here.
    #[test]
    fn a_call_with_very_many_parameters_is_read_in_linear_time() {
        const N: usize = 100_000;
        let g = grammar();
        let mut sp = StreamParser::new(options());
        let begin = std::time::Instant::now();
        for (id, text) in [(TEXT, " to=Bash"), (MESSAGE, ""), (TEXT, "<atem:invoke name=\"Bash\">")] {
            sp.push_token(&g, id, text);
        }
        for i in 0..N {
            sp.push_token(&g, TEXT, &format!("<atem:parameter name=\"a_long_common_beginning_{i:06}\">{i}</atem:parameter>"));
        }
        // A repeated name keeps its first value, and the next call knows none of the names.
        sp.push_token(&g, TEXT, "<atem:parameter name=\"a_long_common_beginning_000007\">other</atem:parameter></atem:invoke>");
        sp.push_token(&g, TEXT, "<atem:invoke name=\"Bash\"><atem:parameter name=\"a_long_common_beginning_000007\">new</atem:parameter></atem:invoke>");
        sp.push_token(&g, EOT, "");
        sp.finish(&g, "");
        let took = begin.elapsed();
        let calls = sp.result().tool_calls.unwrap();
        let first: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!((calls.len(), first.as_object().unwrap().len(), &first["a_long_common_beginning_000007"]), (2, N, &json!("7")));
        assert_eq!(calls[1].arguments, "{\"a_long_common_beginning_000007\": \"new\"}");
        println!("{N} parameters in {took:?}");
        assert!(took.as_secs_f64() < 5.0, "{N} parameters took {took:?}");
    }

    #[test]
    fn suppressed_calls_and_no_tools() {
        let parameters = [("city", "Rome")];
        let sample = format!(" to=commentary<|message|>a<|eom|><|start|>assistant{}", call("get_weather", &parameters));
        let opt = ParseOptions { suppress_tool_calls: true, ..options() };
        assert_eq!(every_split(&opt, &sample), (answer("", "a", &[]), false));
        let opt = ParseOptions { no_tools: true, ..Default::default() };
        let text = format!("a{}", block("get_weather", &parameters));
        assert_eq!(every_split(&opt, &sample), (answer("", &text, &[]), false));
    }

    #[test]
    fn the_state_is_told() {
        let g = grammar();
        let mut sp = StreamParser::new(options());
        for (id, text, state) in [
            (TEXT, " to=self", (false, false, false)),
            (MESSAGE, "", (true, false, false)),
            (EOM, "", (false, false, false)),
            (START, "", (false, false, false)),
            (TEXT, "assistant to=commentary", (false, false, false)),
            (MESSAGE, "", (false, false, false)),
            (EOM, "", (false, false, false)),
            (START, "", (false, false, false)),
            (TEXT, "assistant to=get_weather", (false, false, false)),
            (MESSAGE, "", (false, false, true)),
            (TEXT, "<atem:invoke name=\"get_weather\">", (false, false, true)),
            (TEXT, "</atem:invoke>", (false, false, false)),
            (EOM, "", (false, false, false)),
            (START, "", (false, false, false)),
            (TEXT, "assistant to=user", (false, false, false)),
            (MESSAGE, "", (false, true, false)),
        ] {
            sp.push_token(&g, id, text);
            assert_eq!((sp.in_reasoning(), sp.in_content(), sp.in_call()), state, "after {id} {text:?}");
        }
    }

    #[test]
    fn special_tokens_act_by_id() {
        let g = grammar();
        let mut sp = StreamParser::new(options());
        for (id, text) in [(TEXT, " to=user"), (MESSAGE, ""), (TEXT, "<|eot|>"), (OTHER, "<|patch|>"), (TEXT, ""), (TEXT, "<|start|>")] {
            sp.push_token(&g, id, text);
        }
        sp.finish(&g, "");
        assert_eq!(sp.result(), answer("", "<|eot|><|start|>", &[]));
    }

    #[test]
    fn cut_off_text_and_the_tail() {
        let g = grammar();
        let mut sp = StreamParser::new(options());
        sp.push_token(&g, TEXT, " to=user");
        sp.push_token(&g, MESSAGE, "");
        assert_eq!(sp.push_text(&g, "ab ").content.as_deref(), Some("ab"));
        assert_eq!(sp.finish(&g, "c").content.as_deref(), Some(" c"));
        assert_eq!(sp.push_text(&g, "more"), Delta::default());
        assert_eq!(sp.push_token(&g, TEXT, "more"), Delta::default());
        assert_eq!(sp.finish(&g, ""), Delta::default());
        assert_eq!(sp.result(), answer("", "ab c", &[]));
    }

    #[test]
    fn a_long_value_is_read_once() {
        let g = grammar();
        let mut sp = StreamParser::new(options());
        sp.push_token(&g, TEXT, " to=get_weather");
        sp.push_token(&g, MESSAGE, "");
        sp.push_text(&g, "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">");
        let started = std::time::Instant::now();
        for piece in ["x</atem:parameter>", " ", "\n", "<atem:"] {
            for _ in 0..100_000 {
                sp.push_token(&g, TEXT, piece);
            }
        }
        sp.push_text(&g, "</atem:parameter></atem:invoke>");
        assert_eq!(sp.finish(&g, "").tool_calls.len(), 1);
        assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
    }
}
