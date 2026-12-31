//! Python `json.dumps(obj, ensure_ascii=False)` and `float.__repr__` in Rust,
//! so text that Python-based tooling builds (the chat template's
//! `tojson`, tool-call arguments) comes out byte for byte the same.

use serde_json::Value;

/// `json.dumps(v, ensure_ascii=False)`: separators `", "` and `": "`, keys in
/// insertion order, only `"`, `\` and control characters escaped.
pub fn dumps(v: &Value) -> String {
    let mut s = String::new();
    write_value(&mut s, v);
    s
}

fn write_value(out: &mut String, v: &Value) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                out.push_str(&float_repr(n.as_f64().unwrap_or(f64::NAN)));
            }
        }
        Value::String(s) => write_str(out, s),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(out, x);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str(out, k);
                out.push_str(": ");
                write_value(out, x);
            }
            out.push('}');
        }
    }
}

pub fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `repr(float)`: the shortest round-trip digits, positional
/// notation for decimal exponents in [-4, 16), scientific otherwise
/// (`1e-05`, `1.5e+16`), and a trailing `.0` on integral values.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // Rust's `{:e}` gives the shortest round-trip digits: d.ddddde<exp>.
    let e = format!("{:e}", x);
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let sign = if neg { "-" } else { "" };
    if (-4..16).contains(&exp) {
        let n = digits.len() as i32;
        let point = exp + 1; // digits before the decimal point
        let s = if point <= 0 {
            format!("0.{}{}", "0".repeat((-point) as usize), digits)
        } else if point >= n {
            format!("{}{}.0", digits, "0".repeat((point - n) as usize))
        } else {
            format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
        };
        format!("{sign}{s}")
    } else {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
        format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// Python's `str.isspace()` for one character (str.strip's default set).
pub fn is_py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// Python's `str.strip()`.
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(is_py_space)
}

/// Python's `str.lstrip()`.
pub fn py_strip_start(s: &str) -> &str {
    s.trim_start_matches(is_py_space)
}

/// Python's `str.rstrip()`.
pub fn py_strip_end(s: &str) -> &str {
    s.trim_end_matches(is_py_space)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn floats_match_python_repr() {
        for (x, want) in [
            (0.1, "0.1"),
            (1e-5, "1e-05"),
            (1.5e16, "1.5e+16"),
            (1e16, "1e+16"),
            (123456789012345.6, "123456789012345.6"),
            (2.0, "2.0"),
            (-0.0001, "-0.0001"),
            (0.00001234, "1.234e-05"),
            (1e22, "1e+22"),
        ] {
            assert_eq!(float_repr(x), want, "{x}");
        }
    }

    #[test]
    fn dumps_matches_python() {
        let v = json!({"b": 1, "a": [true, null, "x\"y\n\u{1}é"], "c": 2.5});
        assert_eq!(dumps(&v), r#"{"b": 1, "a": [true, null, "x\"y\n\u0001é"], "c": 2.5}"#);
    }
}

/// A JSON value as Python's `json` module models it: integers of any size,
/// floats that may be non-finite, objects with insertion order where a
/// repeated key keeps its first position and its last value.
#[derive(Debug, Clone, PartialEq)]
pub enum Py {
    Null,
    Bool(bool),
    /// Decimal digits with an optional leading '-'.
    Int(String),
    Float(f64),
    Str(String),
    List(Vec<Py>),
    Dict(Vec<(String, Py)>),
}

impl Py {
    /// The object with these members as written: a repeated key keeps its first position and its last value. The time is
    /// linear in the number of members.
    fn dict(members: Vec<(String, Py)>) -> Py {
        // For each member, the position of the first one with its key.
        let (first, keys) = {
            let mut seen = std::collections::HashMap::with_capacity(members.len());
            let first: Vec<usize> = members.iter().enumerate().map(|(i, (k, _))| *seen.entry(k.as_str()).or_insert(i)).collect();
            (first, seen.len())
        };
        if keys == members.len() {
            return Py::Dict(members);
        }
        let mut place = vec![0; members.len()];
        let mut kept: Vec<(String, Py)> = Vec::with_capacity(keys);
        for (i, (k, v)) in members.into_iter().enumerate() {
            if first[i] == i {
                place[i] = kept.len();
                kept.push((k, v));
            } else {
                kept[place[first[i]]].1 = v;
            }
        }
        Py::Dict(kept)
    }

    /// No inf or nan anywhere, in nested lists and dicts included.
    pub fn is_finite(&self) -> bool {
        match self {
            Py::Float(f) => f.is_finite(),
            Py::List(a) => a.iter().all(Py::is_finite),
            Py::Dict(d) => d.iter().all(|(_, v)| v.is_finite()),
            _ => true,
        }
    }

    pub fn dumps(&self) -> String {
        let mut s = String::new();
        self.write(&mut s);
        s
    }

    fn write(&self, out: &mut String) {
        match self {
            Py::Null => out.push_str("null"),
            Py::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Py::Int(i) => out.push_str(i),
            Py::Float(f) => out.push_str(&float_repr(*f)),
            Py::Str(s) => write_str(out, s),
            Py::List(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    x.write(out);
                }
                out.push(']');
            }
            Py::Dict(d) => {
                out.push('{');
                for (i, (k, x)) in d.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_str(out, k);
                    out.push_str(": ");
                    x.write(out);
                }
                out.push('}');
            }
        }
    }

    pub fn from_json(v: &Value) -> Py {
        match v {
            Value::Null => Py::Null,
            Value::Bool(b) => Py::Bool(*b),
            Value::Number(n) => {
                if n.is_i64() || n.is_u64() {
                    Py::Int(n.to_string())
                } else {
                    Py::Float(n.as_f64().unwrap_or(f64::NAN))
                }
            }
            Value::String(s) => Py::Str(s.clone()),
            Value::Array(a) => Py::List(a.iter().map(Py::from_json).collect()),
            Value::Object(m) => Py::Dict(m.iter().map(|(k, v)| (k.clone(), Py::from_json(v))).collect()),
        }
    }
}

/// Python's `json.loads` (strict mode): `NaN`, `Infinity` and `-Infinity`
/// accepted, control characters inside strings rejected, trailing data
/// rejected. A lone surrogate escape becomes U+FFFD (Python would keep it).
/// Objects and arrays nested deeper than [`MAX_DEPTH`] are rejected, because
/// parsing, writing and dropping a value each recurse once a level.
pub fn loads(s: &str) -> Option<Py> {
    let b = s.as_bytes();
    let mut p = Parser {
        b,
        i: 0,
        depth: 0,
        #[cfg(test)]
        reference: false,
    };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i == b.len() { Some(v) } else { None }
}

/// The most objects and arrays inside each other that [`loads`] accepts. serde_json refuses a request body with this
/// many, so the limit acts only on JSON text inside a string and on what the model writes.
pub const MAX_DEPTH: usize = 128;

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    /// Objects and arrays open at `i`.
    depth: usize,
    /// Tests only: parse strings with the earlier character-by-character copy, as the reference for the
    /// semantic-equality tests.
    #[cfg(test)]
    reference: bool,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn lit(&mut self, l: &str) -> bool {
        if self.b[self.i..].starts_with(l.as_bytes()) {
            self.i += l.len();
            true
        } else {
            false
        }
    }
    fn value(&mut self) -> Option<Py> {
        let c = *self.b.get(self.i)?;
        match c {
            b'{' | b'[' => {
                if self.depth == MAX_DEPTH {
                    return None;
                }
                self.depth += 1;
                let v = if c == b'{' { self.object() } else { self.array() };
                self.depth -= 1;
                v
            }
            b'"' => self.string().map(Py::Str),
            b'n' if self.lit("null") => Some(Py::Null),
            b't' if self.lit("true") => Some(Py::Bool(true)),
            b'f' if self.lit("false") => Some(Py::Bool(false)),
            b'N' if self.lit("NaN") => Some(Py::Float(f64::NAN)),
            b'I' if self.lit("Infinity") => Some(Py::Float(f64::INFINITY)),
            b'-' if self.b[self.i..].starts_with(b"-Infinity") => {
                self.i += 9;
                Some(Py::Float(f64::NEG_INFINITY))
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => None,
        }
    }
    /// An object, with `i` at its `{`.
    fn object(&mut self) -> Option<Py> {
        self.i += 1;
        let mut d = Vec::new();
        self.ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Some(Py::Dict(d));
        }
        loop {
            self.ws();
            if self.b.get(self.i) != Some(&b'"') {
                return None;
            }
            let k = self.string()?;
            self.ws();
            if self.b.get(self.i) != Some(&b':') {
                return None;
            }
            self.i += 1;
            self.ws();
            let v = self.value()?;
            d.push((k, v));
            self.ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Some(Py::dict(d));
                }
                _ => return None,
            }
        }
    }
    /// An array, with `i` at its `[`.
    fn array(&mut self) -> Option<Py> {
        self.i += 1;
        let mut a = Vec::new();
        self.ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Some(Py::List(a));
        }
        loop {
            self.ws();
            a.push(self.value()?);
            self.ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Some(Py::List(a));
                }
                _ => return None,
            }
        }
    }
    fn number(&mut self) -> Option<Py> {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        let d0 = self.i;
        match self.b.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            _ => return None,
        }
        let int_end = self.i;
        let mut is_float = false;
        if self.b.get(self.i) == Some(&b'.') && matches!(self.b.get(self.i + 1), Some(b'0'..=b'9')) {
            is_float = true;
            self.i += 1;
            while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
            let save = self.i;
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                is_float = true;
                while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            } else {
                self.i = save;
            }
        }
        let t = std::str::from_utf8(&self.b[start..self.i]).ok()?;
        if is_float {
            Some(Py::Float(t.parse().ok()?))
        } else {
            let _ = (d0, int_end);
            Some(Py::Int(normalize_int(t)))
        }
    }
    fn string(&mut self) -> Option<String> {
        #[cfg(test)]
        if self.reference {
            return self.string_reference();
        }
        self.i += 1; // opening quote
        let mut out = String::new();
        loop {
            // A run of plain bytes, up to the next quote, backslash or control byte, in one copy (the old
            // per-character copy re-validated the rest of the buffer for every character, O(n^2) in the body). The
            // input is a &str and the three stop bytes are ASCII, so the run ends on a character boundary and the
            // check below validates each byte once.
            let start = self.i;
            while self.i < self.b.len() && !matches!(self.b[self.i], b'"' | b'\\' | 0x00..=0x1f) {
                self.i += 1;
            }
            if self.i > start {
                out.push_str(std::str::from_utf8(&self.b[start..self.i]).ok()?);
            }
            let c = *self.b.get(self.i)?;
            match c {
                b'"' => {
                    self.i += 1;
                    return Some(out);
                }
                b'\\' => {
                    let e = *self.b.get(self.i + 1)?;
                    self.i += 2;
                    self.escape(e, &mut out)?;
                }
                _ => return None, // a control byte
            }
        }
    }
    /// One escape after its backslash (`e`, already consumed): appended to `out`; None for an unknown escape.
    fn escape(&mut self, e: u8, out: &mut String) -> Option<()> {
        match e {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\u{08}'),
            b'f' => out.push('\u{0c}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                let hi = self.hex4()?;
                if (0xD800..0xDC00).contains(&hi) && self.b[self.i..].starts_with(b"\\u") {
                    let save = self.i;
                    self.i += 2;
                    let lo = self.hex4()?;
                    if (0xDC00..0xE000).contains(&lo) {
                        let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                        out.push(char::from_u32(cp)?);
                        return Some(());
                    }
                    self.i = save;
                }
                out.push(char::from_u32(hi).unwrap_or('\u{FFFD}'));
            }
            _ => return None,
        }
        Some(())
    }
    /// The earlier string parser, kept unchanged as the tests' reference.
    #[cfg(test)]
    fn string_reference(&mut self) -> Option<String> {
        self.i += 1; // opening quote
        let mut out = String::new();
        loop {
            let c = *self.b.get(self.i)?;
            match c {
                b'"' => {
                    self.i += 1;
                    return Some(out);
                }
                b'\\' => {
                    let e = *self.b.get(self.i + 1)?;
                    self.i += 2;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            if (0xD800..0xDC00).contains(&hi) && self.b[self.i..].starts_with(b"\\u") {
                                let save = self.i;
                                self.i += 2;
                                let lo = self.hex4()?;
                                if (0xDC00..0xE000).contains(&lo) {
                                    let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                    out.push(char::from_u32(cp)?);
                                    continue;
                                }
                                self.i = save;
                            }
                            out.push(char::from_u32(hi).unwrap_or('\u{FFFD}'));
                        }
                        _ => return None,
                    }
                }
                c if c < 0x20 => return None,
                _ => {
                    // copy one UTF-8 character
                    let s = std::str::from_utf8(&self.b[self.i..]).ok().or_else(|| {
                        // the slice may end mid-way through a later character; decode up to the next boundary
                        let mut end = self.i + 1;
                        while end < self.b.len() && (self.b[end] & 0xC0) == 0x80 {
                            end += 1;
                        }
                        std::str::from_utf8(&self.b[self.i..end]).ok()
                    })?;
                    let ch = s.chars().next()?;
                    out.push(ch);
                    self.i += ch.len_utf8();
                }
            }
        }
    }
    fn hex4(&mut self) -> Option<u32> {
        let h = std::str::from_utf8(self.b.get(self.i..self.i + 4)?).ok()?;
        let v = u32::from_str_radix(h, 16).ok()?;
        self.i += 4;
        Some(v)
    }
}

/// Canonical decimal form of a Python int literal (strips "+", leading zeros of "-0").
fn normalize_int(t: &str) -> String {
    let (neg, d) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let d = d.trim_start_matches('0');
    if d.is_empty() {
        "0".into()
    } else if neg {
        format!("-{d}")
    } else {
        d.into()
    }
}

/// Python `int(s)` for a str: surrounding whitespace, a sign, ASCII digits
/// with single underscores between digits. (Python also accepts other
/// Unicode decimal digits; those are not handled.)
pub fn py_int(s: &str) -> Option<String> {
    let t = py_strip(s);
    let (sign, body) = match t.as_bytes().first() {
        Some(b'+') => ("", &t[1..]),
        Some(b'-') => ("-", &t[1..]),
        _ => ("", t),
    };
    let digits = underscore_digits(body)?;
    Some(normalize_int(&format!("{sign}{digits}")))
}

fn underscore_digits(body: &str) -> Option<String> {
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") {
        return None;
    }
    if !body.bytes().all(|c| c.is_ascii_digit() || c == b'_') {
        return None;
    }
    Some(body.replace('_', ""))
}

/// Python `float(s)` for a str.
pub fn py_float(s: &str) -> Option<f64> {
    let t = py_strip(s);
    let lower = t.to_ascii_lowercase();
    let unsigned = lower.trim_start_matches(['+', '-']);
    if matches!(unsigned, "inf" | "infinity" | "nan") {
        let neg = lower.starts_with('-');
        let v = if unsigned == "nan" { f64::NAN } else { f64::INFINITY };
        return Some(if neg { -v } else { v });
    }
    // Underscores are allowed only between digits.
    let b = t.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' {
            let ok = i > 0 && i + 1 < b.len() && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit();
            if !ok {
                return None;
            }
        }
    }
    let cleaned = t.replace('_', "");
    if cleaned.is_empty() || !cleaned.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'+' | b'-' | b'.' | b'e' | b'E')) {
        return None;
    }
    cleaned.parse::<f64>().ok()
}

#[cfg(test)]
mod py_tests {
    use super::*;

    #[test]
    fn loads_keeps_python_semantics() {
        let v = loads(r#" {"a": 1, "b": [1.5, NaN], "a": 2, "big": 123456789012345678901234567890} "#).unwrap();
        assert_eq!(v.dumps(), r#"{"a": 2, "b": [1.5, NaN], "big": 123456789012345678901234567890}"#);
        assert!(!v.is_finite());
        assert!(loads("{\"a\": \"x\ny\"}").is_none());
        assert!(loads("[1] x").is_none());
        assert_eq!(loads(r#""😀""#).unwrap(), Py::Str("😀".into()));
    }

    /// [`MAX_DEPTH`] levels parse, are written and dropped; one more is refused, and so is any larger number, with and
    /// without the closing half. The small stack is that of a thread with little room left.
    #[test]
    fn deep_nesting_is_refused() {
        let run = || {
            for (open, close) in [("[", "]"), ("{\"a\": ", "}")] {
                let nested = |n: usize| format!("{}1{}", open.repeat(n), close.repeat(n));
                let at_limit = loads(&nested(MAX_DEPTH)).expect("the limit itself is accepted");
                assert_eq!(at_limit.dumps(), nested(MAX_DEPTH));
                assert!(at_limit.is_finite());
                drop(at_limit);
                for n in [MAX_DEPTH + 1, 100_000] {
                    assert_eq!(loads(&nested(n)), None, "{n} levels of {open}");
                    assert_eq!(loads(&open.repeat(n)), None, "{n} levels of {open}, not closed");
                }
            }
            // The limit counts levels, not values: many values beside each other are fine.
            assert!(loads(&format!("[{}[]]", "[[]], ".repeat(1000))).is_some());
        };
        std::thread::Builder::new().stack_size(512 * 1024).spawn(run).expect("a thread").join().expect("no failure");
    }

    /// loads with the earlier string parser (Parser::string_reference).
    fn loads_reference(s: &str) -> Option<Py> {
        let b = s.as_bytes();
        let mut p = Parser { b, i: 0, depth: 0, reference: true };
        p.ws();
        let v = p.value()?;
        p.ws();
        if p.i == b.len() { Some(v) } else { None }
    }

    /// The run copy gives what the old per-character copy gave, accepted or refused, on every case below.
    /// (loads takes a &str, so its input is always valid UTF-8: qwen4_prompt's from_utf8 refuses an invalid body
    /// before loads sees it, and falls back to the parsed Value.)
    #[test]
    fn run_copy_matches_the_reference_parser() {
        let deep = format!("{}\"x\"{}", "[".repeat(200), "]".repeat(200));
        let cases: Vec<String> = [
            r#""""#, r#""plain ascii""#, r#""é ü ß 中文 😀 🇩🇪""#, r#""mixed é then \n then 😀 then \"q\"""#,
            r#""\" \\ \/ \b \f \n \r \t""#, r#""\u0041\u00e9\u4e2d""#, r#""\ud83d\ude00""#, r#""lone high \ud83d end""#,
            r#""lone low \ude00 end""#, r#""high then non-low \ud83d\u0041""#, r#""high at end \ud83d""#, r#""\u0000 nul""#,
            r#""bad escape \x""#, r#""bad hex \u12g4""#, r#""short hex \u12""#, "\"raw control \u{1} byte\"", "\"raw tab \t\"",
            "\"raw newline \n\"", "\"del \u{7f} ok\"", r#""unterminated"#, r#""ends in backslash \"#, r#""é"#,
            r#"{"k\u00e9y": ["a", "b\"c", {"d": "😀\n"}], "k": "v"}"#, r#"{"a": "x", "a": "y"}"#, r#"["a" "b"]"#,
        ]
        .iter()
        .map(|s| s.to_string())
        .chain([deep])
        .collect();
        for c in &cases {
            assert_eq!(loads(c), loads_reference(c), "case {c:?}");
        }
        assert_eq!(loads(r#""\ud83d\ude00 é""#), Some(Py::Str("😀 é".into())));
        assert_eq!(loads("\"a\u{1}b\""), None);
    }

    /// Linear-time parse: parse time grows linearly with the body (the old copy was quadratic). Best of 3
    /// per size; a body 4x larger must parse within 6x the time.
    #[test]
    fn parse_time_is_linear_in_the_body() {
        let body = |lines: usize| -> String {
            let text: String = (0..lines).map(|i| format!("Entry {i:06}: é 中 value {:05} on this line.\n", (i * 7919) % 100003)).collect();
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": text}]}).to_string()
        };
        let time = |s: &str| -> f64 {
            let t = std::time::Instant::now();
            assert!(loads(s).is_some());
            t.elapsed().as_secs_f64()
        };
        let (small, large) = (body(4000), body(16000));
        // The two take turns and the best of 7 runs counts: other work on the machine does not decide the result.
        let (mut ts, mut tl) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..7 {
            ts = ts.min(time(&small));
            tl = tl.min(time(&large));
        }
        assert!(tl <= 6.0 * ts.max(1e-4), "{} bytes {ts:.4} s, {} bytes {tl:.4} s: {:.1}x for a 4x body", small.len(), large.len(), tl / ts.max(1e-4));
    }

    /// One object with 40,000 keys, all different or all repeated, parses within 12 times the time of the same members in
    /// objects of 8 keys (comparing each key with all earlier ones takes hundreds of times). Equal sizes keep the memory
    /// caches out of the ratio; the two take turns, and the best of 5 runs counts, so that other work on the machine
    /// does not decide the result.
    #[test]
    fn parse_time_is_linear_in_the_keys() {
        const KEYS: usize = 40_000;
        for different in [true, false] {
            let members: Vec<String> = (0..KEYS).map(|i| format!("\"k{}\": {i}", if different { i } else { i % (KEYS / 2) })).collect();
            let one = format!("{{{}}}", members.join(", "));
            let many = format!("[{}]", members.chunks(8).map(|c| format!("{{{}}}", c.join(", "))).collect::<Vec<_>>().join(", "));
            let time = |s: &str| -> f64 {
                let t = std::time::Instant::now();
                assert!(loads(s).is_some());
                t.elapsed().as_secs_f64()
            };
            let (mut t1, mut tn) = (f64::INFINITY, f64::INFINITY);
            for _ in 0..5 {
                (t1, tn) = (t1.min(time(&one)), tn.min(time(&many)));
            }
            println!("different {different}: one object {t1:.4} s, objects of 8 keys {tn:.4} s, ratio {:.1}", t1 / tn);
            assert!(t1 <= 12.0 * tn, "different {different}: one object {t1:.4} s, objects of 8 keys {tn:.4} s");
        }
    }

    /// A repeated key keeps its first position and its last value, in small and in large objects.
    #[test]
    fn repeated_keys_keep_the_first_position_and_the_last_value() {
        assert_eq!(loads(r#"{"a": 1, "b": 2, "a": 3, "c": 4, "b": 5, "a": 6}"#).unwrap().dumps(), r#"{"a": 6, "b": 5, "c": 4}"#);
        let members: Vec<String> = (0..900).map(|i| format!("\"k{}\": {i}", i % 300)).collect();
        let want: Vec<String> = (0..300).map(|i| format!("\"k{i}\": {}", i + 600)).collect();
        assert_eq!(loads(&format!("{{{}}}", members.join(", "))).unwrap().dumps(), format!("{{{}}}", want.join(", ")));
    }

    /// Random JSON through serde_json's writer, and through a writer that escapes every non-ASCII
    /// character as \uXXXX (surrogate pairs above U+FFFF), parses to the same value as Py::from_json of the
    /// source, and the same as the reference parser.
    #[test]
    fn random_json_matches_serde_json() {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        const CH: &[char] = &['a', 'Z', '0', ' ', '"', '\\', '/', '\n', '\t', '\u{1}', '\u{1f}', '\u{7f}', 'é', 'ß', '中', '😀', '\u{10ffff}', '\u{fffd}'];
        fn rand_value(r: &mut dyn FnMut(u64) -> u64, depth: u32) -> serde_json::Value {
            use serde_json::Value as V;
            let s = |r: &mut dyn FnMut(u64) -> u64| -> String { (0..r(40)).map(|_| CH[r(CH.len() as u64) as usize]).collect() };
            match if depth == 0 { r(4) } else { r(6) } {
                0 => V::Null,
                1 => V::Bool(r(2) == 1),
                2 => V::from(r(1_000_000) as i64 - 500_000),
                3 => V::String(s(r)),
                4 => V::Array((0..r(5)).map(|_| rand_value(r, depth - 1)).collect()),
                _ => V::Object((0..r(5)).map(|_| (s(r), rand_value(r, depth - 1))).collect()),
            }
        }
        fn ascii_escaped(s: &str) -> String {
            let mut o = String::new();
            for ch in s.chars() {
                if ch.is_ascii() {
                    o.push(ch);
                } else {
                    let mut u = [0u16; 2];
                    for w in ch.encode_utf16(&mut u) {
                        o.push_str(&format!("\\u{w:04x}"));
                    }
                }
            }
            o
        }
        for i in 0..400 {
            let v = rand_value(&mut rnd, 4);
            let want = Py::from_json(&v);
            let text = serde_json::to_string(&v).unwrap();
            let esc = ascii_escaped(&text);
            for t in [&text, &esc] {
                assert_eq!(loads(t).as_ref(), Some(&want), "case {i}: {t}");
                assert_eq!(loads(t), loads_reference(t), "case {i}: {t}");
            }
        }
    }

    #[test]
    fn int_and_float_parsing() {
        assert_eq!(py_int(" 1_000 "), Some("1000".into()));
        assert_eq!(py_int("+007"), Some("7".into()));
        assert_eq!(py_int("1.0"), None);
        assert_eq!(py_float("1e3"), Some(1000.0));
        assert_eq!(py_float(" .5"), Some(0.5));
        assert!(py_float("inf").unwrap().is_infinite());
        assert_eq!(py_float("1__0"), None);
    }
}
