//! Stop strings over streamed (token id, text) pieces.
//!
//! Text that could still turn into a stop string is held back; when a stop
//! string completes, everything before it is released and the rest dropped
//! (the stop string itself is not part of the output). A piece cut by the stop
//! string is released as plain text (its token id no longer applies).
//!
//! After thinking, the model writes a blank line before the answer. A stop
//! string of blanks only (`"\n"`, `"\n\n"`) does not count there: it would end
//! every reply before its first character. From the answer's first character on
//! it counts as always. A stop string that also holds text (`"\n\nUser:"`)
//! counts from the first blank on, since a match of it holds answer text.
//!
//! The end token and the call markers are single tokens whose text is their
//! spelling. A stop string can hold a marker whole (`"</tool_call>"`), but a
//! match does not begin or end inside one: `">"` does not end every reply at
//! `<|im_end|>`.

#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    /// The token id, or `None` for text cut from a token by a stop string.
    pub id: Option<u32>,
    pub text: String,
}

pub struct StopFilter {
    /// Each stop string, and whether it is made of blanks only.
    stops: Vec<(String, bool)>,
    held: Vec<Piece>,
    /// For each held piece: it is a marker, which a match holds whole or not at all.
    markers: Vec<bool>,
    /// The output follows thinking, and nothing but blanks has been released.
    lead: bool,
    /// Matched stop string, once found.
    pub matched: Option<String>,
}

fn is_blank(s: &str) -> bool {
    s.chars().all(char::is_whitespace)
}

impl StopFilter {
    /// `after_thinking`: the pieces follow the model's thinking, so blanks before the first character are not the answer.
    pub fn new(stops: Vec<String>, after_thinking: bool) -> Self {
        let stops = stops.into_iter().filter(|s| !s.is_empty()).map(|s| (is_blank(&s), s)).map(|(b, s)| (s, b)).collect();
        Self { stops, held: Vec::new(), markers: Vec::new(), lead: after_thinking, matched: None }
    }

    /// Releases a piece without looking for a stop string in it (before `min_tokens`).
    pub fn pass(&mut self, p: Piece) -> Vec<Piece> {
        self.lead &= is_blank(&p.text);
        vec![p]
    }

    /// Adds a piece; returns the pieces that are now safe to release. `marker`: its text is the spelling of a marker token.
    pub fn push(&mut self, p: Piece, marker: bool) -> Vec<Piece> {
        if self.matched.is_some() {
            return Vec::new();
        }
        if self.stops.is_empty() {
            return vec![p];
        }
        self.held.push(p);
        self.markers.push(marker);
        let text: String = self.held.iter().map(|p| p.text.as_str()).collect();
        // The bytes of `text` at which no match begins or ends: those inside a marker.
        let mut inside: Vec<std::ops::Range<usize>> = Vec::new();
        let mut at = 0;
        for (p, m) in self.held.iter().zip(&self.markers) {
            if *m {
                inside.push(at + 1..at + p.text.len());
            }
            at += p.text.len();
        }
        let cuts = |i: usize| inside.iter().any(|r| r.contains(&i));
        // Where the answer starts: a stop string of blanks only counts from there on.
        let answer = if self.lead { text.find(|c: char| !c.is_whitespace()).unwrap_or(text.len()) } else { 0 };
        let from = |blank: bool| if blank { answer } else { 0 };
        // A complete stop string: release what precedes the earliest one.
        let find = |s: &str, from: usize| (from..text.len()).find(|&i| text.is_char_boundary(i) && text[i..].starts_with(s) && !cuts(i) && !cuts(i + s.len()));
        let first = self.stops.iter().filter_map(|(s, b)| find(s, from(*b)).map(|i| (i, s))).min_by_key(|(i, _)| *i);
        if let Some((pos, s)) = first {
            self.matched = Some(s.clone());
            return self.cut(pos);
        }
        // Hold the longest suffix that is a prefix of some stop string.
        let mut keep_from = text.len();
        for (s, b) in &self.stops {
            for k in (1..s.len().min(text.len() - from(*b) + 1)).rev() {
                if s.is_char_boundary(k) && text.ends_with(&s[..k]) && !cuts(text.len() - k) {
                    keep_from = keep_from.min(text.len() - k);
                    break;
                }
            }
        }
        // Release whole pieces that end at or before keep_from.
        let mut out = Vec::new();
        let mut acc = 0;
        while let Some(p) = self.held.first() {
            if acc + p.text.len() <= keep_from {
                acc += p.text.len();
                self.lead &= is_blank(&p.text);
                out.push(self.held.remove(0));
                self.markers.remove(0);
            } else {
                break;
            }
        }
        out
    }

    fn cut(&mut self, pos: usize) -> Vec<Piece> {
        let mut out = Vec::new();
        let mut acc = 0;
        for p in self.held.drain(..) {
            if acc + p.text.len() <= pos {
                acc += p.text.len();
                out.push(p);
            } else {
                let k = pos - acc;
                if k > 0 {
                    out.push(Piece { id: None, text: p.text[..k].to_string() });
                }
                break;
            }
        }
        out
    }

    /// Thinking has gone by, so blanks before the next character are not the answer.
    pub fn thought(&mut self) {
        self.lead = true;
    }

    /// A message of Muse has ended, or a call in the thinking of the Qwen models. What is held is released, and no match goes
    /// on into what follows.
    pub fn end_message(&mut self) -> Vec<Piece> {
        self.markers.clear();
        self.lead &= self.held.iter().all(|p| is_blank(&p.text));
        std::mem::take(&mut self.held)
    }

    /// End of stream without a stop string: release everything held.
    pub fn flush(&mut self) -> Vec<Piece> {
        if self.matched.is_some() {
            return Vec::new();
        }
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(t: &str) -> Piece {
        Piece { id: Some(1), text: t.into() }
    }

    /// The released text and the matched stop string of `pieces`.
    fn run(stops: &[&str], after_thinking: bool, pieces: &[&str]) -> (String, Option<String>) {
        let mut f = StopFilter::new(stops.iter().map(|s| s.to_string()).collect(), after_thinking);
        let mut out = Vec::new();
        for t in pieces {
            out.extend(f.push(p(t), t.starts_with("<|") || t.ends_with("tool_call>")));
        }
        out.extend(f.flush());
        (out.iter().map(|p| p.text.as_str()).collect(), f.matched)
    }

    #[test]
    fn holds_partial_and_cuts_at_stop() {
        let (text, matched) = run(&["Thursday"], false, &["Monday\nTues", "day\nWed", "nesday\nThu", "rsday\nFri"]);
        assert_eq!(text, "Monday\nTuesday\nWednesday\n");
        assert_eq!(matched.as_deref(), Some("Thursday"));
    }

    #[test]
    fn a_match_holds_a_marker_whole_or_not_at_all() {
        type Case = (&'static [&'static str], &'static [&'static str], &'static str, Option<&'static str>);
        const END: &str = "<|im_end|>";
        let cases: &[Case] = &[
            (&["end"], &["ready", END], "ready<|im_end|>", None),
            (&[">"], &["ready", END], "ready<|im_end|>", None),
            (&["y<"], &["ready", END], "ready<|im_end|>", None),
            // The marker itself, and text that ends or begins with it.
            (&["<|im_end|>"], &["ready", END], "ready", Some("<|im_end|>")),
            (&["y<|im_end|>"], &["ready", END], "read", Some("y<|im_end|>")),
            (&["</tool_call>"], &["f", "</tool_call>", "x"], "f", Some("</tool_call>")),
            (&["</tool_call>\n"], &["f", "</tool_call>", "\n"], "f", Some("</tool_call>\n")),
            // The same characters as text count as always, also after a marker that they did not match in.
            (&[">"], &["<tool_call>", "a > b"], "<tool_call>a ", Some(">")),
            (&["end"], &["the ", "end"], "the ", Some("end")),
            // A held part is released when a marker follows.
            (&["ab<x"], &["ab", END, "c"], "ab<|im_end|>c", None),
        ];
        for (stops, pieces, text, matched) in cases {
            assert_eq!(run(stops, false, pieces), (text.to_string(), matched.map(str::to_string)), "{stops:?} {pieces:?}");
        }
    }

    #[test]
    fn blanks_before_the_answer_match_no_stop_string_of_blanks() {
        type Case = (&'static [&'static str], &'static [&'static str], &'static str, Option<&'static str>);
        let cases: &[Case] = &[
            // The blank line before the answer does not count, the first one after it does.
            (&["\n\n"], &["\n\n", "Hello", " you", "\n\n", "More"], "\n\nHello you", Some("\n\n")),
            (&["\n"], &["\n\n", "Hello", "\n", "More"], "\n\nHello", Some("\n")),
            // However the text is cut into pieces.
            (&["\n\n"], &["\n", "\n", "Hello\n", "\nMore"], "\n\nHello", Some("\n\n")),
            (&["\n\n"], &["\n\nHello\n\nMore"], "\n\nHello", Some("\n\n")),
            (&["\n\n"], &["\n\nHello\n", "World\n", "\n"], "\n\nHello\nWorld", Some("\n\n")),
            (&["\n\n"], &["\n\n\n", "\nHello"], "\n\n\n\nHello", None),
            // Nothing but blanks: released at the end.
            (&["\n\n"], &["\n\n", "\n"], "\n\n\n", None),
            // A stop string that also holds text counts from the first blank on.
            (&["\n\nUser:"], &["\n\n", "User", ": hi"], "", Some("\n\nUser:")),
            (&["\n\nUser:"], &["\n\n", "Users", " do\n\nUser: x"], "\n\nUsers do", Some("\n\nUser:")),
            (&["\n\n", "\n\nUser:"], &["\n\n", "User", ": hi"], "", Some("\n\nUser:")),
            (&["\n\n", "END"], &["\n\n", "END"], "\n\n", Some("END")),
        ];
        for (stops, pieces, text, matched) in cases {
            assert_eq!(run(stops, true, pieces), (text.to_string(), matched.map(str::to_string)), "{stops:?} {pieces:?}");
        }
    }

    #[test]
    fn without_thinking_a_stop_string_of_blanks_counts_from_the_first_character() {
        assert_eq!(run(&["\n\n"], false, &["\n\n", "Hello"]), (String::new(), Some("\n\n".to_string())));
        assert_eq!(run(&["\n"], false, &["a", "\n", "b"]), ("a".to_string(), Some("\n".to_string())));
    }

    #[test]
    fn a_piece_passed_before_min_tokens_starts_the_answer() {
        for (first, text, matched) in [("Hello", "Hello", Some("\n\n")), ("\n\n", "\n\n\n\nmore", None)] {
            let mut f = StopFilter::new(vec!["\n\n".into()], true);
            let mut out = f.pass(p(first));
            for t in ["\n\n", "more"] {
                out.extend(f.push(p(t), false));
            }
            out.extend(f.flush());
            assert_eq!(out.iter().map(|p| p.text.as_str()).collect::<String>(), text);
            assert_eq!(f.matched.as_deref(), matched);
        }
    }
}
