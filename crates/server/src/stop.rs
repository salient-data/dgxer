//! Stop strings over streamed (token id, text) pieces.
//!
//! Text that could still turn into a stop string is held back; when a stop
//! string completes, everything before it is released and the rest dropped
//! (the stop string itself is not part of the output). A piece cut by the stop
//! string is released as plain text (its token id no longer applies).

#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    /// The token id, or `None` for text cut from a token by a stop string.
    pub id: Option<u32>,
    pub text: String,
}

pub struct StopFilter {
    stops: Vec<String>,
    held: Vec<Piece>,
    /// Matched stop string, once found.
    pub matched: Option<String>,
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> Self {
        Self { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), held: Vec::new(), matched: None }
    }

    /// Adds a piece; returns the pieces that are now safe to release.
    pub fn push(&mut self, p: Piece) -> Vec<Piece> {
        if self.matched.is_some() {
            return Vec::new();
        }
        if self.stops.is_empty() {
            return vec![p];
        }
        self.held.push(p);
        let text: String = self.held.iter().map(|p| p.text.as_str()).collect();
        // A complete stop string: release what precedes the earliest one.
        if let Some((pos, s)) = self.stops.iter().filter_map(|s| text.find(s.as_str()).map(|i| (i, s))).min_by_key(|(i, _)| *i) {
            self.matched = Some(s.clone());
            return self.cut(pos);
        }
        // Hold the longest suffix that is a prefix of some stop string.
        let mut keep_from = text.len();
        for s in &self.stops {
            for k in (1..s.len().min(text.len() + 1)).rev() {
                if s.is_char_boundary(k) && text.ends_with(&s[..k]) {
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
                out.push(self.held.remove(0));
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

    #[test]
    fn holds_partial_and_cuts_at_stop() {
        let mut f = StopFilter::new(vec!["Thursday".into()]);
        let mut out = Vec::new();
        for t in ["Monday\nTues", "day\nWed", "nesday\nThu", "rsday\nFri"] {
            out.extend(f.push(p(t)));
        }
        let text: String = out.iter().map(|p| p.text.as_str()).collect();
        assert_eq!(text, "Monday\nTuesday\nWednesday\n");
        assert_eq!(f.matched.as_deref(), Some("Thursday"));
    }
}
