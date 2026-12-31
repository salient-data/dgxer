//! The checkpoint's tokenizer (`tokenizer.json`) and incremental detokenization.

use std::path::Path;

use tokenizers::Tokenizer as HfTokenizer;

use crate::vision::{PICTURE_END, PICTURE_START, PICTURE_TOKEN};

/// Vocabulary width of the model's logits (lm_head rows); larger than the
/// tokenizer's own vocabulary, which ends at the last added token.
pub const MODEL_VOCAB: u32 = dgx_shapes::PADDED_VOCAB as u32;

/// Placeholder tokens that stand for pixel or audio embeddings. The chat
/// template emits the vision ones for image and video content parts; user
/// text can spell any of them. With no embeddings behind them the model reads
/// garbage, so encoding replaces each with its spelling as ordinary text.
#[cfg(not(dgx_muse))]
pub const MEDIA_TOKENS: [&str; 8] = [
    "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
    "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>",
];
/// Muse Glimmer's names for them. A chat prompt cannot spell one as a token; a completion prompt's text can.
#[cfg(dgx_muse)]
pub const MEDIA_TOKENS: [&str; 8] = [
    "<|image|>", "<|video|>", "<|patch|>", "<|image_start|>", "<|image_end|>",
    "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>",
];

/// How a long text is encoded, so that encoding can stop at a limit and its memory does not grow with the text. Sizes in
/// bytes.
#[derive(Clone, Copy)]
struct Pieces {
    /// A text up to this size is encoded as a whole.
    whole: usize,
    /// A longer one is cut at the first [`next_cut`] after this size.
    piece: usize,
    /// Text that has no such place within this size is cut here all the same. Only then can the ids differ from those of
    /// the whole text, by a few at the cut.
    longest: usize,
}

/// A prompt that fits a context of 262,144 tokens is normally shorter than `whole`.
const PIECES: Pieces = Pieces { whole: 4 << 20, piece: 1 << 20, longest: 4 << 20 };

/// The first place at or after `from` where `text` can be cut without a change of its ids: after a newline before a
/// visible ASCII character other than `/`, or between an ASCII letter and an ASCII digit. The split patterns of all models
/// always end a match there (Muse Glimmer's lets a `/` go on after punctuation and newlines), and normalization never
/// joins characters across it.
fn next_cut(text: &[u8], from: usize) -> Option<usize> {
    (from.max(1)..text.len()).find(|&i| is_cut(text[i - 1], text[i]))
}

fn is_cut(a: u8, b: u8) -> bool {
    (a == b'\n' && b.is_ascii_graphic() && b != b'/') || (a.is_ascii_alphabetic() && b.is_ascii_digit()) || (a.is_ascii_digit() && b.is_ascii_alphabetic())
}

pub struct Tokenizer {
    hf: HfTokenizer,
    /// No added token reaches over a place where [`next_cut`] would cut: none holds one in its spelling, and none takes
    /// in the white space beside it.
    can_cut: bool,
    /// Token ids of the added tokens the tokenizer files mark `special`
    /// (the set skipped when decoding without special tokens).
    special_ids: Vec<u32>,
    /// The media placeholder tokens the checkpoint's vision and audio towers
    /// would fill ([`MEDIA_TOKENS`]), each with the ids of its spelling as
    /// plain text. dgxer runs neither tower, so [`encode`](Self::encode)
    /// never returns these ids.
    media: Vec<(u32, Vec<u32>)>,
    /// The same tokenizer with no added tokens, for segments whose control-token names are plain text
    /// ([`encode_segments`](Self::encode_segments)); loaded only for Qwen4 ([`load_data_mode`](Self::load_data_mode)).
    data: Option<HfTokenizer>,
    /// The token that ends a turn: `<|im_end|>`, or Muse Glimmer's `<|eot|>`.
    pub im_end: u32,
    pub endoftext: u32,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let hf = HfTokenizer::from_file(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let mut special_ids: Vec<u32> =
            hf.get_added_tokens_decoder().into_iter().filter(|(_, t)| t.special).map(|(id, _)| id).collect();
        special_ids.sort_unstable();
        // Qwen's name of the token, then Muse Glimmer's.
        let id = |qwen: &str, muse: &str| hf.token_to_id(qwen).or_else(|| hf.token_to_id(muse)).ok_or_else(|| anyhow::anyhow!("tokenizer has no {qwen}"));
        // "<|", the name and "|>" encoded apart: none of the three pieces is an
        // added token, so the result is plain text that decodes to the name.
        let plain = |s: &str| hf.encode(s, false).map(|e| e.get_ids().to_vec()).unwrap_or_default();
        let mut media: Vec<(u32, Vec<u32>)> = MEDIA_TOKENS
            .iter()
            .filter_map(|t| {
                let name = &t[2..t.len() - 2];
                hf.token_to_id(t).map(|i| (i, [plain("<|"), plain(name), plain("|>")].concat()))
            })
            .collect();
        media.sort_unstable_by_key(|m| m.0);
        let can_cut = hf.get_added_tokens_decoder().values().all(|t| next_cut(t.content.as_bytes(), 0).is_none() && !t.lstrip && !t.rstrip);
        Ok(Self { can_cut, im_end: id("<|im_end|>", "<|eot|>")?, endoftext: id("<|endoftext|>", "<|end_of_text|>")?, hf, special_ids, media, data: None })
    }

    /// Builds the data-mode tokenizer from `path` (the tokenizer.json this tokenizer was loaded from): the file's
    /// JSON with `added_tokens` emptied, so every control-token name in a text encodes as ordinary text. This is
    /// how G1's data-mode file (`tokenizer-data.json`) relates to `tokenizer.json`; gate G2 (iii) checks the
    /// in-memory result against that file's ids.
    pub fn load_data_mode(&mut self, path: &Path) -> anyhow::Result<()> {
        let text = std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let mut j: serde_json::Value = serde_json::from_str(&text)?;
        let obj = j.as_object_mut().ok_or_else(|| anyhow::anyhow!("{}: not a JSON object", path.display()))?;
        obj.insert("added_tokens".into(), serde_json::Value::Array(Vec::new()));
        let data: HfTokenizer = serde_json::to_string(&j)?.parse().map_err(|e| anyhow::anyhow!("{} (data mode): {e}", path.display()))?;
        self.data = Some(data);
        Ok(())
    }

    /// The ids of `text` by `encode`, which is called on pieces when `text` is long. Stops after the piece with which the
    /// count reaches `limit`: then the ids are those of the text's start, and there are at least `limit`.
    fn in_pieces(&self, text: &str, limit: usize, by: Pieces, encode: impl Fn(&str) -> anyhow::Result<Vec<u32>>) -> anyhow::Result<Vec<u32>> {
        if text.len() <= by.whole || !self.can_cut {
            return encode(text);
        }
        let (mut ids, mut at) = (Vec::new(), 0);
        while at < text.len() && ids.len() < limit {
            let last = (at + by.longest).min(text.len());
            let end = next_cut(&text.as_bytes()[..last], at + by.piece)
                .unwrap_or_else(|| (at + 1..=last).rev().find(|&i| text.is_char_boundary(i)).unwrap_or(text.len()));
            ids.extend(encode(&text[at..end])?);
            at = end;
        }
        Ok(ids)
    }

    /// [`encode`](Self::encode) that may stop when it has `limit` ids or more.
    pub fn encode_up_to(&self, text: &str, limit: usize) -> Vec<u32> {
        self.in_pieces(text, limit, PIECES, |t| Ok(self.encode(t))).unwrap_or_default()
    }

    /// [`encode_plain`](Self::encode_plain) that may stop when it has `limit` ids or more.
    pub fn encode_plain_up_to(&self, text: &str, limit: usize) -> anyhow::Result<Vec<u32>> {
        self.in_pieces(text, limit, PIECES, |t| self.encode_plain(t))
    }

    /// The ids of a prompt given as encoder segments (Qwen4, [`crate::encoder_qwen4`]): each segment encoded on its
    /// own, a special segment as [`encode`](Self::encode) does, any other in data mode; then concatenated. Needs
    /// [`load_data_mode`](Self::load_data_mode).
    pub fn encode_segments(&self, segments: &[crate::encoder_qwen4::Segment]) -> anyhow::Result<Vec<u32>> {
        self.encode_segments_up_to(segments, usize::MAX)
    }

    /// [`encode_segments`](Self::encode_segments) that may stop when it has `limit` ids or more.
    pub fn encode_segments_up_to(&self, segments: &[crate::encoder_qwen4::Segment], limit: usize) -> anyhow::Result<Vec<u32>> {
        Ok(self.encode_segments_with_pictures(segments, &[], limit)?.0)
    }

    /// [`encode_segments_up_to`](Self::encode_segments_up_to) for a prompt with pictures. `pictures` holds, ascending,
    /// each picture's segment index and token count; that segment becomes [`PICTURE_START`], the count of
    /// [`PICTURE_TOKEN`] ids and [`PICTURE_END`], whatever its text (a picture segment is the only source of these
    /// ids: [`encode`](Self::encode) gives their spellings). Returns the ids and, per picture reached before `limit`,
    /// the index of its first pad id.
    pub fn encode_segments_with_pictures(
        &self,
        segments: &[crate::encoder_qwen4::Segment],
        pictures: &[(usize, usize)],
        limit: usize,
    ) -> anyhow::Result<(Vec<u32>, Vec<usize>)> {
        let (mut ids, mut offsets) = (Vec::new(), Vec::with_capacity(pictures.len()));
        let mut next = pictures.iter().peekable();
        for (at, s) in segments.iter().enumerate() {
            if ids.len() >= limit {
                break;
            }
            if let Some(&(_, n)) = next.next_if(|p| p.0 == at) {
                let id = |s: &str| self.hf.token_to_id(s).ok_or_else(|| anyhow::anyhow!("the tokenizer has no {s}"));
                ids.push(id(PICTURE_START)?);
                offsets.push(ids.len());
                ids.extend(std::iter::repeat_n(id(PICTURE_TOKEN)?, n));
                ids.push(id(PICTURE_END)?);
                continue;
            }
            let left = limit - ids.len();
            ids.extend(if s.special { self.encode_up_to(&s.text, left) } else { self.encode_plain_up_to(&s.text, left)? });
        }
        Ok((ids, offsets))
    }

    /// The spellings of the tokenizer's added tokens (`<|im_start|>`, `<think>`, ...): the strings that encode to
    /// one control id when added tokens are recognized.
    pub fn control_strings(&self) -> Vec<String> {
        self.hf.get_added_tokens_decoder().into_values().map(|t| t.content).collect()
    }

    /// `text` as plain text: no added token is recognized, so a control spelling encodes as its ordinary pieces.
    /// Needs [`load_data_mode`](Self::load_data_mode).
    pub fn encode_plain(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let data = self.data.as_ref().ok_or_else(|| anyhow::anyhow!("the data-mode tokenizer is not loaded"))?;
        Ok(data.encode(text, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec())
    }

    pub fn hf(&self) -> &HfTokenizer {
        &self.hf
    }

    /// Encodes a rendered chat prompt: added tokens are recognized in the
    /// text, no BOS/EOS is added. As an exception, a media
    /// placeholder token ([`MEDIA_TOKENS`]) comes out as its plain-text spelling.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let ids = self.hf.encode(text, false).map(|e| e.get_ids().to_vec()).unwrap_or_default();
        self.without_media(ids)
    }

    /// [`encode`](Self::encode) for a prompt rendered with image sentinels
    /// ([`crate::vision::VisionTemplate`]): the text between sentinels is
    /// encoded as `encode` does (placeholder spellings stay text), and sentinel
    /// k becomes [`PICTURE_START`], `tokens[k]` [`PICTURE_TOKEN`] ids and
    /// [`PICTURE_END`]. Returns the ids and, per image, the index of its first
    /// pad id. The text must hold exactly `tokens.len()` sentinels.
    pub fn encode_with_media(&self, text: &str, sentinel: &str, tokens: &[usize]) -> anyhow::Result<(Vec<u32>, Vec<usize>)> {
        self.encode_with_media_masked(text, sentinel, tokens, None, usize::MAX)
    }

    /// [`encode_with_media`](Self::encode_with_media) for a prompt rendered from marked input
    /// ([`crate::segment::Masker`]); the text between sentinels is encoded by
    /// [`encode_masked`](Self::encode_masked). May stop when it has `limit` ids or more; images after that point have no index.
    pub fn encode_with_media_masked(
        &self,
        text: &str,
        sentinel: &str,
        tokens: &[usize],
        mask: Option<&crate::segment::Masker>,
        limit: usize,
    ) -> anyhow::Result<(Vec<u32>, Vec<usize>)> {
        let id = |s: &str| self.hf.token_to_id(s).ok_or_else(|| anyhow::anyhow!("the tokenizer has no {s}"));
        let (start, pad, end) = (id(PICTURE_START)?, id(PICTURE_TOKEN)?, id(PICTURE_END)?);
        let pieces: Vec<&str> = text.split(sentinel).collect();
        anyhow::ensure!(
            pieces.len() == tokens.len() + 1,
            "the rendered prompt places {} image(s), the request has {}",
            pieces.len() - 1,
            tokens.len()
        );
        let mut ids = Vec::new();
        let mut offsets = Vec::with_capacity(tokens.len());
        for (k, piece) in pieces.iter().enumerate() {
            if ids.len() >= limit {
                break;
            }
            if !piece.is_empty() {
                let left = limit - ids.len();
                match mask {
                    Some(m) => ids.extend(self.encode_masked(piece, m, left)?),
                    None => ids.extend(self.encode_up_to(piece, left)),
                }
            }
            if let Some(&n) = tokens.get(k) {
                ids.push(start);
                offsets.push(ids.len());
                ids.extend(std::iter::repeat_n(pad, n));
                ids.push(end);
            }
        }
        Ok((ids, offsets))
    }

    /// `ids` with every media placeholder token replaced by the ids of its
    /// plain-text spelling (for prompts given as token ids).
    pub fn without_media(&self, ids: Vec<u32>) -> Vec<u32> {
        if !ids.iter().any(|i| self.is_media(*i)) {
            return ids;
        }
        let mut out = Vec::with_capacity(ids.len() + 8);
        for i in ids {
            match self.media.binary_search_by_key(&i, |m| m.0) {
                Ok(k) => out.extend_from_slice(&self.media[k].1),
                Err(_) => out.push(i),
            }
        }
        out
    }

    /// Whether `id` is a media placeholder token ([`MEDIA_TOKENS`]).
    pub fn is_media(&self, id: u32) -> bool {
        self.media.binary_search_by_key(&id, |m| m.0).is_ok()
    }

    /// Decodes with special tokens kept: the qwen3 parser needs the think and tool-call tags.
    pub fn decode(&self, ids: &[u32]) -> String {
        self.hf.decode(ids, false).unwrap_or_default()
    }

    pub fn token_to_id(&self, s: &str) -> Option<u32> {
        self.hf.token_to_id(s)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.hf.id_to_token(id)
    }

    pub fn special_ids(&self) -> &[u32] {
        &self.special_ids
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.binary_search(&id).is_ok()
    }

    pub fn vocab_size(&self) -> u32 {
        self.hf.get_vocab_size(true) as u32
    }

    /// One past the largest token id the tokenizer defines (added tokens included): every id the model can
    /// emit as a token is below it, and the logits' padding ([`MODEL_VOCAB`]) starts at it. Equals
    /// [`vocab_size`](Self::vocab_size) unless the ids have gaps; never smaller than it.
    pub fn id_limit(&self) -> u32 {
        self.hf.get_vocab(true).values().copied().max().map_or(0, |m| m + 1)
    }
}

/// Incremental detokenizer: text is released only when the decoded suffix no
/// longer ends in an incomplete UTF-8 sequence (a prefix offset and a read
/// offset into the ids, both advanced as text is released).
pub struct Detokenizer {
    ids: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl Default for Detokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Detokenizer {
    pub fn new() -> Self {
        Self { ids: Vec::new(), prefix_offset: 0, read_offset: 0 }
    }

    /// Appends one token and returns the newly complete text, if any.
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.ids.push(id);
        let prefix = tok.decode(&self.ids[self.prefix_offset..self.read_offset]);
        let full = tok.decode(&self.ids[self.prefix_offset..]);
        if full.len() > prefix.len() && !full.ends_with('\u{FFFD}') && full.is_char_boundary(prefix.len()) {
            let new = full[prefix.len()..].to_string();
            self.prefix_offset = self.read_offset;
            self.read_offset = self.ids.len();
            new
        } else {
            String::new()
        }
    }

    /// Text still held back (an incomplete character at the end of the stream).
    pub fn flush(&mut self, tok: &Tokenizer) -> String {
        let prefix = tok.decode(&self.ids[self.prefix_offset..self.read_offset]);
        let full = tok.decode(&self.ids[self.prefix_offset..]);
        self.prefix_offset = self.ids.len();
        self.read_offset = self.ids.len();
        if full.len() > prefix.len() && full.is_char_boundary(prefix.len()) { full[prefix.len()..].to_string() } else { String::new() }
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encoding in pieces gives the ids of the whole text, for every piece size, and stops at the limit.
    #[test]
    fn pieces_give_the_ids_of_the_whole_text() {
        let Some(path) = dgx_model::default_checkpoint_dir().map(|d| d.join("tokenizer.json")).filter(|p| p.exists()) else {
            return eprintln!("no checkpoint; skipped");
        };
        let mut tok = Tokenizer::from_file(&path).unwrap();
        tok.load_data_mode(&path).unwrap();
        assert!(tok.can_cut);
        let texts = [
            "fn main() {\n    println!(\"x1 = {}\", 0x1F);\r\n}\n\n\n// it's 42nd, we'll see: a1b22c333\n",
            "<|im_start|>user\n<think>\n1a</think>\n<|im_end|>\n<|im_start|>assistant\n",
            "Zeile 1: Größe 5m²\nn\u{303}2 e\u{301}3\n\u{301}x \u{1112}\u{1161}\u{11ab}4 中文7字 😀8\n - \n\t9\n",
            "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU2Nzg5Kys=\n...\n---\n#1\n",
        ];
        let text = texts.concat().repeat(20);
        let by = |piece: usize| Pieces { whole: 0, piece, longest: usize::MAX / 2 };
        type Encode<'a> = &'a dyn Fn(&str) -> anyhow::Result<Vec<u32>>;
        let modes: [Encode; 2] = [&|t| Ok(tok.encode(t)), &|t| tok.encode_plain(t)];
        for encode in modes {
            let want = encode(&text).unwrap();
            for piece in [1, 7, 50, 1000, text.len()] {
                assert_eq!(tok.in_pieces(&text, usize::MAX, by(piece), encode).unwrap(), want, "pieces of {piece} bytes");
            }
            let some = tok.in_pieces(&text, 100, by(50), encode).unwrap();
            assert!((100..200).contains(&some.len()), "{} ids", some.len());
            assert_eq!(some, want[..some.len()]);
            // Text without a place to cut is cut at a character, and nothing of it is lost.
            let solid = "é中".repeat(1000);
            let ids = tok.in_pieces(&solid, usize::MAX, Pieces { whole: 0, piece: 10, longest: 101 }, encode).unwrap();
            assert_eq!(tok.decode(&ids), solid);
            let some = tok.in_pieces(&solid, 100, Pieces { whole: 0, piece: 10, longest: 101 }, encode).unwrap();
            assert!(some.len() >= 100 && some.len() < ids.len(), "{} of {} ids", some.len(), ids.len());
        }
    }

    /// Encoder segments stop at the limit, between segments too, and give the same ids before it.
    #[test]
    fn segments_stop_at_the_limit() {
        let Some(path) = dgx_model::default_checkpoint_dir().map(|d| d.join("tokenizer.json")).filter(|p| p.exists()) else {
            return eprintln!("no checkpoint; skipped");
        };
        let mut tok = Tokenizer::from_file(&path).unwrap();
        tok.load_data_mode(&path).unwrap();
        let segments: Vec<crate::encoder_qwen4::Segment> = (0..200)
            .map(|i| crate::encoder_qwen4::Segment { text: if i % 2 == 0 { "<|im_start|>".into() } else { format!("some <|im_end|> text {i}\n") }, special: i % 2 == 0 })
            .collect();
        let all = tok.encode_segments(&segments).unwrap();
        for limit in [1, 100, all.len(), all.len() + 1] {
            let some = tok.encode_segments_up_to(&segments, limit).unwrap();
            assert!(some.len() >= limit.min(all.len()) && some.len() < limit + 50, "limit {limit}: {} ids", some.len());
            assert_eq!(some, all[..some.len()]);
        }
    }
}
