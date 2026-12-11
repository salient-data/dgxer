//! The checkpoint's tokenizer (`tokenizer.json`) and incremental detokenization.

use std::path::Path;

use tokenizers::Tokenizer as HfTokenizer;

/// Vocabulary width of the model's logits (lm_head rows); larger than the
/// tokenizer's own vocabulary, which ends at the last added token.
pub const MODEL_VOCAB: u32 = 248_320;

/// Placeholder tokens that stand for pixel or audio embeddings. The chat
/// template emits the vision ones for image and video content parts; user
/// text can spell any of them. With no embeddings behind them the model reads
/// garbage, so encoding replaces each with its spelling as ordinary text.
pub const MEDIA_TOKENS: [&str; 8] = [
    "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
    "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>",
];

pub struct Tokenizer {
    hf: HfTokenizer,
    /// Token ids of the added tokens the tokenizer files mark `special`
    /// (the set skipped when decoding without special tokens).
    special_ids: Vec<u32>,
    /// The media placeholder tokens the checkpoint's vision and audio towers
    /// would fill ([`MEDIA_TOKENS`]), each with the ids of its spelling as
    /// plain text. dgxer runs neither tower, so [`encode`](Self::encode)
    /// never returns these ids.
    media: Vec<(u32, Vec<u32>)>,
    pub im_end: u32,
    pub endoftext: u32,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let hf = HfTokenizer::from_file(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let mut special_ids: Vec<u32> =
            hf.get_added_tokens_decoder().into_iter().filter(|(_, t)| t.special).map(|(id, _)| id).collect();
        special_ids.sort_unstable();
        let id = |s: &str| hf.token_to_id(s).ok_or_else(|| anyhow::anyhow!("tokenizer has no {s}"));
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
        Ok(Self { im_end: id("<|im_end|>")?, endoftext: id("<|endoftext|>")?, hf, special_ids, media })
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
    /// k becomes `<|vision_start|>`, `tokens[k]` `<|image_pad|>` ids and
    /// `<|vision_end|>`. Returns the ids and, per image, the index of its first
    /// pad id. The text must hold exactly `tokens.len()` sentinels.
    pub fn encode_with_media(&self, text: &str, sentinel: &str, tokens: &[usize]) -> anyhow::Result<(Vec<u32>, Vec<usize>)> {
        let id = |s: &str| self.hf.token_to_id(s).ok_or_else(|| anyhow::anyhow!("the tokenizer has no {s}"));
        let (start, pad, end) = (id("<|vision_start|>")?, id("<|image_pad|>")?, id("<|vision_end|>")?);
        let pieces: Vec<&str> = text.split(sentinel).collect();
        anyhow::ensure!(
            pieces.len() == tokens.len() + 1,
            "the rendered prompt places {} image(s), the request has {}",
            pieces.len() - 1,
            tokens.len()
        );
        let mut ids = Vec::with_capacity(text.len() / 3 + tokens.iter().map(|n| n + 2).sum::<usize>());
        let mut offsets = Vec::with_capacity(tokens.len());
        for (k, piece) in pieces.iter().enumerate() {
            if !piece.is_empty() {
                ids.extend(self.encode(piece));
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
