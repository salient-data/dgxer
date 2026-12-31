//! Token byte table and tokenizer environment for grammar masks.
//!
//! The grammar engine needs to know, for every token id the model can emit, which byte string
//! that id stands for, and it needs a way to turn arbitrary bytes into token ids. This module
//! builds both from the checkpoint tokenizer:
//!
//! - [`token_byte_table`] lists the byte string of every id in `0..MODEL_VOCAB`;
//! - [`tokenizer_env`] wraps that table in a token trie and pairs it with a tokenizer clone, as
//!   the `TokEnv` value the grammar compiler consumes.
//!
//! How each id maps to bytes:
//!
//! - **Special added tokens** (end-of-text, end-of-message, audio and speech pads) get the trie's
//!   special-token marker byte followed by their UTF-8 text.
//! - **Other added tokens** (`<tool_call>`, `<think>` and the like) get their UTF-8 text with no
//!   marker.
//! - **Ordinary vocabulary tokens** are stored in the tokenizer as byte-level strings: each
//!   character stands for one byte (see [`byte_of_char`]). They get those bytes.
//! - **Ids past the tokenizer's vocabulary**, up to the width of the model's logits, stay empty.
//!
//! Building the table, the trie and the environment cannot fail. `tokenizer_env` still returns
//! `anyhow::Result` so the caller can chain it with `?`.

use std::sync::Arc;

use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

use crate::tokenizer::{MODEL_VOCAB, Tokenizer};

/// How one table entry was filled. Only the tests read it; the table itself keeps the bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryKind {
    /// No token string, a string outside the byte-level alphabet, or an id past the vocabulary.
    Empty,
    /// An added token marked `special`: marker byte, then its text.
    Special,
    /// An added token not marked `special`: its text.
    Added,
    /// A byte-level vocabulary token: one byte per character.
    Ordinary,
}

/// The byte that one character of a byte-level token string stands for, or `None` when the
/// character is outside the 256-character alphabet.
///
/// The alphabet keeps the 188 printable Latin-1 bytes as their own code points and moves the
/// other 68 bytes, in ascending order, to U+0100..=U+0143:
///
/// | Characters        | Bytes          |
/// |-------------------|----------------|
/// | U+0021..=U+007E   | 0x21..=0x7E    |
/// | U+00A1..=U+00AC   | 0xA1..=0xAC    |
/// | U+00AE..=U+00FF   | 0xAE..=0xFF    |
/// | U+0100..=U+0120   | 0x00..=0x20    |
/// | U+0121..=U+0142   | 0x7F..=0xA0    |
/// | U+0143            | 0xAD           |
fn byte_of_char(c: char) -> Option<u8> {
    let cp = u32::from(c);
    let byte = match cp {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => cp,
        0x100..=0x120 => cp - 0x100,
        0x121..=0x142 => 0x7F + (cp - 0x121),
        0x143 => 0xAD,
        _ => return None,
    };
    Some(byte as u8)
}

/// The bytes a byte-level token string stands for, or `None` if any character is outside the
/// alphabet.
fn bytes_of_vocab_string(s: &str) -> Option<Vec<u8>> {
    s.chars().map(byte_of_char).collect()
}

/// Every entry of the table with the rule that filled it, indexed by token id.
fn classified_entries(tok: &Tokenizer) -> Vec<(EntryKind, Vec<u8>)> {
    let hf = tok.hf();
    let width = MODEL_VOCAB as usize;
    // Ids at or past `width` cannot be emitted by the model, so they are never considered, even
    // if a tokenizer were ever larger than the logits.
    let considered = hf.get_vocab_size(true).min(width);
    let added = hf.get_added_tokens_decoder();

    let mut entries = Vec::with_capacity(width);
    for id in 0..considered as u32 {
        let entry = match hf.id_to_token(id) {
            None => (EntryKind::Empty, Vec::new()),
            Some(text) => match added.get(&id) {
                Some(token) if token.special => {
                    let mut bytes = Vec::with_capacity(1 + token.content.len());
                    bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
                    bytes.extend_from_slice(token.content.as_bytes());
                    (EntryKind::Special, bytes)
                }
                Some(token) => (EntryKind::Added, token.content.as_bytes().to_vec()),
                None => match bytes_of_vocab_string(&text) {
                    Some(bytes) => (EntryKind::Ordinary, bytes),
                    None => (EntryKind::Empty, Vec::new()),
                },
            },
        };
        entries.push(entry);
    }
    entries.resize(width, (EntryKind::Empty, Vec::new()));
    entries
}

/// The byte string of every token id in `0..MODEL_VOCAB`, indexed by id.
///
/// Special added tokens start with `TokTrie::SPECIAL_TOKEN_MARKER`. Ids the tokenizer does not
/// define, and vocabulary strings outside the byte-level alphabet, give empty entries.
pub(crate) fn token_byte_table(tok: &Tokenizer) -> Vec<Vec<u8>> {
    classified_entries(tok).into_iter().map(|(_, bytes)| bytes).collect()
}

/// The grammar engine's view of the checkpoint tokenizer: a trie over [`token_byte_table`] and
/// a tokenizer clone for turning bytes into ids.
struct VocabEnv {
    trie: TokTrie,
    hf: tokenizers::Tokenizer,
}

impl TokenizerEnv for VocabEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    /// Decodes `s` as UTF-8, replacing invalid sequences with U+FFFD, and encodes the text
    /// without adding special tokens. Added-token text inside `s` still becomes its single id.
    /// An encoding error gives no ids.
    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        let text = String::from_utf8_lossy(s);
        let text: &str = &text;
        match self.hf.encode(text, false) {
            Ok(encoding) => encoding.get_ids().iter().map(|&id| TokenId::from(id)).collect(),
            Err(_) => Vec::new(),
        }
    }
}

/// Builds the tokenizer environment the grammar compiler needs.
///
/// The trie spans all `MODEL_VOCAB` ids. Both its end-of-sequence id and its end-of-turn id are
/// the tokenizer's end-of-message id (`<|im_end|>`). Always returns `Ok`.
pub(crate) fn tokenizer_env(tok: &Tokenizer) -> anyhow::Result<TokEnv> {
    let table = token_byte_table(tok);
    let end_of_message = TokenId::from(tok.im_end);
    let mut info = TokRxInfo::new(MODEL_VOCAB, end_of_message);
    info.tok_end_of_turn = Some(end_of_message);
    let trie = TokTrie::from(&info, &table);
    let env = VocabEnv { trie, hf: tok.hf().clone() };
    let shared: TokEnv = Arc::new(env);
    Ok(shared)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    // ---- Checks that need no checkpoint ----

    #[test]
    fn alphabet_is_a_bijection_onto_all_bytes() {
        let mut seen = [false; 256];
        let mut count = 0;
        for cp in 0..0x400u32 {
            let Some(c) = char::from_u32(cp) else { continue };
            if let Some(b) = byte_of_char(c) {
                assert!(!seen[b as usize], "byte {b:#04x} reached twice");
                seen[b as usize] = true;
                count += 1;
            }
        }
        assert_eq!(count, 256);
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn alphabet_examples() {
        assert_eq!(byte_of_char('A'), Some(0x41));
        assert_eq!(byte_of_char('\u{E9}'), Some(0xE9));
        assert_eq!(byte_of_char('\u{120}'), Some(0x20));
        assert_eq!(byte_of_char('\u{10A}'), Some(0x0A));
        assert_eq!(byte_of_char('\u{109}'), Some(0x09));
        assert_eq!(byte_of_char('\u{122}'), Some(0x80));
        assert_eq!(byte_of_char('\u{100}'), Some(0x00));
        assert_eq!(byte_of_char('\u{121}'), Some(0x7F));
        assert_eq!(byte_of_char('\u{142}'), Some(0xA0));
        assert_eq!(byte_of_char('\u{143}'), Some(0xAD));
        for outside in [' ', '\n', '\u{A0}', '\u{AD}', '\u{144}', '\u{FFFD}', '\u{1F600}'] {
            assert_eq!(byte_of_char(outside), None, "{outside:?}");
        }
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The parser specification, section 7.1, ordinary vocabulary rows: token string and expected bytes.
    const VOCAB_VECTORS: &[(u32, &str, &str)] = &[
        (0, "!", "21"),
        (1, "\"", "22"),
        (13, ".", "2e"),
        (27, "<", "3c"),
        (29, ">", "3e"),
        (197, "\u{109}", "09"),
        (198, "\u{10A}", "0a"),
        (220, "\u{120}", "20"),
        (222, "\u{122}", "80"),
        (262, "\u{120}\u{120}\u{120}", "202020"),
        (271, "\u{10A}\u{10A}", "0a0a"),
        (933, "\u{C3}\u{A9}", "c3a9"),
        (1350, "\u{120}spec", "2073706563"),
        (23066, "\u{120}hello", "2068656c6c6f"),
        (72790, "\u{F0}\u{141}\u{13A}", "f09f98"),
        (95933, "\u{E4}\u{BD}\u{142}", "e4bda0"),
        (
            248043,
            "\u{E3}\u{123}\u{124}\u{E3}\u{124}\u{12C}\u{E3}\u{123}\u{BE}\u{E3}\u{123}\u{13B}\u{E3}\u{123}\u{12D}",
            "e38182e3828ae381bee38199e3818b",
        ),
    ];

    #[test]
    fn vocab_strings_decode_to_spec_bytes() {
        for &(id, s, want) in VOCAB_VECTORS {
            let got = bytes_of_vocab_string(s).unwrap_or_else(|| panic!("id {id}: outside alphabet"));
            assert_eq!(hex(&got), want, "id {id}");
        }
        let last = bytes_of_vocab_string(VOCAB_VECTORS.last().unwrap().1).unwrap();
        assert_eq!(std::str::from_utf8(&last).unwrap(), "\u{3042}\u{308A}\u{307E}\u{3059}\u{304B}");
        assert_eq!(bytes_of_vocab_string("a b"), None);
        assert_eq!(bytes_of_vocab_string(""), Some(Vec::new()));
    }

    // ---- Checks against the checkpoint tokenizer ----
    //
    // These need the checkpoint's tokenizer.json, found the way the HTTP tests find it. Without
    // it each test returns early with a note.

    fn checkpoint_tokenizer() -> Option<Tokenizer> {
        let dir = dgx_model::default_checkpoint_dir()?;
        let path = dir.join("tokenizer.json");
        if !path.exists() {
            return None;
        }
        Some(Tokenizer::from_file(&path).expect("checkpoint tokenizer.json loads"))
    }

    /// What a model's table holds past the ordinary tokens (ids below 248,044, the same number in both), and its
    /// digest. Both columns are computed from the checkpoint's tokenizer.json alone, by the rules of the module's doc.
    struct Expected {
        special: [std::ops::RangeInclusive<usize>; 2],
        added: std::ops::RangeInclusive<usize>,
        /// Numbers of special, added and empty entries.
        counts: [usize; 3],
        stream_len: usize,
        entry_bytes: usize,
        digest: u64,
    }

    const QWEN38: Expected = Expected {
        special: [248_044..=248_057, 248_070..=248_076],
        added: 248_058..=248_069,
        counts: [21, 12, 243],
        stream_len: 2_836_764,
        entry_bytes: 1_843_484,
        digest: 0x7073_fb76_9131_d3f3,
    };

    /// Qwen4's tokenizer marks the tool and think tokens special, and names the ids from 248,077 as reserved tokens.
    const QWEN4: Expected = Expected {
        special: [248_044..=248_059, 248_066..=248_319],
        added: 248_060..=248_065,
        counts: [270, 6, 0],
        stream_len: 2_842_839,
        entry_bytes: 1_849_559,
        digest: 0x4e46_e0d7_1b4a_621e,
    };

    /// Muse Glimmer's tokenizer: 200,000 ordinary tokens, then 2,048 special ones; no added token, no empty id.
    /// The numbers were counted in tokenizer.json with jq. The digest comes from a program of its own:
    /// it reads tokenizer.json alone, and it also gives Qwen3.8's
    /// digest above.
    const MUSE: Expected = Expected {
        special: [200_000..=202_047, 200_000..=202_047],
        // Past the table: no id.
        added: 202_048..=202_048,
        counts: [2048, 0, 0],
        stream_len: 2_282_975,
        entry_bytes: 1_474_783,
        digest: 0x49b4_29a4_7431_6ee5,
    };

    /// Whether the checkpoint is Qwen4's, by the `model_type` of its `config.json`.
    fn qwen4() -> bool {
        let path = dgx_model::default_checkpoint_dir().expect("a tokenizer was loaded").join("config.json");
        let config: serde_json::Value = serde_json::from_slice(&std::fs::read(path).expect("the checkpoint's config.json")).unwrap();
        config["model_type"] == "qwen4_moe"
    }

    fn expected() -> Expected {
        if cfg!(dgx_muse) {
            MUSE
        } else if qwen4() {
            QWEN4
        } else {
            QWEN38
        }
    }

    #[cfg(not(dgx_muse))]
    #[test]
    fn table_matches_spec_entries() {
        let Some(tok) = checkpoint_tokenizer() else { return eprintln!("no checkpoint; skipped") };
        let table = token_byte_table(&tok);
        assert_eq!(table.len(), MODEL_VOCAB as usize);

        for &(id, _, want) in VOCAB_VECTORS {
            assert_eq!(hex(&table[id as usize]), want, "id {id}");
        }

        let marked = |text: &str| {
            let mut v = vec![TokTrie::SPECIAL_TOKEN_MARKER];
            v.extend_from_slice(text.as_bytes());
            v
        };
        assert_eq!(table[248_044], marked("<|endoftext|>"));
        assert_eq!(table[248_046], marked("<|im_end|>"));
        assert_eq!(table[248_072], marked("<tts_pad>"));
        assert_eq!(table[248_076], marked("<|audio_pad|>"));
        let protocol = |text: &str| if qwen4() { marked(text) } else { text.as_bytes().to_vec() };
        assert_eq!(table[248_058], protocol("<tool_call>"));
        assert_eq!(table[248_059], protocol("</tool_call>"));
        assert_eq!(table[248_068], protocol("<think>"));
        assert_eq!(table[248_069], protocol("</think>"));
        if qwen4() {
            assert_eq!(table[248_077], marked("<|reserved_token_248077|>"));
            assert_eq!(table[248_319], marked("<|reserved_token_248319|>"));
        } else {
            assert!(table[248_077].is_empty());
            assert!(table[248_319].is_empty());
        }
        assert_eq!(tok.im_end, 248_046);
    }

    #[test]
    fn table_classes_and_shape() {
        let Some(tok) = checkpoint_tokenizer() else { return eprintln!("no checkpoint; skipped") };
        let entries = classified_entries(&tok);
        assert_eq!(entries.len(), MODEL_VOCAB as usize);

        let count = |kind: EntryKind| entries.iter().filter(|(k, _)| *k == kind).count();
        let e = expected();
        let [special, added, empty] = e.counts;
        // Ordinary tokens, then the longest entry and its id.
        let (ordinary, longest_len, longest_id) = if cfg!(dgx_muse) { (200_000, 113, 169_871) } else { (248_044, 128, 55_036) };
        assert_eq!(count(EntryKind::Ordinary), ordinary);
        assert_eq!(count(EntryKind::Added), added);
        assert_eq!(count(EntryKind::Special), special);
        assert_eq!(count(EntryKind::Empty), empty);

        for (id, (kind, bytes)) in entries.iter().enumerate() {
            let want = if id < ordinary {
                EntryKind::Ordinary
            } else if e.added.contains(&id) {
                EntryKind::Added
            } else if e.special.iter().any(|r| r.contains(&id)) {
                EntryKind::Special
            } else {
                EntryKind::Empty
            };
            assert_eq!(*kind, want, "id {id}");
            assert_eq!(bytes.is_empty(), want == EntryKind::Empty, "id {id}");
            if want == EntryKind::Special {
                assert_eq!(bytes[0], TokTrie::SPECIAL_TOKEN_MARKER, "id {id}");
            }
        }

        let distinct: HashSet<&[u8]> =
            entries.iter().map(|(_, b)| b.as_slice()).filter(|b| !b.is_empty()).collect();
        assert_eq!(distinct.len(), MODEL_VOCAB as usize - empty);

        let longest = entries.iter().map(|(_, b)| b.len()).max().unwrap();
        assert_eq!(longest, longest_len);
        assert_eq!(entries[longest_id].1.len(), longest_len);
    }

    /// Muse's entries. Ids and bytes were read from tokenizer.json with jq, one row for each kind in
    /// [`VOCAB_VECTORS`].
    #[cfg(dgx_muse)]
    #[test]
    fn muse_table_matches_spec_entries() {
        let Some(tok) = checkpoint_tokenizer() else { return eprintln!("no checkpoint; skipped") };
        let table = token_byte_table(&tok);
        assert_eq!(table.len(), MODEL_VOCAB as usize);

        let ordinary: [(usize, &str); 18] = [
            (0, "c0"),
            (13, "21"),
            (14, "22"),
            (26, "2e"),
            (40, "3c"),
            (42, "3e"),
            (197, "09"),
            (198, "0a"),
            (220, "20"),
            (222, "80"),
            (277, "202020"),
            (368, "0a0a"),
            (397, "c3a9"),
            (1797, "2073706563"),
            (47244, "2068656c6c6f"),
            (80883, "f09f98"),
            (5098, "e4bda0"),
            (199_999, "286765"),
        ];
        for (id, want) in ordinary {
            assert_eq!(hex(&table[id]), want, "id {id}");
        }

        let marked = |text: &str| {
            let mut v = vec![TokTrie::SPECIAL_TOKEN_MARKER];
            v.extend_from_slice(text.as_bytes());
            v
        };
        for (id, text) in [
            (200_000, "<|begin_of_text|>"),
            (200_001, "<|end_of_text|>"),
            (200_002, "<|reserved_special_token_2|>"),
            (200_007, "<|eom|>"),
            (200_008, "<|eot|>"),
            (200_022, "<|start|>"),
            (200_023, "<|message|>"),
            (200_092, "<|patch|>"),
            (202_047, "<|reserved_special_token_2047|>"),
        ] {
            assert_eq!(table[id], marked(text), "id {id}");
        }
        assert_eq!(tok.im_end, 200_008);
    }

    fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    #[test]
    fn fnv1a64_reference_values() {
        assert_eq!(fnv1a64(0xcbf2_9ce4_8422_2325, b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(0xcbf2_9ce4_8422_2325, b"a"), 0xaf63_dc4c_8601_ec8c);
    }

    /// The parser specification, section 7.3: each entry, marker dropped, as a 4-byte little-endian length then
    /// its bytes, hashed in id order.
    #[test]
    fn whole_table_digest() {
        let Some(tok) = checkpoint_tokenizer() else { return eprintln!("no checkpoint; skipped") };
        let entries = classified_entries(&tok);

        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut stream_len = 0usize;
        let mut entry_bytes = 0usize;
        for (id, (kind, bytes)) in entries.iter().enumerate() {
            let body: &[u8] = if *kind == EntryKind::Special {
                assert_eq!(bytes[0], TokTrie::SPECIAL_TOKEN_MARKER, "id {id}");
                &bytes[1..]
            } else {
                bytes
            };
            hash = fnv1a64(hash, &(body.len() as u32).to_le_bytes());
            hash = fnv1a64(hash, body);
            stream_len += 4 + body.len();
            entry_bytes += body.len();
        }
        let e = expected();
        assert_eq!(stream_len, e.stream_len);
        assert_eq!(entry_bytes, e.entry_bytes);
        assert_eq!(hash, e.digest);
    }

    /// The parser specification, section 7.4.
    #[cfg(not(dgx_muse))]
    #[test]
    fn tokenize_bytes_vectors() {
        let Some(tok) = checkpoint_tokenizer() else { return eprintln!("no checkpoint; skipped") };
        let env = tokenizer_env(&tok).expect("environment builds");
        let ids = |bytes: &[u8]| -> Vec<u32> { env.tokenize_bytes(bytes).into_iter().map(u32::from).collect() };
        let hf_ids = |text: &str| -> Vec<u32> { tok.hf().encode(text, false).unwrap().get_ids().to_vec() };

        assert_eq!(ids(b""), Vec::<u32>::new());
        assert_eq!(ids(b"<tool_call>"), vec![248_058]);
        assert_eq!(ids(b"<|im_end|>"), vec![248_046]);
        assert_eq!(ids(&[0xFF]), hf_ids("\u{FFFD}"));

        let mut want = hf_ids("A");
        want.push(248_068);
        want.extend(hf_ids("B"));
        assert_eq!(ids(b"A<think>B"), want);
    }

    #[cfg(dgx_muse)]
    #[test]
    fn muse_tokenize_bytes_vectors() {
        let Some(tok) = checkpoint_tokenizer() else { return eprintln!("no checkpoint; skipped") };
        let env = tokenizer_env(&tok).expect("environment builds");
        let ids = |bytes: &[u8]| -> Vec<u32> { env.tokenize_bytes(bytes).into_iter().map(u32::from).collect() };
        let hf_ids = |text: &str| -> Vec<u32> { tok.hf().encode(text, false).unwrap().get_ids().to_vec() };

        assert_eq!(ids(b""), Vec::<u32>::new());
        assert_eq!(ids(b"<|start|>"), vec![200_022]);
        assert_eq!(ids(b"<|eot|>"), vec![200_008]);
        assert_eq!(ids(&[0xFF]), hf_ids("\u{FFFD}"));

        let mut want = hf_ids("A");
        want.push(200_023);
        want.extend(hf_ids("B"));
        assert_eq!(ids(b"A<|message|>B"), want);
    }
}
