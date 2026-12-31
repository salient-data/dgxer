//! Token ids past the tokenizer's id range on the text paths.
//!
//! The lm_head is `MODEL_VOCAB` (248,320) wide, but a tokenizer can define fewer ids (one Qwen3.8 tokenizer defines
//! 248,077: max id 248,076). The engine masks the logits at and above `Tokenizer::id_limit`, so such an id is never
//! sampled. This test records what the text paths do if one arrives anyway:
//!
//! - `Tokenizer::decode` ends in `hf.decode(ids, false).unwrap_or_default()`; the tokenizers crate skips an id it
//!   cannot map to a token, so the result is `Ok("")` and the string is empty;
//! - `Detokenizer::push` and `flush` build on `decode`: the prefix and the full decode are both empty, so nothing is
//!   released and nothing is held back;
//! - the logprobs `token` and `bytes` fields come from `token_str` in api.rs (private), which is
//!   `Tokenizer::decode(&[id])` for one id, `bytes` being that string's UTF-8 bytes; here an empty string and no bytes;
//! - `Tokenizer::id_to_token` (used by the parser and the vocabulary scan) is `None`.
//!
//! Needs a tokenizer.json: DGX_TOKENIZER, else $DGX_CHECKPOINT/tokenizer.json. Without one the test prints
//! "skipped: no tokenizer" and passes.

use std::path::PathBuf;

use dgx_server::tokenizer::{Detokenizer, MODEL_VOCAB, Tokenizer};

fn tokenizer() -> Option<PathBuf> {
    std::env::var_os("DGX_TOKENIZER")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("DGX_CHECKPOINT").map(|c| PathBuf::from(c).join("tokenizer.json")))
        .filter(|p| p.is_file())
}

#[test]
fn ids_past_the_tokenizer_limit_decode_to_nothing() {
    let Some(path) = tokenizer() else {
        eprintln!("ids_past_the_tokenizer_limit_decode_to_nothing: skipped: no tokenizer (set DGX_TOKENIZER or DGX_CHECKPOINT)");
        return;
    };
    let tok = Tokenizer::from_file(&path).expect("tokenizer loads");
    let limit = tok.id_limit();
    eprintln!("tokenizer {}: id_limit {limit}, vocab_size {}, model vocab {MODEL_VOCAB}", path.display(), tok.vocab_size());

    // the control: an ordinary token from encoding plain text
    let control = tok.encode("hello")[0];
    // Muse's tokenizer names every column of its lm_head, so no id inside the width is past its limit: under Muse
    // only ids inside are tested, and what an id past the limit decodes to is not checked.
    let mut ids = if cfg!(dgx_muse) { vec![control, 200_000, MODEL_VOCAB - 1] } else { vec![control, 248_077, 248_255, 248_319] };
    ids.dedup();
    for &id in &ids {
        assert!(id < MODEL_VOCAB, "id {id} is past the lm_head width");
        let in_range = id < limit;

        let decoded = tok.decode(&[id]);
        let mut d = Detokenizer::new();
        let pushed = d.push(&tok, id);
        let flushed = d.flush(&tok);
        let name = tok.id_to_token(id);
        // the logprobs entry: `token` is the decoded string, `bytes` its UTF-8 bytes
        let bytes = decoded.as_bytes().to_vec();

        eprintln!("id {id} in_range={in_range}: decode={decoded:?}");
        eprintln!("id {id} in_range={in_range}: detokenizer push={pushed:?} flush={flushed:?}");
        eprintln!("id {id} in_range={in_range}: logprob token={decoded:?} bytes={bytes:?}");
        eprintln!("id {id} in_range={in_range}: id_to_token={name:?}");

        if id == control {
            assert!(in_range);
            assert!(!decoded.is_empty(), "the control token decodes to text");
            assert!(name.is_some());
            // one token: push releases its text, or flush does
            assert_eq!(format!("{pushed}{flushed}"), decoded);
        } else if in_range {
            // a tokenizer wider than 248,077 ids: whatever the id is, the paths agree with each other
            assert_eq!(format!("{pushed}{flushed}"), decoded);
            assert_eq!(bytes, decoded.as_bytes());
        } else {
            assert_eq!(decoded, "");
            assert_eq!(pushed, "");
            assert_eq!(flushed, "");
            assert!(bytes.is_empty());
            assert_eq!(name, None);
        }
    }

    // out-of-range ids inside a longer stream change nothing about their neighbours
    let past = if limit <= 248_077 && !cfg!(dgx_muse) { 248_077 } else { limit.min(MODEL_VOCAB - 1) };
    if past >= limit {
        let with = [control, past, control];
        assert_eq!(tok.decode(&with), tok.decode(&[control, control]));
        let mut d = Detokenizer::new();
        let mut out = String::new();
        for &id in &with {
            out.push_str(&d.push(&tok, id));
        }
        out.push_str(&d.flush(&tok));
        assert_eq!(out, tok.decode(&[control, control]));
    }
}
