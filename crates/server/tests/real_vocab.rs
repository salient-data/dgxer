//! The real vocabulary, one past the largest id the tokenizer defines, read once by
//! `dgx_server::real_vocab` for the engine, the server state and the worker. A limit wider than the engine's logits or
//! zero fails startup with one line; nothing clamps it. The checkpoint test needs the default checkpoint's tokenizer
//! files (as tests/queue.rs does) and returns early without them; the limit tests build a tiny tokenizer.json.
mod common;

use std::path::PathBuf;
use std::time::Duration;

use dgx_server::api::DEFAULT_REAL_VOCAB;
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;

fn ckpt() -> Option<PathBuf> {
    let d = dgx_model::default_checkpoint_dir()?;
    d.join("tokenizer.json").exists().then_some(d)
}

/// A WordLevel tokenizer.json with the two ids `Tokenizer::from_file` requires (0 and 1) and one more token whose id is
/// `limit - 1`, so its id limit (a count: the largest id + 1) is `limit`.
fn tiny(limit: u32) -> PathBuf {
    let top = limit - 1;
    let p = std::env::temp_dir().join(format!("dgx-real-vocab-{}-{limit}.json", std::process::id()));
    let j = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
        "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"<|im_end|>": 0, "<|endoftext|>": 1, "x": top}, "unk_token": "x"}
    });
    std::fs::write(&p, j.to_string()).unwrap();
    p
}

fn real_vocab_for(limit: u32) -> anyhow::Result<usize> {
    let p = tiny(limit);
    let tok = Tokenizer::from_file(&p).unwrap();
    assert_eq!(tok.id_limit(), limit, "id_limit is a count (the largest id + 1)");
    let r = dgx_server::real_vocab(&tok, &p);
    std::fs::remove_file(&p).unwrap();
    r
}

#[test]
fn a_real_vocab_equal_to_the_logits_width_is_accepted() {
    // No padding: ids 0..248,319 are all real.
    assert_eq!(real_vocab_for(DEFAULT_REAL_VOCAB as u32).unwrap(), DEFAULT_REAL_VOCAB);
    let below = if cfg!(dgx_muse) { 202_000 } else { 248_077 };
    assert_eq!(real_vocab_for(below).unwrap(), below as usize);
}

#[test]
fn a_real_vocab_wider_than_the_logits_fails_with_one_line_and_no_clamp() {
    for limit in [DEFAULT_REAL_VOCAB as u32 + 1, 300_000] {
        let e = real_vocab_for(limit).unwrap_err().to_string();
        assert!(!e.contains('\n'), "{e}");
        assert!(e.contains(&format!("the tokenizer's id limit is {limit}, outside 1..={DEFAULT_REAL_VOCAB}")), "{e}");
    }
}

/// A tokenizer whose ids from `from` to `limit - 1` are `<|reserved_token_N|>`, but for the ids in `named`.
fn with_reserved(from: u32, limit: u32, named: &[u32]) -> Tokenizer {
    let p = std::env::temp_dir().join(format!("dgx-reserved-{}-{from}-{limit}-{}.json", std::process::id(), named.len()));
    let mut vocab = serde_json::Map::from_iter([("<|im_end|>".to_string(), 0.into()), ("<|endoftext|>".to_string(), 1.into())]);
    vocab.extend((2..limit).map(|i| (if i >= from && !named.contains(&i) { format!("<|reserved_token_{i}|>") } else { format!("w{i}") }, i.into())));
    let j = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
        "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w2"}
    });
    std::fs::write(&p, j.to_string()).unwrap();
    let t = Tokenizer::from_file(&p).unwrap();
    std::fs::remove_file(&p).unwrap();
    t
}

/// The reserved ids at the end of a vocabulary are real ids, which a prompt may hold, but no model output: sampling
/// stops below them.
#[test]
fn reserved_ids_at_the_end_are_not_sampled() {
    assert_eq!(dgx_server::sampled_vocab(&with_reserved(40, 60, &[])), 40);
    assert_eq!(dgx_server::sampled_vocab(&with_reserved(60, 60, &[])), 60, "no reserved id: the whole vocabulary");
    // The limit cannot cut below a real token: reserved ids under one stay samplable.
    assert_eq!(dgx_server::sampled_vocab(&with_reserved(40, 60, &[50])), 51);
}

/// Qwen4's tokenizer reserves 248,077 to 248,319; Qwen3.8's ends at 248,077 without any.
#[cfg(not(dgx_muse))]
#[test]
fn both_models_sample_below_248077() {
    let qwen4 = std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/dgxer/qwen4-tok/tokenizer.json"));
    let paths = [ckpt().map(|d| d.join("tokenizer.json")), qwen4];
    let mut seen = 0;
    for p in paths.into_iter().flatten().filter(|p| p.exists()) {
        let tok = Tokenizer::from_file(&p).unwrap();
        assert_eq!(dgx_server::sampled_vocab(&tok), 248_077, "{}", p.display());
        seen += 1;
    }
    eprintln!("{seen} tokenizers checked");
}

#[test]
fn the_checkpoint_tokenizer_gives_one_value_to_the_server_state() {
    let Some(d) = ckpt() else { return };
    let p = d.join("tokenizer.json");
    let tok = Tokenizer::from_file(&p).unwrap();
    let rv = dgx_server::real_vocab(&tok, &p).unwrap();
    assert_eq!(rv, tok.id_limit() as usize);
    // Qwen3.8's lm_head is padded past the tokenizer. Qwen4's tokenizer names every id of it, the last ones reserved.
    if cfg!(dgx_muse) {
        // Muse's output layer has no padding, and none of its ids is a `<|reserved_token_N|>`: all are sampled.
        assert_eq!((rv, dgx_server::sampled_vocab(&tok)), (202_048, 202_048));
    } else if common::qwen4(&d) {
        assert_eq!(rv, DEFAULT_REAL_VOCAB, "{rv}: Qwen4's reserved tokens fill the lm_head");
    } else {
        assert!(rv < DEFAULT_REAL_VOCAB, "{rv}: the checkpoint's lm_head is padded");
    }
    let engine = dgx_server::mock_engine(&tok, MockMode::Echo { eos_after_echo: false }, Duration::ZERO).unwrap();
    let state = dgx_server::app_state(&d, engine, "m", 4096).unwrap();
    assert_eq!(state.real_vocab, rv);
}
