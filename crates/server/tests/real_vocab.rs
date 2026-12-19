//! The real vocabulary, one past the largest id the tokenizer defines, read once by
//! `dgx_server::real_vocab` for the engine, the server state and the worker. A limit wider than the engine's logits or
//! zero fails startup with one line; nothing clamps it. The checkpoint test needs the default checkpoint's tokenizer
//! files (as tests/queue.rs does) and returns early without them; the limit tests build a tiny tokenizer.json.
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
    assert_eq!(real_vocab_for(248_077).unwrap(), 248_077);
}

#[test]
fn a_real_vocab_wider_than_the_logits_fails_with_one_line_and_no_clamp() {
    for limit in [DEFAULT_REAL_VOCAB as u32 + 1, 300_000] {
        let e = real_vocab_for(limit).unwrap_err().to_string();
        assert!(!e.contains('\n'), "{e}");
        assert!(e.contains(&format!("the tokenizer's id limit is {limit}, outside 1..={DEFAULT_REAL_VOCAB}")), "{e}");
    }
}

#[test]
fn the_checkpoint_tokenizer_gives_one_value_to_the_server_state() {
    let Some(d) = ckpt() else { return };
    let p = d.join("tokenizer.json");
    let tok = Tokenizer::from_file(&p).unwrap();
    let rv = dgx_server::real_vocab(&tok, &p).unwrap();
    assert_eq!(rv, tok.id_limit() as usize);
    assert!(rv < DEFAULT_REAL_VOCAB, "{rv}: the checkpoint's lm_head is padded");
    let engine = dgx_server::mock_engine(&tok, MockMode::Echo { eos_after_echo: false }, Duration::ZERO).unwrap();
    let state = dgx_server::app_state(&d, engine, "m", 4096).unwrap();
    assert_eq!(state.real_vocab, rv);
}
