//! The prompt token ids dgx-serve gives Qwen4 chat requests (the prompts for poison_round_trace).
//!
//! usage: qwen4-ids TOKENIZER.json BODIES.jsonl
//!
//! Each line of BODIES.jsonl is a /v1/chat/completions body. Each goes through the server's Qwen4 path with its
//! settings: `api::qwen4_prompt` on the line's bytes, the server's default template kwargs ({"enable_thinking": false},
//! lib.rs) and default effort ("high"), then `Tokenizer::encode_segments` with data mode loaded (lib.rs). Prints one
//! JSON line per body: {"line": i, "n": token count, "prompt_token_ids": [...]}. CPU only.

use std::io::BufRead;

use dgx_server::api::{DefaultEffort, qwen4_prompt};
use dgx_server::tokenizer::Tokenizer;
use serde_json::{Map, Value, json};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(a.len() == 2, "usage: qwen4-ids TOKENIZER.json BODIES.jsonl");
    let tok_path = std::path::Path::new(&a[0]);
    let mut tok = Tokenizer::from_file(tok_path)?;
    tok.load_data_mode(tok_path)?;
    let mut defaults = Map::new();
    defaults.insert("enable_thinking".into(), json!(false));
    for (i, line) in std::io::BufReader::new(std::fs::File::open(&a[1])?).lines().enumerate() {
        let line = line?;
        let body: Value = serde_json::from_str(&line)?;
        let q = qwen4_prompt(&body, Some(line.as_bytes()), &defaults, DefaultEffort::default())
            .map_err(|e| anyhow::anyhow!("line {i}: {}", e.message))?;
        let ids = tok.encode_segments(&q.segments)?;
        println!("{}", json!({"line": i, "n": ids.len(), "prompt_token_ids": ids}));
    }
    Ok(())
}
