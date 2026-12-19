//! Qwen3.8 prompts: pinned prompt windows (token ids from the Qwen4 tokenizer) rebuilt for
//! the Qwen3.8 tokenizer from the same text.
//!
//! usage: q38-prompts QWEN4_TOKENIZER.json QWEN38_TOKENIZER.json Q4S_PROMPTS.jsonl OUT.jsonl
//!
//! Q4S cut one encoding of its source text into contiguous windows from id 0 (q4s-prompts.py: 64 x 4096, 73 x 1024,
//! 65 x 128). This joins the windows' ids in order (each window must start where the last ended), decodes them with the
//! Qwen4 tokenizer (byte-level BPE: lossless, special tokens kept), and checks the text is the source: re-encoded with the
//! Qwen4 tokenizer it gives the same ids (all but the last 16, where the cut may merge differently). It then encodes the
//! text with the Qwen3.8 tokenizer (no special tokens added, as q4s-prompts.py) and cuts the same windows (same id, len, k;
//! start in the new ids). Decode-back check: the Qwen3.8 windows, joined and decoded, are a prefix of the text. Writes
//! OUT.jsonl ({"id", "len", "k", "start", "ids"}; refuses an existing file) only when every check passes, and prints a
//! JSON summary (the caller pins the inputs' and the output's sha256). Exit 1 on any failed check. CPU only.

use std::io::Write;

use dgx_server::tokenizer::Tokenizer;
use serde_json::{Value, json};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(a.len() == 4, "usage: q38-prompts QWEN4_TOKENIZER.json QWEN38_TOKENIZER.json Q4S_PROMPTS.jsonl OUT.jsonl");
    anyhow::ensure!(!std::path::Path::new(&a[3]).exists(), "q38-prompts: REFUSED: {} exists", a[3]);
    let q4 = Tokenizer::from_file(std::path::Path::new(&a[0]))?;
    let q38 = Tokenizer::from_file(std::path::Path::new(&a[1]))?;
    let mut windows: Vec<(String, usize, u64)> = Vec::new();
    let mut all: Vec<u32> = Vec::new();
    for l in std::fs::read_to_string(&a[2])?.lines() {
        let v: Value = serde_json::from_str(l)?;
        let ids: Vec<u32> = v["ids"].as_array().ok_or_else(|| anyhow::anyhow!("no ids"))?.iter().map(|t| t.as_u64().unwrap() as u32).collect();
        let (len, start) = (v["len"].as_u64().unwrap() as usize, v["start"].as_u64().unwrap() as usize);
        anyhow::ensure!(start == all.len() && ids.len() == len, "window {} starts at {start} (want {}) with {} ids (len {len})", v["id"], all.len(), ids.len());
        windows.push((v["id"].as_str().unwrap().to_string(), len, v["k"].as_u64().unwrap()));
        all.extend(ids);
    }
    let text = q4.hf().decode(&all, false).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
    let re4 = q4.hf().encode(text.as_str(), false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
    let keep = all.len().saturating_sub(16);
    let round_trip = re4.len() >= keep && re4[..keep] == all[..keep];
    let ids38 = q38.hf().encode(text.as_str(), false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
    let need: usize = windows.iter().map(|w| w.1).sum();
    let enough = ids38.len() >= need;
    let mut out = Vec::new();
    let mut pos = 0;
    if enough {
        for (id, len, k) in &windows {
            out.push(json!({"id": id, "len": len, "k": k, "start": pos, "ids": &ids38[pos..pos + len]}));
            pos += len;
        }
    }
    let back = if enough { q38.hf().decode(&ids38[..pos], false).map_err(|e| anyhow::anyhow!("decode: {e}"))? } else { String::new() };
    let decode_back = enough && !back.is_empty() && text.starts_with(&back);
    let pass = round_trip && enough && decode_back;
    if pass {
        let mut f = std::fs::File::create_new(&a[3])?;
        for r in &out {
            writeln!(f, "{r}")?;
        }
    }
    println!(
        "{}",
        json!({"pass": pass, "windows": windows.len(), "q4s_ids": all.len(), "text_chars": text.chars().count(), "text_bytes": text.len(),
               "qwen4_round_trip": round_trip, "qwen38_ids": ids38.len(), "needed": need, "enough": enough,
               "decode_back_prefix": decode_back, "decoded_back_bytes": back.len(),
               "out": if pass { a[3].as_str() } else { "not written" }})
    );
    std::process::exit(if pass { 0 } else { 1 });
}
