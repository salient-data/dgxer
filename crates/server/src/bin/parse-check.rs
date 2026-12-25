//! Parser check: run the Rust qwen3 parser on recorded generations and
//! compare with the reasoning, content and tool calls a reference parser
//! produced for the same text (one JSON record per generation in
//! REFERENCE.jsonl). Where the record carries what the live
//! server actually returned (`served`), that is compared too and decides the
//! record (the harness decodes the whole generation at once, while the server
//! never releases an incomplete trailing character).
//!
//! usage: parse-check REFERENCE.jsonl [CHECKPOINT_DIR]

use std::collections::BTreeMap;
use std::io::BufRead;

use dgx_server::parser::{ParseOptions, Qwen3Grammar, StreamParser, parse};
use dgx_server::tokenizer::{Detokenizer, Tokenizer};
use serde_json::{Value, json};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let ckpt = a.get(1).map(std::path::PathBuf::from).or_else(dgx_model::default_checkpoint_dir).ok_or_else(|| anyhow::anyhow!("no checkpoint"))?;
    let tok = Tokenizer::from_file(&ckpt.join("tokenizer.json"))?;
    let g = Qwen3Grammar::new(&tok)?;
    let mut stats: BTreeMap<String, [usize; 5]> = BTreeMap::new(); // records, equal, served_records, served_equal, pass
    let mut stream_ok = 0;
    let mut n = 0;
    let mut bad = Vec::new();
    for l in std::io::BufReader::new(std::fs::File::open(&a[0])?).lines() {
        let r: Value = serde_json::from_str(&l?)?;
        let ids: Vec<u32> = serde_json::from_value(r["token_ids"].clone())?;
        let tools: Vec<Value> = r["tools"].as_array().cloned().unwrap_or_default();
        let opt = ParseOptions { thinking: r["thinking"].as_bool().unwrap_or(false), tools: tools.clone(), suppress_tool_calls: false, ..Default::default() };
        let p = parse(&g, &tok, &ids, &opt);
        let calls: Vec<Value> = if tools.is_empty() {
            vec![]
        } else {
            p.tool_calls.clone().unwrap_or_default().iter().map(|c| json!({"name": c.name, "arguments": c.arguments})).collect()
        };
        let got = json!({"reasoning": p.reasoning, "content": p.content, "tool_calls": calls});
        let exp = &r["expected"];
        let src = r["source"].as_str().unwrap_or("?").to_string();
        let st = stats.entry(src).or_default();
        st[0] += 1;
        let eq = got == *exp;
        if eq {
            st[1] += 1;
        } else if bad.len() < 8 {
            bad.push(json!({"id": r["id"], "got": got, "expected": exp}));
        }
        let mut pass = eq;
        if let Some(s) = r.get("served") {
            st[2] += 1;
            pass = got["content"] == s["content"] && got["tool_calls"] == s["tool_calls"];
            if pass {
                st[3] += 1;
            } else if bad.len() < 8 {
                bad.push(json!({"id": r["id"], "got": got, "served": s}));
            }
        }
        st[4] += pass as usize;
        // Streaming: deltas concatenated equal the non-streaming result.
        let mut sp = StreamParser::new(opt.clone());
        let mut d = Detokenizer::new();
        let (mut sr, mut sc, mut scalls) = (String::new(), String::new(), Vec::new());
        let mut apply = |x: dgx_server::parser::Delta| {
            if let Some(t) = x.reasoning { sr.push_str(&t) }
            if let Some(t) = x.content { sc.push_str(&t) }
            scalls.extend(x.tool_calls);
        };
        for &id in &ids {
            let t = d.push(&tok, id);
            apply(sp.push(&g, &tok, id, &t));
        }
        apply(sp.finish(&g, ""));
        let (sr_dbg, sc_dbg, scalls_dbg) = (sr.chars().take(80).collect::<String>(), sc.chars().take(200).collect::<String>(), scalls.len());
        // With tool calls the final content is strip()ed; a stream has already
        // sent its leading whitespace by then, so the comparison strips both.
        let has_calls = p.tool_calls.is_some();
        let norm = |c: Option<String>| c.map(|c| if has_calls { dgx_server::pyjson::py_strip(&c).to_string() } else { c }).filter(|c| !c.is_empty());
        let same = (if sr.is_empty() { None } else { Some(sr) }) == p.reasoning
            && norm(if sc.is_empty() { None } else { Some(sc) }) == norm(p.content.clone())
            && scalls == p.tool_calls.clone().unwrap_or_default();
        stream_ok += same as usize;
        if !same && std::env::var_os("SHOW_STREAM").is_some() {
            eprintln!("STREAM {} | r={:?} c={:?} calls={}", r["id"], sr_dbg, sc_dbg, scalls_dbg);
        }
        n += 1;
    }
    let ok = stats.values().all(|s| s[0] == s[4]) && stream_ok == n;
    println!("{}", json!({
        "by_source": stats.iter().map(|(k, s)| (k.clone(), json!({"records": s[0], "equal_to_vllm_parser": s[1], "served_records": s[2], "equal_to_served": s[3], "pass": s[4]}))).collect::<serde_json::Map<_, _>>(),
        "streaming_equals_nonstreaming_modulo_strip_with_tool_calls": stream_ok, "records": n, "mismatches": bad}));
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
