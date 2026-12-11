//! Template check: render every prompt of PROMPTS.jsonl with the
//! checkpoint's chat template (thinking off, generation prompt on), tokenize,
//! and compare with the reference prompt_token_ids recorded in a
//! generation file. Prints a JSON summary; exits 1 on any mismatch.
//!
//! usage: render-check PROMPTS.jsonl GEN.jsonl|- [CHECKPOINT_DIR]
//!
//! A prompt record may carry its own `prompt_token_ids` (then GEN is `-`)
//! and template `kwargs` (default `{"enable_thinking": false}`).

use std::io::BufRead;

use dgx_server::template::{ChatTemplate, messages_for_template, tools_for_template};
use dgx_server::tokenizer::Tokenizer;
use serde_json::{Map, Value, json};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(a.len() >= 2, "usage: render-check PROMPTS.jsonl GEN.jsonl [CHECKPOINT_DIR]");
    let ckpt = a.get(2).map(std::path::PathBuf::from).or_else(dgx_model::default_checkpoint_dir).ok_or_else(|| anyhow::anyhow!("no checkpoint"))?;
    let tmpl = ChatTemplate::from_file(&ckpt.join("chat_template.jinja"))?;
    let tok = Tokenizer::from_file(&ckpt.join("tokenizer.json"))?;
    let mut want = std::collections::HashMap::new();
    if a[1] != "-" {
        for l in std::io::BufReader::new(std::fs::File::open(&a[1])?).lines() {
            let r: Value = serde_json::from_str(&l?)?;
            want.insert(r["id"].as_str().unwrap().to_string(), r["prompt_token_ids"].clone());
        }
    }
    let (mut n, mut ok, mut by_cat) = (0, 0, std::collections::BTreeMap::<String, (usize, usize)>::new());
    let mut first_bad = Vec::new();
    for l in std::io::BufReader::new(std::fs::File::open(&a[0])?).lines() {
        let p: Value = serde_json::from_str(&l?)?;
        let id = p["id"].as_str().unwrap();
        let msgs = messages_for_template(p["messages"].as_array().unwrap());
        let tools = p.get("tools").and_then(Value::as_array).map(|t| tools_for_template(t));
        let mut kw = Map::new();
        kw.insert("add_generation_prompt".into(), json!(true));
        kw.insert("enable_thinking".into(), json!(false));
        if let Some(Value::Object(extra)) = p.get("kwargs") {
            for (k, v) in extra {
                kw.insert(k.clone(), v.clone());
            }
        }
        let text = tmpl.render(&msgs, tools.as_ref(), &kw).map_err(|e| anyhow::anyhow!("{id}: {e}"))?;
        let ids = tok.encode(&text);
        let w: Vec<u32> = serde_json::from_value(p.get("prompt_token_ids").cloned().unwrap_or_else(|| want[id].clone()))?;
        n += 1;
        let e = by_cat.entry(p["category"].as_str().unwrap_or("?").to_string()).or_default();
        e.0 += 1;
        if ids == w {
            ok += 1;
            e.1 += 1;
        } else if first_bad.len() < 5 {
            let at = ids.iter().zip(&w).position(|(x, y)| x != y).unwrap_or(ids.len().min(w.len()));
            first_bad.push(json!({"id": id, "len": ids.len(), "want_len": w.len(), "first_diff": at,
                "got": tok.decode(&ids[at.saturating_sub(5)..(at + 10).min(ids.len())]),
                "want": tok.decode(&w[at.saturating_sub(5)..(at + 10).min(w.len())])}));
        }
    }
    println!("{}", json!({"prompts": n, "token_identical": ok,
        "by_category": by_cat.iter().map(|(k, (t, o))| (k.clone(), json!({"prompts": t, "identical": o}))).collect::<Map<_, _>>(),
        "first_mismatches": first_bad}));
    if ok != n {
        std::process::exit(1);
    }
    Ok(())
}
