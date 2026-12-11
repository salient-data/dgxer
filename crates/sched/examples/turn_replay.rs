//! Replays multi-turn conversations (token ids per turn) through the scheduler
//! and reports the prompt tokens each follow-up turn prefills, with the prefix
//! cache as today (prompts only, snapshots every 2,048 tokens) and with
//! completions cached at their committed length. CPU only: the
//! scheduler's bookkeeping, no GPU. Conversations run one at a time, each turn
//! finishing before the next is admitted, as an agent's tool loop does.
//!
//! ```text
//! cargo run --release -p dgx-sched --example turn_replay -- TRACE.jsonl
//! ```
//! TRACE.jsonl: {"id", "turns": [{"prompt": [ids], "gen": [ids]}]} per line
//! (one conversation per line).

use dgx_sched::{Config, LaneParams, Mailbox, Scheduler};

#[derive(Default)]
struct Tally {
    turns: usize,
    prompt: usize,
    prefilled: usize,
    hits: usize,
}

/// Prefilled tokens per turn of each conversation, completions cached or not.
fn replay(convs: &[Vec<(Vec<u32>, Vec<u32>)>], completions: bool) -> Vec<Vec<usize>> {
    // The server's pool: 1M KV tokens, 262,144-token lanes, 16 snapshots.
    let mut s = Scheduler::new(Config { pages: 16_384, pages_per_lane: 4_097, snapshots: 16 });
    let mut mb = Box::<Mailbox>::default();
    let mut out = Vec::new();
    for (c, turns) in convs.iter().enumerate() {
        let mut per = Vec::new();
        for (t, (prompt, out)) in turns.iter().enumerate() {
            let a = s.admit((c * 1000 + t) as u64, prompt).expect("admit");
            if let Some(snap) = a.restore_from {
                s.restored(snap);
            }
            if let Some((src, _)) = a.cow {
                s.cow_done(src);
            }
            // The prompt but its last token, which the first round feeds.
            per.push(prompt.len() - 1 - a.restored);
            s.start(&mut mb, a.lane, LaneParams::default());
            s.grow(a.lane, prompt.len() + out.len()).expect("grow");
            match (completions, out.len()) {
                (true, 1..) => {
                    let committed: Vec<u32> = prompt.iter().chain(&out[..out.len() - 1]).copied().collect();
                    match s.alloc_snapshot() {
                        Some(snap) => s.finish_completion(&mut mb, a.lane, &committed, snap),
                        None => s.finish(&mut mb, a.lane),
                    }
                }
                _ => s.finish(&mut mb, a.lane),
            }
            s.on_applied(mb.posted);
        }
        out.push(per);
    }
    out
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: turn_replay TRACE.jsonl");
    let mut convs: Vec<Vec<(Vec<u32>, Vec<u32>)>> = Vec::new();
    for line in std::fs::read_to_string(&path).expect("read trace").lines() {
        let v: serde_json::Value = serde_json::from_str(line).expect("json");
        let ids = |a: &serde_json::Value| a.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<_>>();
        convs.push(v["turns"].as_array().unwrap().iter().map(|t| (ids(&t["prompt"]), ids(&t["gen"]))).collect());
    }
    let off = replay(&convs, false);
    let on = replay(&convs, true);
    // Follow-up turns only (the first turn of a conversation has nothing to reuse).
    let (mut a, mut b) = (Tally::default(), Tally::default());
    for (c, turns) in convs.iter().enumerate() {
        for t in 1..turns.len() {
            let full = turns[t].0.len() - 1;
            for (tally, got) in [(&mut a, off[c][t]), (&mut b, on[c][t])] {
                tally.turns += 1;
                tally.prompt += full;
                tally.prefilled += got;
                tally.hits += (got < full) as usize;
            }
        }
    }
    println!("{} conversations, {} follow-up turns, mean follow-up prompt {:.0} tokens", convs.len(), a.turns, a.prompt as f64 / a.turns.max(1) as f64);
    for (name, t) in [("prompt cache only (today)", &a), ("completions cached (DGX-36)", &b)] {
        println!(
            "{name:28}: {:.1} tokens prefilled per follow-up turn ({:.1}% of the prompt), {} of {} turns hit",
            t.prefilled as f64 / t.turns.max(1) as f64,
            100.0 * t.prefilled as f64 / t.prompt.max(1) as f64,
            t.hits,
            t.turns
        );
    }
}
