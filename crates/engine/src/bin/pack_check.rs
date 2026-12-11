//! Batch admission check: one packed prefill pass over several
//! prompts (Engine::prefill_begin_packed) must leave every sequence's state
//! byte for byte as a solo pass over the same tokens does.
//!
//! The cases: the first `--prompts` prompts of the MTP reference request file; a
//! prompt of `--long` tokens from the BF16 KL reference file, whose pass
//! snapshots the lane at the 2,048-token boundaries it crosses; and that prompt
//! again as a prefix-cache hit (restored from the long case's solo snapshot at
//! 2,048, its prefix pages shared, the rest prefilled from 2,048). With
//! `--long2 N` (default 4700; 0 drops them): a second long prompt of N tokens,
//! so a second sequence writes snapshots at nonzero slot offsets in the same
//! pass; its hit from 2,048, which crosses 4,096 and so writes a snapshot from
//! a nonzero start, with its first boundary given slot -1 (no snapshot kept,
//! as the worker does); and a 2-token prompt (a 1-row sequence).
//!
//! 1. Solo: case c on lane c, one pass each and its MTP pass, as the server
//!    prefills one prompt (`prompt[..n - 1]`, the last token left to the first round).
//! 2. Packed: every case in one pass on lanes m + c, then one MTP pass.
//! 3. Compares each pair (c, m + c): KV and compressed-key pages, GDN state, conv
//!    and pending rows, QSA rings, PLE history (lane_fingerprint), MTP KV, keys and
//!    ring (mtp_fingerprint), and the snapshot slots the two passes wrote
//!    (snapshot_fingerprint).
//! 4. Starts all 2m lanes in multi-lane speculative rounds (greedy, fixed depth)
//!    and compares each pair's first `--tokens` tokens.
//!
//! Exits non-zero on any difference.
//!
//! ```text
//! pack_check [--dgxw FILE] [--prompts 2] [--long 2600] [--long2 4700] [--tokens 16] [--depth 3]
//! ```
//! `--long 0` drops the long and hit cases. The depth is lowered until 2m lanes x
//! (depth + 1) rows fit in a round's 32. Needs the whole model (about 80 GB): run under the GPU lock.

use std::io::BufRead;
use std::path::PathBuf;

use anyhow::{Result, bail};
use dgx_engine::round_forward::MultiRound;
use dgx_engine::{Engine, Options, SNAP_EVERY, snap_boundaries};
use dgx_spec::draft::DraftHead;
use dgx_spec::sample::SampleSeq;

#[path = "common/load.rs"]
mod load;

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// A prompt to prefill, from position `from` (a prefix-cache hit restores the
/// state at `from` from the snapshot and reads the source lane's prefix pages).
struct Case {
    name: String,
    prompt: Vec<u32>,
    from: usize,
    /// (snapshot slot, source case) of a hit.
    hit: Option<(usize, usize)>,
    /// Boundaries (by index) the pass keeps no snapshot for: slot -1.
    skip: Vec<usize>,
}

impl Case {
    /// Rows the prefill covers: the prompt but its last token.
    fn end(&self) -> usize {
        self.prompt.len() - 1
    }

    fn boundaries(&self) -> usize {
        snap_boundaries(self.from, self.end() - self.from)
    }
}

/// Resets `lane` for case `c`; a hit restores its snapshot and shares the source
/// case's prefix pages (on lane `src_lane`).
fn setup(eng: &mut Engine, lane: usize, c: &Case, src_lane: usize) -> Result<()> {
    eng.lane = lane;
    eng.reset()?;
    if let Some((slot, _)) = c.hit {
        let (_, ppl) = eng.kv_pages();
        let pages: Vec<u32> = (0..(c.from / 64) as u32).map(|p| (src_lane * ppl) as u32 + p).collect();
        eng.set_page_row(lane, 0, &pages)?;
        eng.restore_snapshot(slot, lane)?;
        eng.set_ple_prefix(lane, &c.prompt[..c.from]);
    }
    eng.lane = 0;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw: PathBuf = arg(&args, "--dgxw", PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let n_short: usize = arg(&args, "--prompts", 2);
    let n_long: usize = arg(&args, "--long", 2600);
    let n_tok: usize = arg(&args, "--tokens", 16);
    let mut depth: u32 = arg(&args, "--depth", 3);
    let n_long2: usize = arg(&args, "--long2", 4700);

    let mut cases: Vec<Case> = std::fs::read_to_string("results/mtp-ref/requests.jsonl")?
        .lines()
        .take(n_short)
        .enumerate()
        .map(|(i, l)| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            let prompt = v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
            Case { name: format!("prompt {i}"), prompt, from: 0, hit: None, skip: vec![] }
        })
        .collect();
    if n_long > 0 {
        if n_long <= SNAP_EVERY + 1 {
            bail!("--long must exceed {} tokens (its pass crosses a snapshot boundary)", SNAP_EVERY + 1);
        }
        let mut prompt: Vec<u32> = Vec::new();
        for l in std::io::BufReader::new(std::fs::File::open("results/kl/reference-bf16.jsonl")?).lines() {
            let v: serde_json::Value = serde_json::from_str(&l?)?;
            if v["category"] == "long" {
                prompt.extend(v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32));
                if prompt.len() >= n_long {
                    break;
                }
            }
        }
        prompt.truncate(n_long);
        let long = cases.len();
        cases.push(Case { name: format!("long {n_long}"), prompt: prompt.clone(), from: 0, hit: None, skip: vec![] });
        // The hit restores the long case's solo snapshot at the first boundary (its slot 0, below).
        cases.push(Case { name: format!("hit at {SNAP_EVERY}"), prompt, from: SNAP_EVERY, hit: Some((0, long)), skip: vec![] });
    }
    let long2 = if n_long2 > 0 {
        if n_long2 <= 2 * SNAP_EVERY + 1 {
            bail!("--long2 must exceed {} tokens (its hit from {SNAP_EVERY} crosses a second boundary)", 2 * SNAP_EVERY + 1);
        }
        let mut prompt: Vec<u32> = Vec::new();
        for l in std::io::BufReader::new(std::fs::File::open("results/kl/reference-bf16.jsonl")?).lines() {
            let v: serde_json::Value = serde_json::from_str(&l?)?;
            if v["category"] == "long" {
                prompt.extend(v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32));
                if prompt.len() >= n_long2 + 1000 {
                    break;
                }
            }
        }
        // Different tokens from the first long case: start 1,000 tokens in.
        let prompt: Vec<u32> = prompt[1000.min(prompt.len())..].iter().copied().take(n_long2).collect();
        if prompt.len() < n_long2 {
            bail!("the long KL prompts hold only {} tokens past the first 1,000", prompt.len());
        }
        let at = cases.len();
        cases.push(Case { name: format!("long2 {n_long2}"), prompt: prompt.clone(), from: 0, hit: None, skip: vec![] });
        // Its first boundary is restored from below; the pass keeps no snapshot there.
        cases.push(Case { name: format!("hit2 at {SNAP_EVERY}"), prompt, from: SNAP_EVERY, hit: Some((usize::MAX, at)), skip: vec![0] });
        let first = cases[0].prompt.clone();
        cases.push(Case { name: "two tokens".into(), prompt: first[..2].to_vec(), from: 0, hit: None, skip: vec![] });
        Some(at)
    } else {
        None
    };
    let m = cases.len();
    while depth > 1 && 2 * m as u32 * (depth + 1) > 32 {
        depth -= 1;
    }
    if 2 * m as u32 * (depth + 1) > 32 {
        bail!("{m} cases need {} rows per round at depth 1, more than 32", 4 * m);
    }
    if m < 2 {
        bail!("nothing to pack: {m} case(s)");
    }
    // Snapshot slots: solo case c, then packed case c, one per boundary.
    let mut next_slot = 0usize;
    let mut slots = |c: &Case| -> Vec<i32> {
        let mut v = Vec::new();
        for k in 0..c.boundaries() {
            if c.skip.contains(&k) {
                v.push(-1);
            } else {
                v.push(next_slot as i32);
                next_slot += 1;
            }
        }
        v
    };
    let solo_slots: Vec<Vec<i32>> = cases.iter().map(&mut slots).collect();
    let packed_slots: Vec<Vec<i32>> = cases.iter().map(&mut slots).collect();
    let n_snap = next_slot;
    // The second hit restores its source's solo snapshot at the first boundary.
    if let Some(at) = long2 {
        let slot = solo_slots[at][0] as usize;
        for c in cases.iter_mut().filter(|c| c.hit == Some((usize::MAX, at))) {
            c.hit = Some((slot, at));
        }
    }
    // The long case is the first with boundaries: its solo slot for 2,048 is slot 0.
    if let Some(c) = cases.iter().find(|c| c.hit.is_some_and(|(_, src)| Some(src) != long2)) {
        let (slot, src) = c.hit.unwrap();
        assert_eq!(solo_slots[src].first().copied(), Some(slot as i32), "the hit's snapshot slot");
    }

    let max_ctx = cases.iter().map(|c| c.prompt.len()).max().unwrap() + n_tok + 64;
    // The PLE row table is sized by max_ctx tokens and holds a whole pass's rows:
    // the packed pass covers every case at once.
    let packed_rows: usize = cases.iter().map(|c| c.end() - c.from).sum();
    let max_ctx = max_ctx.max(packed_rows + 64).next_multiple_of(64).max(4096);
    let lanes = 2 * m;
    let mut eng = load::engine_from_dgxw(&dgxw, Options { max_ctx, max_rows: 32, lanes, snapshots: n_snap.max(1), ..Options::default() })?;
    let cfg = dgx_model::ModelConfig::from_file(&dgx_model::default_checkpoint_dir().unwrap().join("config.json"))?;
    let cs = dgx_engine::rope::cos_sin_table(max_ctx + 16, cfg.text_config.rope_parameters.rope_theta);
    let head = DraftHead::new_pooled(&eng.ctx, &eng.module, &eng.weights, &cs, 32, max_ctx)?;
    eng.prefill_reserve(cases.iter().map(|c| c.end() - c.from).sum())?;
    let mut mr = MultiRound::new_with(&mut eng, head, depth, depth, 0.0)?;
    mr.driver.adapt = false;
    mr.driver.caps_by_lanes = None;

    // 1. Solo: one pass per case on lane c.
    for (c, case) in cases.iter().enumerate() {
        setup(&mut eng, c, case, case.hit.map_or(0, |h| h.1))?;
        mr.prefill_guard(&mut eng, true);
        eng.lane = c;
        eng.pos = case.from;
        eng.prefill_begin_snap(&case.prompt[case.from..case.end()], &solo_slots[c])?;
        mr.push_prefill_ple(&mut eng);
        while eng.prefill_layer()? {}
        eng.prefill_finish_async()?;
        eng.prefill_mtp_kv(&mr.head.mtp_kv(), case.prompt[case.end()])?;
        mr.prefill_guard(&mut eng, false);
        eng.lane = 0;
    }
    eng.stream.synchronize()?;
    eprintln!("solo passes done");

    // 2. Packed: every case in one pass on lane m + c (a hit reads the solo source lane's pages).
    for (c, case) in cases.iter().enumerate() {
        setup(&mut eng, m + c, case, case.hit.map_or(0, |h| h.1))?;
    }
    mr.prefill_guard(&mut eng, true);
    let seqs: Vec<(usize, usize, &[u32], &[i32])> =
        cases.iter().enumerate().map(|(c, case)| (m + c, case.from, &case.prompt[case.from..case.end()], &packed_slots[c][..])).collect();
    eng.prefill_begin_packed(&seqs)?;
    mr.push_prefill_ple(&mut eng);
    while eng.prefill_layer()? {}
    eng.prefill_finish_async()?;
    let lasts: Vec<u32> = cases.iter().map(|c| c.prompt[c.end()]).collect();
    eng.prefill_mtp_kv_packed(&mr.head.mtp_kv(), &lasts)?;
    mr.prefill_guard(&mut eng, false);
    eng.lane = 0;
    eng.stream.synchronize()?;
    eprintln!("packed pass done ({} rows)", seqs.iter().map(|s| s.2.len()).sum::<usize>());

    // 3. State, pair by pair.
    eprintln!("depth {depth}, {m} cases, {lanes} lanes, {n_snap} snapshot slots");
    let mut ok = true;
    for (c, case) in cases.iter().enumerate() {
        let n_pages = case.end().div_ceil(64);
        let pairs = [
            ("lane state, KV pages", eng.lane_fingerprint(c, n_pages)?, eng.lane_fingerprint(m + c, n_pages)?),
            ("MTP KV and ring", eng.mtp_fingerprint(c, n_pages)?, eng.mtp_fingerprint(m + c, n_pages)?),
        ];
        for (what, solo, packed) in pairs {
            let same = solo == packed;
            ok &= same;
            println!("{:14} {what:22} solo {solo:016x} packed {packed:016x} {}", case.name, if same { "same" } else { "DIFFER" });
        }
        for (k, (&s, &p)) in solo_slots[c].iter().zip(&packed_slots[c]).enumerate() {
            if s < 0 || p < 0 {
                continue;
            }
            let (fs, fp) = (eng.snapshot_fingerprint(s as usize)?, eng.snapshot_fingerprint(p as usize)?);
            ok &= fs == fp;
            println!("{:14} snapshot {k} (slots {s}, {p})   solo {fs:016x} packed {fp:016x} {}", case.name, if fs == fp { "same" } else { "DIFFER" });
        }
    }

    // 4. The first rounds: every lane greedy, all together.
    for (c, case) in cases.iter().enumerate() {
        for lane in [c, m + c] {
            mr.start(&eng, lane, &case.prompt, SampleSeq { temperature: 0.0, seed: lane as u64, ..Default::default() }, depth)?;
        }
    }
    let mut got: Vec<Vec<u32>> = vec![Vec::new(); lanes];
    let t0 = std::time::Instant::now();
    while got.iter().any(|g| g.len() < n_tok) {
        mr.pump(&mut eng)?;
        let ev = mr.poll(&mut eng);
        anyhow::ensure!(ev.error == 0, "device error bits {:#x}", ev.error);
        for (g, e) in got.iter_mut().zip(ev.tokens) {
            g.extend(e);
        }
        if t0.elapsed().as_secs() > 120 {
            bail!("rounds timed out: {:?} tokens per lane", got.iter().map(Vec::len).collect::<Vec<_>>());
        }
    }
    for l in 0..lanes {
        mr.stop(l);
    }
    mr.pump(&mut eng)?;
    mr.drain(&mut eng)?;
    for (c, case) in cases.iter().enumerate() {
        let (solo, packed) = (&got[c][..n_tok], &got[m + c][..n_tok]);
        ok &= solo == packed;
        println!("{:14} first {n_tok} tokens {} solo {:?}", case.name, if solo == packed { "same" } else { "DIFFER" }, &solo[..8.min(n_tok)]);
        if solo != packed {
            println!("{:14}                        packed {:?}", case.name, &packed[..8.min(n_tok)]);
        }
    }
    if !ok {
        bail!("the packed pass differs from the solo passes");
    }
    println!("packed pass bit-identical to solo passes ({m} cases)");
    Ok(())
}
