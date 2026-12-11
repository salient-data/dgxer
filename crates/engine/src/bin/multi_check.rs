//! Multi-lane speculative rounds (MultiRound) against each sequence
//! decoded alone (SpecRound::adopt, one lane): greedy, fixed draft depth, on
//! the first `--lanes` prompts of the MTP reference request file. Half the
//! lanes start first; the rest join after a few rounds while the others run.
//! Every lane's tokens must equal its run alone.
//!
//! ```text
//! multi_check [--lanes 4] [--tokens 64] [--depth 4] [--overlap] [--steady [--fixed] [--skip 3]] [--stop 0.0] [--batch-depth 3] [--grammar] [--queue 2] [--dgxw FILE]
//!             [--n1 FILE [--count 8] [--dump OUT.jsonl]] [--exact]
//! ```
//! Copy drafts follow the environment (`DGX_COPY=0` turns them off);
//! the engine's rows per sequence cover the copy width. `--exact` turns on the
//! row-identity debug switches (one lane only), so greedy output does not
//! depend on how many rows a round verifies: with `--n1 FILE --dump OUT`, runs
//! with copy drafts on and off must dump the same tokens.
//!
//! `DGX_ROUND_ROWS=48|64` lets a round verify that many rows over
//! all lanes (padded row tiers above 32); `--lanes 8 --fixed` then runs 8 lanes of
//! up to `--depth` + 1 rows each, and every lane must still equal its run alone.
//! `DGX_ROUND_PAD_MIN=N` (debug, N <= 32, not with `--exact`) runs every round of
//! fewer than N rows in the N-row body with padding rows: its `--dump` must equal
//! the dump without it.
//!
//! `--turns` (completion-state cache; `--lanes 2` or more): turn 1 of
//! the first prompt runs on lane 0 with the device stop at EOS or `--tokens`;
//! its pending GDN rows are folded and its state snapshotted at the committed
//! length L. Turn 2 (turn 1's conversation, its stop token, then the second
//! prompt's first 64 tokens as the user's next message) then runs twice, alone
//! each time, greedy: on lane 1 from the snapshot (lane 0's full KV pages, the
//! partial page copied: the cache's path) and on lane 0 itself, which continues
//! from its own state (served continuously). Both must emit the same tokens.
//!
//! `--turns-packed` (`--lanes 4`): after turn 1, lanes 1 and 2 both restore from
//! the snapshot (shared full pages, each its own copy of the partial page) and
//! one packed prefill pass runs them from L together with a fresh prompt on
//! lane 3, as batch admission does; then the three decode together. Run it
//! under compute-sanitizer memcheck (`--queue 1`): it must report no errors.
//!
//! rc48-l64w, the grid-stride check: `--engine-lanes M` builds the engine and the round for M lanes (M >= --lanes),
//! `--lane-map a,b,..` runs prompt i together on lane map[i] (default 0, 1, ..), so a few lanes of a wide engine
//! run at scattered indices (e.g. 3,40,63,17: every forward has fewer rows than sequences, the grid-stride
//! launches); `--retire K` stops prompt 0's lane once it has K tokens, while the others keep decoding (a
//! retirement mid-generation; the joining half is the admission). Each lane must still equal its run alone, and
//! every lane prints an FNV-64 of its tokens ("fnv lane L prompt i: N tokens H"), so runs with
//! DGX_GRID_STRIDE=0 and =1 compare line for line.
//! Needs the whole model: run under the GPU lock.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use dgx_engine::Options;
use dgx_engine::round_forward::{MultiRound, SpecRound};
use dgx_spec::draft::DraftHead;
use dgx_spec::sample::SampleSeq;

#[path = "common/load.rs"]
mod load;

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Prefills `prompt[..n - 1]` into `lane` (layer-major, MTP pass) and starts it.
/// With `overlap`, the rounds keep running meanwhile (the prefill path is
/// stream-ordered); otherwise the round queue is drained first.
fn admit(eng: &mut dgx_engine::Engine, mr: &mut MultiRound, lane: usize, prompt: &[u32], depth: u32, overlap: bool, got: &mut [Vec<u32>]) -> Result<()> {
    let dbg = std::env::var_os("DGX_ROUND_DEBUG").is_some();
    if dbg {
        eprintln!("admit lane {lane}: {} tokens, {} rounds in flight", prompt.len(), mr.in_flight());
    }
    if !overlap {
        // The drained rounds' tokens belong to the running lanes.
        for (g, e) in got.iter_mut().zip(mr.drain(eng)?.tokens) {
            g.extend(e);
        }
    }
    let mark = |what: &str| {
        if dbg {
            eprintln!("  lane {lane}: {what}");
        }
    };
    eng.lane = lane;
    eng.reset()?;
    mark("reset");
    mr.prefill_guard(eng, true);
    let n = prompt.len();
    eng.prefill_begin(&prompt[..n - 1])?;
    mark("prefill_begin");
    mr.push_prefill_ple(eng);
    mark("PLE rows pushed");
    while eng.prefill_layer()? {}
    mark("layers enqueued");
    eng.prefill_finish_async()?;
    mark("finish enqueued");
    eng.prefill_mtp_kv(&mr.head.mtp_kv(), prompt[n - 1])?;
    mr.prefill_guard(eng, false);
    eng.lane = 0;
    if dbg {
        eprintln!("admit lane {lane}: prefill and MTP pass enqueued");
    }
    mr.start(eng, lane, prompt, SampleSeq { temperature: 0.0, seed: lane as u64, ..Default::default() }, depth)?;
    mark("started");
    Ok(())
}

/// Copy-draft totals: lane-rounds that verified copied drafts, the drafts, the accepted ones.
fn print_copy(mr: &MultiRound) {
    let d = &mr.driver;
    match mr.copy.as_ref() {
        None => println!("copy drafts: off"),
        Some(ix) => println!(
            "copy drafts (K {}, width {}): {} lane-rounds, {} drafts, {} accepted ({:.1}%)",
            ix.cfg.k,
            mr.bufs.copy.map_or(0, |c| c.width),
            d.copy_rounds,
            d.copy_drafted,
            d.copy_accepted,
            100.0 * d.copy_accepted as f64 / d.copy_drafted.max(1) as f64
        ),
    }
}

/// Per emitted token: its logprob and the row's 20 most likely tokens with theirs.
type TokLp = (f32, Vec<(u32, f32)>);

/// Pumps `lane` (running alone) until the host has `n` tokens or an EOS, posts
/// its STOP and drains the rounds; returns its tokens through the stop, with
/// their logprobs.
fn run_alone(eng: &mut dgx_engine::Engine, mr: &mut MultiRound, lane: usize, n: usize) -> Result<(Vec<u32>, Vec<TokLp>)> {
    let eos = [248044u32, 248046];
    let (mut got, mut lps) = (Vec::new(), Vec::new());
    let t0 = Instant::now();
    loop {
        mr.pump(eng)?;
        let ev = mr.poll(eng);
        anyhow::ensure!(ev.error == 0, "device error bits {:#x}", ev.error);
        got.extend(&ev.tokens[lane]);
        lps.extend(ev.logprobs.get(lane).cloned().unwrap_or_default());
        if let Some(k) = got.iter().position(|t| eos.contains(t)) {
            got.truncate(k + 1);
            break;
        }
        if got.len() >= n {
            got.truncate(n);
            break;
        }
        anyhow::ensure!(t0.elapsed().as_secs() < 300, "lane {lane}: timed out");
    }
    lps.truncate(got.len());
    let op = mr.stop(lane);
    while mr.applied < op || mr.in_flight() > 0 {
        mr.pump(eng)?;
        mr.poll(eng);
        anyhow::ensure!(t0.elapsed().as_secs() < 300, "lane {lane}: stop not applied");
    }
    Ok((got, lps))
}

/// KL(p || q) of two rows' top-20 distributions, each renormalised over its 20;
/// a token in p's top 20 but not q's gets q's smallest logprob there.
fn top20_kl(p: &[(u32, f32)], q: &[(u32, f32)]) -> f64 {
    let norm = |v: &[(u32, f32)]| {
        let m = v.iter().map(|x| x.1 as f64).fold(f64::NEG_INFINITY, f64::max);
        let z = m + v.iter().map(|x| (x.1 as f64 - m).exp()).sum::<f64>().ln();
        v.iter().map(|x| (x.0, x.1 as f64 - z)).collect::<Vec<_>>()
    };
    let (p, q) = (norm(p), norm(q));
    let q_min = q.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
    p.iter().map(|&(t, lp)| lp.exp() * (lp - q.iter().find(|x| x.0 == t).map_or(q_min, |x| x.1))).sum()
}

/// Prefills `prompt[from..n - 1]` into `lane` from its current state (layer-major,
/// MTP pass) and starts it greedy at `depth`, with the device stop `dstop` and budget `room`.
fn prefill_from(eng: &mut dgx_engine::Engine, mr: &mut MultiRound, lane: usize, prompt: &[u32], from: usize, depth: u32, dstop: Option<&[u32]>, room: u32) -> Result<()> {
    let n = prompt.len();
    eng.lane = lane;
    eng.pos = from;
    mr.prefill_guard(eng, true);
    eng.prefill_begin(&prompt[from..n - 1])?;
    mr.push_prefill_ple(eng);
    while eng.prefill_layer()? {}
    eng.prefill_finish_async()?;
    eng.prefill_mtp_kv(&mr.head.mtp_kv(), prompt[n - 1])?;
    mr.prefill_guard(eng, false);
    eng.lane = 0;
    mr.set_dstop(lane, dstop);
    mr.set_room(lane, room);
    mr.start(eng, lane, prompt, SampleSeq { temperature: 0.0, seed: lane as u64, ..Default::default() }, depth)?;
    Ok(())
}

/// Turn 1 of `p1` on lane 0 with the device stop, folded and saved in snapshot 0;
/// returns turn 2's prompt (turn 1, its stop or last token, then `user`) and the
/// committed length L.
fn turn_one(eng: &mut dgx_engine::Engine, mr: &mut MultiRound, p1: &[u32], user: &[u32], n_tok: usize, depth: u32) -> Result<(Vec<u32>, usize, u32)> {
    let eos = [248044u32, 248046];
    eng.lane = 0;
    eng.reset()?;
    prefill_from(eng, mr, 0, p1, 0, depth, Some(&eos), n_tok as u32)?;
    let (g1, _) = run_alone(eng, mr, 0, n_tok)?;
    let (len, replay) = mr.held(0).ok_or_else(|| anyhow::anyhow!("lane 0 did not stop on the device"))?;
    let l = len as usize;
    anyhow::ensure!(l + 1 == p1.len() + g1.len(), "device length {l}, host {} + {}", p1.len(), g1.len());
    eng.fold_lane(0, replay)?;
    eng.save_snapshot(0, 0)?;
    let mut p2: Vec<u32> = p1.iter().chain(&g1).copied().collect();
    p2.extend(user);
    Ok((p2, l, replay))
}

/// Restores snapshot 0 (lane 0's state at `l`) into `lane` as the cache does: lane
/// 0's full KV pages shared, its partial page copied into the lane's own, the PLE
/// context from `p2[..l]`.
fn restore_like_cache(eng: &mut dgx_engine::Engine, lane: usize, p2: &[u32], l: usize) -> Result<()> {
    let ppl = eng.kv_pages().1;
    let full = l / 64;
    let row: Vec<u32> = (0..full as u32).chain((full..ppl).map(|i| (lane * ppl + i) as u32)).collect();
    eng.set_page_row(lane, 0, &row)?;
    if l % 64 != 0 {
        eng.copy_kv_page(full as u32, (lane * ppl + full) as u32)?;
    }
    eng.restore_snapshot(0, lane)?;
    eng.set_ple_prefix(lane, &p2[..l]);
    Ok(())
}

/// `--turns-packed` (module docs).
fn turns_packed_check(eng: &mut dgx_engine::Engine, mr: &mut MultiRound, prompts: &[Vec<u32>], n_tok: usize, depth: u32) -> Result<()> {
    anyhow::ensure!(prompts.len() >= 4 && eng.lanes() >= 4, "--turns-packed needs --lanes 4 or more");
    let (p2, l, replay) = turn_one(eng, mr, &prompts[0], &prompts[1][..prompts[1].len().min(64)], n_tok, depth)?;
    for lane in [1, 2] {
        restore_like_cache(eng, lane, &p2, l)?;
    }
    // A fresh prompt on lane 3, packed with lanes 1 and 2 (each from l), as batch admission does.
    let p3 = &prompts[3];
    eng.lane = 3;
    eng.reset()?;
    let n2 = p2.len();
    let seqs: Vec<(usize, usize, &[u32], &[i32])> = vec![(3, 0, &p3[..p3.len() - 1], &[]), (1, l, &p2[l..n2 - 1], &[]), (2, l, &p2[l..n2 - 1], &[])];
    mr.prefill_guard(eng, true);
    eng.prefill_begin_packed(&seqs)?;
    mr.push_prefill_ple(eng);
    while eng.prefill_layer()? {}
    eng.prefill_finish_async()?;
    eng.prefill_mtp_kv_packed(&mr.head.mtp_kv(), &[p3[p3.len() - 1], p2[n2 - 1], p2[n2 - 1]])?;
    mr.prefill_guard(eng, false);
    eng.lane = 0;
    for (lane, p) in [(3, p3.as_slice()), (1, p2.as_slice()), (2, p2.as_slice())] {
        mr.set_dstop(lane, None);
        mr.set_room(lane, 0);
        mr.start(eng, lane, p, SampleSeq { temperature: 0.0, seed: lane as u64, ..Default::default() }, depth)?;
    }
    // All three together until each has n_tok tokens or an EOS.
    let eos = [248044u32, 248046];
    let mut got = vec![Vec::new(); eng.lanes()];
    let t0 = Instant::now();
    while [1usize, 2, 3].iter().any(|&q| got[q].len() < n_tok && !got[q].iter().any(|t| eos.contains(t))) {
        mr.pump(eng)?;
        let ev = mr.poll(eng);
        anyhow::ensure!(ev.error == 0, "device error bits {:#x}", ev.error);
        for (g, e) in got.iter_mut().zip(ev.tokens) {
            g.extend(e);
        }
        anyhow::ensure!(t0.elapsed().as_secs() < 300, "timed out");
    }
    for lane in [1, 2, 3] {
        mr.stop(lane);
    }
    mr.drain(eng)?;
    let same = got[1].iter().zip(&got[2]).take_while(|(a, b)| a == b).count();
    println!(
        "turns-packed: L {l} (replay {replay}); packed pass: lane 3 fresh {} rows, lanes 1 and 2 restored at {l}, {} rows each; tokens {} / {} / {}; lanes 1 and 2 agree on {same}",
        p3.len() - 1,
        n2 - 1 - l,
        got[1].len(),
        got[2].len(),
        got[3].len()
    );
    Ok(())
}

/// `--turns` (module docs).
fn turns_check(eng: &mut dgx_engine::Engine, mr: &mut MultiRound, prompts: &[Vec<u32>], n_tok: usize, depth: u32) -> Result<()> {
    anyhow::ensure!(prompts.len() >= 2 && eng.lanes() >= 2, "--turns needs --lanes 2 or more");
    let (p2, l, replay) = turn_one(eng, mr, &prompts[0], &prompts[1][..prompts[1].len().min(64)], n_tok, depth)?;
    let p1 = &prompts[0];
    let g1_len = p2.len() - p1.len() - prompts[1].len().min(64);
    // Cache path on lane 1.
    restore_like_cache(eng, 1, &p2, l)?;
    prefill_from(eng, mr, 1, &p2, l, depth, None, 0)?;
    let (b, b_lp) = run_alone(eng, mr, 1, n_tok)?;
    // Continuous path on lane 0: its own folded state at l.
    eng.set_ple_prefix(0, &p2[..l]);
    prefill_from(eng, mr, 0, &p2, l, depth, None, 0)?;
    let (c, c_lp) = run_alone(eng, mr, 0, n_tok)?;
    let same = b.iter().zip(&c).take_while(|(x, y)| x == y).count();
    // Draft depth: --fixed draws every round the same depth (the rows a round
    // verifies change its arithmetic, so only then must the paths agree bit for bit);
    // otherwise the cost model picks depths from measured round times.
    let mode = if mr.driver.adapt || mr.driver.caps_by_lanes.is_some() { "depth by cost model / lanes" } else { "fixed depth" };
    println!(
        "turns ({mode}): turn 1 {} + {} tokens, L {l}, replay {replay}; turn 2 prompt {} (restored {l}, prefilled {}); cache {} vs continuous {} tokens: {}",
        p1.len(),
        g1_len,
        p2.len(),
        p2.len() - 1 - l,
        b.len(),
        c.len(),
        if b == c { "IDENTICAL".to_string() } else { format!("DIFFER at {same}") }
    );
    // Over the shared prefix: the emitted token's logprob gap and the top-20 KL
    // (continuous || cache) per token; at the first difference, each path's top-2 gap.
    let k = same.min(b_lp.len()).min(c_lp.len());
    if k > 0 {
        let dlp: Vec<f64> = (0..k).map(|i| (b_lp[i].0 - c_lp[i].0).abs() as f64).collect();
        let kl: Vec<f64> = (0..k).map(|i| top20_kl(&c_lp[i].1, &b_lp[i].1)).collect();
        println!(
            "turns: shared {k} tokens: |dlogprob| mean {:.2e} max {:.2e}; top-20 KL mean {:.2e} max {:.2e}",
            dlp.iter().sum::<f64>() / k as f64,
            dlp.iter().cloned().fold(0.0, f64::max),
            kl.iter().sum::<f64>() / k as f64,
            kl.iter().cloned().fold(0.0, f64::max)
        );
    }
    if b != c && same < b_lp.len() && same < c_lp.len() {
        let gap = |v: &TokLp| v.1.get(1).map_or(f32::NAN, |s| v.1[0].1 - s.1);
        println!(
            "turns: first difference at {same}: cache {} (top-2 gap {:.4} nats), continuous {} (top-2 gap {:.4} nats); top-20 KL there {:.2e}",
            b[same],
            gap(&b_lp[same]),
            c[same],
            gap(&c_lp[same]),
            top20_kl(&c_lp[same].1, &b_lp[same].1)
        );
    }
    anyhow::ensure!(b == c, "cache path and continuous path differ");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let lanes: usize = arg(&args, "--lanes", 4);
    let engine_lanes: usize = arg(&args, "--engine-lanes", lanes);
    anyhow::ensure!(engine_lanes >= lanes, "--engine-lanes {engine_lanes} < --lanes {lanes}");
    let lane_map: Vec<usize> = match args.iter().position(|a| a == "--lane-map") {
        Some(i) => args[i + 1].split(',').map(|x| x.trim().parse::<usize>()).collect::<Result<_, _>>()?,
        None => (0..lanes).collect(),
    };
    anyhow::ensure!(lane_map.len() == lanes, "--lane-map has {} lanes, --lanes {lanes}", lane_map.len());
    anyhow::ensure!(lane_map.iter().all(|&l| l < engine_lanes), "--lane-map {lane_map:?}: a lane >= --engine-lanes {engine_lanes}");
    anyhow::ensure!((1..lanes).all(|i| !lane_map[..i].contains(&lane_map[i])), "--lane-map {lane_map:?} repeats a lane");
    let retire: usize = arg(&args, "--retire", 0);
    let n_tok: usize = arg(&args, "--tokens", 64);
    let depth: u32 = arg(&args, "--depth", 4);
    // --overlap: lanes join while the others' rounds stay queued (no drain).
    let overlap = args.iter().any(|a| a == "--overlap");
    let max_ctx = 4096;
    // --dgxw FILE: another packed weight file (e.g. FP4-Local; set DGX_CHECKPOINT to its checkpoint too).
    let dgxw: PathBuf = arg(&args, "--dgxw", PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let copy = dgx_engine::copy_index::CopyConfig::from_env()?;
    let copy_rows = if copy.enabled { copy.max_width.min(31) as usize + 1 } else { 0 };
    let exact = args.iter().any(|a| a == "--exact");
    anyhow::ensure!(!exact || lanes == 1, "--exact needs --lanes 1 (one-row QSA launches cover one sequence)");
    let seq_rows = (depth as usize + 1).max(9).max(copy_rows);
    // --turns: the completion-state cache check, which needs a snapshot slot.
    let turns_packed = args.iter().any(|a| a == "--turns-packed");
    let turns = turns_packed || args.iter().any(|a| a == "--turns");
    let snapshots = if turns { 2 } else { 0 };
    let round_rows = dgx_spec::round::round_rows_env();
    let mut eng = load::engine_from_dgxw(
        &dgxw,
        // DGX_ROUND_ROWS (32 default; 48 or 64: the padded row tiers) sizes the
        // engine's rows and the draft head's catch-up; MultiRound reads it for the round.
        Options { max_ctx, max_rows: round_rows, lanes: engine_lanes, seq_rows, snapshots, debug_gdn_round_rows: exact, debug_qsa_row_launches: exact, ..Options::default() },
    )?;
    let cfg = dgx_model::ModelConfig::from_file(&dgx_model::default_checkpoint_dir().unwrap().join("config.json"))?;
    let cs = dgx_engine::rope::cos_sin_table(max_ctx + 16, cfg.text_config.rope_parameters.rope_theta);
    // --steady: every lane running: no runs alone, all
    // lanes start together on prose prompts, adaptive depth unless --fixed; the window
    // runs from the first round with every lane on until the first lane has --tokens.
    let steady = args.iter().any(|a| a == "--steady");
    let fixed = args.iter().any(|a| a == "--fixed");
    let skip: usize = arg(&args, "--skip", if steady { 3 } else { 0 });
    let prompts: Vec<Vec<u32>> = std::fs::read_to_string("results/mtp-ref/requests.jsonl")?
        .lines()
        .skip(skip)
        .take(lanes)
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
        })
        .collect();

    // Alone: each prompt on lane 0, one sequence per round.
    let mut head = DraftHead::new_pooled(&eng.ctx, &eng.module, &eng.weights, &cs, round_rows, max_ctx)?;
    let mut alone = Vec::new();
    // --no-alone: skip the reference runs (comparison then reports nothing).
    let no_alone = steady || turns || args.iter().any(|a| a == "--no-alone" || a == "--n1");
    for (i, p) in prompts.iter().enumerate() {
        if no_alone {
            alone.push(Vec::new());
            continue;
        }
        eng.lane = 0;
        eng.reset()?;
        eng.prefill(&p[..p.len() - 1])?;
        let mut sr = SpecRound::adopt(&mut eng, head, p, SampleSeq { temperature: 0.0, seed: i as u64, ..Default::default() }, depth, 0.0)?;
        sr.driver.adapt = false;
        let out = sr.generate(&mut eng, n_tok, &[])?;
        eprintln!("alone {i}: {} tokens", out.len());
        alone.push(out);
        head = sr.finish(&mut eng)?;
    }

    // Together: lanes 0 .. lanes/2 first, the rest join after 6 rounds.
    // --turns prefills turn 2: the first prompt, a reply and 64 more tokens.
    eng.prefill_reserve(prompts.iter().map(|p| p.len()).max().unwrap() + if turns { n_tok + 64 } else { 0 })?;
    eprintln!("capturing the {engine_lanes}-lane round ({lanes} run, lanes {lane_map:?})");
    let stop: f32 = arg(&args, "--stop", 0.0);
    let batch: u32 = arg(&args, "--batch-depth", dgx_engine::round_forward::BATCH_DEPTH);
    let mut mr = MultiRound::new_with(&mut eng, head, depth, batch, stop)?;
    eprintln!("captured");
    // --queue N: rounds kept queued (default 2; 1 under compute-sanitizer).
    mr.queue = arg(&args, "--queue", mr.queue);
    // Default: MultiRound's depth by lanes on; --fixed: --depth for every lane;
    // --adaptive: the cost model.
    if fixed {
        mr.driver.caps_by_lanes = None;
    }
    if args.iter().any(|a| a == "--adaptive") {
        mr.driver.caps_by_lanes = None;
    }
    if fixed {
        mr.driver.adapt = false;
    }
    if turns_packed {
        return turns_packed_check(&mut eng, &mut mr, &prompts, n_tok, depth);
    }
    if turns {
        return turns_check(&mut eng, &mut mr, &prompts, n_tok, depth);
    }
    // --n1 FILE: one request at a time on lane 0, over the
    // prompts of FILE ({prompt_token_ids} lines; --skip, --count), each from its
    // first token until --tokens or EOS; --dump writes the tokens.
    if let Some(file) = args.iter().position(|a| a == "--n1").map(|i| args[i + 1].clone()) {
        let count: usize = arg(&args, "--count", 8);
        let eos = [248044u32, 248046];
        let ps: Vec<Vec<u32>> = std::fs::read_to_string(&file)?
            .lines()
            .skip(arg(&args, "--skip", 0))
            .take(count)
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect())
            .collect();
        let (mut toks, mut rounds) = (0usize, 0usize);
        let mut dump = match args.iter().position(|a| a == "--dump") {
            Some(i) => Some(std::fs::File::create(&args[i + 1])?),
            None => None,
        };
        for (i, p) in ps.iter().enumerate() {
            admit(&mut eng, &mut mr, 0, p, depth, false, &mut vec![Vec::new(); lanes])?;
            let mut got: Vec<u32> = Vec::new();
            let mut started = false;
            let (mut r, mut first_len) = (0usize, 0usize);
            loop {
                mr.pump(&mut eng)?;
                let ev = mr.poll(&mut eng);
                anyhow::ensure!(ev.error == 0, "device error bits {:#x}", ev.error);
                if started {
                    r += ev.rounds.len();
                }
                got.extend(&ev.tokens[0]);
                if !started && !got.is_empty() {
                    started = true;
                    first_len = got.len();
                }
                if got.len() >= n_tok || got.iter().any(|t| eos.contains(t)) {
                    break;
                }
            }
            let n = got.iter().position(|t| eos.contains(t)).map_or(got.len(), |k| k + 1).min(n_tok) - first_len;
            eprintln!("request {i}: {n} tokens, {:.2} per round", n as f64 / r.max(1) as f64);
            if let Some(f) = dump.as_mut() {
                use std::io::Write;
                got.truncate(first_len + n);
                writeln!(f, "{}", serde_json::json!({ "request": i, "tokens": got }))?;
            }
            toks += n;
            rounds += r;
            mr.stop(0);
            mr.pump(&mut eng)?;
            mr.drain(&mut eng)?;
        }
        println!(
            "N=1 {file} ({} requests), depth {depth} stop {stop} {}: {toks} tokens, {:.2} tokens per round",
            ps.len(),
            if fixed { "fixed" } else { "adaptive" },
            toks as f64 / rounds.max(1) as f64
        );
        print_copy(&mr);
        return Ok(());
    }
    if steady {
        for (l, p) in prompts.iter().enumerate() {
            admit(&mut eng, &mut mr, l, p, depth, true, &mut vec![Vec::new(); lanes])?;
        }
        let mut got: Vec<Vec<u32>> = vec![Vec::new(); lanes];
        let (mut on, mut base, mut rounds) = (false, 0usize, 0usize);
        let t0 = Instant::now();
        loop {
            mr.pump(&mut eng)?;
            let ev = mr.poll(&mut eng);
            anyhow::ensure!(ev.error == 0, "device error bits {:#x}", ev.error);
            for (g, e) in got.iter_mut().zip(ev.tokens) {
                g.extend(e);
            }
            if !on && mr.driver.on.iter().all(|&o| o) {
                on = true;
                base = got.iter().map(|g| g.len()).sum();
            }
            if on {
                rounds += ev.rounds.len();
            }
            if got.iter().any(|g| g.len() >= n_tok) {
                break;
            }
            if t0.elapsed().as_secs() > 200 {
                anyhow::bail!("timed out");
            }
        }
        let total: usize = got.iter().map(|g| g.len()).sum::<usize>() - base;
        println!(
            "steady {lanes} lanes (prompts {skip}..{}), depth {depth} batch {batch} stop {stop} {}: {total} tokens in {rounds} rounds, {:.2} tokens per lane-round",
            skip + lanes,
            if fixed { "fixed" } else if mr.driver.caps_by_lanes.is_none() { "adaptive" } else { "by lanes on" },
            total as f64 / (rounds * lanes) as f64
        );
        print_copy(&mr);
        // Stop every lane and let the queued rounds finish (they wait on PLE rows the host submits).
        for l in 0..lanes {
            mr.stop(l);
        }
        mr.pump(&mut eng)?;
        mr.drain(&mut eng)?;
        return Ok(());
    }
    mr.driver.adapt = false;
    mr.driver.caps_by_lanes = None;
    // --grammar: lane 0 is grammar-constrained to token ids below GRAMMAR_IDS (the
    // mask republished after every token); the other lanes must stay identical.
    const GRAMMAR_IDS: u32 = 1000;
    let grammar = args.iter().any(|a| a == "--grammar");
    anyhow::ensure!(!grammar || lane_map.iter().enumerate().all(|(i, &l)| i == l), "--grammar runs on the default lane map");
    let mut g_emitted = 0u32;
    let (mut g_checked, mut g_bad) = (0usize, 0usize);
    if grammar {
        mr.set_constrained(0, true);
        for (w, m) in mr.mask_slot(0).iter_mut().enumerate() {
            let lo = (w * 32) as u32;
            *m = if lo + 32 <= GRAMMAR_IDS { u32::MAX } else if lo >= GRAMMAR_IDS { 0 } else { (1u32 << (GRAMMAR_IDS - lo)) - 1 };
        }
    }
    // Tokens per engine lane; prompt i runs on lane_map[i].
    let mut got: Vec<Vec<u32>> = vec![Vec::new(); engine_lanes];
    let first = lanes.div_ceil(2);
    let mut retired = false;
    // DGX_CHECK_TIMEOUT: seconds before the round loop gives up (default 120;
    // tools/sanitize.sh raises it, as the run is many times slower under compute-sanitizer).
    let limit: u64 = std::env::var("DGX_CHECK_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
    for l in 0..first {
        admit(&mut eng, &mut mr, lane_map[l], &prompts[l], depth, overlap, &mut got)?;
        if grammar && l == 0 {
            mr.publish_mask(0, 0);
        }
    }
    let t = Instant::now();
    let t0 = t;
    let mut rounds = 0usize;
    let (mut lp_checked, mut lp_bad) = (0usize, 0usize);
    let mut joined = false;
    let dbg = std::env::var_os("DGX_ROUND_DEBUG").is_some();
    let mut iter = 0u64;
    loop {
        iter += 1;
        if dbg && iter.is_power_of_two() {
            let tb = eng.ple.reader().table();
            eprintln!(
                "loop {iter}: {:.2} s, in flight {}; PLE version {} n {} consumed {} ready {} complete {} error {}",
                t.elapsed().as_secs_f64(),
                mr.in_flight(),
                tb.version(),
                tb.n_rows(),
                tb.consumed(),
                tb.ready(),
                tb.is_complete(),
                tb.error()
            );
            if iter == 1 {
                std::thread::sleep(std::time::Duration::from_secs(3));
                let tb = eng.ple.reader().table();
                eprintln!("after 3 s: PLE version {} n {} consumed {} ready {} complete {}", tb.version(), tb.n_rows(), tb.consumed(), tb.ready(), tb.is_complete());
            }
        }
        mr.pump(&mut eng)?;
        if dbg && iter <= 2 {
            eprintln!("pumped: in flight {}", mr.in_flight());
        }
        let ev = mr.poll(&mut eng);
        anyhow::ensure!(ev.error == 0, "device error bits {:#x}", ev.error);
        rounds += ev.rounds.len();
        // Greedy: each token is its row's argmax, so its logprob is the row's top one.
        for (l, (toks, lps)) in ev.tokens.iter().zip(&ev.logprobs).enumerate() {
            assert_eq!(toks.len(), lps.len(), "lane {l}: logprobs per token");
            if grammar && l == 0 {
                // The constrained lane: allowed tokens only, each the most likely allowed one
                // among its row's top 20.
                for (t, (lp, top)) in toks.iter().zip(lps) {
                    g_checked += 1;
                    let best = top.iter().filter(|x| x.0 < GRAMMAR_IDS).map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
                    g_bad += (*t >= GRAMMAR_IDS || (best.is_finite() && *lp < best)) as usize;
                }
                if !toks.is_empty() {
                    g_emitted += toks.len() as u32;
                    mr.publish_mask(0, g_emitted);
                }
                continue;
            }
            for (t, (lp, top)) in toks.iter().zip(lps) {
                lp_checked += 1;
                lp_bad += (top[0].0 != *t || *lp != top[0].1 || !(*lp <= 0.0)) as usize;
            }
        }
        if std::env::var_os("DGX_ROUND_DEBUG").is_some() && !ev.rounds.is_empty() {
            let t = eng.ple.reader().table();
            eprintln!(
                "{:.2} s: rounds {:?} done, applied {}, lanes on {:?}, tokens {:?}; PLE version {} consumed {} ready {} complete {}",
                t0.elapsed().as_secs_f64(),
                ev.rounds,
                ev.applied,
                mr.driver.on,
                got.iter().map(|g| g.len()).collect::<Vec<_>>(),
                t.version(),
                t.consumed(),
                t.ready(),
                t.is_complete()
            );
        }
        for (g, e) in got.iter_mut().zip(ev.tokens) {
            g.extend(e);
        }
        if !joined && rounds >= 6 {
            for (l, p) in prompts.iter().enumerate().skip(first) {
                admit(&mut eng, &mut mr, lane_map[l], p, depth, overlap, &mut got)?;
            }
            joined = true;
        }
        if retire > 0 && !retired && got[lane_map[0]].len() >= retire {
            // Retire prompt 0's lane mid-generation; the others keep decoding in the same graph.
            mr.stop(lane_map[0]);
            retired = true;
            eprintln!("retired lane {} at {} tokens", lane_map[0], got[lane_map[0]].len());
        }
        if joined
            && (0..lanes).all(|i| {
                let g = &got[lane_map[i]];
                (i == 0 && retired) || g.len() >= if grammar && i == 0 { n_tok / 4 } else { n_tok }
            })
        {
            break;
        }
        if t.elapsed().as_secs() > limit {
            anyhow::bail!("timed out: {:?} tokens per lane after {rounds} rounds", got.iter().map(|g| g.len()).collect::<Vec<_>>());
        }
    }
    for i in 0..lanes {
        if !(i == 0 && retired) {
            mr.stop(lane_map[i]);
        }
    }
    mr.pump(&mut eng)?;
    let ev = mr.drain(&mut eng)?;
    for (g, e) in got.iter_mut().zip(ev.tokens) {
        g.extend(e);
    }
    // Back to prompt order.
    let got: Vec<Vec<u32>> = lane_map.iter().map(|&l| got[l].clone()).collect();
    for (i, g) in got.iter().enumerate() {
        let h = g.iter().fold(0xcbf29ce484222325u64, |h, &t| t.to_le_bytes().iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3)));
        println!("fnv lane {} prompt {i}: {} tokens {h:016x}", lane_map[i], g.len());
    }
    println!("logprobs: {lp_checked} tokens checked, {lp_bad} not their row's top logprob");
    if grammar {
        println!("grammar lane 0: {g_checked} tokens in {rounds} rounds, {g_bad} outside the mask or not its best allowed token");
        alone[0] = got[0].clone();
    }
    let total: usize = got.iter().map(|g| g.len()).sum();
    let mut same = 0;
    for l in 0..lanes {
        let k = got[l].len().min(alone[l].len());
        let ok = got[l][..k] == alone[l][..k];
        same += ok as usize;
        println!(
            "lane {} (prompt {l}): {} tokens together, {} alone; {}",
            lane_map[l],
            got[l].len(),
            alone[l].len(),
            if ok { "identical".to_string() } else { format!("DIFFER at {}", got[l].iter().zip(&alone[l]).position(|(a, b)| a != b).unwrap()) }
        );
    }
    println!("{same}/{lanes} lanes identical to their runs alone; {total} tokens in {rounds} rounds");
    Ok(())
}
