//! End-to-end checks of the GPU engine through the server's Engine trait:
//!
//! 1. `lanes`: `--lanes N` requests at once (default 6; greedy) produce the same tokens as each
//!    request run alone. The engine has max(N, 6) lanes.
//! 2. `prefix`: a long prompt run twice; the second run hits the prefix cache
//!    (its prefill starts at the deepest snapshot) and must produce the cold
//!    run's tokens. A third request extends the prompt (a multi-turn follow-up)
//!    and must match the same request on a fresh cache.
//! 3. `cancel`: a request cancelled mid-generation reports Cancelled, its lane
//!    is free by the next round, and a waiting request starts there.
//! 4. `cancelprefill`: a prompt of eight passes alone on the engine, cancelled at several points: the next request's
//!    first token must come within a quarter of the prompt's full time (the last of its runs alone, which repeat until
//!    two in a row are within 5 %, at most five). A case whose prompt had ended before the cancel is INVALID, and so is
//!    a full time that never settles; both fail the check by that name. Requests sent during such a prompt wait and
//!    leave its tokens as they are. A lane that decodes while such a prompt is dropped or cancelled finishes with the
//!    text of its run alone (run it with `--prefill-first` on Qwen3.8, its server's default). Then two prompts in one
//!    packed pass, one dropped: the other must finish.
//! 6. `multipass`: five requests decode while a prompt of two and a half
//!    passes (`--pass-rows`) is admitted; it must finish within 180 s (a pass
//!    that yields before its PLE layer deadlocks the rounds) and produce its
//!    tokens run alone. The worker drains the rounds
//!    before each later pass (`WorkerConfig::drain_at_pass`), so the next round
//!    is pumped in the gap before the pass's PLE layer on every run: a pass
//!    that yields there stalls deterministically.
//! 7. `turnlanes`: a turn-cache follow-up (the long prompt, its answer, more text)
//!    admitted while five lanes decode gives the tokens of the same follow-up
//!    admitted alone; each side on a fresh engine that served only the first turn.
//!    Stalls exit 2, as multipass. The prefix check also prints the follow-up
//!    tokens' FNV-64, so two builds compare run against run.
//! 8. `onetoken`: three 1-token prompts each finish Length with all their tokens and
//!    give the same tokens beside five decoding lanes as alone; whether the 2-token
//!    prompt [t, o1] continues with o2 .. is reported, not gated. Stalls exit 2.
//! 9. `ctxend` (only when named, at a small `--max-ctx`, `--kv-tokens 1`): one request runs to the end of its
//!    context and must finish Length with no 'KV pages exhausted' error, its length by the worker's stop rule
//!    (rc48-ctxend: sched grow()'s margin clamped to the lane row).
//!
//! Decoding is the speculative multi-lane round unless `--no-spec`, at a fixed
//! draft depth (equality checks) or, with `--production`, the serving default.
//!
//! ```text
//! serve_check [--dgxw FILE] [--tokens 48] [--long 5000] [--max-ctx 262144] [--kv-tokens 600000] [--lanes 6]
//!             [--fixed-depth 3 | --production | --no-spec] [--prefill-first] [--n 4] [checks...]
//! ```
//! `--long` beyond the longest reference prompt joins long prompts end to end.
//! ```text
//! ```
//! Needs the whole model (about 80 GB): run under the GPU lock.

use std::io::BufRead;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
#[cfg(dgx_muse)]
extern crate dgx_muse as dgx_engine;
use dgx_engine::Options;
use dgx_server::engine::{Engine, EngineEvent, FinishReason, GenerateRequest, RequestHandle, SamplingParams};
use dgx_serving::{CudaEngine, WorkerConfig};

#[cfg(not(dgx_muse))]
#[path = "../../../engine/src/bin/common/load.rs"]
mod load;
#[cfg(dgx_muse)]
use dgx_engine::load;

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn greedy(prompt: &[u32], n: u32) -> GenerateRequest {
    let params = SamplingParams { temperature: 0.0, max_tokens: n, ignore_eos: true, ..SamplingParams::default() };
    GenerateRequest { prompt: prompt.to_vec(), params, grammar: None, pictures: Vec::new() }
}

/// Drains a handle: the tokens and how it finished.
async fn collect(mut h: RequestHandle) -> Result<(Vec<u32>, FinishReason)> {
    let mut out = Vec::new();
    while let Some(e) = h.next().await {
        match e {
            EngineEvent::Token { id, .. } => out.push(id),
            EngineEvent::Finished(r) => return Ok((out, r)),
            EngineEvent::Error(m) | EngineEvent::Grammar(m) | EngineEvent::Unavailable(m) => bail!("engine error: {m}"),
        }
    }
    bail!("event stream ended without Finished")
}

async fn run_one(e: &Arc<CudaEngine>, req: GenerateRequest) -> Result<Vec<u32>> {
    Ok(collect(e.clone().submit(req)?).await?.0)
}

/// FNV-1a over the tokens' little-endian bytes: a stable fingerprint to compare runs and builds.
fn fnv64(toks: &[u32]) -> u64 {
    toks.iter().flat_map(|t| t.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

fn prompts(category: &str, n: usize, min_len: usize) -> Result<Vec<Vec<u32>>> {
    let mut out = Vec::new();
    for l in std::io::BufReader::new(std::fs::File::open("results/kl/reference-bf16.jsonl")?).lines() {
        let v: serde_json::Value = serde_json::from_str(&l?)?;
        let ids: Vec<u32> = v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
        if v["category"] == category && ids.len() >= min_len {
            out.push(ids);
            if out.len() == n {
                break;
            }
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw: PathBuf = arg(&args, "--dgxw", PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let n_tok: u32 = arg(&args, "--tokens", 48);
    let long: usize = arg(&args, "--long", 5000);
    let all = !args.iter().any(|a| ["lanes", "prefix", "cancel", "cancelprefill", "multipass", "turnlanes", "onetoken", "ctxend"].contains(&a.as_str()));
    let want = |c: &str| all || args.iter().any(|a| a == c);
    let max_ctx: usize = arg(&args, "--max-ctx", 262_144);
    let kv_tokens: usize = arg(&args, "--kv-tokens", 600_000);
    // --kv-tokens 0: a full context per lane.
    let kv_pages = (kv_tokens > 0).then(|| kv_tokens.div_ceil(64).max(max_ctx.div_ceil(64) + 1));
    let snapshots: usize = arg(&args, "--snapshots", 16);
    // The lanes check's requests at once; the other checks need six lanes (five decoding + one).
    let lanes_n: usize = arg(&args, "--lanes", 6);
    // Checks of equality run at a fixed depth (default 3); --production uses the
    // serving default (adaptive depth up to 8, confidence stop), for speed.
    let no_spec = args.iter().any(|a| a == "--no-spec");
    let production = args.iter().any(|a| a == "--production");
    let dir = dgx_model::default_checkpoint_dir().ok_or_else(|| anyhow::anyhow!("no checkpoint"))?;
    let pass_rows: usize = arg(&args, "--pass-rows", 16384);
    let spec = if no_spec {
        None
    } else if production {
        Some(dgx_serving::spec_config(&dir)?)
    } else {
        Some(dgx_serving::spec_config_fixed(&dir, arg(&args, "--fixed-depth", 3))?)
    };
    // drain_at_pass: the multipass check opens each later pass with no round queued.
    // The schedule is chosen per run, and a build runs both: interleaved (the default
    // here) exercises passes that yield to decode rounds (the PLE-join guard);
    // `--prefill-first` (the server's default) never yields, so multipass then checks
    // that an unbroken run of layers beside five decoding lanes still drains the
    // launch queue through the poll before every layer.
    let prefill_first = args.iter().any(|a| a == "--prefill-first");
    eprintln!("serve_check: prefill {}", if prefill_first { "first" } else { "interleaved" });
    let wc = WorkerConfig { pass_rows, spec, drain_at_pass: true, prefill_first, ..WorkerConfig::default() };
    let max_rows = if spec.is_some() { dgx_spec::round::round_rows_env() } else { 8 };
    let opts = Options { max_ctx, lanes: lanes_n.max(6), snapshots, kv_pages, max_rows, seq_rows: dgx_serving::seq_rows(spec.as_ref()), ..Options::default() };
    let start = |wc: WorkerConfig| {
        let (dgxw, opts) = (dgxw.clone(), opts.clone());
        CudaEngine::start(move || load::engine_from_dgxw(&dgxw, opts), wc)
    };
    // The lanes check compares outputs, so it runs at a fixed depth even with
    // --production (greedy output depends on the draft depth); the engine then
    // restarts with the production settings for the other checks.
    let fixed_lanes = production && want("lanes");
    let lanes_wc = WorkerConfig { spec: Some(dgx_serving::spec_config_fixed(&dir, arg(&args, "--fixed-depth", 3))?), ..wc };
    let mut eng = start(if fixed_lanes { lanes_wc } else { wc })?;
    eprintln!("{}", eng.describe());
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let mut failed = Vec::new();

    if want("lanes") {
        // Mixed lengths, one long prompt so a prefill runs across decode rounds.
        let k = lanes_n - 1;
        let mut ps = prompts("prose", k - k / 2, 0)?;
        ps.extend(prompts("code", k / 2, 0)?);
        ps.extend(prompts("long", 1, 0)?.into_iter().map(|mut p| {
            p.truncate(3000);
            p
        }));
        anyhow::ensure!(ps.len() == lanes_n, "lanes: {} reference prompts for --lanes {lanes_n}", ps.len());
        let alone: Vec<Vec<u32>> = ps.iter().map(|p| rt.block_on(run_one(&eng, greedy(p, n_tok)))).collect::<Result<_>>()?;
        let together: Vec<Vec<u32>> = rt.block_on(async {
            let hs: Vec<_> = ps.iter().map(|p| eng.clone().submit(greedy(p, n_tok))).collect::<Result<_>>()?;
            let mut out = Vec::new();
            for h in hs {
                out.push(collect(h).await?.0);
            }
            anyhow::Ok(out)
        })?;
        let same = alone.iter().zip(&together).filter(|(a, b)| a == b).count();
        println!("lanes: {same}/{} requests run {lanes_n} at once equal their runs alone ({} tokens each)", ps.len(), n_tok);
        for (i, (a, b)) in alone.iter().zip(&together).enumerate() {
            if a != b {
                let d = a.iter().zip(b.iter()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
                println!(
                    "  request {i} ({} prompt tokens): first difference at token {d} of {}/{}: alone {:?} together {:?}",
                    ps[i].len(),
                    a.len(),
                    b.len(),
                    &a[d.saturating_sub(2)..(d + 4).min(a.len())],
                    &b[d.saturating_sub(2)..(d + 4).min(b.len())]
                );
            }
        }
        if same != ps.len() {
            failed.push("lanes");
        }
        if fixed_lanes {
            drop(eng);
            eng = start(wc)?;
            eprintln!("{}", eng.describe());
        }
    }

    if want("prefix") {
        let mut p: Vec<u32> = prompts("long", 12, 0)?.concat();
        while p.len() < long {
            p.extend_from_within(..);
        }
        p.truncate(long);
        let cold = rt.block_on(run_one(&eng, greedy(&p, n_tok)))?;
        let hit = rt.block_on(run_one(&eng, greedy(&p, n_tok)))?;
        // A follow-up turn: the prompt, the answer, more text.
        let mut follow = p.clone();
        follow.extend(&cold);
        follow.extend(&prompts("prose", 1, 0)?[0]);
        let follow_hit = rt.block_on(run_one(&eng, greedy(&follow, n_tok)))?;
        println!("prefix: {} prompt tokens: hit tokens {}", p.len(), if hit == cold { "equal the cold run's" } else { "DIFFER" });
        if hit != cold {
            failed.push("prefix");
        }
        drop(eng);
        // The follow-up on a fresh engine (a cold cache).
        eng = start(wc)?;
        let follow_cold = rt.block_on(run_one(&eng, greedy(&follow, n_tok)))?;
        println!("prefix: follow-up of {} tokens: tokens after a hit {} a cold cache's", follow.len(), if follow_hit == follow_cold { "equal" } else { "DIFFER from" });
        // The tokens themselves, hashed, so two builds can be compared run against run.
        println!("prefix: follow-up tokens fnv64: after a hit {:016x}, cold {:016x}", fnv64(&follow_hit), fnv64(&follow_cold));
        if follow_hit != follow_cold {
            failed.push("prefix follow-up");
        }
    }
    if want("cancel") {
        cancel(&rt, &eng, n_tok, &mut failed)?;
    }
    if want("cancelprefill") {
        cancel_prefill(&rt, &eng, pass_rows, n_tok, &mut failed)?;
        drop(eng);
        eng = start(WorkerConfig { pack_admission: true, ..wc })?;
        cancel_packed(&rt, &eng, pass_rows, n_tok, &mut failed)?;
        // The checks after this one run without packed admission; alone, this one saves the reload.
        if want("multipass") || want("turnlanes") || want("onetoken") || args.iter().any(|a| a == "ctxend") {
            drop(eng);
            eng = start(wc)?;
        }
    }
    if want("multipass") {
        multipass(&rt, &eng, pass_rows, n_tok, &mut failed)?;
    }
    if want("turnlanes") {
        // A turn-cache follow-up admitted while five lanes decode must give the tokens of the
        // same follow-up admitted alone. Each side runs on a fresh engine, so both restore the
        // same cached turn (the prompt and its answer) and nothing else.
        let mut p: Vec<u32> = prompts("long", 12, 0)?.concat();
        while p.len() < long {
            p.extend_from_within(..);
        }
        p.truncate(long);
        let prose = prompts("prose", 6, 0)?;
        drop(eng);
        eng = start(wc)?;
        let cold = rt.block_on(run_one(&eng, greedy(&p, n_tok)))?;
        let mut follow = p.clone();
        follow.extend(&cold);
        follow.extend(&prose[0]);
        let r = rt.block_on(async {
            tokio::time::timeout(MULTIPASS_LIMIT, async {
                let mut hs: Vec<RequestHandle> = prose[1..].iter().map(|q| eng.clone().submit(greedy(q, 32 * n_tok))).collect::<Result<_>>()?;
                for h in hs.iter_mut() {
                    h.next().await;
                }
                let beside = run_one(&eng, greedy(&follow, n_tok)).await?;
                for h in hs {
                    collect(h).await?;
                }
                anyhow::Ok(beside)
            })
            .await
        });
        let beside = match r {
            Err(_) => {
                println!("turnlanes: STALLED: a {}-token turn-cache follow-up beside 5 decoding lanes, no finish in {} s", follow.len(), MULTIPASS_LIMIT.as_secs());
                std::process::exit(2);
            }
            Ok(b) => b?,
        };
        drop(eng);
        eng = start(wc)?;
        let cold2 = rt.block_on(run_one(&eng, greedy(&p, n_tok)))?;
        let alone = rt.block_on(run_one(&eng, greedy(&follow, n_tok)))?;
        println!(
            "turnlanes: follow-up of {} tokens after a turn-cache hit, beside 5 decoding lanes: tokens {} the same follow-up alone; fnv64 beside {:016x}, alone {:016x}; first turns {}",
            follow.len(),
            if beside == alone { "equal" } else { "DIFFER from" },
            fnv64(&beside),
            fnv64(&alone),
            if cold == cold2 { "equal" } else { "DIFFER" }
        );
        if beside != alone || cold != cold2 {
            failed.push("turnlanes");
        }
    }

    if want("onetoken") {
        // RC47 item 3: a 1-token prompt prefills nothing and starts its lane with the token at
        // position 0. Gated: each of three such prompts finishes Length with all its tokens, and
        // gives the same tokens beside five decoding lanes as alone. Reported only: whether the
        // 2-token prompt [t, o1] (the prefill path) continues with o2 ..; the 1-token path decodes
        // position 0 where the 2-token path prefills it, so they need not agree exactly.
        let firsts: Vec<u32> = prompts("prose", 3, 0)?.iter().map(|p| p[0]).collect();
        let prose = prompts("code", 5, 0)?;
        let mut ok = true;
        for &t in &firsts {
            let (alone, r) = rt.block_on(async { collect(eng.clone().submit(greedy(&[t], n_tok))?).await })?;
            let r2 = rt.block_on(async {
                tokio::time::timeout(MULTIPASS_LIMIT, async {
                    let mut hs: Vec<RequestHandle> = prose.iter().map(|q| eng.clone().submit(greedy(q, 32 * n_tok))).collect::<Result<_>>()?;
                    for h in hs.iter_mut() {
                        h.next().await;
                    }
                    let beside = collect(eng.clone().submit(greedy(&[t], n_tok))?).await?;
                    for h in hs {
                        collect(h).await?;
                    }
                    anyhow::Ok(beside)
                })
                .await
            });
            let (beside, rb) = match r2 {
                Err(_) => {
                    println!("onetoken: STALLED: token {t} beside 5 decoding lanes, no finish in {} s", MULTIPASS_LIMIT.as_secs());
                    std::process::exit(2);
                }
                Ok(b) => b?,
            };
            let full = alone.len() == n_tok as usize && r == FinishReason::Length && rb == FinishReason::Length;
            let same = alone == beside;
            // Consistency (reported): [t, o1] on the prefill path, against o2 .. of the 1-token run.
            let two = if alone.len() >= 2 { rt.block_on(run_one(&eng, greedy(&[t, alone[0]], n_tok - 1)))? } else { Vec::new() };
            let agree = two.iter().zip(&alone[1..]).take_while(|(a, b)| a == b).count();
            println!(
                "onetoken: prompt [{t}]: {} tokens, finish {r:?}; beside 5 decoding lanes: tokens {} alone ({rb:?}); \
                 [t, o1] agrees with o2.. for {agree} of {} tokens (reported, not gated)",
                alone.len(),
                if same { "equal" } else { "DIFFER from" },
                two.len().min(alone.len().saturating_sub(1))
            );
            ok &= full && same;
        }
        if !ok {
            failed.push("onetoken");
        }
    }

    if args.iter().any(|a| a == "ctxend") {
        // rc48-ctxend (LX2, 2026-11-27: a lone lane failed 'KV pages exhausted at 40931' of max_ctx 40960 with the
        // pool's pages free; sched grow()'s margin ran past the lane row). Only when named, at a small context:
        //   serve_check --max-ctx 1024 --kv-tokens 1 [--no-spec | --production | --fixed-depth D] ctxend
        // (--kv-tokens 1: the pool is its floor, max_ctx.div_ceil(64) + 1 pages, one lane row, as LX2's 641.)
        // One prose prompt cut to 100 tokens, greedy, ignore_eos, max_tokens past the context: it must end
        // finish Length with no engine error (collect bails on an Error event), and its length follows the
        // worker's stop rule:
        //   host step (--no-spec): stop when pos + 1 >= max_ctx, pos = the last token's position = prompt - 1 + n,
        //     so exactly n = max_ctx - prompt;
        //   rounds (MTP): stop when len + ahead >= max_ctx, len = prompt + n, ahead = 2 (max_depth + 1); a round adds
        //     up to max_depth + 1 tokens and rounds in flight may still deliver, so max_ctx - ahead - prompt <= n,
        //     and no KV write at or past max_ctx: prompt + n <= max_ctx.
        anyhow::ensure!(max_ctx <= 8192, "ctxend runs at a small --max-ctx (<= 8192), got {max_ctx}");
        let p: Vec<u32> = prompts("prose", 1, 100)?[0][..100].to_vec();
        let res = rt.block_on(async { collect(eng.clone().submit(greedy(&p, max_ctx as u32))?).await });
        let ok = match &res {
            Err(e) => {
                println!("ctxend: max_ctx {max_ctx}, prompt {}: FAILED: {e:#}", p.len());
                false
            }
            Ok((toks, r)) => {
                let n = toks.len();
                let (lo, hi, rule) = match spec {
                    None => (max_ctx - p.len(), max_ctx - p.len(), "host step: n = max_ctx - prompt".to_string()),
                    Some(s) => {
                        let ahead = 2 * (s.max_depth as usize + 1);
                        (max_ctx - ahead - p.len(), max_ctx - p.len(), format!("rounds, ahead {ahead}: max_ctx - ahead - prompt <= n <= max_ctx - prompt"))
                    }
                };
                let good = *r == FinishReason::Length && (lo..=hi).contains(&n);
                println!("ctxend: max_ctx {max_ctx}, prompt {}: {n} tokens, finish {r:?}; {rule} ({lo}..={hi}): {}", p.len(), if good { "ok" } else { "WRONG" });
                good
            }
        };
        if !ok {
            failed.push("ctxend");
        }
    }

    if !failed.is_empty() {
        bail!("failed: {failed:?}");
    }
    Ok(())
}

/// Six requests fill the lanes and a seventh waits; cancelling one must free
/// its lane by the next round, so the seventh starts.
fn cancel(rt: &tokio::runtime::Runtime, eng: &Arc<CudaEngine>, n_tok: u32, failed: &mut Vec<&str>) -> Result<()> {
    let ps = prompts("prose", 7, 0)?;
    rt.block_on(async {
        let mut hs: Vec<RequestHandle> = ps[..6].iter().map(|p| eng.clone().submit(greedy(p, 4 * n_tok))).collect::<Result<_>>()?;
        // Wait for every request's first token, so all six lanes are decoding.
        for h in hs.iter_mut() {
            h.next().await;
        }
        let mut waiter = eng.clone().submit(greedy(&ps[6], 4))?;
        let t_wait = Instant::now();
        while eng.waiting() == 0 && t_wait.elapsed() < Duration::from_secs(5) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let (running, waiting) = (eng.running(), eng.waiting());
        // One round's length: the gap between two fresh tokens of a running lane.
        while hs[1].events.try_recv().is_ok() {}
        hs[1].next().await;
        hs[1].next().await;
        let mut victim = hs.remove(0);
        victim.cancel();
        let mut reason = None;
        while let Some(e) = victim.events.recv().await {
            if let EngineEvent::Finished(r) = e {
                reason = Some(r);
                break;
            }
        }
        let first = waiter.next().await;
        let (mut toks, r) = collect(waiter).await?;
        if let Some(EngineEvent::Token { id, .. }) = first {
            toks.insert(0, id);
        }
        println!(
            "cancel: before {running} running, {waiting} waiting; victim finished {reason:?}; \
             the waiting request then started and finished ({r:?}, {} tokens)",
            toks.len()
        );
        if reason != Some(FinishReason::Cancelled) || waiting != 1 || r != FinishReason::Length {
            failed.push("cancel");
        }
        drop(hs);
        anyhow::Ok(())
    })
}

/// Whether the last two run times differ by at most 5 % of the longer one.
fn settled(runs: &[Duration]) -> bool {
    matches!(runs, [.., a, b] if a.abs_diff(*b) <= (*a).max(*b).mul_f64(0.05))
}

/// A long prompt alone on the engine, cancelled at several points: the next request must not wait for the rest of it.
/// Then the prompt with short requests sent beside it: they wait, and the prompt's tokens do not change. `long` is
/// eight passes; a full run of it is the measure, and a cancelled one may hold the engine for a quarter of that.
/// The measure is taken again until two runs in a row are close ([`settled`]), at most five times.
fn cancel_prefill(rt: &tokio::runtime::Runtime, eng: &Arc<CudaEngine>, pass_rows: usize, n_tok: u32, failed: &mut Vec<&str>) -> Result<()> {
    let mut text: Vec<u32> = prompts("long", 12, 0)?.concat();
    while text.len() < 8 * pass_rows {
        text.extend_from_within(..);
    }
    text.truncate(8 * pass_rows);
    // Another first token for each run, so that none restores another's pages.
    let long = |k: usize| {
        let mut p = text.clone();
        p[0] = text[k + 1];
        p[1] = 1000 + k as u32;
        p
    };
    let short = prompts("prose", 6, 0)?;
    // The measure: the first runs after a load are slower, and the points below would then lie past the prompt's end. So
    // the prompt runs until two runs in a row are close, and the last one counts.
    let mut runs: Vec<Duration> = Vec::new();
    for k in [0, 8, 10, 11, 12] {
        let t = Instant::now();
        rt.block_on(run_one(eng, greedy(&long(k), 1)))?;
        runs.push(t.elapsed());
        if settled(&runs) {
            break;
        }
    }
    let full = runs[runs.len() - 1];
    // Without a settled measure the cases still run: one that is too late fails, and the others prove nothing.
    let (mut ok, mut invalid) = (true, !settled(&runs));
    println!(
        "cancelprefill: {} tokens alone, first token after {} s: {}",
        text.len(),
        runs.iter().map(|r| format!("{:.2}", r.as_secs_f64())).collect::<Vec<_>>().join(", "),
        if invalid { "INVALID: no two runs in a row within 5 %" } else { "the last run is the measure" }
    );
    // By dropping the handle (a client that disconnects) and by a cancel whose events are still read.
    for (k, (part, drop_it)) in [(0.05, true), (0.5, true), (0.5, false), (0.9, true)].into_iter().enumerate() {
        let (freed, first, ended) = rt.block_on(async {
            let mut h = eng.clone().submit(greedy(&long(k + 1), n_tok))?;
            tokio::time::sleep(full.mul_f64(part)).await;
            // An event here: the prompt is done, and what follows would show nothing about a prompt.
            let ended = h.events.try_recv().is_ok();
            let t = Instant::now();
            let mut kept = None;
            if drop_it {
                drop(h);
            } else {
                h.cancel();
                kept = Some(h);
            }
            let mut next = eng.clone().submit(greedy(&short[k], 4))?;
            let freed = match kept {
                None => None,
                Some(mut h) => loop {
                    match h.events.recv().await {
                        Some(EngineEvent::Finished(FinishReason::Cancelled)) => break Some(t.elapsed()),
                        Some(EngineEvent::Token { .. }) => {}
                        e => bail!("cancelprefill: the cancelled prompt ended with {e:?}"),
                    }
                },
            };
            anyhow::ensure!(matches!(next.next().await, Some(EngineEvent::Token { .. })), "cancelprefill: the next request got no token");
            let first = t.elapsed();
            collect(next).await?;
            anyhow::Ok((freed, first, ended))
        })?;
        let good = first < full / 4;
        invalid |= ended;
        println!(
            "cancelprefill: {} at {:.0} % of the prompt: the next request's first token after {:.2} s{}: {}",
            if drop_it { "dropped" } else { "cancelled" },
            100.0 * part,
            first.as_secs_f64(),
            freed.map_or(String::new(), |f| format!(" (cancel answered after {:.2} s)", f.as_secs_f64())),
            if ended { "INVALID: the prompt had ended before" } else if good { "ok" } else { "TOO LATE" }
        );
        ok &= good || ended;
    }
    // Requests that arrive during the prompt: each makes the pass return once; they are answered after it.
    let p = long(5);
    let (beside, early) = rt.block_on(async {
        let mut h = eng.clone().submit(greedy(&p, n_tok))?;
        let mut waiters = Vec::new();
        for q in &short[..4] {
            tokio::time::sleep(full / 10).await;
            waiters.push(eng.clone().submit(greedy(q, 4))?);
        }
        let first = h.next().await;
        let early = waiters.iter_mut().map(|w| usize::from(w.events.try_recv().is_ok())).sum::<usize>();
        let mut toks = collect(h).await?.0;
        if let Some(EngineEvent::Token { id, .. }) = first {
            toks.insert(0, id);
        }
        for w in waiters {
            collect(w).await?;
        }
        anyhow::Ok((toks, early))
    })?;
    let alone = rt.block_on(run_one(eng, greedy(&p, n_tok)))?;
    println!(
        "cancelprefill: four requests sent during the prompt: {early} answered before its first token; its tokens {} the run alone",
        if beside == alone { "equal" } else { "DIFFER from" }
    );
    ok &= beside == alone;
    // A lane that decodes while such a prompt is dropped: it finishes, with the text of its run alone. With
    // `--prefill-first` the prompt's passes do not yield to the lane, so there the drop is seen inside the prefill.
    // Long enough that the lane still decodes at the drop when prefill and rounds take turns.
    let live_len = 64 * n_tok;
    let live_alone = rt.block_on(run_one(eng, greedy(&short[5], live_len)))?;
    // The lane beside such a prompt, which is dropped at 30 %, cancelled there with its events still read, or kept to its
    // end: the lane's tokens, how it finished, how many were out at that point, the time from there to the next request's
    // first token, and whether the prompt had ended before.
    #[derive(Clone, Copy, PartialEq)]
    enum Fate {
        Dropped,
        Cancelled,
        Kept,
    }
    let limit = Duration::from_secs(240);
    let lane = |prompt: Vec<u32>, fate: Fate| rt.block_on(async {
        tokio::time::timeout(limit, async {
            let mut live = eng.clone().submit(greedy(&short[5], live_len))?;
            let mut toks = Vec::new();
            match live.next().await {
                Some(EngineEvent::Token { id, .. }) => toks.push(id),
                e => bail!("cancelprefill: the live lane began with {e:?}"),
            }
            let mut beside = eng.clone().submit(greedy(&prompt, n_tok))?;
            tokio::time::sleep(full.mul_f64(0.3)).await;
            let ended = beside.events.try_recv().is_ok();
            // Tokens already waiting here, then the lane's end: the drop must come while the lane still decodes.
            while let Ok(e) = live.events.try_recv() {
                match e {
                    EngineEvent::Token { id, .. } => toks.push(id),
                    e => bail!("no result from cancelprefill: the live lane ended before the drop: {e:?}"),
                }
            }
            let before = toks.len();
            let t = Instant::now();
            let mut kept = Some(beside);
            match fate {
                Fate::Dropped => drop(kept.take()),
                Fate::Cancelled => kept.as_mut().unwrap().cancel(),
                Fate::Kept => {}
            }
            let mut next = eng.clone().submit(greedy(&short[4], 4))?;
            anyhow::ensure!(matches!(next.next().await, Some(EngineEvent::Token { .. })), "cancelprefill: the request after the drop got no token");
            let first = t.elapsed();
            collect(next).await?;
            let (rest, end) = collect(live).await?;
            toks.extend(rest);
            if let Some(h) = kept {
                let how = collect(h).await?.1;
                anyhow::ensure!(ended || (how == FinishReason::Cancelled) == (fate == Fate::Cancelled), "cancelprefill: the prompt beside the lane ended with {how:?}");
            }
            anyhow::Ok((toks, end, before, first, ended))
        })
        .await
    });
    let differs_at = |t: &[u32]| t.iter().zip(&live_alone).position(|(a, b)| a != b).or((t.len() != live_alone.len()).then(|| t.len().min(live_alone.len())));
    let mut control: Option<Option<usize>> = None;
    for (k, fate, word) in [(6, Fate::Dropped, "dropped"), (9, Fate::Cancelled, "cancelled")] {
        let Ok(r) = lane(long(k), fate) else {
            println!("cancelprefill: STALLED: a prompt {word} beside a decoding lane, no finish in {} s", limit.as_secs());
            std::process::exit(2);
        };
        let (toks, end, before, first, ended) = r?;
        // Only if the lane's text differs from its run alone: the same lane beside a prompt that is kept (other first
        // tokens, so that nothing comes from the cache). A difference that appears there too does not come from the drop.
        let mut text_ok = true;
        if let Some(d) = differs_at(&toks) {
            if control.is_none() {
                let Ok(r) = lane(long(7), Fate::Kept) else {
                    println!("cancelprefill: STALLED: the control, a prompt kept beside a decoding lane, no finish in {} s", limit.as_secs());
                    std::process::exit(2);
                };
                control = Some(differs_at(&r?.0));
            }
            let c = control.flatten();
            text_ok = c.is_some();
            println!(
                "cancelprefill: control: the lane's first token that differs from its run alone: {d} beside the {word} prompt (after token {before}), {} beside a kept one: {}",
                c.map_or("none".to_string(), |c| c.to_string()),
                if text_ok { "the difference does not come from the drop" } else { "ONLY WITH THE DROP" }
            );
        }
        let good = text_ok && end == FinishReason::Length && first < full / 4;
        println!(
            "cancelprefill: {word} at 30 % beside a decoding lane ({before} of its {live_len} tokens out): the next request's first token after {:.2} s; the lane finished {end:?}, tokens {} its run alone: {}",
            first.as_secs_f64(),
            if toks == live_alone { "equal" } else { "DIFFER from" },
            if ended { "INVALID: the prompt had ended before" } else if good { "ok" } else { "WRONG" }
        );
        invalid |= ended;
        ok &= good || ended;
    }
    if !ok {
        failed.push("cancelprefill");
    } else if invalid {
        failed.push("cancelprefill INVALID");
    }
    Ok(())
}

/// Two prompts packed into one pass, one of them dropped while it runs: the other finishes with its own tokens, and
/// the dropped one's lane is free afterwards. `eng` packs admissions.
fn cancel_packed(rt: &tokio::runtime::Runtime, eng: &Arc<CudaEngine>, pass_rows: usize, n_tok: u32, failed: &mut Vec<&str>) -> Result<()> {
    let mut text: Vec<u32> = prompts("long", 12, 0)?.concat();
    while text.len() < pass_rows {
        text.extend_from_within(..);
    }
    let half = pass_rows / 2 - 64;
    let (a, b) = (text[..half].to_vec(), text[half..2 * half].to_vec());
    let got = rt.block_on(async {
        let live = eng.clone().submit(greedy(&a, n_tok))?;
        let gone = eng.clone().submit(greedy(&b, n_tok))?;
        tokio::time::sleep(Duration::from_millis(100)).await;
        drop(gone);
        tokio::time::timeout(MULTIPASS_LIMIT, collect(live)).await.map_err(|_| anyhow::anyhow!("cancelpacked: the live prompt never finished"))?
    })?;
    let idle = rt.block_on(async {
        for _ in 0..200 {
            if eng.running() == 0 {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        false
    });
    let alone = rt.block_on(run_one(eng, greedy(&a, n_tok)))?;
    let ok = got.0 == alone && got.1 == FinishReason::Length && idle;
    println!("cancelpacked: one of two packed prompts dropped: the other finished {:?}, tokens {} the run alone; lanes free: {idle}", got.1, if got.0 == alone { "equal" } else { "DIFFER from" });
    if !ok {
        failed.push("cancelpacked");
    }
    Ok(())
}

/// The multipass check's stall limit.
const MULTIPASS_LIMIT: Duration = Duration::from_secs(180);

/// A prompt longer than two passes admitted while five lanes decode: its later
/// passes open while rounds are queued. Fails on a stall (no finish in
/// [`MULTIPASS_LIMIT`]) or on tokens
/// that differ from the same prompt run alone (afterwards, from the cache).
fn multipass(rt: &tokio::runtime::Runtime, eng: &Arc<CudaEngine>, pass_rows: usize, n_tok: u32, failed: &mut Vec<&str>) -> Result<()> {
    let mut long: Vec<u32> = prompts("long", 12, 0)?.concat();
    let want = 2 * pass_rows + pass_rows / 2;
    while long.len() < want {
        long.extend_from_within(..);
    }
    long.truncate(want);
    let ps = prompts("prose", 5, 0)?;
    let t0 = Instant::now();
    let r = rt.block_on(async {
        tokio::time::timeout(MULTIPASS_LIMIT, async {
            let mut hs: Vec<RequestHandle> = ps.iter().map(|p| eng.clone().submit(greedy(p, 32 * n_tok))).collect::<Result<_>>()?;
            for h in hs.iter_mut() {
                h.next().await;
            }
            let together = run_one(eng, greedy(&long, n_tok)).await?;
            for h in hs {
                collect(h).await?;
            }
            anyhow::Ok(together)
        })
        .await
    });
    match r {
        Err(_) => {
            // The worker is stuck: dropping the engine would wait on it forever.
            println!("multipass: STALLED: {} prompt tokens ({pass_rows}-row passes) under 5 decoding lanes, no finish in {} s", long.len(), MULTIPASS_LIMIT.as_secs());
            std::process::exit(2);
        }
        Ok(together) => {
            let together = together?;
            // After the run under load, so that the load run is a cold prefill;
            // this one restores from its snapshots (the prefix check shows a hit
            // reproduces a cold run's tokens).
            let alone = rt.block_on(run_one(eng, greedy(&long, n_tok)))?;
            let same = together == alone;
            println!(
                "multipass: {} prompt tokens ({pass_rows}-row passes) under 5 decoding lanes finished within the limit; tokens {} the run alone",
                long.len(),
                if same { "equal" } else { "DIFFER from" }
            );
            if !same {
                failed.push("multipass");
            }
        }
    }
    Ok(())
}
