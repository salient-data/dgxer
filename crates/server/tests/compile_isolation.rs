//! Isolation: no grammar input may stall the HTTP runtime.
//!
//! The chat handlers are async and call `GrammarCompiler::compile` synchronously (api.rs `chat` -> `start_chat` ->
//! `submit_chat`). The compile waits for one of the `COMPILE_SLOTS`, up to 30 s, and then for the compile thread. A
//! compile that blocks a tokio worker this way takes that worker from every other request, `/health` included. With as
//! many hostile requests as workers (20 on the Spark: `new_multi_thread()` defaults to one per core), the server stops
//! answering. This test runs a 2-worker runtime with 6 slow compiles in flight. A probe task must still be scheduled
//! within `PROBE_MAX` the whole time.
//!
//! Needs the Qwen4 tokenizer.json: DGX_TOKENIZER, else $DGX_CHECKPOINT/tokenizer.json. Without one the test prints
//! "no tokenizer; skipped" and passes.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use dgx_server::grammar::{GrammarCompiler, GrammarSpec};
use dgx_server::tokenizer::Tokenizer;
use serde_json::json;

/// The worst wait a probe may see for a worker while the compiles run (the gate: /health p99 < 100 ms).
const PROBE_MAX: Duration = Duration::from_millis(100);

fn tokenizer() -> Option<PathBuf> {
    std::env::var_os("DGX_TOKENIZER")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("DGX_CHECKPOINT").map(|c| PathBuf::from(c).join("tokenizer.json")))
        .filter(|p| p.is_file())
}

/// A slow compile under every dgxer limit: the near-cap schema of grammar.rs's peak test. llguidance works about 0.7 s
/// on it, then refuses it (500,000 symbols): a hostile request's shape.
fn slow() -> GrammarSpec {
    let t: Vec<serde_json::Value> = (0..1400).map(|_| json!(true)).collect();
    GrammarSpec::JsonSchema(json!({"type": "array", "prefixItems": t, "anyOf": t}))
}

#[test]
fn slow_compiles_leave_the_runtime_free() {
    let Some(path) = tokenizer() else {
        eprintln!("slow_compiles_leave_the_runtime_free: no tokenizer; skipped");
        return;
    };
    let tok = Tokenizer::from_file(&path).expect("tokenizer loads");
    let gc = Arc::new(GrammarCompiler::new(&tok).expect("grammar compiler"));
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    rt.block_on(async {
        let t0 = Instant::now();
        let mut hs = Vec::new();
        for _ in 0..6 {
            let (gc, s) = (gc.clone(), slow());
            // as the handlers do: a synchronous compile inside an async task
            hs.push(tokio::spawn(async move { gc.compile(&s).map(|_| ()).map_err(|e| format!("{e:#}")) }));
        }
        // the probe (from the start: a timer of its own here would absorb the stall it measures): a task that needs a worker, then a 20 ms timer (the workers drive tokio's timers too), until the
        // compiles end; its wait is each round's lateness past those 20 ms
        let (mut worst, mut n) = (Duration::ZERO, 0);
        while !hs.iter().all(|h| h.is_finished()) {
            let t = Instant::now();
            tokio::spawn(async {}).await.unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
            worst = worst.max(t.elapsed().saturating_sub(Duration::from_millis(20)));
            n += 1;
        }
        let mut ok = 0;
        for h in hs {
            match h.await.unwrap() {
                Ok(()) => ok += 1,
                Err(e) => println!("DGX174 ISOLATION compile error: {e}"),
            }
        }
        println!(
            "DGX174 ISOLATION: 6 compiles ({ok} ok) in {:.1} s on 2 workers; {n} probes, worst wait {:.1} ms (max {} ms)",
            t0.elapsed().as_secs_f64(),
            worst.as_secs_f64() * 1e3,
            PROBE_MAX.as_millis()
        );
        assert!(n > 0, "no probe ran: the compiles ended before the probe started");
        assert!(worst < PROBE_MAX, "a probe waited {:.1} ms for a worker (max {} ms)", worst.as_secs_f64() * 1e3, PROBE_MAX.as_millis());
    });
}
