//! Replays measured prefill pass times through the quantum calculator. CPU only.
//!
//! ```text
//! cargo run --release -p dgx-sched --example quantum_replay -- PASSES.tsv [T_Q_MS ...]
//! ```
//! PASSES.tsv: one finished pass per line, `prompt_len pos0 rows pass_ms` (whitespace separated; lines starting
//! with `#` are comments). A run of a prompt starts at the line whose pos0 is 0.
//!
//! The calculator is calibrated on every pass in the file (QSA-to-GDN per-row ratio 1). Each budget then replays
//! every run in file order with feedback: each pass is cut into the granted pieces, a piece's measured time is
//! the pass's measured time times the piece's share of the pass's predicted time (whole-pass times cannot say
//! more), and the calculator observes it. Per budget the output gives the pieces, the pieces over budget that
//! were not forced single layers, the forced pieces, the largest measured piece over the budget, and the final
//! feedback scale. The last line is `QUANTUM REPLAY SUMMARY: ok` when every pass was covered exactly once with
//! no empty grant, or `NOT ok: <why>`; the exit status follows it.
//!
//! Per-layer mode plans prefill pieces that can be smaller than one layer:
//!
//! ```text
//! cargo run --release -p dgx-sched --example quantum_replay -- --layers [--qsa-fixed-ms C] [--gdn-fixed-ms C] LAYERS.tsv [LAYERS.tsv ...]
//! ```
//! LAYERS.tsv: one layer of one pass per line, `pos0 rows layer layer_ms` (tab or space separated; lines
//! starting with `#` are comments); the layer index gives the kind (Qwen4 layout: layers 3, 7, ... are QSA).
//! The cost model is fitted per layer kind over the rows of every file; the fit's mean and worst relative error
//! are printed per kind. A kind whose rows all have the same count cannot separate its fixed per-launch cost
//! from its per-row cost: that fixed cost is then taken from the flags (default 0 ms for GDN, 5 ms for QSA),
//! and the sub-chunk overhead scales with the QSA value. Then, for prompts of 262144, 524288 and 1048576
//! tokens and budgets of 100, 200, 300, 500 and 1000 ms, the planner prints the pieces, the worst predicted
//! piece, the QSA sub-chunks and the sub-chunk overhead (extra fixed cost over total predicted prefill time).
//! Prompts longer than the measured ones are predictions from the fitted model. The last line is
//! `QUANTUM PLAN SUMMARY: ok` when every worst predicted piece fits its budget, else `QUANTUM PLAN SUMMARY: FAIL
//! <cells>`; the exit status follows it.

use dgx_sched::quantum::{
    AssumedFixed, FitStats, LayerSample, Layout, OpenPass, PassSample, PlanConfig, Quantum, calibrate, calibrate_layers, plan_prompt,
};

/// Prompt lengths of the planner table.
const PLAN_PROMPTS: [usize; 3] = [262_144, 524_288, 1_048_576];

/// Budgets of the planner table, in milliseconds.
const PLAN_BUDGETS: [f64; 5] = [100.0, 200.0, 300.0, 500.0, 1000.0];

/// Default fixed cost of a QSA launch when the rows do not vary, in milliseconds.
const DEFAULT_QSA_FIXED_MS: f64 = 5.0;

/// Parses one per-layer TSV: `pos0 rows layer layer_ms` per line.
fn read_layers(path: &str) -> Result<Vec<LayerSample>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    for (n, l) in text.lines().enumerate().map(|(n, l)| (n + 1, l.trim())).filter(|(_, l)| !l.is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() != 4 {
            return Err(format!("{path}:{n}: want pos0 rows layer layer_ms, got {l:?}"));
        }
        let bad = |what: &str| format!("{path}:{n}: bad {what} in {l:?}");
        out.push(LayerSample {
            pos0: f[0].parse().map_err(|_| bad("pos0"))?,
            rows: f[1].parse().map_err(|_| bad("rows"))?,
            layer: f[2].parse().map_err(|_| bad("layer"))?,
            layer_ms: f[3].parse().map_err(|_| bad("layer_ms"))?,
        });
    }
    Ok(out)
}

fn fit_line(s: &FitStats) -> String {
    format!(
        "{} samples, fixed cost {}, mean error {:.2} %, worst {:.2} %",
        s.samples,
        if s.fixed_fitted { "fitted" } else { "assumed" },
        100.0 * s.mean_rel_err,
        100.0 * s.worst_rel_err
    )
}

/// The per-layer mode: returns the exit status.
fn layers_mode(args: &[String]) -> i32 {
    let mut assumed = AssumedFixed { gdn_ms: 0.0, qsa_ms: DEFAULT_QSA_FIXED_MS };
    let mut paths = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--qsa-fixed-ms" | "--gdn-fixed-ms" => {
                let Some(v) = it.next().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v >= 0.0) else {
                    eprintln!("{a} wants a non-negative number of milliseconds");
                    return 2;
                };
                if a == "--qsa-fixed-ms" {
                    assumed.qsa_ms = v;
                } else {
                    assumed.gdn_ms = v;
                }
            }
            flag if flag.starts_with("--") => {
                eprintln!("unknown flag {flag}");
                return 2;
            }
            path => paths.push(path),
        }
    }
    if paths.is_empty() {
        eprintln!("usage: quantum_replay --layers [--qsa-fixed-ms C] [--gdn-fixed-ms C] LAYERS.tsv [LAYERS.tsv ...]");
        return 2;
    }
    let mut samples = Vec::new();
    for p in &paths {
        match read_layers(p) {
            Ok(mut s) => samples.append(&mut s),
            Err(e) => {
                eprintln!("{e}");
                return 2;
            }
        }
    }
    let layout = Layout::qwen4();
    let fit = match calibrate_layers(&layout, &samples, assumed) {
        Ok(f) => f,
        Err(e) => {
            println!("QUANTUM PLAN SUMMARY: FAIL calibration: {e}");
            return 1;
        }
    };
    let m = fit.model;
    println!("QUANTUM LAYER FIT: {} layer rows from {} files", samples.len(), paths.len());
    println!("QUANTUM LAYER FIT gdn: fixed {:.4} ms, per row {:.6e} ms; {}", m.gdn_fixed, m.gdn_row, fit_line(&fit.gdn));
    println!(
        "QUANTUM LAYER FIT qsa: fixed {:.4} ms, per row {:.6e} ms, per row per position {:.4e} ms; {}",
        m.qsa_fixed,
        m.qsa_row,
        m.qsa_attn,
        fit_line(&fit.qsa)
    );
    if !fit.qsa.fixed_fitted {
        println!(
            "QUANTUM LAYER NOTE: the QSA rows have one count, so the fixed launch cost is assumed ({:.2} ms), not measured; the overhead scales with it",
            m.qsa_fixed
        );
    }
    let mut failed = Vec::new();
    for &len in &PLAN_PROMPTS {
        for &t_q in &PLAN_BUDGETS {
            let plan = plan_prompt(&layout, &m, len, &PlanConfig::new(t_q));
            if let Err(e) = plan.validate(&layout) {
                failed.push(format!("L={len} t_q={t_q} invalid plan: {e}"));
                continue;
            }
            let s = plan.summary(&m);
            println!(
                "QUANTUM PLAN L {len} t_q {t_q} ms: passes {}, pieces {}, worst {:.1} ms = {:.3} x t_q, qsa sub-chunks {} in {} layers, forced {}, overhead {:.2} % ({:.1} of {:.1} ms)",
                s.passes, s.pieces, s.worst_ms, s.worst_over_budget, s.qsa_chunks, s.split_layers, s.forced, s.overhead_pct, s.extra_fixed_ms, s.total_ms
            );
            if !s.within_budget() {
                failed.push(format!("L={len} t_q={t_q} worst {:.3} x t_q", s.worst_over_budget));
            }
        }
    }
    if failed.is_empty() {
        println!("QUANTUM PLAN SUMMARY: ok");
        0
    } else {
        println!("QUANTUM PLAN SUMMARY: FAIL {}", failed.join("; "));
        1
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--layers") {
        std::process::exit(layers_mode(&args[1..]));
    }
    let Some(path) = args.first() else {
        eprintln!("usage: quantum_replay PASSES.tsv [T_Q_MS ...]");
        eprintln!("       quantum_replay --layers [--qsa-fixed-ms C] [--gdn-fixed-ms C] LAYERS.tsv [LAYERS.tsv ...]");
        std::process::exit(2);
    };
    let budgets: Vec<f64> = if args.len() > 1 {
        args[1..].iter().map(|a| a.parse().expect("a budget in milliseconds")).collect()
    } else {
        vec![100.0, 200.0, 300.0, 500.0, 1000.0]
    };
    let text = std::fs::read_to_string(path).expect("read PASSES.tsv");
    let mut runs: Vec<(usize, Vec<PassSample>)> = Vec::new();
    for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = l.split_whitespace().collect();
        assert_eq!(f.len(), 4, "line {l:?}: want prompt_len pos0 rows pass_ms");
        let (len, s) = (f[0].parse().unwrap(), PassSample { pos0: f[1].parse().unwrap(), rows: f[2].parse().unwrap(), pass_ms: f[3].parse().unwrap() });
        if s.pos0 == 0 || runs.is_empty() {
            runs.push((len, Vec::new()));
        }
        runs.last_mut().unwrap().1.push(s);
    }
    let all: Vec<PassSample> = runs.iter().flat_map(|r| r.1.iter().copied()).collect();
    let layout = Layout::qwen4();
    let model = match calibrate(&layout, &all, 1.0) {
        Ok(m) => m,
        Err(e) => {
            println!("QUANTUM REPLAY SUMMARY: NOT ok: calibration: {e}");
            std::process::exit(1);
        }
    };
    let (mut sum, mut worst) = (0.0f64, 0.0f64);
    for s in &all {
        let e = (model.predict_pass_ms(&layout, s.rows, s.pos0) - s.pass_ms).abs() / s.pass_ms;
        sum += e;
        worst = worst.max(e);
    }
    println!(
        "QUANTUM REPLAY: {} passes in {} runs (prompts {:?}); model a_gdn {:.6} a_qsa {:.6} b_qsa {:.3e} ms; pass fit mean error {:.2} %, worst {:.2} %",
        all.len(),
        runs.len(),
        runs.iter().map(|r| r.0).collect::<Vec<_>>(),
        model.a_gdn,
        model.a_qsa,
        model.b_qsa,
        100.0 * sum / all.len() as f64,
        100.0 * worst
    );
    let mut why = Vec::new();
    for &t_q in &budgets {
        let mut q = Quantum::new(layout.clone(), model);
        let (mut pieces, mut over, mut forced, mut max_ratio) = (0usize, 0usize, 0usize, 0.0f64);
        for (len, passes) in &runs {
            for s in passes {
                // The share is taken from the unscaled model, so the feedback scale cannot feed its own input.
                let pred_pass = model.predict_pass_ms(&layout, s.rows, s.pos0);
                let mut next_layer = 0;
                while next_layer < layout.len() {
                    let g = q.grant(t_q, OpenPass { rows: s.rows, pos0: s.pos0, next_layer });
                    if g.layers == 0 {
                        why.push(format!("t_q {t_q}: an empty grant at layer {next_layer} of the pass at {} of {len}", s.pos0));
                        break;
                    }
                    let measured = s.pass_ms * model.predict_layers_ms(&layout, next_layer, g.layers, s.rows, s.pos0) / pred_pass;
                    q.observe(g.predicted_ms, measured);
                    pieces += 1;
                    forced += g.forced as usize;
                    if measured > t_q && !g.forced {
                        over += 1;
                    }
                    max_ratio = max_ratio.max(measured / t_q);
                    next_layer += g.layers;
                }
                if next_layer != layout.len() {
                    why.push(format!("t_q {t_q}: the pass at {} of {len} covered {next_layer} of {} layers", s.pos0, layout.len()));
                }
            }
        }
        println!(
            "QUANTUM REPLAY t_q {t_q} ms: pieces {pieces}, over budget (not forced) {over}, forced single layers {forced}, largest measured piece {:.2} x t_q, final scale {:.3}",
            max_ratio,
            q.scale()
        );
    }
    if why.is_empty() {
        println!("QUANTUM REPLAY SUMMARY: ok");
    } else {
        println!("QUANTUM REPLAY SUMMARY: NOT ok: {}", why.join("; "));
        std::process::exit(1);
    }
}
