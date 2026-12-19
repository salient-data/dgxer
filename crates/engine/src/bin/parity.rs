//! Per-layer parity against the reference activations (a directory of reference tensors).
//!
//! For each prompt: run the whole prompt through the engine in steps of up to
//! `--rows` rows (prefill by decode), then the 16 decode forwards with the
//! reference's generated tokens fed back (teacher forcing). At every row the
//! reference kept, compare every tensor the engine taps (cosine similarity),
//! and the logits' top-1.
//!
//! ```text
//! parity [--dgxw FILE] [--ckpt SNAP] [--ref DIR] [--prompts N] [--rows R] [--kv16] [--ix8] [--per-layer] [--out FILE.json]
//! ```
//! Needs the whole model (about 80 GB): run under the GPU lock.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use dgx_engine::{Options, TapData};
use dgx_parity::refact::{Index, RefActivations};

#[path = "common/load.rs"]
mod load;

/// Per-layer mode: the state points that take the reference value, so every
/// gated tensor is measured from reference inputs.
const INJECT: [&str; 4] = [".attn_hc.state", ".mlp_hc.state", "final_mixer.state", ".ple.in"];

/// Tensors the per-layer 0.999 gate covers: attention, GDN,
/// PLE and hyper-connection outputs. The MoE output (W4A16 here, W4A4 in the
/// reference) and the states right after its combine are reported, not gated.
const GATED: [&str; 7] = [
    "attn_hc.block_input",
    "attn_hc.injection",
    "mlp_hc.state",
    "mlp_hc.block_input",
    "mlp_hc.injection",
    "ple.out",
    "final_mixer.block_input",
];

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
    }
    if aa == 0.0 && bb == 0.0 { 1.0 } else { ab / (aa.sqrt() * bb.sqrt()).max(1e-30) }
}

fn bf(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[derive(Default, Clone, Copy)]
struct Stat {
    min: f64,
    sum: f64,
    n: usize,
    below: usize,
}

impl Stat {
    fn add(&mut self, c: f64) {
        if self.n == 0 || c < self.min {
            self.min = c;
        }
        self.sum += c;
        self.n += 1;
        self.below += (c < 0.999) as usize;
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw: PathBuf = arg(&args, "--dgxw", PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let n_prompts: usize = arg(&args, "--prompts", 64);
    let rows: usize = arg(&args, "--rows", 8);
    let out: String = arg(&args, "--out", String::new());
    // --per-layer: feed the reference state into every layer (at kept rows), so
    // each layer's error is measured alone instead of accumulated.
    let inject = args.iter().any(|a| a == "--per-layer");
    let opts = Options {
        max_ctx: 4096,
        max_rows: rows,
        kv_fp8: !args.iter().any(|a| a == "--kv16"),
        ix_fp8: args.iter().any(|a| a == "--ix8"),
        pdl: true,
        graphs: true,
        ..Options::default()
    };
    eprintln!("{opts:?}");
    // --ckpt SNAP: the checkpoint snapshot (default: the Qwen3.8 default directory); --ref DIR: the reference
    // activations (default results/ref-activations, the Qwen3.8 reference taps); both can be pointed at Qwen4.
    let mut eng = match args.iter().position(|a| a == "--ckpt").and_then(|i| args.get(i + 1)) {
        Some(c) => load::engine_from_dgxw_in(&PathBuf::from(c), &dgxw, opts)?,
        None => load::engine_from_dgxw(&dgxw, opts)?,
    };
    let refdir: PathBuf = arg(&args, "--ref", PathBuf::from("results/ref-activations"));
    let index = Index::open(&refdir)?;
    // Per tensor kind ("attn_hc.state", ...): stats over all layers and prompts; per (kind, layer) min.
    let mut kinds: BTreeMap<String, Stat> = BTreeMap::new();
    // The same, without position 0 (the chat template's first token, where W4A16
    // experts differ most from the reference's W4A4).
    let mut kinds_p1: BTreeMap<String, Stat> = BTreeMap::new();
    let mut worst: Vec<(f64, String, String, usize)> = Vec::new();
    let mut top1 = (0usize, 0usize);
    // Per tensor name in first-tap order (for --names): min cosine.
    let mut by_name: Vec<(String, Stat)> = Vec::new();
    // Gated tensors (GATED): worst rows, and the gate's min per prompt.
    let mut gated_worst: Vec<(f64, String, String)> = Vec::new();
    let mut gated_prompt_min: Vec<(String, usize, f64)> = Vec::new();
    let mut per_prompt = Vec::new();
    for (pi, e) in index.prompts.iter().take(n_prompts).enumerate() {
        let t0 = Instant::now();
        let r = RefActivations::open(&refdir.join(&e.file))?;
        let fwd = r.i64("forward_index")?.data;
        let rix = r.i64("row_index")?.data;
        let prompt: Vec<u32> = r.i64("prompt_token_ids")?.data.iter().map(|&t| t as u32).collect();
        let generated: Vec<u32> = r.i64("generated_token_ids")?.data.iter().map(|&t| t as u32).collect();
        // Reference row of (forward, row_index).
        let ref_row: HashMap<(i64, i64), usize> = fwd.iter().zip(&rix).enumerate().map(|(i, (&f, &x))| ((f, x), i)).collect();
        let names: Vec<String> = r.names();
        let mut cache: HashMap<String, dgx_parity::refact::Dense<f32>> = HashMap::new();
        let mut pmin = 1f64;
        let mut gmin = 1f64;
        let mut pworst = String::new();
        eng.reset()?;
        // Steps: (tokens, forward index, row index of the first token).
        let mut steps: Vec<(Vec<u32>, i64, i64)> = prompt.chunks(rows).enumerate().map(|(i, c)| (c.to_vec(), 0, (i * rows) as i64)).collect();
        for f in 1..generated.len() {
            steps.push((vec![generated[f - 1]], f as i64, 0));
        }
        let mut logits_rows: Vec<(i64, usize)> = Vec::new();
        for (toks, f, row0) in &steps {
            let mut tap = |name: &str, rows_n: usize, width: usize, mut data: TapData| -> bool {
                if !names.iter().any(|n| n == name) {
                    return false;
                }
                let mut wrote = false;
                for m in 0..rows_n {
                    let Some(&ri) = ref_row.get(&(*f, row0 + m as i64)) else { continue };
                    let want = cache.entry(name.to_string()).or_insert_with(|| r.f32(name).unwrap());
                    let wrow = want.row(ri);
                    let got: Vec<f32> = match &data {
                        TapData::Bf16(v) => v[m * width..(m + 1) * width].iter().map(|&b| bf(b)).collect(),
                        TapData::F32(v) => v[m * width..(m + 1) * width].iter().map(|&x| bf(((x.to_bits() + (((x.to_bits() >> 16) & 1) + 0x7fff)) >> 16) as u16)).collect(),
                        TapData::I32(_) => return false,
                    };
                    let c = cosine(&got, &wrow[..width]);
                    if std::env::var("PARITY_ROWS").is_ok_and(|v| name.contains(v.as_str()) && *f == 0 && row0 + m as i64 == 0) {
                        eprintln!("{name} f{f} row{}: {c:.6}", row0 + m as i64);
                    }
                    if std::env::var_os("PARITY_DUMP").is_some() && *f == 0 && m == 0 && row0 == &0 {
                        eprintln!("{name}: got {:?} want {:?} cos {c}", &got[..5.min(width)], &wrow[..5.min(width)]);
                    }
                    let (kind, layer) = match name.strip_prefix("layers.") {
                        Some(rest) => {
                            let (l, k) = rest.split_once('.').unwrap();
                            (k.to_string(), l.parse().unwrap_or(0))
                        }
                        None => (name.to_string(), 0),
                    };
                    kinds.entry(kind.clone()).or_default().add(c);
                    if !(*f == 0 && row0 + m as i64 == 0) {
                        kinds_p1.entry(kind.clone()).or_default().add(c);
                    }
                    match by_name.iter_mut().find(|(n, _)| n == name) {
                        Some((_, s)) => s.add(c),
                        None => {
                            let mut s = Stat::default();
                            s.add(c);
                            by_name.push((name.to_string(), s));
                        }
                    }
                    if c < pmin {
                        pmin = c;
                        pworst = format!("{name} f{f} row{}", row0 + m as i64);
                    }
                    if c < 0.999 {
                        worst.push((c, e.id.clone(), name.to_string(), layer));
                    }
                    if GATED.contains(&kind.as_str()) {
                        gmin = gmin.min(c);
                        if c < 0.999 {
                            gated_worst.push((c, e.id.clone(), format!("{name} f{f} row{}", row0 + m as i64)));
                        }
                    }
                    // Per-layer mode: continue from the reference state at every kept row.
                    if inject && INJECT.iter().any(|k| name.ends_with(k)) {
                        if let TapData::Bf16(v) = &mut data {
                            for (d, &w) in v[m * width..(m + 1) * width].iter_mut().zip(&wrow[..width]) {
                                *d = (w.to_bits() >> 16) as u16;
                            }
                            wrote = true;
                        }
                    }
                }
                wrote
            };
            eng.step(toks, Some(&mut tap))?;
            // Logits of this forward's sampled row: the last prompt row, or the decode row.
            let last = toks.len() - 1;
            let is_last_prefill = *f == 0 && (*row0 as usize + toks.len()) == prompt.len();
            if *f > 0 || is_last_prefill {
                let o = eng.read_out(toks.len())?;
                let want = generated[*f as usize];
                top1.1 += 1;
                if o.top_idx[last][0] == want {
                    top1.0 += 1;
                }
                logits_rows.push((*f, o.top_idx[last][0] as usize));
            }
        }
        eprintln!(
            "[{}/{}] {} ({} prompt tokens): min cosine {:.6} at {}; {:.1} s",
            pi + 1,
            n_prompts.min(index.prompts.len()),
            e.id,
            prompt.len(),
            pmin,
            pworst,
            t0.elapsed().as_secs_f64()
        );
        per_prompt.push(serde_json::json!({"id": e.id, "prompt_tokens": prompt.len(), "min_cosine": pmin, "gated_min_cosine": gmin, "worst": pworst}));
        gated_prompt_min.push((e.id.clone(), prompt.len(), gmin));
    }
    println!("tensor kind: min / mean cosine over all layers, kept rows and prompts");
    for (k, s) in &kinds {
        println!("  {k:28} {:.6} / {:.6}  ({} rows, {} below 0.999)", s.min, s.sum / s.n as f64, s.n, s.below);
    }
    println!("the same without position 0");
    for (k, s) in &kinds_p1 {
        println!("  {k:28} {:.6} / {:.6}  ({} rows, {} below 0.999)", s.min, s.sum / s.n as f64, s.n, s.below);
    }
    if args.iter().any(|a| a == "--names") {
        for (n, s) in &by_name {
            println!("  {n:36} min {:.6} mean {:.6}", s.min, s.sum / s.n as f64);
        }
    }
    gated_worst.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let gated_ok = gated_prompt_min.iter().filter(|p| p.2 >= 0.999).count();
    println!(
        "gate (min cosine >= 0.999 over {:?}): {gated_ok}/{} prompts pass, {} gated rows below 0.999",
        GATED,
        gated_prompt_min.len(),
        gated_worst.len()
    );
    for w in gated_worst.iter().take(20) {
        println!("  {:.6} {} {}", w.0, w.1, w.2);
    }
    for (id, n, m) in gated_prompt_min.iter().filter(|p| p.2 < 0.999) {
        println!("  prompt below: {id} ({n} prompt tokens) gated min {m:.6}");
    }
    worst.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    println!("rows below 0.999: {}", worst.len());
    for w in worst.iter().take(20) {
        println!("  {:.6} {} {} (layer {})", w.0, w.1, w.2, w.3);
    }
    println!("greedy top-1 equal to the reference token: {}/{}", top1.0, top1.1);
    if !out.is_empty() {
        let j = serde_json::json!({
            "kinds_without_position0": kinds_p1.iter().map(|(k, s)| (k.clone(), serde_json::json!({"min": s.min, "mean": s.sum / s.n as f64, "rows": s.n, "below_0999": s.below}))).collect::<BTreeMap<_, _>>(),
            "per_layer": inject,
            // Per tensor (layers.L.kind), in first-tap order: the per-layer attribution.
            "by_name": by_name.iter().map(|(n, s)| serde_json::json!({"name": n, "min": s.min, "mean": s.sum / s.n as f64, "rows": s.n})).collect::<Vec<_>>(),
            "kinds": kinds.iter().map(|(k, s)| (k.clone(), serde_json::json!({"min": s.min, "mean": s.sum / s.n as f64, "rows": s.n, "below_0999": s.below}))).collect::<BTreeMap<_, _>>(),
            "below_0999": worst.len(),
            "gated": GATED,
            "gated_prompts_pass": gated_ok,
            "gated_rows_below_0999": gated_worst.len(),
            "top1": [top1.0, top1.1],
            "prompts": per_prompt,
        });
        std::fs::write(&out, serde_json::to_string_pretty(&j)?)?;
    }
    Ok(())
}
