//! KV bits of a prompt's last row: decode-step-written against prefill-written (root cause of a prefix-reuse mismatch).
//!
//! The server prefills a prompt but its last token, and the first decode round writes row n - 1's KV
//! (worker.rs:596). A cold recompute of a longer prompt writes the same row by prefill. This compares, per
//! QSA layer, the KV of row n - 1 and of a control row n - 65 (inside the prefill in every case):
//!   P   prefill prompt[..n-1], then a 1-row decode step on prompt[n-1]
//!   P4  prefill prompt[..n-1], then a 4-row decode step on prompt[n-1..n+3] (a round with 3 drafts)
//!   C   cold prefill of prompt[..n+64] (row n - 1 inside the pass, as a recompute of a later turn)
//! Every pass gives slot -1 at each 2,048 boundary, as the scheduler does when it keeps no snapshot.
//! Prints per layer max |difference| and the bit-equal fraction of the stored elements (FP8 bytes, or BF16 with
//! --kv16), for P vs C and P4 vs C. Exits non-zero unless the control row is bit-equal in every layer.
//!
//! ```text
//! kv_row_check --dgxw FILE --checkpoint DIR --ids FILE [--prompt-tokens 8320] [--kv16]
//! ```
//! --ids: a jsonl file whose 'long' rows' prompt_token_ids are concatenated (results/kl/reference-bf16.jsonl).
//! Needs the whole model: run under the GPU lock.

use std::io::BufRead;
use std::path::PathBuf;

use anyhow::{Result, bail};
use dgx_engine::round_forward::target_kv;
use dgx_engine::{Engine, Options, snap_boundaries};
use dgx_model::ModelConfig;
use dgx_model::config::LayerType;

#[path = "common/load.rs"]
mod load;

const PAGE: usize = 64;
const KV_ROW: usize = dgx_shapes::NKV * dgx_shapes::HEAD_DIM;

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

fn fp8(b: u8) -> f32 {
    let (s, e, m) = ((b >> 7) as i32, ((b >> 3) & 15) as i32, (b & 7) as f32);
    let v = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    if s == 1 { -v } else { v }
}

/// Row `row`'s K then V of QSA layer `qi` on the current lane, as raw element bits (FP8 byte or BF16 word).
fn kv_row(eng: &Engine, qi: usize, row: usize, elem: usize) -> Vec<u16> {
    let (kv, table, tw) = target_kv(eng, qi);
    let lp = row / PAGE;
    assert!(lp < tw, "row {row} beyond the page-table row");
    let mut tbl = vec![0i32; tw];
    let r = unsafe { dgx_gpu::sys::cuMemcpyDtoH_v2(tbl.as_mut_ptr().cast(), table, tw * 4) };
    assert_eq!(r, dgx_gpu::sys::CUresult::CUDA_SUCCESS);
    let page_bytes = 2 * PAGE * KV_ROW * elem;
    let mut buf = vec![0u8; page_bytes];
    let src = kv + (tbl[lp] as usize * page_bytes) as u64;
    let r = unsafe { dgx_gpu::sys::cuMemcpyDtoH_v2(buf.as_mut_ptr().cast(), src, page_bytes) };
    assert_eq!(r, dgx_gpu::sys::CUresult::CUDA_SUCCESS);
    let mut out = Vec::with_capacity(2 * KV_ROW);
    for h in 0..2 {
        let base = (h * PAGE + row % PAGE) * KV_ROW * elem;
        for c in 0..KV_ROW {
            out.push(if elem == 2 { u16::from_le_bytes([buf[base + 2 * c], buf[base + 2 * c + 1]]) } else { buf[base + c] as u16 });
        }
    }
    out
}

fn value(bits: u16, elem: usize) -> f32 {
    if elem == 2 { f32::from_bits((bits as u32) << 16) } else { fp8(bits as u8) }
}

/// (max |a - b| over finite pairs, bit-equal fraction).
fn compare(a: &[u16], b: &[u16], elem: usize) -> (f32, f64) {
    let eq = a.iter().zip(b).filter(|(x, y)| x == y).count();
    let mx = a.iter().zip(b).map(|(&x, &y)| (value(x, elem) - value(y, elem)).abs()).filter(|d| d.is_finite()).fold(0f32, f32::max);
    (mx, eq as f64 / a.len() as f64)
}

/// One layer-major pass from the current position with slot -1 at every boundary it crosses.
fn prefill(eng: &mut Engine, tokens: &[u32]) -> Result<()> {
    let skip = vec![-1; snap_boundaries(eng.pos, tokens.len())];
    eng.prefill_begin_snap(tokens, &skip)?;
    while eng.prefill_layer()? {}
    eng.prefill_finish()?;
    Ok(())
}

/// Per QSA layer: (row n - 1, control row n - 65) element bits.
type Rows = Vec<(Vec<u16>, Vec<u16>)>;

fn rows(eng: &mut Engine, nq: usize, n: usize, elem: usize) -> Result<Rows> {
    eng.stream.synchronize()?;
    Ok((0..nq).map(|qi| (kv_row(eng, qi, n - 1, elem), kv_row(eng, qi, n - 65, elem))).collect())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(dgxw), Some(ckpt), Some(ids)) = (arg(&args, "--dgxw"), arg(&args, "--checkpoint"), arg(&args, "--ids")) else {
        bail!("usage: kv_row_check --dgxw FILE --checkpoint DIR --ids FILE [--prompt-tokens 8320] [--kv16]");
    };
    let n: usize = arg(&args, "--prompt-tokens").map_or(Ok(8320), |v| v.parse())?;
    let kv16 = args.iter().any(|a| a == "--kv16");
    if n % PAGE != 0 || n < 2 * PAGE {
        bail!("--prompt-tokens must be a multiple of {PAGE} and at least {}", 2 * PAGE);
    }
    let (dgxw, ckpt) = (PathBuf::from(dgxw), PathBuf::from(ckpt));
    let cfg = ModelConfig::from_file(&ckpt.join("config.json"))?;
    let nq = cfg.text_config.layer_types.iter().filter(|t| matches!(t, LayerType::FullAttention)).count();
    let vocab = cfg.text_config.vocab_size as u32;
    let mut prompt: Vec<u32> = Vec::new();
    for l in std::io::BufReader::new(std::fs::File::open(&ids)?).lines() {
        let v: serde_json::Value = serde_json::from_str(&l?)?;
        if v["category"] == "long" {
            prompt.extend(v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32));
            if prompt.len() >= n + 64 {
                break;
            }
        }
    }
    if prompt.len() < n + 64 {
        bail!("{ids}: only {} long ids, want {}", prompt.len(), n + 64);
    }
    prompt.truncate(n + 64);
    if let Some(t) = prompt.iter().find(|&&t| t >= vocab) {
        bail!("id {t} is outside the vocabulary ({vocab})");
    }
    let elem = if kv16 { 2 } else { 1 };
    let opts = Options { max_ctx: n + 2 * PAGE, lanes: 1, snapshots: 0, kv_fp8: !kv16, ..Options::default() };
    let mut eng = load::engine_from_dgxw_in(&ckpt, &dgxw, opts)?;
    println!("KVROW config: n {n}, {nq} QSA layers, KV row {KV_ROW} elements x 2 (K, V), {}, ids {} (first 4 {:?})",
        if kv16 { "BF16 KV" } else { "FP8 KV" }, ids, &prompt[..4]);

    eng.lane = 0;
    eng.reset()?;
    prefill(&mut eng, &prompt[..n - 1])?;
    eng.step(&prompt[n - 1..n], None)?;
    let p = rows(&mut eng, nq, n, elem)?;

    eng.reset()?;
    prefill(&mut eng, &prompt[..n - 1])?;
    eng.step(&prompt[n - 1..n + 3], None)?;
    let p4 = rows(&mut eng, nq, n, elem)?;

    eng.reset()?;
    prefill(&mut eng, &prompt[..n + 64])?;
    let c = rows(&mut eng, nq, n, elem)?;

    // A repeat of C: the floor (cold prefill is bit-deterministic per RVR's c passes).
    eng.reset()?;
    prefill(&mut eng, &prompt[..n + 64])?;
    let c2 = rows(&mut eng, nq, n, elem)?;

    let mut ok = true;
    for (name, x) in [("P", &p), ("P4", &p4), ("C2", &c2)] {
        let (mut last_eq, mut ctl_eq) = (0f64, 0f64);
        for qi in 0..nq {
            let (lm, lf) = compare(&x[qi].0, &c[qi].0, elem);
            let (cm, cf) = compare(&x[qi].1, &c[qi].1, elem);
            println!("KVROW {name} vs C layer {qi}: row n-1 max-abs {lm:.4e} bit-equal {:.4}; control n-65 max-abs {cm:.4e} bit-equal {:.4}", lf, cf);
            last_eq += lf;
            ctl_eq += cf;
            ok &= cf == 1.0;
        }
        println!("KVROW {name} vs C mean over {nq} layers: row n-1 bit-equal {:.4}; control bit-equal {:.4}", last_eq / nq as f64, ctl_eq / nq as f64);
    }
    if !ok {
        println!("KVROW GATE: FAIL (a control row differs from C)");
        bail!("a control row is not bit-equal");
    }
    println!("KVROW GATE: PASS (every control row bit-equal)");
    Ok(())
}
