//! G0 (CPU): the per-channel FP8 row-scale plan of RedHatAI Qwen4, built from checkpoint headers alone
//! (no GPU, no tensor data). Checks every `_rowscales` entry's size, and that its `RowScalesBf16` jobs tile the
//! entry's non-padding rows exactly once, in the order the kernels index them:
//! - strip-layout entries: one f32 per strip row, segment i at its first strip (plan `fp8_terms`);
//! - T8 experts (shared, MTP routed): gate rows, up rows, down rows per expert (moe.cu MOE_RS_STRIDE);
//! - PLE key/value: key rows then value rows (ple.cu kv_body, ple_prefill.cu pf_kv_body).
//! Skips outside Qwen4 builds and when the checkpoint is not on this machine.

use std::collections::BTreeMap;
use std::path::Path;

use dgx_kernels::dense;
use dgx_loader::plan::{self, ROWSCALES_SUFFIX, T8_RS_FLOATS, Work};
use dgx_model::{CheckpointIndex, ModelConfig};

/// RedHatAI/Qwen4-35B-A3B-NVFP4 at 151b6076, under $HOME (testing only).
const REDHAT_QWEN4: &str =
    ".cache/huggingface/hub/models--RedHatAI--Qwen4-35B-A3B-NVFP4/snapshots/151b6076f903ebae4044c9298e599ad7f8345619";

fn open() -> Option<(CheckpointIndex, ModelConfig)> {
    if !dgx_shapes::IS_QWEN4 {
        eprintln!("skipped: not a Qwen4 build (DGX_MODEL=2)");
        return None;
    }
    let dir = Path::new(&std::env::var("HOME").unwrap_or_default()).join(REDHAT_QWEN4);
    if !dir.join("config.json").exists() {
        eprintln!("skipped: no checkpoint at {}", dir.display());
        return None;
    }
    Some((CheckpointIndex::open(&dir).unwrap(), ModelConfig::from_file(&dir.join("config.json")).unwrap()))
}

/// Row-scale jobs per `_rowscales` entry name: (byte offset, source rows), sorted by offset.
fn rowscale_jobs(p: &plan::Plan) -> BTreeMap<String, Vec<(u64, u64)>> {
    let mut m: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    for j in &p.jobs {
        if let Work::RowScalesBf16 { entry, at } = j.work {
            assert_eq!(j.srcs.len(), 1);
            assert!(j.srcs[0].tensor.ends_with(".weight_scale"), "{}", j.srcs[0].tensor);
            assert_eq!(j.srcs[0].start, 0, "{}: a row-scale source is read whole", j.srcs[0].tensor);
            m.entry(p.manifest.entries[entry].name.clone()).or_default().push((at, j.srcs[0].len / 2));
        }
    }
    for v in m.values_mut() {
        v.sort();
    }
    m
}

/// The jobs of one entry cover `expect` (offset in f32s, rows) exactly, and stay inside `bytes`.
fn assert_cover(name: &str, jobs: &[(u64, u64)], expect: &[(usize, usize)], bytes: u64) {
    let want: Vec<(u64, u64)> = expect.iter().map(|&(o, n)| (4 * o as u64, n as u64)).collect();
    assert_eq!(jobs, want.as_slice(), "{name}: row-scale jobs (byte offset, rows)");
    for &(at, n) in jobs {
        assert!(at + 4 * n <= bytes, "{name}: job at {at} of {n} rows past the entry's {bytes} bytes");
    }
}

#[test]
fn qwen4_rowscale_entries_and_jobs() {
    let Some((index, cfg)) = open() else { return };
    let tc = &cfg.text_config;
    let p = plan::build(tc, &index, &plan::Options::full(tc)).unwrap();
    let jobs = rowscale_jobs(&p);
    let rows = |t: &str| index.get(t).unwrap_or_else(|| panic!("{t} missing")).shape[0];
    let mut seen = 0;
    for e in &p.manifest.entries {
        let Some(base) = e.name.strip_suffix(ROWSCALES_SUFFIX) else { continue };
        seen += 1;
        let js = jobs.get(&e.name).unwrap_or_else(|| panic!("{}: no row-scale jobs", e.name));
        if base.ends_with(".moe.shared") || base == "mtp.L0.moe.experts" {
            // T8: [gate INTER; up INTER; down HIDDEN] per expert.
            let n = (e.bytes as usize) / (4 * T8_RS_FLOATS);
            assert_eq!(e.bytes as usize, n * 4 * T8_RS_FLOATS, "{}", e.name);
            let (i, h) = (dgx_moe::INTER, dgx_moe::HIDDEN);
            let expect: Vec<(usize, usize)> =
                (0..n).flat_map(|x| [(x * T8_RS_FLOATS, i), (x * T8_RS_FLOATS + i, i), (x * T8_RS_FLOATS + 2 * i, h)]).collect();
            assert_cover(&e.name, js, &expect, e.bytes);
        } else if base.ends_with(".ple.kv") {
            // [key rows; value rows].
            let (c, h) = (dgx_shapes::HC * dgx_shapes::HIDDEN, dgx_shapes::HIDDEN);
            assert_eq!(e.bytes as usize, 4 * (c + h), "{}", e.name);
            assert_cover(&e.name, js, &[(0, c), (c, h)], e.bytes);
        } else {
            // Strip layout: one f32 per strip row; segment i at its first strip row.
            assert!(p.manifest.get(base).is_some(), "{base}: row scales without weights");
            let segs: Vec<usize> = js.iter().map(|&(_, n)| n as usize).collect();
            let first = dense::segment_strips(&segs);
            let strips = first.last().unwrap() + dense::strips(*segs.last().unwrap());
            assert_eq!(e.bytes as usize, strips * dense::STRIP_ROWS * 4, "{}", e.name);
            let expect: Vec<(usize, usize)> = first.iter().zip(&segs).map(|(&f, &n)| (f * dense::STRIP_ROWS, n)).collect();
            assert_cover(&e.name, js, &expect, e.bytes);
        }
    }
    // Every job targets a `_rowscales` entry that was checked above.
    assert_eq!(jobs.len(), seen, "row-scale jobs outside the checked entries");
    eprintln!("{seen} row-scale entries checked");
    // The families the kernels cover all appear (layer 0 is a GDN layer; layer 3 a QSA layer; layer 1 has PLE).
    for name in ["L0.gdn.in", "L0.gdn.out", "L0.moe.shared", "L0.moe.shared_gu", "L0.moe.shared_down", "L3.qsa.in", "L3.qsa.out", "L1.ple.kv"] {
        assert!(p.manifest.get(&format!("{name}{ROWSCALES_SUFFIX}")).is_some(), "{name}{ROWSCALES_SUFFIX} missing");
    }
    // Row-scale-free consumers stay without row scales.
    for e in p.manifest.entries.iter().filter(|e| e.name.ends_with(ROWSCALES_SUFFIX)) {
        let n = &e.name;
        assert!(!(n.contains(".hc_") || n.starts_with("final.hc") || n.starts_with("mtp.hc") || n.starts_with("lm_head")), "{n}");
    }
    // Per-channel codes: Fp8Codes / T8Codes / PleKv{fp8} jobs exist, and no Fp8 (BF16-source) job reads an F8_E4M3 tensor.
    let mut codes = 0;
    for j in &p.jobs {
        match j.work {
            Work::Fp8Codes { k, rows: r, .. } => {
                codes += 1;
                assert_eq!(j.srcs[0].len as usize, r * k, "{}: one byte a code", j.srcs[0].tensor);
            }
            Work::T8Codes { .. } => {
                codes += 1;
                assert_eq!(j.srcs.len(), 3);
                assert_eq!(rows(&j.srcs[0].tensor), dgx_moe::INTER);
                assert_eq!(rows(&j.srcs[2].tensor), dgx_moe::HIDDEN);
            }
            Work::PleKv { fp8, .. } => assert!(fp8, "RedHatAI PLE key/value are per-channel FP8"),
            Work::Fp8 { .. } => {
                let d = format!("{:?}", index.get(&j.srcs[0].tensor).unwrap().dtype);
                assert_eq!(d, "BF16", "{}: a BF16-source job on {d}", j.srcs[0].tensor);
            }
            _ => {}
        }
    }
    assert!(codes > 0);
}
