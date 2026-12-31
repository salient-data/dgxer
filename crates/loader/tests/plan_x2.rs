//! The BF16-dense (FP8x2) plan, built from checkpoint headers alone: no GPU and
//! no tensor data. Checks which entries double and which stay FP8, the marker
//! entry, the jobs, and the refusal of an MXFP8 checkpoint. Each test skips when
//! its checkpoint is not on this machine; `DGX_TEST_FP4LOCAL` names the decoded
//! FP4-Local snapshot directory.
// The plan of Qwen3.8's checkpoint.
#![cfg(not(dgx_muse))]

use std::path::Path;

use dgx_kernels::dense;
use dgx_loader::{
    Region,
    plan::{self, DenseFormat, Work},
};
use dgx_model::{CheckpointIndex, ModelConfig};

/// The variable naming the FP4-Local snapshot directory with its CSF scales decoded (the release checkpoint, as
/// `tools/prepare-weights.sh` writes it; dense GDN, attention and shared-expert weights in MXFP8).
const FP4_LOCAL_VAR: &str = "DGX_TEST_FP4LOCAL";

/// The decoded FP4-Local snapshot directory, or None (with a skip message) when the variable is unset.
fn fp4_local_dir() -> Option<std::path::PathBuf> {
    match std::env::var_os(FP4_LOCAL_VAR).filter(|v| !v.is_empty()) {
        Some(d) => Some(std::path::PathBuf::from(d)),
        None => {
            eprintln!("skipped: set {FP4_LOCAL_VAR} to the decoded FP4-Local snapshot directory");
            None
        }
    }
}

fn open(dir: &Path) -> Option<(CheckpointIndex, ModelConfig)> {
    if !dir.join("config.json").exists() {
        eprintln!("skipped: no checkpoint at {}", dir.display());
        return None;
    }
    Some((CheckpointIndex::open(dir).unwrap(), ModelConfig::from_file(&dir.join("config.json")).unwrap()))
}

/// The engine's default checkpoint, nvidia/Qwen3.8-Flash-Next-NVFP4 (BF16 dense weights). The numbers below are its
/// layer count and sizes, so a build of another model skips.
fn nvfp4() -> Option<(CheckpointIndex, ModelConfig)> {
    if dgx_shapes::MODEL != "qwen38" {
        eprintln!("skipped: a test of Qwen3.8's plan, and this build serves {}", dgx_shapes::MODEL);
        return None;
    }
    match dgx_model::default_checkpoint_dir() {
        Some(dir) => open(&dir),
        None => {
            eprintln!("skipped: no NVFP4 checkpoint in the Hugging Face cache");
            None
        }
    }
}

/// Entries the BF16-dense pack stores as FP8x2: the target model's dense GEMV weights.
fn is_target_dense(name: &str) -> bool {
    let base = name.strip_suffix("_scales").unwrap_or(name);
    if matches!(base, "lm_head" | "final.hc.down" | "final.hc.up") {
        return true;
    }
    base.starts_with('L')
        && [".hc_attn.down", ".hc_attn.up", ".hc_mlp.down", ".hc_mlp.up", ".gdn.in", ".gdn.out", ".qsa.in", ".qsa.out"]
            .iter()
            .any(|s| base.ends_with(s))
}

#[test]
fn x2_doubles_the_target_dense_entries_only() {
    let Some((index, cfg)) = nvfp4() else { return };
    let tc = &cfg.text_config;
    let opts = plan::Options::full(tc);
    let a = plan::build_with(tc, &index, &opts, DenseFormat::Fp8).unwrap();
    let b = plan::build_with(tc, &index, &opts, DenseFormat::Fp8x2).unwrap();
    // The default pack is the old build(), unchanged and unmarked.
    assert_eq!(plan::build(tc, &index, &opts).unwrap().manifest, a.manifest);
    assert!(!a.manifest.dense_x2() && b.manifest.dense_x2());
    assert_eq!((a.dense, b.dense), (DenseFormat::Fp8, DenseFormat::Fp8x2));
    assert_eq!(b.manifest.entries.len(), a.manifest.entries.len() + 1, "only the marker is new");

    let mut doubled = 0;
    for e in &a.manifest.entries {
        let f = b.manifest.get(&e.name).unwrap_or_else(|| panic!("{} missing from the x2 plan", e.name));
        assert_eq!(f.region, e.region, "{}", e.name);
        let x2 = is_target_dense(&e.name);
        assert_eq!(f.bytes, if x2 { 2 * e.bytes } else { e.bytes }, "{}", e.name);
        doubled += x2 as usize;
    }
    // 48 layers x (4 mixer weights + in + out) + final mixer (2) + lm_head, each with its scales.
    assert_eq!(doubled, 2 * (48 * 6 + 3));
    for n in ["mtp.fc_hidden", "mtp.L0.qsa.in", "mtp.L0.hc_attn.down", "L0.moe.shared_gu", "L0.moe.shared", "L0.moe.router"] {
        assert_eq!(b.manifest.get(n).unwrap().bytes, a.manifest.get(n).unwrap().bytes, "{n} must stay FP8 / BF16");
    }

    // The dense region grows by exactly the target dense weights' FP8 bytes and
    // scales (the second term; about 4.0 GB, within one alignment pad per
    // entry); no other region changes.
    let grow = b.manifest.region_bytes[Region::Dense as usize] - a.manifest.region_bytes[Region::Dense as usize];
    let want: u64 = a.manifest.entries.iter().filter(|e| is_target_dense(&e.name)).map(|e| e.bytes).sum();
    assert!(grow.abs_diff(want) <= 4096 * doubled as u64, "dense region grows by {grow} bytes, second terms {want}");
    assert!((3.9e9..4.3e9).contains(&(grow as f64)), "dense region grows by {grow} bytes");
    for r in [Region::Experts, Region::Embed, Region::MtpExperts] {
        assert_eq!(b.manifest.region_bytes[r as usize], a.manifest.region_bytes[r as usize], "{}", r.name());
    }

    // Every x2 job packs BF16 rows into a target entry sized for both terms of its strips.
    let mut x2_jobs = 0;
    for j in &b.jobs {
        if let Work::Fp8x2 { w, s, k, rows, strip0, strips } = j.work {
            let (we, se) = (&b.manifest.entries[w], &b.manifest.entries[s]);
            assert!(is_target_dense(&we.name) && se.name == format!("{}_scales", we.name), "{}", we.name);
            assert_eq!(we.bytes, dense::x2::packed_bytes(strips, k) as u64, "{}", we.name);
            assert_eq!(se.bytes, (dense::x2::scale_count(strips, k) * 4) as u64, "{}", se.name);
            assert!(strip0 + dense::strips(rows) <= strips, "{}", we.name);
            assert_eq!(j.srcs.len(), 1);
            assert_eq!(j.srcs[0].len, (rows * k * 2) as u64, "{}: BF16 rows", j.srcs[0].tensor);
            x2_jobs += 1;
        }
    }
    let fp8_jobs = a.jobs.iter().filter(|j| matches!(j.work, Work::Fp8 { .. })).count();
    let fp8_left = b.jobs.iter().filter(|j| matches!(j.work, Work::Fp8 { .. })).count();
    assert_eq!(x2_jobs + fp8_left, fp8_jobs, "every target FP8 job becomes an x2 job");
    assert!(x2_jobs > 0 && fp8_left > 0);
    // The x2 pack reads the same checkpoint bytes.
    assert_eq!(a.read_bytes(), b.read_bytes());
}

#[test]
fn x2_refuses_an_mxfp8_checkpoint() {
    let Some(dir) = fp4_local_dir() else { return };
    let Some((index, cfg)) = open(&dir) else { return };
    let tc = &cfg.text_config;
    // Layer 0 is a GDN layer: its hyper-connections are BF16, its in_proj_qkv MXFP8.
    let opts = plan::Options { layers: vec![0], experts: 0..1, embed: false, lm_head: false, final_mixer: false, mtp: false };
    let err = plan::build_with(tc, &index, &opts, DenseFormat::Fp8x2).err().expect("an FP4-Local x2 plan must fail");
    assert!(err.to_string().contains("MXFP8"), "{err}");
    plan::build_with(tc, &index, &opts, DenseFormat::Fp8).unwrap();
}
