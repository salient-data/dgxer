//! Builds the loader's plan for a checkpoint without a GPU and summarises it:
//! entries per region, jobs per kind, bytes read. Fails where a tensor the
//! plan needs is missing or has an unexpected type.
//!
//! ```text
//! DGX_CHECKPOINT=/path/to/snapshot target/release/examples/plan_check [--dense-bf16 | --dense-bf16-native]
//! ```
//!
//! `--dense-bf16` builds the BF16-dense (FP8x2) plan instead; `--dense-bf16-native` the bf16 dense mode's
//! (native BF16, `weights cold --dense-bf16-native`).
use std::collections::BTreeMap;

use dgx_loader::dgxw::region_offsets;
use dgx_loader::{REGIONS, plan};
use dgx_model::{CheckpointIndex, ModelConfig, default_checkpoint_dir};

fn main() {
    let dense = if std::env::args().any(|a| a == "--dense-bf16-native") {
        plan::DenseFormat::Bf16
    } else if std::env::args().any(|a| a == "--dense-bf16") {
        plan::DenseFormat::Fp8x2
    } else {
        plan::DenseFormat::Fp8
    };
    let dir = default_checkpoint_dir().expect("checkpoint not found (set DGX_CHECKPOINT)");
    println!("checkpoint {}, dense {dense:?}", dir.display());
    let index = CheckpointIndex::open(&dir).unwrap();
    let cfg = ModelConfig::from_file(&dir.join("config.json")).unwrap();
    cfg.text_config.check_engine_shapes().unwrap();
    let p = plan::build_with(&cfg.text_config, &index, &plan::Options::full(&cfg.text_config), dense).unwrap();
    for r in REGIONS {
        println!("region {:12} {:7.2} GB", r.name(), p.manifest.region_bytes[r as usize] as f64 / 1e9);
    }
    // The writer rounds the last region up to a direct-I/O block, as each of its chunks.
    let last = REGIONS.iter().map(|&r| r as usize).max_by_key(|&r| region_offsets(&p.manifest)[r]).unwrap();
    let end = region_offsets(&p.manifest)[last] + p.manifest.region_bytes[last].next_multiple_of(dgx_loader::uring::ALIGN);
    println!("packed file {end} bytes");
    let mut kinds: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for j in &p.jobs {
        let k = format!("{:?}", j.work);
        let k = k.split([' ', '{', '(']).next().unwrap().to_string();
        let e = kinds.entry(k).or_default();
        e.0 += 1;
        e.1 += j.srcs.iter().map(|s| s.len).sum::<u64>();
    }
    for (k, (n, b)) in kinds {
        println!("jobs {k:10} {n:6}  reads {:7.2} GB", b as f64 / 1e9);
    }
    println!(
        "entries {}, read {:.2} GB, MXFP8 scratch {:.1} MB",
        p.manifest.entries.len(),
        p.read_bytes() as f64 / 1e9,
        p.mx_scratch_bytes() as f64 / 1e6
    );
}
