//! Loads the engine's weights and reports timings.
//!
//! ```text
//! weights cold [--dense-bf16 | --dense-bf16-native] [OUT.dgxw]
//!                                          checkpoint -> regions (all layers), then optionally write the packed file
//! weights read FILE.dgxw                   packed file -> regions, page cache dropped first (the serving boot)
//! ```
//!
//! `--dense-bf16-native` packs the target model's dense weights as native BF16 (the bf16 dense mode,
//! dgx_loader::plan::DenseFormat::Bf16, served with `qwen4_dense_precision=bf16`): BF16 GEMV strips and T16 shared
//! and MTP experts, the MTP head's dense weights FP8 as before. It needs a checkpoint whose dense weights are BF16.
//!
//! `--dense-bf16` packs the target model's dense GEMV weights as FP8x2, the
//! BF16-dense option (dgx_loader::plan, "BF16 dense"). It needs a
//! checkpoint whose dense weights are BF16 (nvidia/Qwen3.8-Flash-Next-NVFP4)
//! and makes the pack about 4.2 GB larger.
//!
//! A full load needs about 75 GB (80 GB with `--dense-bf16`) plus the 8 GB
//! reserve: run it under the GPU lock, e.g.
//! `flock .gpu-bench.lock timeout 1800 target/release/examples/weights cold ~/.cache/dgxer/w.dgxw`.

use std::path::PathBuf;
use std::time::Instant;

use dgx_gpu::{Context, Module, Stream};
use dgx_kernels::FATBIN;
use dgx_loader::{Region, cold, dgxw, mem_available, plan};
use dgx_model::{CheckpointIndex, ModelConfig, default_checkpoint_dir};

fn main() {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let (x2, native) = (all.iter().any(|a| a == "--dense-bf16"), all.iter().any(|a| a == "--dense-bf16-native"));
    assert!(!(x2 && native), "--dense-bf16 (FP8x2) and --dense-bf16-native exclude each other");
    let dense = if native {
        plan::DenseFormat::Bf16
    } else if x2 {
        plan::DenseFormat::Fp8x2
    } else {
        plan::DenseFormat::Fp8
    };
    let args: Vec<String> = all.into_iter().filter(|a| a != "--dense-bf16" && a != "--dense-bf16-native").collect();
    let dir = default_checkpoint_dir().expect("checkpoint not found");
    let rev = dir.file_name().unwrap().to_string_lossy().into_owned();
    println!("MemAvailable at start: {:.1} GB", mem_available().unwrap() as f64 / 1e9);
    let t0 = Instant::now();
    let ctx = match Context::new(0) {
        Ok(c) => c,
        Err(e) => {
            eprintln!(
                "weights: cannot open GPU 0 ({e}). The pack runs on the GPU: check that nvidia-smi lists it and that \
                 CUDA_VISIBLE_DEVICES does not hide it."
            );
            std::process::exit(2);
        }
    };
    let module = Module::load(&ctx, FATBIN).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    println!("CUDA context and module: {:.2} s", t0.elapsed().as_secs_f64());
    let report = |w: &dgx_loader::Weights| {
        let regions: Vec<String> = dgx_loader::REGIONS
            .iter()
            .map(|&r: &Region| format!("{} {:.2} GB", r.name(), w.manifest.region_bytes[r as usize] as f64 / 1e9))
            .collect();
        let x2 = if w.manifest.dense_bf16() {
            "; dense BF16 (native)"
        } else if w.manifest.dense_x2() {
            "; dense FP8x2 (BF16)"
        } else {
            ""
        };
        println!("  regions: {}; {} entries{x2}", regions.join(", "), w.manifest.entries.len());
    };
    match args.first().map(String::as_str) {
        Some("cold") => {
            let index = CheckpointIndex::open(&dir).unwrap();
            let cfg = ModelConfig::from_file(&dir.join("config.json")).unwrap();
            let opts = plan::Options::full(&cfg.text_config);
            let p = plan::build_with(&cfg.text_config, &index, &opts, dense).unwrap();
            let (w, s) = cold::load(&ctx, &module, &stream, &index, &p).unwrap();
            println!(
                "cold load from safetensors: {:.1} GB read in {:.1} s ({:.2} GB/s)",
                s.bytes_read as f64 / 1e9,
                s.seconds,
                s.gb_per_s()
            );
            report(&w);
            if let Some(out) = args.get(1) {
                let out = PathBuf::from(out);
                if let Some(parent) = out.parent() {
                    std::fs::create_dir_all(parent).unwrap();
                }
                let ws = dgxw::write(&ctx, &stream, &w, &rev, &out).unwrap();
                println!("wrote {}: {:.1} GB in {:.1} s", out.display(), ws.bytes_read as f64 / 1e9, ws.seconds);
            }
        }
        Some("read") => {
            let path = PathBuf::from(args.get(1).expect("weights read FILE.dgxw"));
            let (w, s) = dgxw::read(&ctx, &stream, &path, &rev, true).unwrap();
            println!(
                "packed file load (page cache dropped): {:.1} GB in {:.1} s ({:.2} GB/s); total since process start {:.1} s",
                s.bytes_read as f64 / 1e9,
                s.seconds,
                s.gb_per_s(),
                t0.elapsed().as_secs_f64()
            );
            report(&w);
        }
        _ => eprintln!("usage: weights cold [--dense-bf16 | --dense-bf16-native] [OUT.dgxw] | weights read FILE.dgxw"),
    }
}
