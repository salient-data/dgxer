//! Cold-loads layers 0..LAYERS (default 4) of a checkpoint and scans every
//! packed entry for values a correct pack never holds: non-finite or
//! non-positive f32 scales (`*_scales`, `*.scale2`) and FP8 NaN bytes in FP8
//! strip entries. Prints one line per suspect entry and a summary.
//!
//! ```text
//! DGX_CHECKPOINT=/path/to/snapshot target/release/examples/pack_scan [LAYERS]
//! ```
use dgx_gpu::{Context, Module, Stream, sys};
use dgx_kernels::FATBIN;
use dgx_loader::{cold, plan};
use dgx_model::{CheckpointIndex, ModelConfig, default_checkpoint_dir};

fn main() {
    let layers: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(4);
    let dir = default_checkpoint_dir().expect("checkpoint not found (set DGX_CHECKPOINT)");
    let index = CheckpointIndex::open(&dir).unwrap();
    let cfg = ModelConfig::from_file(&dir.join("config.json")).unwrap();
    let tc = &cfg.text_config;
    let opts = plan::Options { layers: (0..layers).collect(), experts: 0..tc.num_experts, embed: false, lm_head: false, final_mixer: false, mtp: false };
    let p = plan::build(tc, &index, &opts).unwrap();
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, FATBIN).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let (w, _) = cold::load(&ctx, &module, &stream, &index, &p).unwrap();
    let (mut suspect, mut scanned) = (0, 0);
    for e in &w.manifest.entries {
        let mut b = vec![0u8; e.bytes as usize];
        let src = w.regions[e.region as usize].device_ptr() + e.offset;
        unsafe { sys::cuMemcpyDtoH_v2(b.as_mut_ptr().cast(), src, b.len()) };
        scanned += 1;
        if e.name.ends_with("_scales") || e.name.ends_with(".scale2") {
            let f: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let bad = f.iter().filter(|x| !x.is_finite() || **x <= 0.0).count();
            let (lo, hi) = f.iter().fold((f32::MAX, 0f32), |(l, h), &x| (l.min(x), h.max(x)));
            if bad > 0 || hi > 1e3 || lo < 1e-12 {
                suspect += 1;
                println!("{}: {} of {} scales bad, min {lo:e}, max {hi:e}", e.name, bad, f.len());
            }
        } else if p.manifest.get(&format!("{}_scales", e.name)).is_some() {
            let nan = b.iter().filter(|&&x| x & 0x7f == 0x7f).count();
            if nan > 0 {
                suspect += 1;
                println!("{}: {nan} FP8 NaN bytes of {}", e.name, b.len());
            }
        }
    }
    println!("scanned {scanned} entries, {suspect} suspect");
}
