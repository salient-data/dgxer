//! For a ModelOpt NVFP4 checkpoint: does every routed expert of a layer carry the same `input_scale` per projection?
//!
//! `dgx_moe::input_scales` takes expert 0's `gate_proj.input_scale` and `down_proj.input_scale` as the layer's two
//! W4A4 activation scales (`moe_pf_row_scale`'s floor). That is right only where all experts agree. This reads the
//! scalar tensors only (4 bytes each, through `read_small`), never a weight, and prints per layer and projection the
//! number of distinct values, the min and the max. Exit status 1 if any layer has more than one value.
//!
//! ```text
//! DGX_CHECKPOINT=/path/to/snapshot target/release/examples/input_scale_check
//! ```
use dgx_model::{CheckpointIndex, default_checkpoint_dir};

fn main() {
    let dir = default_checkpoint_dir().expect("checkpoint not found (set DGX_CHECKPOINT)");
    let index = CheckpointIndex::open(&dir).unwrap();
    let mut differs = false;
    for l in 0.. {
        let pre = format!("model.language_model.layers.{l}.mlp.experts.");
        if index.get(&format!("{pre}0.gate_proj.input_scale")).is_none() {
            if l == 0 {
                eprintln!("layer 0 has no ModelOpt input_scale (compressed-tensors or not NVFP4)");
                std::process::exit(2);
            }
            break;
        }
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let mut vals = Vec::new();
            for e in 0.. {
                let name = format!("{pre}{e}.{proj}.input_scale");
                if index.get(&name).is_none() {
                    break;
                }
                let b = index.read_small(&name).unwrap();
                vals.push(f32::from_le_bytes(b[..4].try_into().unwrap()));
            }
            let mut bits: Vec<u32> = vals.iter().map(|v| v.to_bits()).collect();
            bits.sort_unstable();
            bits.dedup();
            let (lo, hi) = vals.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            println!("layer {l:2} {proj:9} experts {:3} distinct {:3} min {lo:e} max {hi:e} expert0 {:e}", vals.len(), bits.len(), vals[0]);
            differs |= bits.len() > 1;
        }
    }
    std::process::exit(differs as i32);
}
