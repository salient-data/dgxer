//! The loader's MTP entries against the standalone kernels: the T8 routed
//! experts against `mtp_pack_experts` on the checkpoint bytes, and the draft
//! head against [`DraftHead::build_head`], byte for byte.

use std::fs::File;
use std::os::unix::fs::FileExt;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{FATBIN, names};
use dgx_loader::{cold, plan};
use dgx_model::{CheckpointIndex, ModelConfig, default_checkpoint_dir};
use dgx_spec::draft::DraftHead;

const EXPERTS: usize = 6;

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn loaded_mtp_experts_and_draft_head_equal_the_standalone_packers() {
    let dir = default_checkpoint_dir().expect("checkpoint");
    let index = CheckpointIndex::open(&dir).unwrap();
    let cfg = ModelConfig::from_file(&dir.join("config.json")).unwrap();
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, FATBIN).unwrap();
    let stream = Stream::new(&ctx).unwrap();

    // The MTP head with experts 10..16 only (the slot is the expert's index in the range).
    let opts = plan::Options { layers: vec![], experts: 10..10 + EXPERTS, embed: false, lm_head: false, final_mixer: false, mtp: true };
    let p = plan::build(&cfg.text_config, &index, &opts).unwrap();
    let (weights, st) = cold::load(&ctx, &module, &stream, &index, &p).unwrap();
    eprintln!("MTP cold load: {:.2} GB read in {:.2} s", st.bytes_read as f64 / 1e9, st.seconds);
    let experts = weights.read("mtp.L0.moe.experts").unwrap();
    let head = weights.read("mtp.draft_head").unwrap();
    let gscale = weights.read("mtp.draft_head_gscale").unwrap();
    drop(weights);

    // Experts: checkpoint bytes back to back, then mtp_pack_experts.
    let stride = (3 * 640 * 2560 + 3 * 5 * 20 * 2usize).next_multiple_of(256);
    let mut src = vec![0u8; EXPERTS * stride];
    for (i, x) in (10..10 + EXPERTS).enumerate() {
        let mut at = i * stride;
        for t in ["gate_proj.weight", "up_proj.weight", "down_proj.weight", "gate_proj.weight_scale_inv", "up_proj.weight_scale_inv", "down_proj.weight_scale_inv"] {
            let e = index.get(&format!("mtp.layers.0.mlp.experts.{x}.{t}")).unwrap();
            let n = e.bytes as usize;
            File::open(index.shard_path(e)).unwrap().read_exact_at(&mut src[at..at + n], e.offset).unwrap();
            at += n;
        }
    }
    let mut srcd = DeviceBuffer::<u8>::alloc(&ctx, src.len()).unwrap();
    srcd.copy_from_host(&src).unwrap();
    let dst = DeviceBuffer::<u8>::alloc(&ctx, EXPERTS * dgx_moe::SHARED_BYTES).unwrap();
    let (d, s, n, sr) = (dst.device_ptr(), srcd.device_ptr(), EXPERTS as i32, stride as i64);
    let f = module.function(names::MTP_PACK_EXPERTS).unwrap();
    unsafe { stream.launch(&f, &LaunchConfig::linear(48 * 8, 256), &mut args![d, s, n, sr]).unwrap() };
    stream.synchronize().unwrap();
    assert!(dst.to_vec().unwrap() == experts, "loaded T8 experts differ from mtp_pack_experts");
    drop((dst, srcd));

    // Draft head.
    let (tiles, g) = DraftHead::build_head(&ctx, &module, &stream, &index).unwrap();
    assert_eq!(g.to_vec().unwrap()[0].to_le_bytes().to_vec(), gscale, "draft head global scale");
    assert!(tiles.to_vec().unwrap() == head, "loaded draft head differs from DraftHead::build_head");
    eprintln!("{EXPERTS} T8 experts ({} MB) and the draft head ({} MB) identical", experts.len() >> 20, head.len() >> 20);
}
