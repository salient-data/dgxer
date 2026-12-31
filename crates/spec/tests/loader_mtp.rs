//! The loader's MTP entries against the standalone kernels: the T8 routed
//! experts against the packing kernels on the checkpoint bytes that this test
//! reads itself, and the draft head against [`DraftHead::build_head`], byte for
//! byte. Qwen3.8 stores the experts as FP8 with block scales
//! (`mtp_pack_experts`); Qwen4 stores them as fused BF16 tensors, packed as the
//! shared expert is (`moe_fp8_block_scales`, `moe_pack_fp8`).

mod common;

use dgx_gpu::{Context, Module, Stream};
use dgx_loader::{cold, plan};
use dgx_model::{CheckpointIndex, ModelConfig, default_checkpoint_dir};
use dgx_spec::draft::DraftHead;

/// The experts that the test loads: a range that does not start at 0, so that a slot is not the expert's number.
const FIRST: usize = 10;
const EXPERTS: usize = 6;

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn loaded_mtp_experts_and_draft_head_equal_the_standalone_packers() {
    let dir = default_checkpoint_dir().expect("checkpoint");
    let index = CheckpointIndex::open(&dir).unwrap();
    let cfg = ModelConfig::from_file(&dir.join("config.json")).unwrap();
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let stream = Stream::new(&ctx).unwrap();

    // The MTP head with experts FIRST.. only (the slot is the expert's index in the range).
    let opts = plan::Options { layers: vec![], experts: FIRST..FIRST + EXPERTS, embed: false, lm_head: false, final_mixer: false, mtp: true };
    let p = plan::build(&cfg.text_config, &index, &opts).unwrap();
    let (weights, st) = cold::load(&ctx, &module, &stream, &index, &p).unwrap();
    eprintln!("MTP cold load: {:.2} GB read in {:.2} s", st.bytes_read as f64 / 1e9, st.seconds);
    let experts = weights.read("mtp.L0.moe.experts").unwrap();
    let head = weights.read("mtp.draft_head").unwrap();
    let gscale = weights.read("mtp.draft_head_gscale").unwrap();
    drop(weights);

    let dst = common::pack(&ctx, &module, &stream, &index, &(FIRST..FIRST + EXPERTS).collect::<Vec<_>>()).to_vec().unwrap();
    assert!(dst == experts, "loaded T8 experts differ from the standalone packer's");
    assert!(dst.chunks_exact(dgx_moe::SHARED_BYTES).all(|e| e.iter().any(|&b| b != 0)), "an expert packed to zeros");

    // Draft head.
    let (tiles, g) = DraftHead::build_head(&ctx, &module, &stream, &index).unwrap();
    assert_eq!(g.to_vec().unwrap()[0].to_le_bytes().to_vec(), gscale, "draft head global scale");
    assert!(tiles.to_vec().unwrap() == head, "loaded draft head differs from DraftHead::build_head");
    eprintln!("{EXPERTS} T8 experts ({} MB) and the draft head ({} MB) identical", experts.len() >> 20, head.len() >> 20);
}
