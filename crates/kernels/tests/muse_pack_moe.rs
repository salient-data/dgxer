//! Gate G4e, second half: the packing kernel of the Qwen builds, `moe_pack_nvfp4`, must give the same tiles for one of Muse Glimmer's matrices as
//! Muse's own packer, which runs on the CPU. A Muse build does not compile that kernel, so this test belongs to a Qwen build. It judges the packing of
//! one matrix and nothing else.
#![cfg(not(dgx_muse))]

mod common;
#[path = "common/muse_pack.rs"]
mod muse_pack;

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use common::*;
use dgx_gpu::{LaunchConfig, Stream, args};
use dgx_model::CheckpointIndex;

/// MUSE_PACK: the packed file. MUSE_CHECKPOINT: the checkpoint's folder.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn the_packing_kernel_gives_the_same_tiles() {
    let var = |n: &str| std::env::var(n).unwrap_or_else(|_| panic!("{n} is not set"));
    let want = muse_pack::Pack::open(&var("MUSE_PACK")).bytes("L0.mlp.out");
    let index = CheckpointIndex::open(Path::new(&var("MUSE_CHECKPOINT"))).unwrap();
    let read = |end: &str| {
        let t = index.get(&format!("model.language_model.layers.0.mlp.down_proj.{end}")).unwrap();
        let mut v = vec![0u8; t.bytes as usize];
        File::open(index.shard_path(t)).unwrap().read_exact_at(&mut v, t.offset).unwrap();
        (v, t.shape.clone())
    };
    let ((codes, shape), (scales, _)) = (read("weight"), read("weight_scale"));
    let (rows, inputs) = (shape[0], shape[1] * 2);
    assert!(rows == 6656 && inputs == 19968 && scales.len() == rows * inputs / 16 && want.len() == rows / 32 * (inputs / 128) * 2304);

    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let pack = module.function(c"moe_pack_nvfp4").unwrap();
    let run = |codes: &[u8]| {
        let (w, s, t) = (upload(&ctx, codes), upload(&ctx, &scales), zeros::<u8>(&ctx, want.len()));
        let (pt, pw, ps, null, slices, k) = (t.device_ptr(), w.device_ptr(), s.device_ptr(), 0u64, (rows / 32) as i32, inputs as i32);
        unsafe { stream.launch(&pack, &LaunchConfig::linear(48 * 16, 256), &mut args![pt, pw, ps, null, null, slices, k]).unwrap() };
        stream.synchronize().unwrap();
        t.to_vec().unwrap().iter().zip(&want).filter(|(a, b)| a != b).count()
    };
    println!();
    let wrong = run(&codes);
    println!("G4e L0.mlp.out: {wrong} of {} bytes differ", want.len());
    assert_eq!(wrong, 0);
    // A control: one changed code must show in one byte.
    let mut changed = codes.clone();
    changed[12_345_678] ^= 1;
    assert_eq!(run(&changed), 1, "the comparison does not see one changed code");
    println!("G4e RESULT: PASS: one matrix; one changed code shows in one byte");
}
