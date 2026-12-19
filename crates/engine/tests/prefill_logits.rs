//! The logits of a layer-major prefill (`Engine::prefill`, then `Engine::logits(0)`) carry the tokenizer's id limit:
//! exactly `real_vocab` finite values, and -inf in the padding columns `real_vocab .. VOCAB` (kernels/gemv.cu
//! lm_head_body). The prefill lm_head launch must pass `real_vocab` as the kernel's 16th argument, as the decode
//! launch does. With 15 arguments the driver reads the 16th past the host argument array, and the row comes out
//! all -inf (a value of 0 or below) or unmasked (a value above `real_vocab`); either fails here.
//!
//! The test sets `real_vocab` to VOCAB - 64, so that the padding columns exist whatever the build's vocabulary.
//!
//! Needs the whole model and the GPU:
//! `DGX_CHECKPOINT=<snapshot dir> DGX_TEST_DGXW=<pack> cargo test --release -p dgx-engine --test prefill_logits -- --ignored --nocapture`

#[path = "../src/bin/common/load.rs"]
#[allow(dead_code)]
mod load;

use std::path::PathBuf;

use dgx_engine::{Options, VOCAB};

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn prefill_logits_respect_real_vocab() {
    let (dir, dgxw) = (env_path("DGX_CHECKPOINT"), env_path("DGX_TEST_DGXW"));
    let real_vocab = VOCAB - 64;
    let opts = Options { max_ctx: 4096, real_vocab, ..Options::default() };
    let mut eng = load::engine_from_dgxw_in(&dir, &dgxw, opts).expect("load the engine");
    // A fixed prompt of 300 ids below 150000 (xorshift64*): any valid ids give finite logits.
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let prompt: Vec<u32> = (0..300)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as u32 % 150_000
        })
        .collect();
    eng.reset().unwrap();
    eng.prefill(&prompt).expect("prefill");
    let row = eng.logits(0).expect("logits(0)");
    assert_eq!(row.len(), VOCAB);
    let finite = row.iter().filter(|v| v.is_finite()).count();
    let finite_below = row[..real_vocab].iter().filter(|v| v.is_finite()).count();
    let pad_neg_inf = row[real_vocab..].iter().filter(|v| **v == f32::NEG_INFINITY).count();
    let (arg, max) = row.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a });
    println!(
        "prefill_logits: VOCAB {VOCAB}, real_vocab {real_vocab}, finite {finite} (below real_vocab {finite_below}), \
         padding -inf {pad_neg_inf} of {}, argmax {arg} ({max})",
        VOCAB - real_vocab
    );
    assert_eq!(finite_below, real_vocab, "every column below real_vocab is finite");
    assert_eq!(pad_neg_inf, VOCAB - real_vocab, "every padding column is -inf");
    assert!(arg < real_vocab && max.is_finite(), "the argmax is a real id");
}
