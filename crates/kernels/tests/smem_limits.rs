//! Every kernel whose dynamic shared memory the engine raises above the 48 KB default, at the size the
//! engine sets (a `dgx_kernels` constant), fits the device's per-block opt-in limit together with the kernel's own
//! static shared memory, and `cuFuncSetAttribute` accepts it. Both KV formats are listed, whichever one the engine
//! runs. Sizes the engine computes from its options (hc_pre, the decode ple_kv kernels) are not listed: an engine
//! load covers them.

mod common;

use common::*;
use dgx_gpu::sys;
use dgx_kernels::{names, prefill as pfk};

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn engine_shared_memory_attributes_fit() {
    let (ctx, module) = setup();
    let optin = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).unwrap();
    let reserved = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK).unwrap();
    println!("device: opt-in shared memory per block {optin} B, reserved per block {reserved} B; dgx_kernels::SMEM_OPTIN {}", dgx_kernels::SMEM_OPTIN);
    assert_eq!(optin as u32, dgx_kernels::SMEM_OPTIN, "dgx_kernels::SMEM_OPTIN is not this device's opt-in limit");
    let mut list = vec![
        (names::GDN_STEP, dgx_kernels::GDN_STEP_SMEM),
        (names::GDN_STEP_GS, dgx_kernels::GDN_STEP_SMEM),
        (names::QSA_SELECT_SCORE_IX8, dgx_kernels::QSA_SELECT_SCORE_IX8_SMEM),
        (names::QSA_SELECT_SCORE_IX16, dgx_kernels::QSA_SELECT_SCORE_IX16_SMEM),
        (names::GDN_CHUNK_FWD, dgx_kernels::GDN_CHUNK_SMEM),
        (names::QSA_PF_SCORE_IX8, dgx_kernels::QSA_PF_SCORE_SMEM),
        (names::QSA_PF_SCORE_IX16, dgx_kernels::QSA_PF_SCORE_SMEM),
        (names::QSA_PF_ATTEND_KV8, dgx_kernels::QSA_PF_ATTEND_KV8_SMEM),
        (names::QSA_PF_ATTEND_KV16, dgx_kernels::QSA_PF_ATTEND_KV16_SMEM),
        (names::QSA_PF_TOPK_SB, dgx_kernels::QSA_PF_TOPK_SB_SMEM),
        (names::PF_GEMM_BF16, pfk::GEMM_SMEM_BYTES),
        (names::PF_GEMM_SWIGLU, pfk::GEMM_SMEM_BYTES),
        (names::PF_HC_DOWN, pfk::GEMM_SMEM_BYTES),
        (names::PF_HC_UP, pfk::UP_SMEM_BYTES),
        (names::PLE_PF_KV, dgx_kernels::PLE_PF_KV_SMEM),
    ];
    for (kv8, kv16, smem8, smem16) in [
        (names::QSA_ATTEND_KV8, names::QSA_ATTEND_KV16, dgx_kernels::QSA_ATTEND_KV8_SMEM, dgx_kernels::QSA_ATTEND_KV16_SMEM),
        (names::QSA_ATTEND_KV8_P2, names::QSA_ATTEND_KV16_P2, dgx_kernels::QSA_ATTEND_KV8_SMEM, dgx_kernels::QSA_ATTEND_KV16_SMEM),
        (names::QSA_ATTEND_KV8_P4, names::QSA_ATTEND_KV16_P4, dgx_kernels::QSA_ATTEND_KV8_SMEM, dgx_kernels::QSA_ATTEND_KV16_SMEM),
        (names::QSA_ATTEND_KV8_GS, names::QSA_ATTEND_KV16_GS, dgx_kernels::QSA_ATTEND_KV8_SMEM, dgx_kernels::QSA_ATTEND_KV16_SMEM),
    ] {
        list.push((kv8, smem8));
        list.push((kv16, smem16));
    }
    if dgx_shapes::PLE_BF16 {
        // Qwen4: no NVFP4 ple_pf_kv.
    } else {
        list.push((names::PLE_PF_KV_NVFP4, dgx_kernels::PLE_PF_KV_SMEM));
    }
    if dgx_shapes::IS_QWEN4 {
        list.push((names::PLE_PF_KV_F8, dgx_kernels::PLE_PF_KV_SMEM));
    }
    let mut bad = Vec::new();
    for (name, dynamic) in &list {
        let f = module.function(name).unwrap();
        let mut stat = 0i32;
        let r = unsafe { sys::cuFuncGetAttribute(&mut stat, sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f.raw()) };
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "{name:?}: cuFuncGetAttribute");
        let total = stat as i64 + *dynamic as i64;
        let set = f.set_max_dynamic_shared_mem(*dynamic);
        let fits = total <= optin as i64;
        println!(
            "{}: static {stat} + dynamic {dynamic} = {total} B of {optin}: {}; set {}",
            name.to_str().unwrap(),
            if fits { "fits" } else { "OVER" },
            if set.is_ok() { "ok".to_string() } else { format!("{:?}", set.as_ref().err()) }
        );
        if !fits || set.is_err() {
            bad.push(name.to_str().unwrap().to_string());
        }
    }
    println!("{} kernels checked, {} over the limit or refused", list.len(), bad.len());
    assert!(bad.is_empty(), "shared memory over the per-block opt-in limit or refused: {bad:?}");
}
