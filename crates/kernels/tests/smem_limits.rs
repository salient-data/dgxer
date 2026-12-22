//! Every kernel whose dynamic shared memory the engine raises above the 48 KB default
//! (`dgx_kernels::raised_smem`), at the size the engine sets, fits the device's per-block opt-in limit together with
//! the kernel's own static shared memory, and `cuFuncSetAttribute` accepts it. tests/smem_fit.rs makes the same check
//! on the CPU from `cuobjdump`, which counts the per-block reserve checked here as `dgx_kernels::SMEM_RESERVED`.

mod common;

use common::*;
use dgx_gpu::sys;

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn engine_shared_memory_attributes_fit() {
    let (ctx, _) = setup();
    let optin = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).unwrap();
    let reserved = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK).unwrap();
    println!("device: opt-in shared memory per block {optin} B, reserved per block {reserved} B; dgx_kernels::SMEM_OPTIN {}", dgx_kernels::SMEM_OPTIN);
    assert_eq!(optin as u32, dgx_kernels::SMEM_OPTIN, "dgx_kernels::SMEM_OPTIN is not this device's opt-in limit");
    assert_eq!(reserved as u32, dgx_kernels::SMEM_RESERVED, "dgx_kernels::SMEM_RESERVED is not this device's per-block reserve");
    for m in dgx_kernels::MODULES {
        let module = dgx_gpu::Module::load(&ctx, m.image()).expect("load the module");
        assert!(std::ptr::eq(dgx_kernels::module_of(module.image()).expect("this build's image"), m));
        m.check(m.max_ctx, module.function(dgx_kernels::names::QSA_UNION_TEST).is_ok()).unwrap();
        let list = dgx_kernels::raised_smem(m);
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
        println!("{}: {} kernels checked, {} over the limit or refused", m.describe(), list.len(), bad.len());
        assert!(bad.is_empty(), "{}: shared memory over the per-block opt-in limit or refused: {bad:?}", m.describe());
    }
}
