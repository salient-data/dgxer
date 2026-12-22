//! Every kernel of `dgx_kernels::raised_smem()`, in each embedded module, fits the per-block opt-in limit together with
//! its static shared memory, checked on the CPU: the static size is `cuobjdump -res-usage`'s SHARED figure, less
//! the per-block reserve (`dgx_kernels::SMEM_RESERVED`) that cuobjdump counts and the device does not.
//! tests/smem_limits.rs makes the same check on the device; this one runs in every CPU test pass, so a dynamic size
//! that only fits without the kernel's static arrays fails before any take.

use std::collections::HashMap;
use std::process::Command;

/// The SHARED figure of each function in `cuobjdump -res-usage` of `m`'s fatbin, largest across its ELF images. `test`
/// names the temporary file, so tests can run side by side.
fn cuobjdump_shared(m: &dgx_kernels::KernelModule, test: &str) -> HashMap<String, u32> {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{test}-{}-{}.fatbin", m.max_ctx, std::process::id()));
    std::fs::write(&path, m.image()).unwrap();
    let out = Command::new(dgx_kernels::CUOBJDUMP)
        .arg("-res-usage")
        .arg(&path)
        .output()
        .unwrap_or_else(|e| panic!("{}: {e}", dgx_kernels::CUOBJDUMP));
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "cuobjdump -res-usage: {}", String::from_utf8_lossy(&out.stderr));
    let mut shared = HashMap::new();
    let mut function: Option<String> = None;
    for line in String::from_utf8(out.stdout).unwrap().lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("Function ") {
            function = Some(rest.trim_end_matches(':').to_string());
        } else if let (Some(f), Some(i)) = (function.as_ref(), line.find("SHARED:")) {
            let n: u32 = line[i + 7..].split_whitespace().next().unwrap().parse().unwrap();
            let e = shared.entry(f.clone()).or_insert(0);
            *e = (*e).max(n);
            function = None;
        }
    }
    shared
}

#[test]
fn raised_shared_memory_fits_with_static() {
    let (optin, reserve) = (dgx_kernels::SMEM_OPTIN, dgx_kernels::SMEM_RESERVED);
    for m in dgx_kernels::MODULES {
        let shared = cuobjdump_shared(m, "smem_fit");
        let list = dgx_kernels::raised_smem(m);
        let mut bad = Vec::new();
        for (name, dynamic) in &list {
            let name = name.to_str().unwrap();
            let s = *shared.get(name).unwrap_or_else(|| panic!("{name}: not in cuobjdump -res-usage"));
            assert!(s >= reserve, "{name}: cuobjdump SHARED {s} B is below the {reserve} B per-block reserve it includes");
            let total = s - reserve + dynamic;
            let fits = total <= optin;
            println!("{name}: static {} + dynamic {dynamic} = {total} B of {optin}: {}", s - reserve, if fits { "fits" } else { "OVER" });
            if !fits {
                bad.push(name.to_string());
            }
        }
        println!("{}: {} kernels checked, {} over the limit", m.describe(), list.len(), bad.len());
        assert!(bad.is_empty(), "{}: shared memory over the per-block opt-in limit: {bad:?}", m.describe());
    }
}

/// Each record sits beside its own image. The union's test kernels tell the two apart: they exist only with the 32-bit
/// attend, whose shared memory layout differs from the 16-bit one's. The engine makes the same check on the module the
/// driver loaded (`KernelModule::check`).
#[test]
fn each_record_describes_its_own_image() {
    for m in dgx_kernels::MODULES {
        let kernels = cuobjdump_shared(m, "record");
        assert_eq!(kernels.contains_key("qsa_union_test"), m.union_tests, "{}: {} kernels", m.describe(), kernels.len());
        assert_eq!(kernels.contains_key("qsa_union_bitmap_1m_test"), m.union_tests, "{}", m.describe());
    }
}
