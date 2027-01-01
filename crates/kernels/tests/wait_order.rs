//! No kernel reads another kernel's output before its wait, checked in the machine code of each embedded module.
//!
//! A kernel launched with the early-launch flag may start before the kernel ahead of it has finished; its
//! `griddepcontrol.wait` holds it until then. The source puts the wait first, but a plain load through a
//! `const T* __restrict__` pointer may be compiled as a load of constant memory, which the compiler may move above the
//! wait. The kernel then reads unfinished data now and then, and no test of its output shows it reliably. So this test
//! reads the disassembly: a load of global memory above the wait is allowed only in the kernels that fetch weights early
//! on purpose. A wait behind a predicate counts as a fault, because the kernel may skip it. A branch that leads around the wait is not looked for.
//! It needs no GPU.
//!
//! Muse Glimmer's module has its own form, tests/muse_wait_order.rs.
#![cfg(not(dgx_muse))]

use std::process::Command;

/// The instruction `griddepcontrol.wait` compiles to on sm_121a.
const WAIT: &str = "ACQBULK";

/// Kernels that read before their wait on purpose, by the start of their name, and what they read: only weights and
/// constants that the loader wrote, and `moe_experts*` data behind its own flag. A new name here needs the same proof.
const EARLY: [(&str, &str); 13] = [
    ("moe_plan_from_topk", "nothing: it only clears the flag x_ready, as moe_route does"),
    ("moe_bench_read", "the buffer of a bandwidth test, which nothing writes"),
    ("gdn_step", "weights"),
    ("gdn_chunk_fwd", "weights"),
    ("gemv_in_", "weight strips and scales"),
    ("gemv_proj_out_", "weight strips and scales"),
    ("gemv_lm_head_", "weight strips and scales"),
    ("hc_pre_", "weights and scales"),
    ("moe_route", "router weights"),
    ("moe_experts", "x and the plan, behind the flag x_ready"),
    ("ple_kv", "tiled weights"),
    ("ple_pf_kv", "tiled weights"),
    ("mtp_head_m", "the scale and weight tiles"),
];

/// Kernels without a wait, by the start of their name. The engine and the loader launch them without the early-launch
/// flag, so they start after everything ahead of them has finished.
const NO_WAIT: [&str; 15] = [
    "moe_layout",
    "round_layout",
    "moe_fp8_block_scales",
    "nonfinite_scan",
    "mtp_pack_",
    "mtp_head_amax",
    "mtp_head_quant",
    "pf_scales_t",
    "gemv_pack_",
    "mxfp8_to_bf16",
    "moe_pack_",
    "ple_pack_",
    "dgx_",
    "qsa_union_",
    "bench_",
];

/// Kernels with two waits, by the start of their name: every thread waits first, then calls a shared body that waits too.
const TWO_WAITS: [&str; 1] = ["pf_moe_finalize_hc"];

/// One kernel of a disassembly: how many waits it has, and its reads of global memory above the first one.
#[derive(Debug, Default, PartialEq)]
struct Kernel {
    name: String,
    waits: usize,
    /// Waits behind a predicate: the kernel may skip them.
    maybe: usize,
    early: Vec<String>,
}

/// Whether `op` (an instruction without its predicate) reads global memory, directly or through a generic address. LDGSTS
/// copies it to shared memory.
fn reads_global(op: &str) -> bool {
    let name = op.split_whitespace().next().unwrap_or("");
    ["LDG", "LDGSTS", "LD", "ATOMG", "ATOM", "SULD", "TLD"].contains(&name.split('.').next().unwrap())
}

/// The kernels in `cuobjdump -sass` output, in its order.
fn kernels(sass: &str) -> Vec<Kernel> {
    let mut list: Vec<Kernel> = Vec::new();
    for line in sass.lines() {
        let line = line.trim();
        if let Some(name) = line.strip_prefix("Function :") {
            list.push(Kernel { name: name.trim().to_string(), ..Kernel::default() });
            continue;
        }
        // An instruction: `/*0080*/  @P0 LDG.E R1, desc[UR10][R2.64] ;  /* 0x... */`.
        let Some((_, rest)) = line.strip_prefix("/*").and_then(|l| l.split_once("*/")) else { continue };
        let Some((text, _)) = rest.split_once(';') else { continue };
        let mut op = text.trim();
        if op.starts_with('@') {
            op = op.split_once(char::is_whitespace).map_or("", |(_, o)| o.trim());
        }
        let Some(k) = list.last_mut() else { continue };
        if op.split(|c: char| c == '.' || c.is_whitespace()).next() == Some(WAIT) {
            k.waits += 1;
            k.maybe += usize::from(text.trim().starts_with('@'));
        } else if k.waits == 0 && reads_global(op) {
            k.early.push(op.to_string());
        }
    }
    list
}

/// What is wrong with `k`, if anything.
fn fault(k: &Kernel) -> Option<String> {
    if k.waits == 0 {
        let listed = NO_WAIT.iter().any(|n| k.name.starts_with(n));
        return (!listed).then(|| format!("{}: no wait, and not listed in NO_WAIT", k.name));
    }
    if k.maybe > 0 {
        return Some(format!("{}: a wait behind a predicate, which the kernel may skip", k.name));
    }
    if EARLY.iter().any(|(n, _)| k.name.starts_with(n)) {
        return None;
    }
    if k.waits > 1 + usize::from(TWO_WAITS.iter().any(|n| k.name.starts_with(n))) {
        return Some(format!("{}: {} waits: a load between them may belong to a thread that has not waited", k.name, k.waits));
    }
    k.early.first().map(|op| format!("{}: {} load(s) of global memory above the wait, the first: {op}", k.name, k.early.len()))
}

#[test]
fn no_kernel_reads_a_predecessors_output_before_its_wait() {
    for m in dgx_kernels::MODULES {
        let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("wait_order-{}-{}.fatbin", m.max_ctx, std::process::id()));
        std::fs::write(&path, m.image()).unwrap();
        let out = Command::new(dgx_kernels::CUOBJDUMP).arg("-sass").arg(&path).output().unwrap_or_else(|e| panic!("{}: {e}", dgx_kernels::CUOBJDUMP));
        let _ = std::fs::remove_file(&path);
        assert!(out.status.success(), "cuobjdump -sass: {}", String::from_utf8_lossy(&out.stderr));
        let list = kernels(&String::from_utf8_lossy(&out.stdout));
        // The parser saw the kernels, and the wait's name is right: fwd_embed begins with it in the source.
        for name in ["fwd_embed", "sample_prep", "sample_accept", "round_prep", "ple_gate", "ple_conv"] {
            let k = list.iter().find(|k| k.name == name).unwrap_or_else(|| panic!("{name} is not in the disassembly"));
            assert_eq!(k.waits, 1, "{name}: {WAIT} instructions");
        }
        let bad: Vec<String> = list.iter().filter_map(fault).collect();
        println!("{}: {} kernels, {} with a wait, {} read early by design", m.describe(), list.len(), list.iter().filter(|k| k.waits > 0).count(), list.iter().filter(|k| !k.early.is_empty()).count());
        assert!(bad.is_empty(), "{}:\n{}", m.describe(), bad.join("\n"));
    }
}

/// The check itself: it accepts the shape of today's `sample_prep` and fails when a load moves above the wait.
#[test]
fn a_load_moved_above_the_wait_is_found() {
    const HEAD: &str = "\t\tFunction : sample_prep\n        /*0080*/                   S2R R60, SR_CTAID.X ;    /* 0x0000 */\n";
    const ACQ: &str = "        /*0100*/                   ACQBULK ;    /* 0x000000000000782e */\n";
    const LOAD: &str = "        /*0120*/               @P0 LDG.E.CONSTANT R3, desc[UR10][R2.64] ;    /* 0x0001 */\n";
    const PARAM: &str = "        /*0090*/                   LDC.64 R2, c[0x0][0x388] ;    /* 0x0002 */\n";
    let one = |sass: String| {
        let mut k = kernels(&sass);
        assert_eq!(k.len(), 1);
        k.pop().unwrap()
    };
    let good = one([HEAD, PARAM, ACQ, LOAD].concat());
    assert_eq!((good.waits, good.early.len()), (1, 0), "a parameter is no global load");
    assert_eq!(fault(&good), None);
    let moved = one([HEAD, PARAM, LOAD, ACQ].concat());
    assert_eq!(moved.early, ["LDG.E.CONSTANT R3, desc[UR10][R2.64]"]);
    assert!(fault(&moved).unwrap().contains("above the wait"));
    let shared = one([HEAD, &LOAD.replace("LDG.E.CONSTANT R3", "LDGSTS.E [R3]"), ACQ].concat());
    assert!(fault(&shared).unwrap().contains("the first: LDGSTS.E [R3]"), "a copy from global to shared memory reads too");
    assert!(fault(&one([HEAD, LOAD].concat())).unwrap().contains("no wait"), "a lost wait is found too");
    assert!(fault(&one([HEAD, ACQ, LOAD, ACQ].concat())).unwrap().contains("2 waits"));
    assert!(fault(&one([HEAD, PARAM, &ACQ.replace("ACQBULK", "@P0 ACQBULK"), LOAD].concat())).unwrap().contains("may skip"));
    // Early by design, whatever stands above the wait.
    assert_eq!(fault(&Kernel { name: "gdn_step_gs".into(), waits: 1, maybe: 0, early: vec!["LDG R1".into()] }), None);
}
