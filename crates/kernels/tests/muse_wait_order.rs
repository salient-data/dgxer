//! No kernel of Muse Glimmer's module reads another kernel's output before its wait, checked in the machine code. tests/wait_order.rs says why, and
//! does the same for the Qwen builds. This form also counts the asynchronous copies from global to shared memory (`LDGSTS`), and it follows a wait
//! that the compiler made a subroutine: there the call counts, not the place where the subroutine stands. It needs no GPU.
//!
//! What it cannot see: a read that the compiler moved behind the kernel's end and that runs before the wait. Addresses stand for time here.
#![cfg(dgx_muse)]

use std::process::Command;

use dgx_kernels::muse::{GEMV_SMEM_BYTES, TILE_BYTES};

/// Kernels without a wait, by the start of their name: launched without the early-launch flag.
const NO_WAIT: [&str; 3] = ["round_layout", "nonfinite_scan", "dgx_"];
/// `muse_gemv*` copies the weights of its first steps before the wait: three of its four stages. A stage begins with the two weight tiles, and the
/// activations, which another kernel wrote, follow them.
const STAGES: u64 = 4;
const STAGE_BYTES: u64 = GEMV_SMEM_BYTES as u64 / STAGES;
const WEIGHT_BYTES: u64 = 2 * TILE_BYTES as u64;

#[derive(Debug)]
struct Kernel {
    name: String,
    /// Address and text of each instruction, without its predicate.
    ops: Vec<(u64, String)>,
    /// The addresses of those that have a predicate, so the kernel may skip them.
    maybe: Vec<u64>,
}

fn word(op: &str) -> &str {
    op.split(|c: char| c == '.' || c.is_whitespace()).next().unwrap()
}

fn hex(s: &str) -> Option<u64> {
    let s = &s[s.find("0x")? + 2..];
    u64::from_str_radix(&s[..s.find(|c: char| !c.is_ascii_hexdigit()).unwrap_or(s.len())], 16).ok()
}

fn kernels(sass: &str) -> Vec<Kernel> {
    let mut list: Vec<Kernel> = Vec::new();
    for line in sass.lines().map(str::trim) {
        if let Some(name) = line.strip_prefix("Function :") {
            list.push(Kernel { name: name.trim().to_string(), ops: Vec::new(), maybe: Vec::new() });
            continue;
        }
        let Some((at, rest)) = line.strip_prefix("/*").and_then(|l| l.split_once("*/")) else { continue };
        let (Ok(at), Some((text, _)), Some(k)) = (u64::from_str_radix(at, 16), rest.split_once(';'), list.last_mut()) else { continue };
        let text = text.trim();
        let op = if text.starts_with('@') { text.split_once(char::is_whitespace).map_or("", |(_, o)| o.trim()) } else { text };
        if text.starts_with('@') {
            k.maybe.push(at);
        }
        k.ops.push((at, op.to_string()));
    }
    list
}

impl Kernel {
    /// Where the kernel waits: the wait's address, or that of the call if the wait stands in a subroutine.
    fn waits(&self) -> Vec<u64> {
        let ends = |from: u64, to: u64| self.ops.iter().any(|(a, o)| (from..to).contains(a) && ["EXIT", "RET"].contains(&word(o)));
        let mut list = Vec::new();
        for &(at, _) in self.ops.iter().filter(|(_, o)| word(o) == "ACQBULK") {
            let calls: Vec<u64> = self.ops.iter().filter(|(_, o)| word(o) == "CALL" && hex(o).is_some_and(|t| t <= at && !ends(t, at))).map(|c| c.0).collect();
            if calls.is_empty() { list.push(at) } else { list.extend(calls) }
        }
        list
    }

    /// Whether the kernel can go past the wait at `wait` without it: the wait or its call has a predicate, a branch above it leads behind it, or a branch
    /// above it does not say where it leads.
    fn passes(&self, wait: u64) -> bool {
        let round = |(at, o): &(u64, String)| {
            *at < wait && (["BRX", "JMX"].contains(&word(o)) || ["BRA", "JMP"].contains(&word(o)) && hex(o).is_none_or(|to| to > wait))
        };
        // In a subroutine the wait has an address of its own.
        let own = self.ops.iter().filter(|(_, o)| word(o) == "ACQBULK").any(|(at, _)| self.maybe.contains(at));
        own || self.maybe.contains(&wait) || self.ops.iter().any(round)
    }

    fn reads(&self) -> impl Iterator<Item = &(u64, String)> {
        self.ops.iter().filter(|(_, o)| ["LDG", "LD", "LDGSTS", "ATOMG", "ATOM", "SULD", "TLD"].contains(&word(o)))
    }

    /// What is wrong, if anything.
    fn fault(&self) -> Option<String> {
        let waits = self.waits();
        let [wait] = waits[..] else {
            let listed = waits.is_empty() && NO_WAIT.iter().any(|n| self.name.starts_with(n));
            return (!listed).then(|| format!("{}: {} waits", self.name, waits.len()));
        };
        if self.passes(wait) {
            return Some(format!("{}: the wait can be skipped", self.name));
        }
        let early: Vec<&str> = self.reads().filter(|r| r.0 < wait).map(|r| r.1.as_str()).collect();
        if !self.name.starts_with("muse_gemv") {
            return early.first().map(|o| format!("{}: {} reads above the wait, the first: {o}", self.name, early.len()));
        }
        // The place in shared memory: `LDGSTS.E.BYPASS.128 [R17+0x5200], desc[UR8][R10.64]`.
        let weights = |o: &str| {
            let place = &o[o.find('[').unwrap()..o.find(']').unwrap()];
            word(o) == "LDGSTS" && hex(place).unwrap_or(0) % STAGE_BYTES < WEIGHT_BYTES
        };
        if let Some(o) = early.iter().find(|o| !weights(o)) {
            return Some(format!("{}: reads something else than weights above the wait: {o}", self.name));
        }
        if early.len() as u64 != STAGES - 1 {
            return Some(format!("{}: {} copies above the wait, not {}", self.name, early.len(), STAGES - 1));
        }
        let later = self.reads().filter(|r| r.0 > wait && word(&r.1) == "LDGSTS" && !weights(&r.1)).count();
        (later == 0).then(|| format!("{}: no copy of activations below the wait: this check does not see them", self.name))
    }
}

#[test]
fn no_kernel_of_muse_reads_a_predecessors_output_before_its_wait() {
    for m in dgx_kernels::MODULES {
        let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("muse_wait_order-{}.fatbin", std::process::id()));
        std::fs::write(&path, m.image()).unwrap();
        let out = Command::new(dgx_kernels::CUOBJDUMP).arg("-sass").arg(&path).output().unwrap_or_else(|e| panic!("{}: {e}", dgx_kernels::CUOBJDUMP));
        let _ = std::fs::remove_file(&path);
        assert!(out.status.success(), "cuobjdump -sass: {}", String::from_utf8_lossy(&out.stderr));
        let list = kernels(&String::from_utf8_lossy(&out.stdout));
        for name in ["sample_prep", "sample_accept", "round_prep", "muse_gemv", "muse_gemv_swiglu", "muse_gemv_swiglu_exit", "muse_norm", "muse_norm_add", "muse_embed", "muse_prep",
            "muse_attend", "muse_attend_merge", "muse_attend_merge_exit", "muse_attend_pf", "muse_attend_pf_exit", "muse_head", "muse_gemm16", "muse_quant", "muse_gemm4", "muse_gemm4_swiglu", "muse_gemm4_swiglu_exit"] {
            let k = list.iter().find(|k| k.name == name).unwrap_or_else(|| panic!("{name} is not in the disassembly"));
            assert_eq!(k.waits().len(), 1, "{name}");
        }
        let bad: Vec<String> = list.iter().filter_map(Kernel::fault).collect();
        println!("{}: {} kernels, {} with a wait", m.describe(), list.len(), list.iter().filter(|k| !k.waits().is_empty()).count());
        assert!(bad.is_empty(), "{}:\n{}", m.describe(), bad.join("\n"));
    }
}

/// The check itself: it accepts the shape of today's `muse_gemv` and fails on each way to read too early.
#[test]
fn a_read_moved_above_the_wait_is_found() {
    let sass = |name: &str, ops: &[&str]| {
        let lines = ops.iter().enumerate().map(|(i, o)| format!("        /*{:04x}*/    {o} ;    /* 0x0000 */\n", 16 * i));
        let mut k = kernels(&format!("\t\tFunction : {name}\n{}", lines.collect::<String>()));
        assert!(k.len() == 1 && k[0].ops.len() == ops.len());
        k.pop().unwrap()
    };
    const W: [&str; 3] = ["LDGSTS.E.BYPASS.128 [R15], desc[UR8][R10.64]", "@P0 LDGSTS.E.BYPASS.128 [R17+0x5200], desc[UR8][R10.64]", "LDGSTS.E.BYPASS.128 [R17+0xa400], desc[UR8][R6.64]"];
    const X: &str = "LDGSTS.E.BYPASS.128 [R9+0x6400], desc[UR8][R6.64]";
    const LOAD: &str = "@P0 LDG.E.CONSTANT R3, desc[UR10][R2.64]";
    let gemv = |ops: &[&str]| sass("muse_gemv", ops).fault();
    // The wait at 0x70, called from 0x30.
    let good = [W[0], W[1], W[2], "CALL.REL.NOINC 0x70", X, "LDGDEPBAR", "EXIT", "ACQBULK", "RET.REL.NODEC R4 0x0"];
    let changed = |i: usize, o: &'static str| { let mut v = good; v[i] = o; v };
    assert_eq!(sass("muse_gemv", &good).waits(), [0x30]);
    assert_eq!(gemv(&good), None);
    assert!(gemv(&changed(2, X)).unwrap().contains("something else than weights"));
    assert!(gemv(&changed(2, LOAD)).unwrap().contains("something else than weights"));
    assert!(gemv(&changed(2, "NOP")).unwrap().contains("2 copies above the wait"));
    assert!(gemv(&changed(4, "NOP")).unwrap().contains("does not see them"));
    assert!(gemv(&changed(7, "NOP")).unwrap().contains("0 waits"));
    assert!(gemv(&changed(5, "CALL.REL.NOINC 0x70")).unwrap().contains("2 waits"));
    // A wait that the kernel may skip is none: its call, the wait itself, and a branch around the call.
    for (i, o) in [(3, "@P0 CALL.REL.NOINC 0x70"), (7, "@!P1 ACQBULK"), (0, "@P0 BRA 0x40"), (0, "BRX R2 -0x10")] {
        assert!(gemv(&changed(i, o)).unwrap().contains("can be skipped"), "{o}");
    }
    assert!(sass("sample_prep", &["@P0 ACQBULK", LOAD]).fault().unwrap().contains("can be skipped"));
    // A branch that stays above the wait skips nothing.
    assert_eq!(sass("sample_prep", &["@P0 BRA 0x10", "NOP", "ACQBULK", LOAD]).fault(), None);
    // Every other kernel: nothing at all above the wait, copies included.
    assert_eq!(sass("sample_prep", &["LDC.64 R2, c[0x0][0x388]", "ACQBULK", LOAD]).fault(), None);
    assert!(sass("sample_prep", &[LOAD, "ACQBULK"]).fault().unwrap().contains("above the wait"));
    assert!(sass("sample_prep", &[W[0], "ACQBULK"]).fault().unwrap().contains("above the wait"));
    assert!(sass("sample_prep", &[LOAD]).fault().unwrap().contains("0 waits"));
    assert_eq!(sass("nonfinite_scan", &[LOAD]).fault(), None);
}
