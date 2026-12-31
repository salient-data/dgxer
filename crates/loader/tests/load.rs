//! Cold load of a few layers from the checkpoint, checked against the packers
//! the kernel tests use, and a packed-weight-file round trip.
//!
//! - FP8 dense weights: checksums of the NumPy packer in
//!   crates/kernels/tests/data/dense_ref.bin (the same values dense.rs checks
//!   `gemv_pack_fp8` against).
//! - Experts, scale2, shared expert, router: `dgx_moe::MoeLayer::from_checkpoint`.
//! - PLE key/value projections: `dgx_ple::kv_weights::tile`.
//! - BF16 vectors: the checkpoint bytes.
//!
//! GPU memory stays under the 2 GB test budget: the loader's regions are
//! copied to the host and freed before the MoE packer runs.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

use dgx_gpu::{Context, Module, Stream};
use dgx_loader::{Region, cold, dgxw, plan};
use dgx_model::{CheckpointIndex, ModelConfig, default_checkpoint_dir};

const L: &str = "model.language_model.";

fn checkpoint() -> (PathBuf, CheckpointIndex, ModelConfig) {
    let dir = default_checkpoint_dir().expect("checkpoint");
    let index = CheckpointIndex::open(&dir).unwrap();
    let cfg = ModelConfig::from_file(&dir.join("config.json")).unwrap();
    (dir, index, cfg)
}

fn revision(dir: &std::path::Path) -> String {
    dir.file_name().unwrap().to_string_lossy().into_owned()
}

fn checksum(bytes: &[u8]) -> u64 {
    let mut s = 0u64;
    for (i, c) in bytes.chunks(8).enumerate() {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        s = s.wrapping_add(u64::from_le_bytes(w).wrapping_mul(i as u64 + 1));
    }
    s
}

/// `{tag}.checksum` arrays of the dense NumPy fixture.
fn dense_checksums() -> HashMap<String, Vec<u64>> {
    let path = format!("{}/../kernels/tests/data/{}dense_ref.bin", env!("CARGO_MANIFEST_DIR"), dgx_shapes::FIXTURE_SUBDIR);
    let b = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}; see crates/TEST-FIXTURES.md"));
    assert_eq!(&b[..4], b"DGXF");
    let u32_at = |p: usize| u32::from_le_bytes(b[p..p + 4].try_into().unwrap());
    let mut p = 4;
    let n = u32_at(p);
    p += 4;
    let mut out = HashMap::new();
    for _ in 0..n {
        let nl = u32_at(p) as usize;
        let name = String::from_utf8(b[p + 4..p + 4 + nl].to_vec()).unwrap();
        p += 4 + nl;
        let dtype = u32_at(p);
        let ndim = u32_at(p + 4) as usize;
        p += 8;
        let shape: Vec<usize> = (0..ndim).map(|i| u64::from_le_bytes(b[p + 8 * i..p + 8 * i + 8].try_into().unwrap()) as usize).collect();
        p += 8 * ndim;
        let nb = shape.iter().product::<usize>() * [4, 2, 1, 4, 4, 8][dtype as usize];
        if let Some(tag) = name.strip_suffix(".checksum") {
            out.insert(tag.to_string(), b[p..p + nb].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect());
        }
        p += nb;
    }
    out
}

fn tensor_bytes(index: &CheckpointIndex, name: &str) -> Vec<u8> {
    let t = index.get(name).unwrap();
    let mut b = vec![0u8; t.bytes as usize];
    File::open(index.shard_path(t)).unwrap().read_exact_at(&mut b, t.offset).unwrap();
    b
}

fn u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn cold_load_matches_kernel_packers_and_dgxw_round_trips() {
    let (dir, index, cfg) = checkpoint();
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let opts = plan::Options { layers: vec![0, 1, 3], experts: 0..16, embed: false, lm_head: true, final_mixer: true, mtp: true };
    let plan = plan::build(&cfg.text_config, &index, &opts).unwrap();
    let (weights, stats) = cold::load(&ctx, &module, &stream, &index, &plan).unwrap();
    println!(
        "cold load: {} entries, {:.2} GB read in {:.2} s ({:.1} GB/s)",
        plan.manifest.entries.len(),
        stats.bytes_read as f64 / 1e9,
        stats.seconds,
        stats.gb_per_s()
    );

    // FP8 dense weights against the NumPy packer's checksums.
    let ck = dense_checksums();
    let pair = |name: &str| [checksum(&weights.read(name).unwrap()), checksum(&weights.read(&format!("{name}_scales")).unwrap())];
    for (tag, name) in [
        ("gdn_in", "L0.gdn.in"),
        ("qsa_in", "L3.qsa.in"),
        ("proj_out_gdn", "L0.gdn.out"),
        ("proj_out_qsa", "L3.qsa.out"),
        ("lm", "lm_head"),
    ] {
        assert_eq!(pair(name).to_vec(), ck[tag], "{name} differs from the NumPy packer ({tag})");
    }
    for (tag, name) in [("hc_attn", "L0.hc_attn"), ("hc_mlp", "L3.hc_mlp"), ("hc_final", "final.hc")] {
        let got = [pair(&format!("{name}.down")), pair(&format!("{name}.up"))].concat();
        assert_eq!(got, ck[tag], "{name} differs from the NumPy packer ({tag})");
    }

    // BF16 vectors are the checkpoint bytes.
    for (entry, tensor) in [
        ("L0.gdn.A_log", "layers.0.linear_attn.A_log"),
        ("L0.gdn.conv_w", "layers.0.linear_attn.conv1d.weight"),
        ("L3.qsa.ik_norm", "layers.3.self_attn.indexer.k_layernorm.weight"),
        ("L1.ple.norm_conv", "layers.1.ple.norm_conv.weight"),
        ("L3.hc_mlp.norm", "layers.3.mlp_hyper_connection.hc_norm.weight"),
    ] {
        assert_eq!(weights.read(entry).unwrap(), tensor_bytes(&index, &format!("{L}{tensor}")), "{entry}");
    }

    // MTP head: dense parts packed like the target's. The routed experts (T8)
    // and the draft head are checked byte for byte against their kernels'
    // standalone use in crates/spec/tests/loader_mtp.rs.
    for name in ["mtp.fc_embedding", "mtp.fc_hidden", "mtp.L0.qsa.in", "mtp.L0.qsa.out", "mtp.hc_final.down", "mtp.L0.hc_mlp.up"] {
        assert!(weights.manifest.get(name).is_some() && weights.manifest.get(&format!("{name}_scales")).is_some(), "{name}");
    }
    assert_eq!(weights.read("mtp.pre_fc_norm_hidden").unwrap(), tensor_bytes(&index, "mtp.pre_fc_norm_hidden.weight"));
    assert_eq!(weights.manifest.get("mtp.L0.moe.experts").unwrap().bytes, 16 * dgx_moe::SHARED_BYTES as u64);
    assert_eq!(weights.manifest.get("mtp.draft_head").unwrap().bytes, plan::DRAFT_HEAD_BYTES);
    let g = f32::from_le_bytes(weights.read("mtp.draft_head_gscale").unwrap().try_into().unwrap());
    assert!(g > 0.0 && g.is_finite(), "draft head global scale {g}");

    // PLE key/value projections against the PLE crate's tiling.
    let key = u16s(&tensor_bytes(&index, &format!("{L}layers.1.ple.key_proj.weight")));
    let value = u16s(&tensor_bytes(&index, &format!("{L}layers.1.ple.value_proj.weight")));
    assert_eq!(u16s(&weights.read("L1.ple.kv").unwrap()), dgx_ple::kv_weights::tile(&key, &value), "L1.ple.kv");

    // Packed weight file: write, read back with the page cache dropped, compare every region.
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("loader_test.dgxw");
    let rev = revision(&dir);
    let ws = dgxw::write(&ctx, &stream, &weights, &rev, &path).unwrap();
    println!("dgxw write: {:.2} GB in {:.2} s", ws.bytes_read as f64 / 1e9, ws.seconds);
    let regions: Vec<Vec<u8>> = weights.regions.iter().map(|r| r.to_vec().unwrap()).collect();
    let moe0: Vec<(String, Vec<u8>)> = ["L0.moe.experts", "L0.moe.scale2", "L0.moe.shared", "L0.moe.router"]
        .iter()
        .map(|n| (n.to_string(), weights.read(n).unwrap()))
        .collect();
    let manifest = weights.manifest.clone();
    drop(weights);
    let (back, rs) = dgxw::read(&ctx, &stream, &path, &rev, true).unwrap();
    println!("dgxw read: {:.2} GB in {:.2} s ({:.1} GB/s)", rs.bytes_read as f64 / 1e9, rs.seconds, rs.gb_per_s());
    assert_eq!(back.manifest, manifest);
    for (r, want) in dgx_loader::REGIONS.iter().zip(&regions) {
        assert!(back.regions[*r as usize].to_vec().unwrap() == *want, "region {} differs after the round trip", r.name());
    }
    drop(back);
    // A file for another checkpoint revision, or with a damaged header, is refused.
    assert!(dgxw::read_manifest(&path, "0000").is_err());
    let mut raw = std::fs::read(&path).unwrap();
    raw[200] ^= 1;
    let bad = path.with_extension("bad");
    std::fs::write(&bad, &raw).unwrap();
    assert!(dgxw::read_manifest(&bad, &rev).is_err(), "header hash must catch the flipped byte");
    std::fs::remove_file(&bad).unwrap();
    std::fs::remove_file(&path).unwrap();

    // Experts, scale2, shared expert and router against the MoE crate's packer.
    let k = dgx_moe::MoeKernels::load(&module).unwrap();
    let moe = dgx_moe::MoeLayer::from_checkpoint(&ctx, &stream, &k, &index, 0).unwrap();
    let get = |n: &str| moe0.iter().find(|(m, _)| m == n).unwrap().1.clone();
    let experts = get("L0.moe.experts");
    assert_eq!(experts.len(), 16 * dgx_moe::EXPERT_BYTES);
    assert!(moe.experts.to_vec().unwrap()[..experts.len()] == experts[..], "routed experts 0..16 differ from MoeLayer");
    let s2: Vec<u8> = moe.scale2.to_vec().unwrap().iter().take(48).flat_map(|f| f.to_le_bytes()).collect();
    assert_eq!(get("L0.moe.scale2"), s2, "scale2");
    assert!(moe.shared.to_vec().unwrap() == get("L0.moe.shared"), "shared expert");
    let router: Vec<u8> = moe.router.to_vec().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(get("L0.moe.router"), router, "router");
    let _ = Region::Dense;
}

/// A copy of a real packed file (`DGX_TEST_DGXW`) that stopped early is refused at every place, with both lengths in the
/// message, before any weight is read. The copies hold the real header and are sparse, so they take almost no disk.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_cut_copy_of_a_real_file_is_refused() {
    let pack = PathBuf::from(std::env::var_os("DGX_TEST_DGXW").expect("DGX_TEST_DGXW is not set"));
    let rev = revision(&default_checkpoint_dir().expect("checkpoint"));
    let ctx = Context::new(0).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let manifest = dgxw::read_manifest(&pack, &rev).unwrap();
    let whole = dgxw::file_bytes(&manifest);
    assert_eq!(std::fs::metadata(&pack).unwrap().len(), whole, "the file itself is whole");
    let first = dgxw::region_offsets(&manifest)[0];
    let mut header = vec![0; first as usize];
    File::open(&pack).unwrap().read_exact_at(&mut header, 0).unwrap();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cut_copy.dgxw");
    let cuts = dgxw::region_offsets(&manifest).into_iter().filter(|&at| at < whole).chain([first + 4096, whole / 2, whole - 4096, whole - 1]);
    for len in cuts {
        let copy = File::create(&path).unwrap();
        copy.write_all_at(&header, 0).unwrap();
        copy.set_len(len).unwrap();
        assert!(dgxw::read_manifest(&path, &rev).is_ok(), "the header is whole");
        let Err(e) = dgxw::read(&ctx, &stream, &path, &rev, false) else { panic!("{len} of {whole} bytes were taken") };
        let e = e.to_string();
        assert!(e.contains(&len.to_string()) && e.contains(&whole.to_string()) && e.contains("incomplete"), "{len} of {whole}: {e}");
        println!("cut at {len} of {whole}: refused");
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn refuses_to_start_below_the_reserve() {
    let gb = 1u64 << 30;
    assert!(dgx_loader::check_memory_against(80 * gb, 100 * gb).is_ok());
    let e = dgx_loader::check_memory_against(95 * gb, 100 * gb).unwrap_err();
    assert!(e.to_string().contains("MemAvailable"), "{e}");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn full_plan_matches_the_spec_budget() {
    let (_, index, cfg) = checkpoint();
    let p = plan::build(&cfg.text_config, &index, &plan::Options::full(&cfg.text_config)).unwrap();
    let gb = |r: Region| p.manifest.region_bytes[r as usize] as f64 / 1e9;
    println!(
        "full plan: {} entries, {} jobs, dense {:.2} GB, experts {:.2} GB, embed {:.2} GB, reads {:.1} GB",
        p.manifest.entries.len(),
        p.jobs.len(),
        gb(Region::Dense),
        gb(Region::Experts),
        gb(Region::Embed),
        p.read_bytes() as f64 / 1e9
    );
    // From the shapes alone: NVFP4 is 4 bits a value and one byte for 16 values; the embedding is BF16.
    let c = &cfg.text_config;
    let experts = c.num_hidden_layers * c.num_experts * 3 * c.hidden_size * c.moe_intermediate_size * 9 / 16;
    let embed = c.vocab_size * c.hidden_size * 2;
    println!("from the config: experts {:.2} GB, embed {:.2} GB", experts as f64 / 1e9, embed as f64 / 1e9);
    assert!((gb(Region::Experts) - experts as f64 / 1e9).abs() < 0.05);
    assert!((gb(Region::Embed) - embed as f64 / 1e9).abs() < 0.01);
}
