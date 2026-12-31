//! The loader plan for nvidia/Qwen4-35B-NVFP4 (fp8 mode), from a synthetic header-only checkpoint: no GPU, no
//! tensor data, no real checkpoint. The index is written as sparse safetensors files whose headers have the
//! compiled shapes (`dgx_shapes`) and the checkpoint's layout (facts read from the real shard headers):
//! BF16 everywhere except the ModelOpt NVFP4 routed experts, fused BF16 MTP experts, unfused BF16 MTP shared expert.
//!
//! Checks, per item of the plan:
//! 1. the MTP fused experts: shapes refused when wrong, byte ranges (gate rows, up rows, down) per expert and slot;
//! 2. ModelOpt routed experts: nine sources per expert, `weight_scale_2` stored as it is, the T4 tile layout is a
//!    bijection of the checkpoint's code and scale bytes (a CPU port of `moe_pack_nvfp4`, packed and unpacked);
//! 3. BF16 dense to FP8 128 x 128 blocks: no row-scale entries or jobs anywhere, every dense weight a `Fp8` job.
//!
//! The port in `t4_pack_is_lossless` is of kernels/moe.cu's source, not of the compiled kernel; the GPU run of the
//! real kernel on the real pack is a separate check.
// The plan of a Qwen4 checkpoint.
#![cfg(not(dgx_muse))]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use dgx_kernels::dense;
use dgx_loader::plan::{self, DenseFormat, ExpertSrc, Options, Plan, ROWSCALES_SUFFIX, Src, T8_RS_FLOATS, Work};
use dgx_loader::Region;
use dgx_model::{CheckpointIndex, ModelConfig};
use dgx_shapes as s;

type T = (String, &'static str, Vec<usize>);

const LM: &str = "model.language_model.";
const VOCAB: usize = 248_320;
const PLE_LAYER_ID: usize = 2; // a PLE layer runs before layer 2, so it attaches to the end of layer 1

fn t(v: &mut Vec<T>, name: impl Into<String>, dtype: &'static str, shape: &[usize]) {
    v.push((name.into(), dtype, shape.to_vec()));
}

/// A hyper-connection mixer (`inject`: with the block-inject strip rows).
fn hc(v: &mut Vec<T>, p: &str, inject: bool) {
    let xw = s::HC * s::HIDDEN;
    t(v, format!("{p}hc_norm.weight"), "BF16", &[xw]);
    t(v, format!("{p}input_mix_weight_down.weight"), "BF16", &[s::RANK, xw]);
    if inject {
        t(v, format!("{p}block_inject_weight.weight"), "BF16", &[2 * s::HC, xw]);
    }
    t(v, format!("{p}input_mix_weight_up.weight"), "BF16", &[xw, s::RANK]);
}

/// The dense tensors of one block (attention or GDN, mixers, router, shared expert), prefix `p` ("…layers.N.").
fn block(v: &mut Vec<T>, p: &str, gdn: bool) {
    let h = s::HIDDEN;
    hc(v, &format!("{p}attn_hyper_connection."), true);
    hc(v, &format!("{p}mlp_hyper_connection."), true);
    if gdn {
        let g = format!("{p}linear_attn.");
        let qkv = s::GDN_QKV;
        t(v, format!("{g}in_proj_qkv.weight"), "BF16", &[qkv, h]);
        t(v, format!("{g}in_proj_z.weight"), "BF16", &[s::GDN_VDIM, h]);
        t(v, format!("{g}in_proj_a.weight"), "BF16", &[s::NV, h]);
        t(v, format!("{g}in_proj_b.weight"), "BF16", &[s::NV, h]);
        t(v, format!("{g}out_proj.weight"), "BF16", &[h, s::GDN_VDIM]);
        t(v, format!("{g}A_log"), "BF16", &[s::NV]);
        t(v, format!("{g}dt_bias"), "BF16", &[s::NV]);
        t(v, format!("{g}conv1d.weight"), "BF16", &[qkv, 1, 4]);
        t(v, format!("{g}norm.weight"), "BF16", &[s::GDN_DIM]);
    } else {
        let a = format!("{p}self_attn.");
        t(v, format!("{a}q_proj.weight"), "BF16", &[2 * s::NQ * s::HEAD_DIM, h]);
        t(v, format!("{a}k_proj.weight"), "BF16", &[s::NKV * s::HEAD_DIM, h]);
        t(v, format!("{a}v_proj.weight"), "BF16", &[s::NKV * s::HEAD_DIM, h]);
        t(v, format!("{a}o_proj.weight"), "BF16", &[h, s::NQ * s::HEAD_DIM]);
        t(v, format!("{a}indexer.index_qk_proj.weight"), "BF16", &[256, h]);
        for n in ["q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"] {
            t(v, format!("{a}{n}.weight"), "BF16", &[s::HEAD_DIM]);
        }
    }
    let m = format!("{p}mlp.");
    t(v, format!("{m}gate.weight"), "BF16", &[s::NEXP, h]);
    t(v, format!("{m}shared_expert_gate.weight"), "BF16", &[1, h]);
    t(v, format!("{m}shared_expert.gate_proj.weight"), "BF16", &[s::SHARED_INTER, h]);
    t(v, format!("{m}shared_expert.up_proj.weight"), "BF16", &[s::SHARED_INTER, h]);
    t(v, format!("{m}shared_expert.down_proj.weight"), "BF16", &[h, s::SHARED_INTER]);
}

/// One ModelOpt NVFP4 routed expert under `q` ("…experts.E.").
fn modelopt_expert(v: &mut Vec<T>, q: &str) {
    let (h, i) = (s::HIDDEN, s::INTER);
    for (proj, n, k) in [("gate_proj", i, h), ("up_proj", i, h), ("down_proj", h, i)] {
        t(v, format!("{q}{proj}.weight"), "U8", &[n, k / 2]);
        t(v, format!("{q}{proj}.weight_scale"), "F8_E4M3", &[n, k / 16]);
        t(v, format!("{q}{proj}.weight_scale_2"), "F32", &[]);
        t(v, format!("{q}{proj}.input_scale"), "F32", &[]);
    }
}

/// The checkpoint's tensors: the NVIDIA Qwen4 layout, MTP experts fused.
fn nvidia() -> Vec<T> {
    let mut v = Vec::new();
    let h = s::HIDDEN;
    t(&mut v, format!("{LM}embed_tokens.weight"), "BF16", &[VOCAB, h]);
    t(&mut v, "lm_head.weight", "BF16", &[VOCAB, h]);
    hc(&mut v, &format!("{LM}hyper_connection_mixer."), false);
    for l in 0..s::LAYERS {
        let p = format!("{LM}layers.{l}.");
        block(&mut v, &p, (l + 1) % 4 != 0);
        for e in 0..s::NEXP {
            modelopt_expert(&mut v, &format!("{p}mlp.experts.{e}."));
        }
        if l + 1 == PLE_LAYER_ID {
            let q = format!("{p}ple.");
            t(&mut v, format!("{q}key_proj.weight"), "BF16", &[s::HC * h, s::PLE_DIM]);
            t(&mut v, format!("{q}value_proj.weight"), "BF16", &[h, s::PLE_DIM]);
            for n in ["norm_key", "norm_query", "norm_conv"] {
                t(&mut v, format!("{q}{n}.weight"), "BF16", &[s::PLE_DIM]);
            }
            t(&mut v, format!("{q}conv1d.weight"), "BF16", &[s::PLE_DIM, 1, 4]);
        }
    }
    t(&mut v, "mtp.fc_embedding.weight", "BF16", &[h, h]);
    t(&mut v, "mtp.fc_hidden.weight", "BF16", &[h, h]);
    t(&mut v, "mtp.pre_fc_norm_embedding.weight", "BF16", &[h]);
    t(&mut v, "mtp.pre_fc_norm_hidden.weight", "BF16", &[h]);
    hc(&mut v, "mtp.hyper_connection_mixer.", false);
    block(&mut v, "mtp.layers.0.", false);
    t(&mut v, "mtp.layers.0.mlp.experts.gate_up_proj", "BF16", &[s::NEXP, 2 * s::INTER, h]);
    t(&mut v, "mtp.layers.0.mlp.experts.down_proj", "BF16", &[s::NEXP, h, s::INTER]);
    v
}

fn config_json() -> String {
    let layers: Vec<&str> = (0..s::LAYERS).map(|l| if (l + 1) % 4 == 0 { "\"full_attention\"" } else { "\"linear_attention\"" }).collect();
    format!(
        r#"{{"model_type":"qwen4","architectures":["Qwen4ForConditionalGeneration"],"image_token_id":1,"video_token_id":2,
"vision_start_token_id":3,"vision_end_token_id":4,"tie_word_embeddings":false,
"vision_config":{{"depth":1,"hidden_size":1,"intermediate_size":1,"num_heads":1,"out_hidden_size":1,"patch_size":1,"spatial_merge_size":1,"temporal_patch_size":1}},
"text_config":{{"model_type":"qwen4_text","vocab_size":{VOCAB},"hidden_size":{h},"num_hidden_layers":{nl},"layer_types":[{lt}],
"full_attention_interval":4,"bos_token_id":0,"eos_token_id":1,"rms_norm_eps":1e-6,"max_position_embeddings":262144,
"hc_count":{hc},"hc_lowrank":{rank},"num_attention_heads":{nq},"num_key_value_heads":{nkv},"head_dim":{hd},
"partial_rotary_factor":0.25,"output_gate_type":"headwise","indexer_budget":512,"indexer_compress_ratio":4,
"indexer_head_dim":64,"indexer_kv_heads":1,"indexer_n_heads":4,
"rope_parameters":{{"rope_theta":1e6,"rope_type":"default","partial_rotary_factor":0.25,"mrope_interleaved":true,"mrope_section":[11,11,10]}},
"linear_conv_kernel_dim":4,"linear_key_head_dim":{gd},"linear_num_key_heads":{nk},"linear_num_value_heads":{nv},
"linear_value_head_dim":{gd},"mamba_ssm_dtype":"float32","num_experts":{ne},"num_experts_per_tok":{topk},
"moe_intermediate_size":{inter},"shared_expert_intermediate_size":{si},"ple_layer_ids":[{ple}],"ple_embed_dim":{pd},
"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":1000,
"make_ngram_vocab_size_divisible_by":128,"split_ngram_parts":1,"mtp_num_hidden_layers":1,"mtp_use_dedicated_embeddings":false}}}}"#,
        h = s::HIDDEN,
        nl = s::LAYERS,
        lt = layers.join(","),
        hc = s::HC,
        rank = s::RANK,
        nq = s::NQ,
        nkv = s::NKV,
        hd = s::HEAD_DIM,
        gd = s::GDN_DIM,
        nk = s::NK,
        nv = s::NV,
        ne = s::NEXP,
        topk = s::TOPK,
        inter = s::INTER,
        si = s::SHARED_INTER,
        ple = PLE_LAYER_ID,
        pd = s::PLE_DIM,
    )
}

fn bits(dtype: &str) -> usize {
    match dtype {
        "BF16" => 16,
        "U8" | "F8_E4M3" => 8,
        "F32" => 32,
        d => panic!("dtype {d}"),
    }
}

/// Writes `tensors` as one sparse safetensors file plus config.json under a fresh directory.
fn write_checkpoint(name: &str, tensors: &[T]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("plan_nvidia-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config_json()).unwrap();
    let mut json = String::from("{");
    let mut at = 0usize;
    for (i, (n, d, shape)) in tensors.iter().enumerate() {
        let bytes = shape.iter().product::<usize>() * bits(d) / 8;
        let sh: Vec<String> = shape.iter().map(|x| x.to_string()).collect();
        write!(json, "{}\"{n}\":{{\"dtype\":\"{d}\",\"shape\":[{}],\"data_offsets\":[{at},{}]}}", if i == 0 { "" } else { "," }, sh.join(","), at + bytes)
            .unwrap();
        at += bytes;
    }
    json.push('}');
    let pad = (8 - json.len() % 8) % 8;
    json.push_str(&" ".repeat(pad));
    let mut f = std::fs::File::create(dir.join("model-00001-of-00001.safetensors")).unwrap();
    f.write_all(&(json.len() as u64).to_le_bytes()).unwrap();
    f.write_all(json.as_bytes()).unwrap();
    f.set_len(8 + json.len() as u64 + at as u64).unwrap(); // sparse: the data region is never read
    dir
}

/// Builds the plan of a synthetic checkpoint and removes it.
fn plan_of(name: &str, tensors: &[T], dense: DenseFormat) -> dgx_loader::Result<Plan> {
    let dir = write_checkpoint(name, tensors);
    let index = CheckpointIndex::open(&dir).unwrap();
    let cfg = ModelConfig::from_file(&dir.join("config.json")).unwrap();
    let r = plan::build_with(&cfg.text_config, &index, &Options::full(&cfg.text_config), dense);
    drop(index);
    std::fs::remove_dir_all(&dir).unwrap();
    r
}

fn err_text<X>(r: dgx_loader::Result<X>) -> String {
    match r {
        Ok(_) => panic!("expected the plan to be refused"),
        Err(e) => e.to_string(),
    }
}

fn bytes_of(tensors: &[T], name: &str) -> u64 {
    let (_, d, shape) = tensors.iter().find(|x| x.0 == name).unwrap_or_else(|| panic!("{name}"));
    (shape.iter().product::<usize>() * bits(d) / 8) as u64
}

#[test]
fn nvidia_plan_builds_with_fused_mtp_experts() {
    let tensors = nvidia();
    let p = plan_of("fp8", &tensors, DenseFormat::Fp8).unwrap();
    let n = s::NEXP;

    // The MTP experts: one T8 slot each in the MtpExperts region, no row scales, no scale2.
    let e = p.manifest.get("mtp.L0.moe.experts").expect("mtp experts entry");
    assert_eq!((e.region, e.bytes), (Region::MtpExperts, (n * dgx_moe::SHARED_BYTES) as u64));
    assert!(p.manifest.get("mtp.L0.moe.scale2").is_none() && p.manifest.get("mtp.L0.moe.experts_rowscales").is_none());
    let entry = p.manifest.entries.iter().position(|x| x.name == "mtp.L0.moe.experts").unwrap();

    // Each expert is exactly one Shared job over three byte ranges of the fused tensors, in slot order.
    let (gu, dn) = ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj");
    let (inter, hid) = (s::INTER as u64, s::HIDDEN as u64);
    let jobs: Vec<_> = p.jobs.iter().filter(|j| matches!(j.work, Work::Shared { entry: x, .. } if x == entry)).collect();
    assert_eq!(jobs.len(), n);
    for (x, j) in jobs.iter().enumerate() {
        let Work::Shared { slot, .. } = j.work else { unreachable!() };
        assert_eq!(slot, x);
        let want = [
            (gu, x as u64 * 2 * inter * hid * 2, inter * hid * 2),
            (gu, x as u64 * 2 * inter * hid * 2 + inter * hid * 2, inter * hid * 2),
            (dn, x as u64 * hid * inter * 2, hid * inter * 2),
        ];
        let got: Vec<(&str, u64, u64)> = j.srcs.iter().map(|s: &Src| (s.tensor.as_str(), s.start, s.len)).collect();
        assert_eq!(got, want, "expert {x}");
    }
    // Together the ranges tile both fused tensors exactly once.
    for (name, parts) in [(gu, 2), (dn, 1)] {
        let mut ranges: Vec<(u64, u64)> = jobs.iter().flat_map(|j| &j.srcs).filter(|s| s.tensor == name).map(|s| (s.start, s.len)).collect();
        assert_eq!(ranges.len(), parts * n);
        ranges.sort();
        let mut at = 0;
        for (st, len) in ranges {
            assert_eq!(st, at, "{name}: gap or overlap");
            at = st + len;
        }
        assert_eq!(at, bytes_of(&tensors, name), "{name}: not fully covered");
    }

    // ModelOpt routed experts of every layer: nine sources per expert, F32 scalars last of each triple.
    let mut experts_jobs = 0;
    for j in &p.jobs {
        if let Work::Experts { n: cnt, src, .. } = j.work {
            experts_jobs += 1;
            assert_eq!(src, ExpertSrc::ModelOpt);
            assert_eq!(j.srcs.len(), 9 * cnt);
            for (i, s) in j.srcs.iter().enumerate() {
                let suffix = ["weight", "weight_scale", "weight_scale_2"][i % 3];
                assert!(s.tensor.ends_with(&format!(".{suffix}")), "{}", s.tensor);
                assert_eq!(s.len, bytes_of(&tensors, &s.tensor), "{}: read whole", s.tensor);
            }
        }
    }
    assert_eq!(experts_jobs, s::LAYERS * n.div_ceil(plan::EXPERTS_PER_JOB));

    // Item 3: BF16 dense in FP8 128 x 128 blocks, no row scales anywhere (every consumer's kernels take a null
    // row-scale pointer then: DGX_RS_APPLY, prefill.cu rs_on, moe.cu rs_e, ple.cu rs_o).
    assert!(p.manifest.entries.iter().all(|e| !e.name.ends_with(ROWSCALES_SUFFIX)), "no _rowscales entry on an all-BF16 dense checkpoint");
    for j in &p.jobs {
        assert!(!matches!(j.work, Work::Fp8Codes { .. } | Work::T8Codes { .. } | Work::RowScalesBf16 { .. } | Work::Mxfp8 { .. }));
        if let Work::PleKv { fp8, .. } = j.work {
            assert!(!fp8, "PLE key/value are BF16 here");
        }
        if let Work::Fp8 { rows, k, .. } = j.work {
            // Qwen3.8's mixer up-projection has K = 320 and packs already; Qwen4's K values all divide by 128.
            assert!(rows <= plan::FP8_PIECE_ROWS && (!s::IS_QWEN4 || k % 128 == 0), "block scales need K % 128 == 0 (k {k})");
        }
    }
    // Every dense GEMV weight and shared-expert prefill copy is a block-scaled FP8 entry with its scales.
    for name in ["L0.gdn.in", "L0.gdn.out", "L3.qsa.in", "L3.qsa.out", "L0.moe.shared_gu", "L0.moe.shared_down", "L0.hc_attn.down", "L0.hc_attn.up", "lm_head", "final.hc.down", "mtp.fc_embedding", "mtp.fc_hidden", "mtp.L0.qsa.in", "mtp.L0.qsa.out"] {
        let w = p.manifest.get(name).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(w.region, Region::Dense);
        let sc = p.manifest.get(&format!("{name}_scales")).unwrap_or_else(|| panic!("{name}_scales"));
        assert!(sc.bytes > 0 && sc.bytes % 4 == 0);
        assert!(p.jobs.iter().any(|j| matches!(j.work, Work::Fp8 { w: x, .. } if p.manifest.entries[x].name == name)), "{name}: no Fp8 job");
    }
    // PLE key/value: BF16 tiles, the bytes of both sources.
    let kv = p.manifest.get("L1.ple.kv").expect("L1.ple.kv");
    assert_eq!(kv.bytes, bytes_of(&tensors, &format!("{LM}layers.1.ple.key_proj.weight")) + bytes_of(&tensors, &format!("{LM}layers.1.ple.value_proj.weight")));
    // The router and the target's shared expert stay: BF16 router copy, T8 shared of SHARED_BYTES.
    assert_eq!(p.manifest.get("L0.moe.shared").unwrap().bytes, dgx_moe::SHARED_BYTES as u64);
    assert_eq!(p.manifest.get("L0.moe.experts").unwrap().bytes, (n * dgx_moe::EXPERT_BYTES) as u64);
    assert_eq!(p.manifest.get("L0.moe.scale2").unwrap().bytes, (n * 3 * 4) as u64);
    assert!(p.draft_head.is_some());
    assert_eq!(p.dense, DenseFormat::Fp8);
}

#[test]
fn nvidia_plan_builds_for_bf16_dense_x2_too() {
    let p = plan_of("x2", &nvidia(), DenseFormat::Fp8x2).unwrap();
    assert!(p.manifest.dense_x2());
    assert!(p.manifest.get("mtp.L0.moe.experts").is_some());
    assert!(p.jobs.iter().any(|j| matches!(j.work, Work::Fp8x2 { .. })));
}

/// The bf16 dense mode ([`DenseFormat::Bf16`]): the marker; every target strip-layout entry (dense and
/// shared-expert prefill copies) is twice its FP8 bytes with the FP8-size scales, packed by `Work::Bf16` jobs; the MTP
/// head's strip-layout entries stay FP8 (`Work::Fp8`, as in the x2 pack); the decode shared experts (target and MTP)
/// and the fused MTP experts are T16 (`Work::Shared16`); routed NVFP4 experts, router and PLE are unchanged; and the
/// FP8 plan's entry names are all present.
#[test]
fn nvidia_plan_builds_for_bf16_dense() {
    let tensors = nvidia();
    let (a, p) = (plan_of("bf-a", &tensors, DenseFormat::Fp8).unwrap(), plan_of("bf", &tensors, DenseFormat::Bf16).unwrap());
    assert!(p.manifest.dense_bf16() && !p.manifest.dense_x2() && !a.manifest.dense_bf16());
    assert_eq!(p.dense, DenseFormat::Bf16);
    for e in &a.manifest.entries {
        assert!(p.manifest.get(&e.name).is_some(), "{}: in the FP8 plan, not in the bf16 one", e.name);
    }
    for name in ["L0.gdn.in", "L0.gdn.out", "L3.qsa.in", "L3.qsa.out", "L0.moe.shared_gu", "L0.moe.shared_down", "L0.hc_attn.down", "L0.hc_attn.up", "lm_head", "final.hc.down"] {
        let (w8, w) = (a.manifest.get(name).unwrap(), p.manifest.get(name).unwrap_or_else(|| panic!("{name}")));
        assert_eq!(w.bytes, 2 * w8.bytes, "{name}: BF16 strip bytes");
        let sc = format!("{name}_scales");
        assert_eq!(p.manifest.get(&sc).unwrap().bytes, a.manifest.get(&sc).unwrap().bytes, "{sc}: FP8 size, unread");
        assert!(p.jobs.iter().any(|j| matches!(j.work, Work::Bf16 { w: x, .. } if p.manifest.entries[x].name == name)), "{name}: no Bf16 job");
    }
    for name in ["mtp.fc_embedding", "mtp.fc_hidden", "mtp.L0.qsa.in", "mtp.L0.qsa.out", "mtp.L0.hc_attn.down", "mtp.hc_final.up", "mtp.L0.moe.shared_gu", "mtp.L0.moe.shared_down"] {
        assert_eq!(p.manifest.get(name).unwrap().bytes, a.manifest.get(name).unwrap().bytes, "{name}: MTP head stays FP8");
        assert!(p.jobs.iter().any(|j| matches!(j.work, Work::Fp8 { w: x, .. } if p.manifest.entries[x].name == name)), "{name}: no Fp8 job");
    }
    let fp8_names: Vec<&str> = p.jobs.iter().filter_map(|j| match j.work { Work::Fp8 { w, .. } => Some(p.manifest.entries[w].name.as_str()), _ => None }).collect();
    assert!(fp8_names.iter().all(|n| n.starts_with("mtp.")), "an Fp8 job outside the MTP head: {:?}", fp8_names.iter().find(|n| !n.starts_with("mtp.")));
    assert!(!p.jobs.iter().any(|j| matches!(j.work, Work::Fp8x2 { .. } | Work::Shared { .. })), "an FP8x2 or T8 shared job in a bf16 plan");
    for name in ["L0.moe.shared", "mtp.L0.moe.shared"] {
        assert_eq!(p.manifest.get(name).unwrap().bytes, dgx_moe::SHARED16_BYTES as u64, "{name}");
    }
    let n_mtp = a.manifest.get("mtp.L0.moe.experts").unwrap().bytes as usize / dgx_moe::SHARED_BYTES;
    assert_eq!(p.manifest.get("mtp.L0.moe.experts").unwrap().bytes, (n_mtp * dgx_moe::SHARED16_BYTES) as u64);
    let shared16 = p.jobs.iter().filter(|j| matches!(j.work, Work::Shared16 { .. })).count();
    let shared8 = a.jobs.iter().filter(|j| matches!(j.work, Work::Shared { .. })).count();
    assert_eq!(shared16, shared8, "one T16 job for each FP8 T8 shared or fused MTP expert job");
    for name in ["L0.moe.experts", "L0.moe.scale2", "L0.moe.router", "L1.ple.kv"] {
        assert_eq!(p.manifest.get(name).unwrap().bytes, a.manifest.get(name).unwrap().bytes, "{name}: unchanged");
    }
}

#[test]
fn fused_mtp_experts_with_wrong_headers_are_refused() {
    let (inter, hid, n) = (s::INTER, s::HIDDEN, s::NEXP);
    let gu = "mtp.layers.0.mlp.experts.gate_up_proj";
    let dn = "mtp.layers.0.mlp.experts.down_proj";
    let with = |name: &str, dtype: &'static str, shape: &[usize]| {
        let mut v = nvidia();
        let x = v.iter_mut().find(|x| x.0 == name).unwrap();
        (x.1, x.2) = (dtype, shape.to_vec());
        v
    };
    // gate and up swapped in the shape (up-first or transposed fused layouts are not a thing the plan can read).
    let e = err_text(plan_of("bad-gu", &with(gu, "BF16", &[n, hid, 2 * inter]), DenseFormat::Fp8));
    assert!(e.contains(gu) && e.contains("fused MTP experts"), "{e}");
    let e = err_text(plan_of("bad-dn", &with(dn, "BF16", &[n, inter, hid]), DenseFormat::Fp8));
    assert!(e.contains(dn), "{e}");
    let e = err_text(plan_of("f32", &with(gu, "F32", &[n, 2 * inter, hid]), DenseFormat::Fp8));
    assert!(e.contains(gu) && e.contains("F32"), "{e}");
    let e = err_text(plan_of("few", &with(dn, "BF16", &[n - 1, hid, inter]), DenseFormat::Fp8));
    assert!(e.contains(dn), "{e}");
    // A missing down_proj is a missing tensor, named.
    let mut v = nvidia();
    v.retain(|x| x.0 != dn);
    let e = err_text(plan_of("no-dn", &v, DenseFormat::Fp8));
    assert!(e.contains(dn) && e.contains("missing"), "{e}");
}

/// Nvidia Qwen3.8's MTP experts (FP8, `weight_scale_inv` 128 x 128 blocks, per expert) keep their `MtpExpert` jobs.
#[test]
fn per_expert_fp8_mtp_path_is_unchanged() {
    let (inter, hid) = (s::INTER, s::HIDDEN);
    let mut v = nvidia();
    v.retain(|x| !x.0.starts_with("mtp.layers.0.mlp.experts."));
    for x in 0..s::NEXP {
        let q = format!("mtp.layers.0.mlp.experts.{x}.");
        for (proj, n, k) in [("gate_proj", inter, hid), ("up_proj", inter, hid), ("down_proj", hid, inter)] {
            t(&mut v, format!("{q}{proj}.weight"), "F8_E4M3", &[n, k]);
            t(&mut v, format!("{q}{proj}.weight_scale_inv"), "BF16", &[n / 128, k / 128]);
        }
    }
    let p = plan_of("fp8-mtp", &v, DenseFormat::Fp8).unwrap();
    let e = p.manifest.get("mtp.L0.moe.experts").unwrap();
    assert_eq!((e.region, e.bytes), (Region::MtpExperts, (s::NEXP * dgx_moe::SHARED_BYTES) as u64));
    let slots: Vec<usize> = p.jobs.iter().filter_map(|j| if let Work::MtpExpert { slot, .. } = j.work { Some(slot) } else { None }).collect();
    assert_eq!(slots, (0..s::NEXP).collect::<Vec<_>>());
    assert!(!p.jobs.iter().any(|j| matches!(j.work, Work::Shared { entry, .. } if p.manifest.entries[entry].name == "mtp.L0.moe.experts")));
}

/// nvidia/Qwen4-35B-A3B-FP4-Local's layout (facts read from the real shard headers at fffdb878): the target's GDN and
/// attention projections, shared experts and `lm_head` are MXFP8 (E4M3 with a U8 [N][K/32] UE8M0 scale), the mixer and PLE
/// norms F32, the MTP experts ModelOpt NVFP4 without `input_scale`; everything else as in [`nvidia`].
fn fp4_local() -> Vec<T> {
    let mut v = Vec::new();
    for (n, d, shape) in nvidia() {
        let target = n.starts_with(LM);
        let mx = n == "lm_head.weight"
            || (target
                && n.ends_with("proj.weight")
                | n.ends_with("proj_qkv.weight")
                | n.ends_with("proj_z.weight")
                | n.ends_with("proj_a.weight")
                | n.ends_with("proj_b.weight")
                && !n.contains(".experts.")
                && !n.contains(".ple."));
        if n.starts_with("mtp.layers.0.mlp.experts.") {
            continue;
        } else if mx {
            assert_eq!((d, shape.len()), ("BF16", 2), "{n}");
            t(&mut v, format!("{n}_scale"), "U8", &[shape[0], shape[1] / 32]);
            t(&mut v, n, "F8_E4M3", &shape);
        } else if target && (n.ends_with("hc_norm.weight") || n.contains(".ple.norm_")) {
            t(&mut v, n, "F32", &shape);
        } else {
            t(&mut v, n, d, &shape);
        }
    }
    let (h, i) = (s::HIDDEN, s::INTER);
    for x in 0..s::NEXP {
        for (proj, n, k) in [("gate_proj", i, h), ("up_proj", i, h), ("down_proj", h, i)] {
            let q = format!("mtp.layers.0.mlp.experts.{x}.{proj}.");
            t(&mut v, format!("{q}weight"), "U8", &[n, k / 2]);
            t(&mut v, format!("{q}weight_scale"), "F8_E4M3", &[n, k / 16]);
            t(&mut v, format!("{q}weight_scale_2"), "F32", &[]);
        }
    }
    v
}

/// FP4-Local at Qwen4 packs: MXFP8 dense through `Work::Mxfp8` and `Work::SharedMx`, the F32 norms rounded to BF16, the
/// MTP experts as T4 tiles with their scale2, and the draft head's rows expanded from the MXFP8 `lm_head`.
#[test]
fn fp4_local_plan_builds() {
    let tensors = fp4_local();
    let p = plan_of("fp4local", &tensors, DenseFormat::Fp8).unwrap();
    let n = s::NEXP;
    let name_of = |e: usize| p.manifest.entries[e].name.as_str();

    // MTP experts: T4 tiles in the MtpExperts region, scale2 beside them, ModelOpt's three sources per projection.
    let e = p.manifest.get("mtp.L0.moe.experts").unwrap();
    assert_eq!((e.region, e.bytes), (Region::MtpExperts, (n * dgx_moe::EXPERT_BYTES) as u64));
    assert_eq!(p.manifest.get("mtp.L0.moe.scale2").unwrap().bytes, (n * 3 * 4) as u64);
    let mut slots = Vec::new();
    for j in &p.jobs {
        if let Work::Experts { experts, slot0, n: cnt, src, .. } = j.work {
            assert_eq!(src, ExpertSrc::ModelOpt);
            if name_of(experts) == "mtp.L0.moe.experts" {
                assert!(j.srcs[0].tensor == format!("mtp.layers.0.mlp.experts.{slot0}.gate_proj.weight"), "{}", j.srcs[0].tensor);
                slots.extend(slot0..slot0 + cnt);
            }
        }
    }
    assert_eq!(slots, (0..n).collect::<Vec<_>>());

    // Every target entry is made by the job kind of its source's format, and nothing carries row scales.
    let made_by = |name: &str, mx: bool| {
        let (mut a, mut b) = (0, 0);
        for j in &p.jobs {
            match j.work {
                Work::Mxfp8 { w, k, rows, .. } if name_of(w) == name => {
                    a += 1;
                    assert_eq!((j.srcs[0].len, j.srcs[1].len), ((rows * k) as u64, (rows * k / 32) as u64), "{name}");
                    assert_eq!(j.srcs[1].tensor, format!("{}_scale", j.srcs[0].tensor));
                }
                Work::Fp8 { w, .. } if name_of(w) == name => b += 1,
                _ => {}
            }
        }
        assert!(if mx { a > 0 && b == 0 } else { a == 0 && b > 0 }, "{name}: {a} MXFP8 jobs, {b} BF16 jobs");
    };
    for name in ["L0.gdn.in", "L0.gdn.out", "L3.qsa.in", "L3.qsa.out", "L0.moe.shared_gu", "L0.moe.shared_down", "lm_head"] {
        made_by(name, true);
    }
    for name in ["L0.hc_attn.down", "L0.hc_attn.up", "L0.hc_mlp.down", "final.hc.up", "mtp.fc_embedding", "mtp.L0.qsa.in", "mtp.L0.moe.shared_gu"] {
        made_by(name, false);
    }
    assert!(p.manifest.entries.iter().all(|e| !e.name.ends_with(ROWSCALES_SUFFIX)));
    assert_eq!(p.jobs.iter().filter(|j| matches!(j.work, Work::SharedMx { .. })).count(), s::LAYERS, "one MXFP8 shared expert a layer");
    for name in ["L0.hc_attn.norm", "L0.hc_mlp.norm", "final.hc.norm", "L1.ple.norm_key", "L1.ple.norm_query", "L1.ple.norm_conv"] {
        let e = p.manifest.get(name).unwrap();
        let j = p.jobs.iter().find(|j| matches!(j.work, Work::CopyF32Bf16 { entry, .. } if name_of(entry) == name)).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(j.srcs[0].len, 2 * e.bytes, "{name}: F32 to BF16");
    }

    // The draft head's rows: E4M3 rows and their scales, tiling the staging buffer once, from the right lm_head rows.
    assert!(!p.jobs.iter().any(|j| matches!(j.work, Work::DraftRows { .. })), "no BF16 copy from an MXFP8 lm_head");
    let h = s::HIDDEN as u64;
    let mut want_at = 0u64;
    for j in &p.jobs {
        let Work::DraftRowsMx { at, rows } = j.work else { continue };
        assert_eq!(at, want_at, "gap or overlap in the staged rows");
        let staged = (at / (2 * h)) as usize;
        let row = if staged < plan::DRAFT_BASE { staged } else { plan::SPECIAL0 + staged - plan::DRAFT_BASE } as u64;
        let r = rows as u64;
        let got: Vec<(&str, u64, u64)> = j.srcs.iter().map(|s| (s.tensor.as_str(), s.start, s.len)).collect();
        assert_eq!(got, [("lm_head.weight", row * h, r * h), ("lm_head.weight_scale", row * h / 32, r * h / 32)]);
        want_at += r * 2 * h;
    }
    assert_eq!(want_at, plan::DRAFT_STAGE_BYTES);
    assert!(p.draft_head.is_some());

    // The BF16 dense formats need BF16 sources: both are refused.
    for (name, dense) in [("fp4-x2", DenseFormat::Fp8x2), ("fp4-bf", DenseFormat::Bf16)] {
        let e = err_text(plan_of(name, &tensors, dense));
        assert!(e.contains("BF16") && e.to_lowercase().contains("mxfp8"), "{e}");
    }
}

/// The per-channel FP8 layout of RedHatAI/Qwen4-35B-A3B-NVFP4 (facts read from the real shard headers at 151b6076): the
/// target's attention, GDN, shared-expert and PLE key/value projections and the MTP routed experts are E4M3 with one BF16
/// scale a row ([N][1]); the target's routed experts compressed-tensors NVFP4; everything else BF16 as in [`nvidia`].
fn per_channel() -> Vec<T> {
    let mut v = Vec::new();
    for (n, d, shape) in nvidia() {
        let target = n.starts_with(LM);
        if n.starts_with("mtp.layers.0.mlp.experts.") {
            continue;
        } else if target && n.contains(".mlp.experts.") {
            // The codes are `weight_packed`, and the global scales have other names and one element.
            if let Some(q) = n.strip_suffix("input_scale") {
                t(&mut v, format!("{q}input_global_scale"), "F32", &[1]);
            } else if let Some(q) = n.strip_suffix("weight_scale_2") {
                t(&mut v, format!("{q}weight_global_scale"), "F32", &[1]);
            } else if let Some(q) = n.strip_suffix(".weight") {
                t(&mut v, format!("{q}.weight_packed"), d, &shape);
            } else {
                t(&mut v, n, d, &shape);
            }
        } else if target && n.contains("proj") {
            assert_eq!((d, shape.len()), ("BF16", 2), "{n}");
            t(&mut v, format!("{n}_scale"), "BF16", &[shape[0], 1]);
            t(&mut v, n, "F8_E4M3", &shape);
        } else {
            t(&mut v, n, d, &shape);
        }
    }
    let (h, i) = (s::HIDDEN, s::INTER);
    for x in 0..s::NEXP {
        for (proj, n, k) in [("gate_proj", i, h), ("up_proj", i, h), ("down_proj", h, i)] {
            let q = format!("mtp.layers.0.mlp.experts.{x}.{proj}.weight");
            t(&mut v, format!("{q}_scale"), "BF16", &[n, 1]);
            t(&mut v, q, "F8_E4M3", &[n, k]);
        }
    }
    v
}

/// Row-scale jobs per `_rowscales` entry name: (byte offset, source rows), sorted by offset.
fn rowscale_jobs(p: &Plan) -> BTreeMap<String, Vec<(u64, u64)>> {
    let mut m: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    for j in &p.jobs {
        if let Work::RowScalesBf16 { entry, at } = j.work {
            assert_eq!(j.srcs.len(), 1);
            assert!(j.srcs[0].tensor.ends_with(".weight_scale"), "{}", j.srcs[0].tensor);
            assert_eq!(j.srcs[0].start, 0, "{}: a row-scale source is read whole", j.srcs[0].tensor);
            m.entry(p.manifest.entries[entry].name.clone()).or_default().push((at, j.srcs[0].len / 2));
        }
    }
    for v in m.values_mut() {
        v.sort();
    }
    m
}

/// The jobs of one entry cover `expect` (offset in f32s, rows) exactly, and stay inside `bytes`.
fn assert_cover(name: &str, jobs: &[(u64, u64)], expect: &[(usize, usize)], bytes: u64) {
    let want: Vec<(u64, u64)> = expect.iter().map(|&(o, n)| (4 * o as u64, n as u64)).collect();
    assert_eq!(jobs, want.as_slice(), "{name}: row-scale jobs (byte offset, rows)");
    for &(at, n) in jobs {
        assert!(at + 4 * n <= bytes, "{name}: job at {at} of {n} rows past the entry's {bytes} bytes");
    }
}

/// The per-channel FP8 row-scale plan: every `_rowscales` entry's size, and that its `RowScalesBf16` jobs tile the entry's
/// non-padding rows exactly once, in the order the kernels index them:
/// - strip-layout entries: one f32 per strip row, segment i at its first strip (plan `fp8_terms`);
/// - T8 experts (shared, MTP routed): gate rows, up rows, down rows per expert (moe.cu MOE_RS_STRIDE);
/// - PLE key/value: key rows then value rows (ple.cu kv_body, ple_prefill.cu pf_kv_body).
#[test]
fn per_channel_rowscale_entries_and_jobs() {
    if !s::IS_QWEN4 {
        return eprintln!("skipped: not a Qwen4 build (DGX_MODEL=2)");
    }
    let tensors = per_channel();
    let p = plan_of("rowscales", &tensors, DenseFormat::Fp8).unwrap();
    let of = |n: &str| tensors.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("{n} missing"));
    let jobs = rowscale_jobs(&p);
    let mut seen = 0;
    for e in &p.manifest.entries {
        let Some(base) = e.name.strip_suffix(ROWSCALES_SUFFIX) else { continue };
        seen += 1;
        let js = jobs.get(&e.name).unwrap_or_else(|| panic!("{}: no row-scale jobs", e.name));
        if base.ends_with(".moe.shared") || base == "mtp.L0.moe.experts" {
            // T8: [gate INTER; up INTER; down HIDDEN] per expert.
            let n = (e.bytes as usize) / (4 * T8_RS_FLOATS);
            assert_eq!(e.bytes as usize, n * 4 * T8_RS_FLOATS, "{}", e.name);
            let (i, h) = (dgx_moe::INTER, dgx_moe::HIDDEN);
            let expect: Vec<(usize, usize)> =
                (0..n).flat_map(|x| [(x * T8_RS_FLOATS, i), (x * T8_RS_FLOATS + i, i), (x * T8_RS_FLOATS + 2 * i, h)]).collect();
            assert_cover(&e.name, js, &expect, e.bytes);
        } else if base.ends_with(".ple.kv") {
            // [key rows; value rows].
            let (c, h) = (s::HC * s::HIDDEN, s::HIDDEN);
            assert_eq!(e.bytes as usize, 4 * (c + h), "{}", e.name);
            assert_cover(&e.name, js, &[(0, c), (c, h)], e.bytes);
        } else {
            // Strip layout: one f32 per strip row; segment i at its first strip row.
            assert!(p.manifest.get(base).is_some(), "{base}: row scales without weights");
            let segs: Vec<usize> = js.iter().map(|&(_, n)| n as usize).collect();
            let first = dense::segment_strips(&segs);
            let strips = first.last().unwrap() + dense::strips(*segs.last().unwrap());
            assert_eq!(e.bytes as usize, strips * dense::STRIP_ROWS * 4, "{}", e.name);
            let expect: Vec<(usize, usize)> = first.iter().zip(&segs).map(|(&f, &n)| (f * dense::STRIP_ROWS, n)).collect();
            assert_cover(&e.name, js, &expect, e.bytes);
        }
    }
    // Every job targets a `_rowscales` entry that was checked above.
    assert_eq!(jobs.len(), seen, "row-scale jobs outside the checked entries");
    eprintln!("{seen} row-scale entries checked");
    // The families the kernels cover all appear (layer 0 is a GDN layer; layer 3 a QSA layer; layer 1 has PLE).
    for name in ["L0.gdn.in", "L0.gdn.out", "L0.moe.shared", "L0.moe.shared_gu", "L0.moe.shared_down", "L3.qsa.in", "L3.qsa.out", "L1.ple.kv", "mtp.L0.moe.experts"] {
        assert!(p.manifest.get(&format!("{name}{ROWSCALES_SUFFIX}")).is_some(), "{name}{ROWSCALES_SUFFIX} missing");
    }
    // Row-scale-free consumers stay without row scales.
    for e in p.manifest.entries.iter().filter(|e| e.name.ends_with(ROWSCALES_SUFFIX)) {
        let n = &e.name;
        assert!(!(n.contains(".hc_") || n.starts_with("final.hc") || n.starts_with("mtp.hc") || n.starts_with("lm_head")), "{n}");
    }
    // Per-channel codes: Fp8Codes / T8Codes / PleKv{fp8} jobs exist, and no Fp8 (BF16-source) job reads an F8_E4M3 tensor.
    let mut codes = 0;
    for j in &p.jobs {
        match j.work {
            Work::Fp8Codes { k, rows, .. } => {
                codes += 1;
                assert_eq!(j.srcs[0].len as usize, rows * k, "{}: one byte a code", j.srcs[0].tensor);
            }
            Work::T8Codes { .. } => {
                codes += 1;
                assert_eq!(j.srcs.len(), 3);
                assert_eq!((of(&j.srcs[0].tensor).2[0], of(&j.srcs[2].tensor).2[0]), (dgx_moe::INTER, dgx_moe::HIDDEN));
            }
            Work::PleKv { fp8, .. } => assert!(fp8, "the PLE key/value are per-channel FP8"),
            Work::Fp8 { .. } => assert_eq!(of(&j.srcs[0].tensor).1, "BF16", "{}: a BF16-source job", j.srcs[0].tensor),
            _ => {}
        }
    }
    assert!(codes > 0);
}

/// ModelOpt keeps weight_scale_2's bits (multiplied by the kernels); compressed-tensors' reciprocal is its own rule.
#[test]
fn scale2_bits_unchanged_for_modelopt() {
    for bits in [0x3f80_0000u32, 0x0000_0001, 0x7f7f_ffff, 0x7fc0_1234, 0x3ba8_0000, 0x0000_0000, 0x8000_0000, 0x7f80_0000] {
        let g = f32::from_bits(bits);
        assert_eq!(ExpertSrc::ModelOpt.scale2(g).to_bits(), bits);
    }
    assert_eq!(ExpertSrc::CompressedTensors.scale2(4.0), 0.25);
    assert_eq!(ExpertSrc::ModelOpt.suffixes()[2], "weight_scale_2");
}

// ---- A CPU port of moe_pack_nvfp4 (kernels/moe.cu) and its inverse ------------------------------------------------

const T4_U4: usize = 144; // 128 code uint4 + 16 scale uint4 per 32-row x 128-K tile
const P: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

/// Which (matrix 0 = lo / 1 = hi, row) tile row `r` of slice `s` reads: gate-up (`hi`): rows 16s.. of lo then of hi.
fn src_row(hi: bool, s: usize, r: usize) -> (usize, usize) {
    if hi { (r / 16, 16 * s + (r & 15)) } else { (0, 32 * s + r) }
}

/// `moe_pack_nvfp4`: `w[m]` [N][K/2] codes and `sc[m]` [N][K/16] scales of matrix m (one, or lo and hi).
fn pack_t4(w: &[&[u8]], sc: &[&[u8]], hi: bool, n_slices: usize, k: usize) -> Vec<u8> {
    let kt4 = k / 128;
    let mut out = vec![0u8; n_slices * kt4 * T4_U4 * 16];
    for i in 0..n_slices * kt4 * T4_U4 {
        let (idx, tile) = (i % T4_U4, i / T4_U4);
        let (kt, s) = (tile % kt4, tile / kt4);
        let mut o = [0u32; 4];
        if idx < 128 {
            let (q, l) = (idx / 32, idx % 32);
            let (g, t) = (l >> 2, l & 3);
            for (j, oj) in o.iter_mut().enumerate() {
                let (m, row) = src_row(hi, s, 8 * j + g);
                let at = row * (k / 2) + (kt * 128 + 32 * q + 8 * t) / 2;
                let v = u32::from_le_bytes(w[m][at..at + 4].try_into().unwrap());
                for (e, &pe) in P.iter().enumerate() {
                    *oj |= ((v >> (4 * e)) & 0xF) << (4 * pe);
                }
            }
        } else {
            let (m_, h) = (idx - 128, (idx - 128) & 1);
            let g = m_ >> 1;
            for (q, oq) in o.iter_mut().enumerate() {
                for j in 0..4 {
                    let (m, row) = src_row(hi, s, 8 * j + g);
                    *oq |= (sc[m][row * (k / 16) + kt * 8 + 2 * q + h] as u32) << (8 * j);
                }
            }
        }
        for (x, v) in o.iter().enumerate() {
            out[i * 16 + 4 * x..i * 16 + 4 * x + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// The inverse, written from the tile layout alone: recovers `w` and `sc` of every matrix.
#[allow(clippy::type_complexity)]
fn unpack_t4(tiles: &[u8], hi: bool, n_slices: usize, k: usize) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let (kt4, mats) = (k / 128, if hi { 2 } else { 1 });
    let rows = if hi { 16 * n_slices } else { 32 * n_slices };
    let mut w = vec![vec![0u8; rows * k / 2]; mats];
    let mut sc = vec![vec![0u8; rows * k / 16]; mats];
    let word = |i: usize, x: usize| u32::from_le_bytes(tiles[i * 16 + 4 * x..i * 16 + 4 * x + 4].try_into().unwrap());
    for i in 0..n_slices * kt4 * T4_U4 {
        let (idx, tile) = (i % T4_U4, i / T4_U4);
        let (kt, s) = (tile % kt4, tile / kt4);
        if idx < 128 {
            let (q, l) = (idx / 32, idx % 32);
            let (g, t) = (l >> 2, l & 3);
            for j in 0..4 {
                let (m, row) = src_row(hi, s, 8 * j + g);
                let o = word(i, j);
                let mut v = 0u32;
                for (e, &pe) in P.iter().enumerate() {
                    v |= ((o >> (4 * pe)) & 0xF) << (4 * e);
                }
                let at = row * (k / 2) + (kt * 128 + 32 * q + 8 * t) / 2;
                w[m][at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        } else {
            let (m_, h) = (idx - 128, (idx - 128) & 1);
            let g = m_ >> 1;
            for q in 0..4 {
                let o = word(i, q);
                for j in 0..4 {
                    let (m, row) = src_row(hi, s, 8 * j + g);
                    sc[m][row * (k / 16) + kt * 8 + 2 * q + h] = (o >> (8 * j)) as u8;
                }
            }
        }
    }
    (w, sc)
}

fn fill(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// One synthetic ModelOpt expert at the compiled shapes: pack gate-up and down as `Work::Experts` does, check the
/// sizes against EXPERT_BYTES, unpack, and compare every code nibble and E4M3 scale byte with the checkpoint's.
/// Random bytes: every byte pattern (all codes, all scale bytes including NaN encodings) must survive.
#[test]
fn t4_pack_is_lossless() {
    let (h, i) = (s::HIDDEN, s::INTER);
    let (gw, uw, dw) = (fill(1, i * h / 2), fill(2, i * h / 2), fill(3, h * i / 2));
    let (gs, us, ds) = (fill(4, i * h / 16), fill(5, i * h / 16), fill(6, h * i / 16));
    let gu = pack_t4(&[&gw, &uw], &[&gs, &us], true, dgx_moe::A_UNITS, h);
    let dn = pack_t4(&[&dw], &[&ds], false, dgx_moe::B_UNITS, i);
    assert_eq!(gu.len(), dgx_moe::EXPERT_GU_BYTES);
    assert_eq!(gu.len() + dn.len(), dgx_moe::EXPERT_BYTES, "the pack holds exactly the checkpoint's code and scale bytes");

    let (w, sc) = unpack_t4(&gu, true, dgx_moe::A_UNITS, h);
    assert!(w[0] == gw && w[1] == uw, "gate/up FP4 codes differ after the round trip");
    assert!(sc[0] == gs && sc[1] == us, "gate/up E4M3 block scales differ after the round trip");
    let (w, sc) = unpack_t4(&dn, false, dgx_moe::B_UNITS, i);
    assert!(w[0] == dw, "down FP4 codes differ after the round trip");
    assert!(sc[0] == ds, "down E4M3 block scales differ after the round trip");

    // The layout is a bijection, not just invertible on this sample: a single flipped input bit changes exactly
    // one bit of the packed bytes.
    let mut gw2 = gw.clone();
    gw2[12345 % gw.len()] ^= 0x10;
    let gu2 = pack_t4(&[&gw2, &uw], &[&gs, &us], true, dgx_moe::A_UNITS, h);
    let diff: u32 = gu.iter().zip(&gu2).map(|(a, b)| (a ^ b).count_ones()).sum();
    assert_eq!(diff, 1);
}
