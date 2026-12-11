//! What the loader produces and how: one [`Manifest`] entry per packed weight
//! and the [`Job`]s that fill them from checkpoint tensors.
//!
//! Entry names, per layer `L` (prefix `L{L}.`):
//!
//! | Entry | Format | Source |
//! |---|---|---|
//! | `hc_attn.norm`, `hc_mlp.norm` | BF16 [10240] | `*_hyper_connection.hc_norm` |
//! | `hc_*.down`, `.down_scales` | FP8 strips, K 10240: `input_mix_weight_down` then `block_inject_weight` (41 strips) | |
//! | `hc_*.up`, `.up_scales` | FP8 strips, K 320 | `input_mix_weight_up` |
//! | `gdn.in`, `.in_scales` | FP8 strips, K 2560: `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` | GDN layers |
//! | `gdn.conv_w` | BF16 [10240][4] | `conv1d.weight` |
//! | `gdn.A_log`, `gdn.dt_bias`, `gdn.norm` | BF16 | |
//! | `gdn.out`, `.out_scales` | FP8 strips, K 6144 | `out_proj` |
//! | `qsa.in`, `.in_scales` | FP8 strips, K 2560: `q_proj`, `k_proj`, `v_proj`, `indexer.index_qk_proj` | QSA layers |
//! | `qsa.q_norm`, `k_norm`, `iq_norm`, `ik_norm` | BF16 | `q_norm`, `k_norm`, `indexer.{q,k}_layernorm` |
//! | `qsa.out`, `.out_scales` | FP8 strips, K 6144 | `o_proj` |
//! | `moe.router` | BF16 [513][2560]: `mlp.gate` then `shared_expert_gate` | |
//! | `moe.experts` (Experts region) | 512 x [`dgx_moe::EXPERT_BYTES`], `moe_pack_nvfp4` | `mlp.experts.*` |
//! | `moe.scale2` | f32 [512][3]: gate, up, down `weight_scale_2` | |
//! | `moe.shared` | [`dgx_moe::SHARED_BYTES`], `moe_pack_fp8` | `mlp.shared_expert.*` |
//! | `moe.shared_gu`, `_scales` | FP8 strips, K 2560: `gate_proj` (strips 0..79) then `up_proj` (80..159), for `pf_gemm_swiglu` (prefill) | `mlp.shared_expert.*` |
//! | `moe.shared_down`, `_scales` | FP8 strips, K 640, for the prefill down projection | `mlp.shared_expert.down_proj` |
//! | `ple.kv` | BF16, `dgx_ple::kv_weights::tile(key_proj, value_proj)` | PLE layers |
//! | `ple.norm_key`, `ple.norm_query`, `ple.norm_conv`, `ple.conv_w` | BF16 | |
//!
//! Global entries: `embed` (Embed region, BF16 [248320][2560]); `lm_head`,
//! `lm_head_scales` (FP8 strips, K 2560); `final.hc.norm`, `final.hc.down`
//! (40 strips, no injection), `final.hc.up` and their scales.
//!
//! MTP head (prefix `mtp.`): `fc_embedding`, `fc_hidden` (FP8 strips, K 2560),
//! `pre_fc_norm_embedding`, `pre_fc_norm_hidden` (BF16), `hc_final` (the MTP
//! mixer, no injection), and layer 0 as `mtp.L0.*` with the QSA entries,
//! `hc_attn`, `hc_mlp`, `moe.router` and `moe.shared` as above, plus:
//!
//! | Entry | Format | Source |
//! |---|---|---|
//! | `mtp.L0.moe.experts` (MtpExperts region) | experts x [`dgx_moe::SHARED_BYTES`]: the shared expert's FP8 T8 layout, `mtp_pack_expert` (the checkpoint's FP8 bytes and BF16 block scales, not requantised) | `mlp.experts.*.{gate,up,down}_proj.{weight,weight_scale_inv}` |
//! | `mtp.draft_head` | [`DRAFT_HEAD_BYTES`]: NVFP4 T4 tiles of the draft vocabulary (`mtp_head_amax`, `mtp_head_quant`, `moe_pack_nvfp4`) | `lm_head.weight` rows 0..65535 and 248044..248076 |
//! | `mtp.draft_head_gscale` | f32: the draft head's global scale | |
//!
//! The draft rows are staged in a temporary device buffer during the load
//! and quantised once all of them are in (the global scale needs them all).
//! The draft vocabulary is dgx_spec::mtp's (constants mirrored below).
//!
//! Not loaded: the PLE n-gram table (read from NVMe at run time) and the
//! vision tower.
//!
//! Checkpoints whose dense weights are MXFP8 (E4M3 with a UE8M0 `weight_scale`
//! per row per 32 inputs, as nvidia/Qwen3.8-Flash-Next-FP4-Local) fill the same
//! FP8 entries: each piece is expanded exactly to BF16 (`mxfp8_to_bf16`) and
//! packed with power-of-two block scales (`gemv_pack_fp8_pow2`,
//! `moe_fp8_block_scales_pow2`), which keeps the checkpoint's FP8 values
//! except those that fall into the FP8 subnormal range (about 0.03% of
//! values, relative L2 error about 1e-6).
//!
//! **BF16 dense ([`DenseFormat::Fp8x2`]).** [`build_with`] can pack the
//! target model's dense GEMV weights (every layer's `hc_*.down`, `hc_*.up`,
//! `gdn.in`, `gdn.out`, `qsa.in`, `qsa.out`, then `final.hc.*` and `lm_head`)
//! as FP8x2 (`gemv_pack_fp8x2`; layout in kernels/stream.cuh and
//! [`dgx_kernels::dense::x2`]): two FP8 terms that equal the checkpoint's BF16
//! values, each entry twice its FP8 size, the hi term first. The manifest then
//! holds the marker entry [`DENSE_X2_MARKER`], and the engine runs the `_x2`
//! decode kernels. Unchanged: the MTP head (its drafts are verified exactly,
//! so their precision changes only acceptance), the shared expert (`moe.shared`
//! for decode and the `shared_gu` / `shared_down` prefill copies), routers,
//! norms and PLE. Prefill GEMMs read the hi term as an ordinary FP8 weight.
//! An MXFP8 checkpoint is refused: its dense weights are already FP8, so a
//! second term would add bytes and no precision.

use dgx_kernels::dense;
use dgx_model::{CheckpointIndex, TextConfig, config::LayerType};

use crate::{Error, Manifest, Region, Result};

/// The manifest entry (4 bytes, no content) whose presence marks a pack built
/// with [`DenseFormat::Fp8x2`].
pub const DENSE_X2_MARKER: &str = "dense.x2";

/// How the target model's dense GEMV weights are packed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseFormat {
    /// FP8 with 128 x 128 block scales (the default pack).
    #[default]
    Fp8,
    /// FP8x2: the BF16 values as two FP8 terms (the BF16-dense option).
    Fp8x2,
}

const LM: &str = "model.language_model.";
/// Largest row piece of an FP8 weight packed in one job (as in the kernel tests).
pub const FP8_PIECE_ROWS: usize = 16384;
/// Largest byte piece of a copied tensor.
pub const COPY_PIECE: u64 = 64 << 20;
/// Routed experts packed per job.
pub const EXPERTS_PER_JOB: usize = 32;
/// The MTP draft vocabulary (mirrors dgx_spec::mtp): token ids
/// 0..DRAFT_BASE, then the added tokens SPECIAL0..SPECIAL0 + N_SPECIAL,
/// padded to DRAFT_ROWS rows of NVFP4 tiles.
pub const DRAFT_BASE: usize = 65_536;
pub const SPECIAL0: usize = 248_044;
pub const N_SPECIAL: usize = 33;
pub const DRAFT_ROWS: usize = 65_600;
/// Bytes of the packed draft head: DRAFT_ROWS / 32 slices x 20 T4 tiles of 2304 bytes.
pub const DRAFT_HEAD_BYTES: u64 = (DRAFT_ROWS / 32 * 20 * 2304) as u64;
/// BF16 bytes of the staged draft rows.
pub const DRAFT_STAGE_BYTES: u64 = ((DRAFT_BASE + N_SPECIAL) * 2560 * 2) as u64;

/// What to load. [`Options::full`] is the engine's set; tests load a subset.
#[derive(Clone, Debug)]
pub struct Options {
    pub layers: Vec<usize>,
    /// Routed experts loaded per layer, MTP included (the expert regions hold this many per layer).
    pub experts: std::ops::Range<usize>,
    pub embed: bool,
    pub lm_head: bool,
    pub final_mixer: bool,
    pub mtp: bool,
}

impl Options {
    pub fn full(cfg: &TextConfig) -> Self {
        Self {
            layers: (0..cfg.num_hidden_layers).collect(),
            experts: 0..cfg.num_experts,
            embed: true,
            lm_head: true,
            final_mixer: true,
            mtp: true,
        }
    }
}

/// A byte range of a checkpoint tensor.
#[derive(Clone, Debug)]
pub struct Src {
    pub tensor: String,
    pub start: u64,
    pub len: u64,
}

/// How a job turns its sources (in order) into packed bytes.
#[derive(Clone, Debug)]
pub enum Work {
    /// `gemv_pack_fp8` of one BF16 piece of `rows` x `k`, first strip `strip0`.
    Fp8 { w: usize, s: usize, k: usize, rows: usize, strip0: usize },
    /// As `Fp8` for an MXFP8 piece: sources are the E4M3 rows and their UE8M0
    /// scales, expanded to BF16 in the loader's scratch, then packed with
    /// power-of-two block scales.
    Mxfp8 { w: usize, s: usize, k: usize, rows: usize, strip0: usize },
    /// `gemv_pack_fp8x2` of one BF16 piece into an FP8x2 entry of `strips`
    /// strips in all: the hi term at the start of `w` and `s`, the lo term at
    /// byte `packed_bytes(strips, k)` of `w` and float `scale_count(strips, k)` of `s`.
    Fp8x2 { w: usize, s: usize, k: usize, rows: usize, strip0: usize, strips: usize },
    /// The sources concatenated, at byte `at` of the entry.
    Copy { entry: usize, at: u64 },
    /// An F32 source rounded to BF16 (nearest even) at byte `at` of a BF16 entry:
    /// norms the FP4-Local checkpoint stores in F32 where the kernels read BF16.
    CopyF32Bf16 { entry: usize, at: u64 },
    /// Routed experts `e0 .. e0 + n` (nine sources each: gate, up, down x weight, weight_scale,
    /// weight_scale_2); `slot0` is the first one's index within the entry.
    Experts { experts: usize, scale2: usize, slot0: usize, n: usize },
    /// The shared expert: gate, up, down (BF16).
    Shared { entry: usize },
    /// The shared expert from MXFP8: gate, up, down, each weight then its scales.
    SharedMx { entry: usize },
    /// PLE key and value projections (BF16), tiled on the host.
    PleKv { entry: usize },
    /// One MTP routed expert (gate, up, down weight, then their
    /// weight_scale_inv) into slot `slot` of the T8 entry.
    MtpExpert { entry: usize, slot: usize },
    /// lm_head rows for the draft head, copied to byte `at` of the staging buffer.
    DraftRows { at: u64 },
}

/// The draft head's entries, built after the jobs from the staged rows.
#[derive(Clone, Copy, Debug)]
pub struct DraftHeadPlan {
    pub tiles: usize,
    pub gscale: usize,
}

#[derive(Clone, Debug)]
pub struct Job {
    pub srcs: Vec<Src>,
    pub work: Work,
}

/// The manifest and the jobs that fill it.
pub struct Plan {
    pub manifest: Manifest,
    pub jobs: Vec<Job>,
    /// Set when the MTP head is loaded: the draft head is built from staged rows.
    pub draft_head: Option<DraftHeadPlan>,
    /// How the target model's dense GEMV weights are packed.
    pub dense: DenseFormat,
}

impl Plan {
    /// Checkpoint bytes the jobs read.
    pub fn read_bytes(&self) -> u64 {
        self.jobs.iter().flat_map(|j| &j.srcs).map(|s| s.len).sum()
    }

    /// Device scratch the MXFP8 jobs need for their BF16 expansion (0 when there are none).
    pub fn mx_scratch_bytes(&self) -> u64 {
        let shared = (3 * dgx_moe::HIDDEN * dgx_moe::INTER * 2) as u64;
        self.jobs
            .iter()
            .map(|j| match j.work {
                Work::Mxfp8 { k, rows, .. } => (rows * k * 2) as u64,
                Work::SharedMx { .. } => shared,
                _ => 0,
            })
            .max()
            .unwrap_or(0)
    }
}

struct Builder<'a> {
    index: &'a CheckpointIndex,
    m: Manifest,
    jobs: Vec<Job>,
    draft_head: Option<DraftHeadPlan>,
    dense: DenseFormat,
}

impl Builder<'_> {
    fn tensor(&self, name: &str) -> Result<&dgx_model::TensorEntry> {
        self.index.get(name).ok_or_else(|| Error::Tensor(name.into(), "missing".into()))
    }

    fn whole(&self, name: &str) -> Result<Src> {
        Ok(Src { tensor: name.into(), start: 0, len: self.tensor(name)?.bytes })
    }

    /// Whether `t` is an MXFP8 weight (E4M3 values; UE8M0 scales in `{t}_scale`).
    fn is_mxfp8(&self, t: &str) -> Result<bool> {
        Ok(format!("{:?}", self.tensor(t)?.dtype) == "F8_E4M3")
    }

    /// An [N][K] FP8-packed weight made of `tensors` (BF16 or MXFP8) concatenated along N.
    fn fp8(&mut self, name: &str, tensors: &[String]) -> Result<()> {
        self.fp8_terms(name, tensors, false)
    }

    /// A target-model dense GEMV weight: [`Self::fp8`], or FP8x2 when the
    /// builder packs [`DenseFormat::Fp8x2`] and `target` is set (the MTP head's
    /// copies of these entries pass false).
    fn dense(&mut self, name: &str, tensors: &[String], target: bool) -> Result<()> {
        self.fp8_terms(name, tensors, target && self.dense == DenseFormat::Fp8x2)
    }

    /// [`Self::fp8`], or with `x2` the FP8x2 layout (BF16 sources only).
    fn fp8_terms(&mut self, name: &str, tensors: &[String], x2: bool) -> Result<()> {
        let terms: u64 = if x2 { 2 } else { 1 };
        let mut rows = Vec::new();
        let mut k = 0;
        for t in tensors {
            let e = self.tensor(t)?;
            let dtype = format!("{:?}", e.dtype);
            if !(dtype == "BF16" || dtype == "F8_E4M3") || e.shape.len() != 2 {
                return Err(Error::Tensor(t.clone(), format!("expected BF16 or F8_E4M3 [N][K], found {:?} {:?}", e.dtype, e.shape)));
            }
            if dtype == "F8_E4M3" {
                if x2 {
                    return Err(Error::Tensor(
                        t.clone(),
                        "BF16 dense (FP8x2) needs BF16 dense weights; this checkpoint stores them in MXFP8, \
                         which the FP8 pack already holds exactly (use nvidia/Qwen3.8-Flash-Next-NVFP4)"
                            .into(),
                    ));
                }
                let sc = self.tensor(&format!("{t}_scale"))?;
                if sc.shape != [e.shape[0], e.shape[1] / 32] {
                    return Err(Error::Tensor(format!("{t}_scale"), format!("expected [{}][{}] UE8M0, found {:?}", e.shape[0], e.shape[1] / 32, sc.shape)));
                }
            }
            if k != 0 && e.shape[1] != k {
                return Err(Error::Tensor(t.clone(), format!("K {} differs from {k}", e.shape[1])));
            }
            k = e.shape[1];
            rows.push(e.shape[0]);
        }
        let first = dense::segment_strips(&rows);
        let strips = first.last().unwrap() + dense::strips(*rows.last().unwrap());
        let w = self.m.add(name, Region::Dense, terms * dense::packed_bytes(strips, k) as u64);
        let s = self.m.add(format!("{name}_scales"), Region::Dense, terms * (dense::scale_count(strips, k) * 4) as u64);
        for (i, t) in tensors.iter().enumerate() {
            let mx = self.is_mxfp8(t)?;
            for r0 in (0..rows[i]).step_by(FP8_PIECE_ROWS) {
                let r1 = (r0 + FP8_PIECE_ROWS).min(rows[i]);
                let strip0 = first[i] + r0 / 8;
                if x2 {
                    let src = Src { tensor: t.clone(), start: (r0 * k * 2) as u64, len: ((r1 - r0) * k * 2) as u64 };
                    self.jobs.push(Job { srcs: vec![src], work: Work::Fp8x2 { w, s, k, rows: r1 - r0, strip0, strips } });
                } else if mx {
                    let srcs = vec![
                        Src { tensor: t.clone(), start: (r0 * k) as u64, len: ((r1 - r0) * k) as u64 },
                        Src { tensor: format!("{t}_scale"), start: (r0 * k / 32) as u64, len: ((r1 - r0) * k / 32) as u64 },
                    ];
                    self.jobs.push(Job { srcs, work: Work::Mxfp8 { w, s, k, rows: r1 - r0, strip0 } });
                } else {
                    let src = Src { tensor: t.clone(), start: (r0 * k * 2) as u64, len: ((r1 - r0) * k * 2) as u64 };
                    self.jobs.push(Job { srcs: vec![src], work: Work::Fp8 { w, s, k, rows: r1 - r0, strip0 } });
                }
            }
        }
        Ok(())
    }

    /// Copies of `tensors`, concatenated, as one entry. F32 tensors are rounded
    /// to BF16 (every copied entry is read as BF16 or as its stored type, and
    /// the only F32 sources are norms the NVFP4 checkpoint stores in BF16).
    fn copy(&mut self, name: &str, region: Region, tensors: &[String]) -> Result<()> {
        let f32_src = |e: &dgx_model::TensorEntry| format!("{:?}", e.dtype) == "F32";
        let out = |e: &dgx_model::TensorEntry| if f32_src(e) { e.bytes / 2 } else { e.bytes };
        let bytes: u64 = tensors.iter().map(|t| self.tensor(t).map(out)).sum::<Result<u64>>()?;
        let entry = self.m.add(name, region, bytes);
        let mut at = 0;
        for t in tensors {
            let (n, conv, step) = {
                let e = self.tensor(t)?;
                (e.bytes, f32_src(e), out(e))
            };
            for s in (0..n).step_by(COPY_PIECE as usize) {
                let len = COPY_PIECE.min(n - s);
                let work = if conv { Work::CopyF32Bf16 { entry, at: at + s / 2 } } else { Work::Copy { entry, at: at + s } };
                self.jobs.push(Job { srcs: vec![Src { tensor: t.clone(), start: s, len }], work });
            }
            at += step;
        }
        Ok(())
    }

    /// A hyper-connection mixer; `target`: of the target model (not the MTP head).
    fn hc(&mut self, name: &str, prefix: &str, inject: bool, target: bool) -> Result<()> {
        self.copy(&format!("{name}.norm"), Region::Dense, &[format!("{prefix}hc_norm.weight")])?;
        let mut down = vec![format!("{prefix}input_mix_weight_down.weight")];
        if inject {
            down.push(format!("{prefix}block_inject_weight.weight"));
        }
        self.dense(&format!("{name}.down"), &down, target)?;
        self.dense(&format!("{name}.up"), &[format!("{prefix}input_mix_weight_up.weight")], target)
    }

    /// Router, routed NVFP4 experts and shared expert of target layer `l`.
    fn moe(&mut self, l: usize, experts: &std::ops::Range<usize>) -> Result<()> {
        let p = format!("{LM}layers.{l}.mlp.");
        let e = format!("L{l}.moe");
        self.router_shared(&e, &p)?;
        self.nvfp4_experts(&e, &p, Region::Experts, experts)
    }

    /// `{e}.experts` (T4 tiles in `region`) and `{e}.scale2` from the NVFP4 experts under prefix `p`.
    fn nvfp4_experts(&mut self, e: &str, p: &str, region: Region, experts: &std::ops::Range<usize>) -> Result<()> {
        let n = experts.len();
        let ex = self.m.add(format!("{e}.experts"), region, (n * dgx_moe::EXPERT_BYTES) as u64);
        let s2 = self.m.add(format!("{e}.scale2"), Region::Dense, (n * 3 * 4) as u64);
        let mut x0 = experts.start;
        while x0 < experts.end {
            let cnt = EXPERTS_PER_JOB.min(experts.end - x0);
            let mut srcs = Vec::with_capacity(9 * cnt);
            for x in x0..x0 + cnt {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    for suffix in ["weight", "weight_scale", "weight_scale_2"] {
                        srcs.push(self.whole(&format!("{p}experts.{x}.{proj}.{suffix}"))?);
                    }
                }
            }
            self.jobs.push(Job { srcs, work: Work::Experts { experts: ex, scale2: s2, slot0: x0 - experts.start, n: cnt } });
            x0 += cnt;
        }
        Ok(())
    }

    /// `{e}.router` (BF16: `gate` then `shared_expert_gate`) and `{e}.shared` (moe_pack_fp8).
    fn router_shared(&mut self, e: &str, p: &str) -> Result<()> {
        self.copy(&format!("{e}.router"), Region::Dense, &[format!("{p}gate.weight"), format!("{p}shared_expert_gate.weight")])?;
        let shared = self.m.add(format!("{e}.shared"), Region::Dense, dgx_moe::SHARED_BYTES as u64);
        let w = |proj: &str| format!("{p}shared_expert.{proj}.weight");
        if self.is_mxfp8(&w("gate_proj"))? {
            let mut srcs = Vec::with_capacity(6);
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                srcs.push(self.whole(&w(proj))?);
                srcs.push(self.whole(&format!("{}_scale", w(proj)))?);
            }
            self.jobs.push(Job { srcs, work: Work::SharedMx { entry: shared } });
        } else {
            let srcs = ["gate_proj", "up_proj", "down_proj"].iter().map(|proj| self.whole(&w(proj))).collect::<Result<Vec<_>>>()?;
            self.jobs.push(Job { srcs, work: Work::Shared { entry: shared } });
        }
        // The prefill GEMMs read the strip layout: a second copy (about 4.9 MB per layer).
        self.fp8(&format!("{e}.shared_gu"), &[format!("{p}shared_expert.gate_proj.weight"), format!("{p}shared_expert.up_proj.weight")])?;
        self.fp8(&format!("{e}.shared_down"), &[format!("{p}shared_expert.down_proj.weight")])
    }

    /// QSA entries `{e}.*` from attention prefix `a`; `target` as for [`Self::hc`].
    fn qsa(&mut self, e: &str, a: &str, target: bool) -> Result<()> {
        let t = |n: &str| format!("{a}{n}");
        self.dense(&format!("{e}.in"), &["q_proj.weight", "k_proj.weight", "v_proj.weight", "indexer.index_qk_proj.weight"].map(t), target)?;
        self.copy(&format!("{e}.q_norm"), Region::Dense, &[t("q_norm.weight")])?;
        self.copy(&format!("{e}.k_norm"), Region::Dense, &[t("k_norm.weight")])?;
        self.copy(&format!("{e}.iq_norm"), Region::Dense, &[t("indexer.q_layernorm.weight")])?;
        self.copy(&format!("{e}.ik_norm"), Region::Dense, &[t("indexer.k_layernorm.weight")])?;
        self.dense(&format!("{e}.out"), &[t("o_proj.weight")], target)
    }

    /// The MTP head; see the module documentation.
    fn mtp(&mut self, experts: &std::ops::Range<usize>) -> Result<()> {
        self.fp8("mtp.fc_embedding", &["mtp.fc_embedding.weight".to_string()])?;
        self.fp8("mtp.fc_hidden", &["mtp.fc_hidden.weight".to_string()])?;
        self.copy("mtp.pre_fc_norm_embedding", Region::Dense, &["mtp.pre_fc_norm_embedding.weight".to_string()])?;
        self.copy("mtp.pre_fc_norm_hidden", Region::Dense, &["mtp.pre_fc_norm_hidden.weight".to_string()])?;
        self.hc("mtp.hc_final", "mtp.hyper_connection_mixer.", false, false)?;
        let p = "mtp.layers.0.";
        self.hc("mtp.L0.hc_attn", &format!("{p}attn_hyper_connection."), true, false)?;
        self.hc("mtp.L0.hc_mlp", &format!("{p}mlp_hyper_connection."), true, false)?;
        self.qsa("mtp.L0.qsa", &format!("{p}self_attn."), false)?;
        self.router_shared("mtp.L0.moe", &format!("{p}mlp."))?;
        // NVFP4 MTP experts (FP4-Local) pack as the target layers' T4 tiles.
        if format!("{:?}", self.tensor(&format!("{p}mlp.experts.0.gate_proj.weight"))?.dtype) == "U8" {
            self.nvfp4_experts("mtp.L0.moe", &format!("{p}mlp."), Region::MtpExperts, experts)?;
        } else {
            self.mtp_fp8_experts(p, experts)?;
        }
        self.draft_head()
    }

    /// The MTP layer's FP8 routed experts in the shared expert's T8 layout.
    fn mtp_fp8_experts(&mut self, p: &str, experts: &std::ops::Range<usize>) -> Result<()> {
        let entry = self.m.add("mtp.L0.moe.experts", Region::MtpExperts, (experts.len() * dgx_moe::SHARED_BYTES) as u64);
        for x in experts.clone() {
            let q = format!("{p}mlp.experts.{x}.");
            let mut srcs = Vec::with_capacity(6);
            for suffix in ["weight", "weight_scale_inv"] {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    srcs.push(self.whole(&format!("{q}{proj}.{suffix}"))?);
                }
            }
            self.jobs.push(Job { srcs, work: Work::MtpExpert { entry, slot: x - experts.start } });
        }
        Ok(())
    }

    /// The draft head: stage lm_head rows 0..65535 and the added tokens.
    fn draft_head(&mut self) -> Result<()> {
        let tiles = self.m.add("mtp.draft_head", Region::Dense, DRAFT_HEAD_BYTES);
        let gscale = self.m.add("mtp.draft_head_gscale", Region::Dense, 4);
        let row = 2560 * 2;
        for (first, n, at0) in [(0, DRAFT_BASE, 0u64), (SPECIAL0, N_SPECIAL, (DRAFT_BASE * row) as u64)] {
            let (start, len) = ((first * row) as u64, (n * row) as u64);
            for s in (0..len).step_by(COPY_PIECE as usize) {
                let piece = COPY_PIECE.min(len - s);
                let src = Src { tensor: "lm_head.weight".into(), start: start + s, len: piece };
                self.jobs.push(Job { srcs: vec![src], work: Work::DraftRows { at: at0 + s } });
            }
        }
        self.draft_head = Some(DraftHeadPlan { tiles, gscale });
        Ok(())
    }
}

/// Builds the manifest and jobs for `opts` with the default FP8 dense format.
pub fn build(cfg: &TextConfig, index: &CheckpointIndex, opts: &Options) -> Result<Plan> {
    build_with(cfg, index, opts, DenseFormat::Fp8)
}

/// Builds the manifest and jobs for `opts`, packing the target model's dense
/// GEMV weights in `dense` (see the module documentation).
pub fn build_with(cfg: &TextConfig, index: &CheckpointIndex, opts: &Options, dense: DenseFormat) -> Result<Plan> {
    // Refuse a checkpoint whose config or tensors differ from the compiled shapes
    index.check_engine_shapes(cfg).map_err(|e| Error::Tensor("checkpoint".into(), e.to_string()))?;
    let mut b = Builder { index, m: Manifest::default(), jobs: Vec::new(), draft_head: None, dense };
    if dense == DenseFormat::Fp8x2 {
        b.m.add(DENSE_X2_MARKER, Region::Dense, 4);
    }
    for &l in &opts.layers {
        let p = format!("{LM}layers.{l}.");
        b.hc(&format!("L{l}.hc_attn"), &format!("{p}attn_hyper_connection."), true, true)?;
        b.hc(&format!("L{l}.hc_mlp"), &format!("{p}mlp_hyper_connection."), true, true)?;
        match cfg.layer_types[l] {
            LayerType::LinearAttention => {
                let g = format!("{p}linear_attn.");
                let t = |n: &str| format!("{g}{n}");
                b.dense(&format!("L{l}.gdn.in"), &["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight"].map(t), true)?;
                b.copy(&format!("L{l}.gdn.conv_w"), Region::Dense, &[t("conv1d.weight")])?;
                b.copy(&format!("L{l}.gdn.A_log"), Region::Dense, &[t("A_log")])?;
                b.copy(&format!("L{l}.gdn.dt_bias"), Region::Dense, &[t("dt_bias")])?;
                b.copy(&format!("L{l}.gdn.norm"), Region::Dense, &[t("norm.weight")])?;
                b.dense(&format!("L{l}.gdn.out"), &[t("out_proj.weight")], true)?;
            }
            LayerType::FullAttention => b.qsa(&format!("L{l}.qsa"), &format!("{p}self_attn."), true)?,
        }
        b.moe(l, &opts.experts)?;
        // ple_layer_ids name the layer a PLE layer runs before, so id l + 1 attaches it to the end of layer l.
        if cfg.ple_layer_ids.contains(&(l + 1)) {
            let q = format!("{p}ple.");
            let srcs = vec![b.whole(&format!("{q}key_proj.weight"))?, b.whole(&format!("{q}value_proj.weight"))?];
            let bytes = srcs.iter().map(|s| s.len).sum();
            let entry = b.m.add(format!("L{l}.ple.kv"), Region::Dense, bytes);
            b.jobs.push(Job { srcs, work: Work::PleKv { entry } });
            for n in ["norm_key", "norm_query", "norm_conv"] {
                b.copy(&format!("L{l}.ple.{n}"), Region::Dense, &[format!("{q}{n}.weight")])?;
            }
            b.copy(&format!("L{l}.ple.conv_w"), Region::Dense, &[format!("{q}conv1d.weight")])?;
        }
    }
    if opts.final_mixer {
        b.hc("final.hc", &format!("{LM}hyper_connection_mixer."), false, true)?;
    }
    if opts.lm_head {
        b.dense("lm_head", &["lm_head.weight".to_string()], true)?;
    }
    if opts.embed {
        b.copy("embed", Region::Embed, &[format!("{LM}embed_tokens.weight")])?;
    }
    if opts.mtp {
        b.mtp(&opts.experts)?;
    }
    Ok(Plan { manifest: b.m, jobs: b.jobs, draft_head: b.draft_head, dense })
}
