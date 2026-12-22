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
//! | `mtp.L0.moe.experts` (fused BF16, nvidia Qwen4) | as above: the shared expert's T8 layout, packed as `moe.shared` is (block scales from the BF16 values) | `mlp.experts.gate_up_proj` [E][2 x INTER][HIDDEN] (gate rows, then up rows, per expert), `mlp.experts.down_proj` [E][HIDDEN][INTER], one expert's byte ranges per job |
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

/// The manifest entry (4 bytes, no content) whose presence marks a pack built with [`DenseFormat::Bf16`].
pub const DENSE_BF16_MARKER: &str = "dense.bf16";

/// How the target model's dense GEMV weights are packed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseFormat {
    /// FP8 with 128 x 128 block scales (the default pack).
    #[default]
    Fp8,
    /// FP8x2: the BF16 values as two FP8 terms (the BF16-dense option).
    Fp8x2,
    /// Native BF16 (the bf16 dense mode; Qwen4 `qwen4_dense_precision=bf16`): the target model's BF16 weights
    /// outside the routed experts, and the MTP experts, keep their values. The MTP head's strip-layout entries
    /// (`mtp.*`: fc, qsa, hc and its shared-expert prefill copies) stay FP8 as in [`Self::Fp8x2`] (its drafts are
    /// verified exactly, so their precision changes only acceptance, and the draft path keeps its FP8 kernels). The
    /// target's strip-layout entries (every `fp8`/`dense` entry not under `mtp.`) hold the BF16 strip layout (`gemv_pack_bf16`, [`dgx_kernels::dense::bf16w`]; twice the FP8 bytes); their `_scales`
    /// entries keep the FP8 size and are never written or read (the `_bf16` / `_w16` kernels take the same arguments
    /// and read no scales). The decode shared expert and the MTP head's fused BF16 routed experts hold the T16 tiles
    /// (`moe_pack_bf16`, [`dgx_moe::SHARED16_BYTES`] each). Every source must be BF16; anything else is refused.
    Bf16,
}

/// How a checkpoint stores its routed NVFP4 experts. Decided once per checkpoint from the tensor names; any other
/// layout is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertSrc {
    /// ModelOpt (nvidia Qwen3.8 checkpoints): `weight` (U8 codes), `weight_scale` (E4M3 per 16 inputs),
    /// `weight_scale_2` (F32, multiplied).
    ModelOpt,
    /// compressed-tensors (RedHatAI Qwen4): `weight_packed` (U8 codes, same nibble order), `weight_scale` (E4M3 per
    /// 16 inputs), `weight_global_scale` (F32, divided). The packer stores scale2 = 1 / weight_global_scale in F32,
    /// which can differ from the division in the last bit (PACK-PLAN 2a).
    CompressedTensors,
}

impl ExpertSrc {
    /// The suffixes of one projection's three tensors: codes, block scales, global scale.
    pub fn suffixes(self) -> [&'static str; 3] {
        match self {
            ExpertSrc::ModelOpt => ["weight", "weight_scale", "weight_scale_2"],
            ExpertSrc::CompressedTensors => ["weight_packed", "weight_scale", "weight_global_scale"],
        }
    }

    /// The F32 the pack stores in `{e}.scale2` for a stored global scale `g`; the decode kernels multiply the
    /// accumulator by it. ModelOpt's `weight_scale_2` is stored as it is, bit for bit (even NaN payloads), so no
    /// requantisation or rounding enters. compressed-tensors' `weight_global_scale` divides, so its F32 reciprocal is
    /// stored (PACK-PLAN 2a).
    pub fn scale2(self, g: f32) -> f32 {
        match self {
            ExpertSrc::ModelOpt => g,
            ExpertSrc::CompressedTensors => 1.0 / g,
        }
    }
}

/// How one dense source tensor (an [N][K] weight) is stored. Decided per tensor: one checkpoint mixes them (RedHatAI
/// Qwen4 keeps the mixers BF16 and the attention and shared-expert weights FP8 per channel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseSrc {
    Bf16,
    /// E4M3 with a UE8M0 `{weight}_scale` [N][K/32] (nvidia/Qwen3.8-Flash-Next-FP4-Local).
    Mxfp8,
    /// E4M3 with a BF16 `{weight}_scale` [N][1], one scale per output row (RedHatAI Qwen4). Packed exactly: the FP8
    /// codes with block scales of 1 and the row scales applied by the kernels (PACK-PLAN 2b, option A).
    Fp8Channel,
}

/// Suffix of a per-channel FP8 entry's row scales ([`DenseSrc::Fp8Channel`]): `{entry}_rowscales`, f32, one per
/// strip row. Its presence in the manifest is what tells the engine to apply row scales for that entry.
pub const ROWSCALES_SUFFIX: &str = "_rowscales";
pub use dgx_moe::T8_RS_FLOATS;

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
/// Bytes of the packed draft head: DRAFT_ROWS / 32 slices x HIDDEN / 128 T4 tiles (20 for Qwen3.8) of 2304 bytes.
pub const DRAFT_HEAD_BYTES: u64 = (DRAFT_ROWS / 32 * (dgx_shapes::HIDDEN / 128) * 2304) as u64;
/// BF16 bytes of the staged draft rows.
pub const DRAFT_STAGE_BYTES: u64 = ((DRAFT_BASE + N_SPECIAL) * dgx_shapes::HIDDEN * 2) as u64;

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
#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// A per-channel FP8 piece ([`DenseSrc::Fp8Channel`]): the E4M3 codes of `rows` x `k`, unchanged, into the
    /// strip layout with block scales of 1 (`gemv_pack_fp8_codes`, Qwen4 builds only).
    Fp8Codes { w: usize, s: usize, k: usize, rows: usize, strip0: usize },
    /// A BF16 [rows][1] row-scale source widened to f32 (exact) at byte `at` of a `_rowscales` entry.
    RowScalesBf16 { entry: usize, at: u64 },
    /// One per-channel FP8 expert (gate, up, down E4M3 weights) into T8 slot `slot` of `entry`: the codes unchanged,
    /// every tile block scale 1 (`mtp_pack_expert` with BF16 ones as its block scales).
    T8Codes { entry: usize, slot: usize },
    /// `gemv_pack_fp8x2` of one BF16 piece into an FP8x2 entry of `strips`
    /// strips in all: the hi term at the start of `w` and `s`, the lo term at
    /// byte `packed_bytes(strips, k)` of `w` and float `scale_count(strips, k)` of `s`.
    Fp8x2 { w: usize, s: usize, k: usize, rows: usize, strip0: usize, strips: usize },
    /// BF16 rows into the BF16 strip layout of entry `w` (`gemv_pack_bf16`, [`DenseFormat::Bf16`]).
    Bf16 { w: usize, k: usize, rows: usize, strip0: usize },
    /// One expert's BF16 gate, up and down (sources 0..3) into T16 tiles at slot `slot` of `entry`
    /// (`moe_pack_bf16`, [`DenseFormat::Bf16`]).
    Shared16 { entry: usize, slot: usize },
    /// The sources concatenated, at byte `at` of the entry.
    Copy { entry: usize, at: u64 },
    /// An F32 source rounded to BF16 (nearest even) at byte `at` of a BF16 entry:
    /// norms the FP4-Local checkpoint stores in F32 where the kernels read BF16.
    CopyF32Bf16 { entry: usize, at: u64 },
    /// Routed experts `e0 .. e0 + n` (nine sources each: gate, up, down x codes, block scales, global scale, as
    /// [`ExpertSrc::suffixes`]); `slot0` is the first one's index within the entry. With
    /// [`ExpertSrc::CompressedTensors`] the stored scale2 is 1 / weight_global_scale.
    Experts { experts: usize, scale2: usize, slot0: usize, n: usize, src: ExpertSrc },
    /// One expert in the shared expert's FP8 T8 layout: gate, up, down (BF16 sources, possibly byte ranges of a
    /// fused tensor), 128 x 128 block scales from the values, into slot `slot` of `entry` (the shared expert
    /// is slot 0 of its own entry).
    Shared { entry: usize, slot: usize },
    /// The shared expert from MXFP8: gate, up, down, each weight then its scales.
    SharedMx { entry: usize },
    /// PLE key and value projections, tiled on the host as BF16: BF16 sources as they are, or (`fp8`) per-channel
    /// FP8 codes widened to BF16 exactly (the row scales are separate `RowScalesBf16` jobs).
    PleKv { entry: usize, fp8: bool },
    /// One MTP routed expert (gate, up, down weight, then their
    /// weight_scale_inv) into slot `slot` of the T8 entry.
    MtpExpert { entry: usize, slot: usize },
    /// lm_head rows for the draft head, copied to byte `at` of the staging buffer.
    DraftRows { at: u64 },
    /// As `DraftRows` for `rows` rows of an MXFP8 lm_head (nvidia/Qwen4-35B-A3B-FP4-Local): sources are the E4M3 rows
    /// and their UE8M0 scales, expanded exactly to BF16 (`mxfp8_to_bf16`) at byte `at` of the staging buffer.
    DraftRowsMx { at: u64, rows: usize },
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

    /// How dense weight `t` is stored; refuses any layout the packer does not know.
    fn dense_src(&self, t: &str) -> Result<DenseSrc> {
        let e = self.tensor(t)?;
        let bad = |m: String| Error::Tensor(t.into(), m);
        if e.shape.len() != 2 {
            return Err(bad(format!("expected an [N][K] weight, found {:?} {:?}", e.dtype, e.shape)));
        }
        let (n, k) = (e.shape[0], e.shape[1]);
        match format!("{:?}", e.dtype).as_str() {
            "BF16" => Ok(DenseSrc::Bf16),
            "F8_E4M3" => {
                let sn = format!("{t}_scale");
                let sc = self.tensor(&sn)?;
                let sd = format!("{:?}", sc.dtype);
                if k % 32 == 0 && sc.shape == [n, k / 32] && sd != "BF16" && sd != "F32" {
                    Ok(DenseSrc::Mxfp8)
                } else if sc.shape == [n, 1] && sd == "BF16" {
                    // Only Qwen4 builds' kernels take row scales (kernels/shapes.cuh DGX_RS_*); elsewhere the scales
                    // would be dropped.
                    if !dgx_shapes::IS_QWEN4 {
                        return Err(bad("FP8 per channel needs a Qwen4 build (DGX_MODEL=2): row scales".into()));
                    }
                    Ok(DenseSrc::Fp8Channel)
                } else {
                    Err(bad(format!(
                        "F8_E4M3 weight whose scale {sn} is {sd} {:?}: neither MXFP8 ([{n}][{}] UE8M0) nor FP8 per channel ([{n}][1] BF16)",
                        sc.shape,
                        k / 32
                    )))
                }
            }
            d => Err(bad(format!("dense weight of dtype {d}: expected BF16 or F8_E4M3"))),
        }
    }

    /// Row-scale jobs of one per-channel FP8 T8 expert: gate rows, up rows, down rows (BF16 [rows][1] each) at byte
    /// `at` of entry `rs` ([`T8_RS_FLOATS`] f32), the order moe_experts reads them in (moe.cu MOE_RS_STRIDE).
    fn t8_rowscales(&mut self, rs: usize, at: u64, gate: &str, up: &str, down: &str) -> Result<()> {
        let mut o = at;
        for (t, n) in [(gate, dgx_moe::INTER), (up, dgx_moe::INTER), (down, dgx_moe::HIDDEN)] {
            let sc = self.tensor(&format!("{t}_scale"))?;
            if sc.shape != [n, 1] {
                return Err(Error::Tensor(sc.name.clone(), format!("expected [{n}][1] BF16 row scales, found {:?}", sc.shape)));
            }
            self.jobs.push(Job { srcs: vec![Src { tensor: format!("{t}_scale"), start: 0, len: (n * 2) as u64 }], work: Work::RowScalesBf16 { entry: rs, at: o } });
            o += (n * 4) as u64;
        }
        Ok(())
    }

    /// How the routed experts under prefix `p` are stored, read from expert `x`.
    fn expert_src(&self, p: &str, x: usize) -> Result<ExpertSrc> {
        let q = format!("{p}experts.{x}.gate_proj.");
        let has = |s: &str| self.index.get(&format!("{q}{s}")).is_some();
        let codes_u8 = |s: &str| self.index.get(&format!("{q}{s}")).is_some_and(|e| format!("{:?}", e.dtype) == "U8");
        if codes_u8("weight") && has("weight_scale") && has("weight_scale_2") && !has("weight_packed") {
            Ok(ExpertSrc::ModelOpt)
        } else if codes_u8("weight_packed") && has("weight_scale") && has("weight_global_scale") && !has("weight") {
            Ok(ExpertSrc::CompressedTensors)
        } else {
            Err(Error::Tensor(format!("{q}*"), "routed expert is neither ModelOpt NVFP4 nor compressed-tensors NVFP4".into()))
        }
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

    /// [`Self::fp8`], or with `x2` the FP8x2 layout (BF16 sources only); in a [`DenseFormat::Bf16`] pack, the BF16
    /// strip layout for every target entry (BF16 sources only; `mtp.` entries stay FP8).
    fn fp8_terms(&mut self, name: &str, tensors: &[String], x2: bool) -> Result<()> {
        let bf = self.dense == DenseFormat::Bf16 && !name.starts_with("mtp.");
        let terms: u64 = if x2 || bf { 2 } else { 1 };
        let mut rows = Vec::new();
        let mut srcs = Vec::new();
        let mut k = 0;
        for t in tensors {
            let src = self.dense_src(t)?;
            if bf && src != DenseSrc::Bf16 {
                return Err(Error::Tensor(t.clone(), format!("bf16 dense needs BF16 dense weights; this checkpoint stores {name} as {src:?}")));
            }
            if x2 && src != DenseSrc::Bf16 {
                // The MXFP8 wording is v1's, word for word (tests/plan_x2.rs checks for "MXFP8").
                let stored = match src {
                    DenseSrc::Mxfp8 => "in MXFP8",
                    _ => "as FP8 with one scale per output channel",
                };
                return Err(Error::Tensor(
                    t.clone(),
                    format!(
                        "BF16 dense (FP8x2) needs BF16 dense weights; this checkpoint stores them {stored}, \
                         which the FP8 pack already holds exactly (use nvidia/Qwen3.8-Flash-Next-NVFP4)"
                    ),
                ));
            }
            // Row scales cover a whole entry, so an entry is either all per-channel FP8 or none of it.
            if srcs.first().is_some_and(|&s0: &DenseSrc| (s0 == DenseSrc::Fp8Channel) != (src == DenseSrc::Fp8Channel)) {
                return Err(Error::Tensor(t.clone(), format!("{name} mixes FP8 per-channel and other dense formats")));
            }
            let e = self.tensor(t)?;
            if k != 0 && e.shape[1] != k {
                return Err(Error::Tensor(t.clone(), format!("K {} differs from {k}", e.shape[1])));
            }
            k = e.shape[1];
            rows.push(e.shape[0]);
            srcs.push(src);
        }
        let first = dense::segment_strips(&rows);
        let strips = first.last().unwrap() + dense::strips(*rows.last().unwrap());
        let w = self.m.add(name, Region::Dense, terms * dense::packed_bytes(strips, k) as u64);
        // Bf16: the scales entry keeps the FP8 size (unread) so every entry keeps its name and shape.
        let s = self.m.add(format!("{name}_scales"), Region::Dense, if bf { 1 } else { terms } * (dense::scale_count(strips, k) * 4) as u64);
        // Per-channel FP8: one f32 scale per strip row (padding rows stay 0), applied by the kernels after the
        // block-scaled sums (block scales are 1).
        let rs = (srcs[0] == DenseSrc::Fp8Channel)
            .then(|| self.m.add(format!("{name}{ROWSCALES_SUFFIX}"), Region::Dense, (strips * dense::STRIP_ROWS * 4) as u64));
        for (i, t) in tensors.iter().enumerate() {
            if let Some(rs) = rs {
                // BF16 [rows][1] -> f32 at the segment's first strip row: exact.
                let n = rows[i];
                self.jobs.push(Job {
                    srcs: vec![Src { tensor: format!("{t}_scale"), start: 0, len: (n * 2) as u64 }],
                    work: Work::RowScalesBf16 { entry: rs, at: (first[i] * dense::STRIP_ROWS * 4) as u64 },
                });
            }
            for r0 in (0..rows[i]).step_by(FP8_PIECE_ROWS) {
                let r1 = (r0 + FP8_PIECE_ROWS).min(rows[i]);
                let strip0 = first[i] + r0 / 8;
                if srcs[i] == DenseSrc::Fp8Channel {
                    let src = Src { tensor: t.clone(), start: (r0 * k) as u64, len: ((r1 - r0) * k) as u64 };
                    self.jobs.push(Job { srcs: vec![src], work: Work::Fp8Codes { w, s, k, rows: r1 - r0, strip0 } });
                    continue;
                }
                let mx = srcs[i] == DenseSrc::Mxfp8;
                if bf {
                    let src = Src { tensor: t.clone(), start: (r0 * k * 2) as u64, len: ((r1 - r0) * k * 2) as u64 };
                    self.jobs.push(Job { srcs: vec![src], work: Work::Bf16 { w, k, rows: r1 - r0, strip0 } });
                } else if x2 {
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
        // Copied entries are read as BF16 (or their stored type); 1-byte FP8 codes would be misread silently.
        for t in tensors {
            let d = format!("{:?}", self.tensor(t)?.dtype);
            if d.starts_with("F8") {
                return Err(Error::Tensor(t.clone(), format!("{name}: a copied entry cannot hold {d} codes (no dequantizing copy)")));
            }
        }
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

    /// Refuses per-channel FP8 for weights whose kernels take no row scales (`what` names the consumer): packing
    /// them would drop the scales silently. The S5 row-scale path covers gemv_in, gemv_proj_out, the prefill GEMMs
    /// and the T8 expert kernels only.
    fn no_row_scales(&self, what: &str, tensors: &[String]) -> Result<()> {
        for t in tensors {
            if self.dense_src(t)? == DenseSrc::Fp8Channel {
                return Err(Error::Tensor(t.clone(), format!("per-channel FP8 {what}: its kernels take no row scales")));
            }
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
        let up = [format!("{prefix}input_mix_weight_up.weight")];
        // hc_pre and pf_hc_* are row-scale free.
        self.no_row_scales("hyper-connection mixer", &down)?;
        self.no_row_scales("hyper-connection mixer", &up)?;
        self.dense(&format!("{name}.down"), &down, target)?;
        self.dense(&format!("{name}.up"), &up, target)
    }

    /// Router, routed NVFP4 experts and shared expert of target layer `l`.
    fn moe(&mut self, l: usize, experts: &std::ops::Range<usize>) -> Result<()> {
        let p = format!("{LM}layers.{l}.mlp.");
        let e = format!("L{l}.moe");
        self.router_shared(&e, &p)?;
        self.nvfp4_experts(&e, &p, Region::Experts, experts)
    }

    /// `{e}.experts` (T4 tiles in `region`) and `{e}.scale2` from the NVFP4 experts under prefix `p`.
    ///
    /// **Lossless for ModelOpt (nvidia/Qwen4-35B-NVFP4; the same path as Qwen3.8).** `moe_pack_nvfp4` only moves
    /// bits: each FP4 code nibble goes to its T4 tile position (kernels/moe.cu, `P[8]` nibble permutation), each E4M3
    /// block scale byte (one per 16 inputs) to the tile's scale rows. `Work::Experts` stores `weight_scale_2`'s F32
    /// bits unchanged in `{e}.scale2`, and the decode kernels multiply the accumulator by it (moe.cu
    /// `acc * sg`, `acc * sd`), as ModelOpt defines the global scale. compressed-tensors' `weight_global_scale` is the
    /// reciprocal and is divided in ([`ExpertSrc::CompressedTensors`]). Nothing is requantised.
    /// `tests/plan_nvidia.rs::t4_pack_is_lossless` checks the tile layout bit for bit on the CPU.
    ///
    /// `input_scale` (ModelOpt, per expert and projection) is not packed here. `dgx_moe::input_scales` reads expert
    /// 0's `gate_proj.input_scale` and `down_proj.input_scale` as the layer's two activation scales. Only W4A4
    /// prefill uses them: `moe_pf_row_scale` (kernels/moe_prefill.cu) takes `in_r = max(input_scale, amax_r / 2688)`
    /// per row. W4A16 prefill (the Qwen4 default) and decode ignore them. Expert 0's value stands for the layer only
    /// if every expert has the same one: `examples/input_scale_check.rs` reports it for a checkpoint.
    fn nvfp4_experts(&mut self, e: &str, p: &str, region: Region, experts: &std::ops::Range<usize>) -> Result<()> {
        let n = experts.len();
        let src = self.expert_src(p, experts.start)?;
        let ex = self.m.add(format!("{e}.experts"), region, (n * dgx_moe::EXPERT_BYTES) as u64);
        let s2 = self.m.add(format!("{e}.scale2"), Region::Dense, (n * 3 * 4) as u64);
        let mut x0 = experts.start;
        while x0 < experts.end {
            let cnt = EXPERTS_PER_JOB.min(experts.end - x0);
            let mut srcs = Vec::with_capacity(9 * cnt);
            for x in x0..x0 + cnt {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    for suffix in src.suffixes() {
                        srcs.push(self.whole(&format!("{p}experts.{x}.{proj}.{suffix}"))?);
                    }
                    // The global scale is one F32; the kernels read the codes and block scales unchanged.
                    let g = self.tensor(&format!("{p}experts.{x}.{proj}.{}", src.suffixes()[2]))?;
                    if format!("{:?}", g.dtype) != "F32" || g.bytes != 4 {
                        return Err(Error::Tensor(g.name.clone(), format!("expected one F32, found {:?} {:?}", g.dtype, g.shape)));
                    }
                }
            }
            self.jobs.push(Job { srcs, work: Work::Experts { experts: ex, scale2: s2, slot0: x0 - experts.start, n: cnt, src } });
            x0 += cnt;
        }
        Ok(())
    }

    /// `{e}.router` (BF16: `gate` then `shared_expert_gate`) and `{e}.shared` (moe_pack_fp8).
    fn router_shared(&mut self, e: &str, p: &str) -> Result<()> {
        self.copy(&format!("{e}.router"), Region::Dense, &[format!("{p}gate.weight"), format!("{p}shared_expert_gate.weight")])?;
        let bf = self.dense == DenseFormat::Bf16;
        let bytes = if bf { dgx_moe::SHARED16_BYTES } else { dgx_moe::SHARED_BYTES };
        let shared = self.m.add(format!("{e}.shared"), Region::Dense, bytes as u64);
        let w = |proj: &str| format!("{p}shared_expert.{proj}.weight");
        let src = self.dense_src(&w("gate_proj"))?;
        for proj in ["up_proj", "down_proj"] {
            if self.dense_src(&w(proj))? != src {
                return Err(Error::Tensor(w(proj), format!("shared expert projections differ in format from gate_proj ({src:?})")));
            }
        }
        if bf && src != DenseSrc::Bf16 {
            return Err(Error::Tensor(w("gate_proj"), format!("bf16 dense needs a BF16 shared expert; this checkpoint stores it as {src:?}")));
        }
        if bf {
            // T16 tiles of the BF16 values (moe_pack_bf16), read by moe_experts_w16 / moe_experts_t16.
            let srcs = ["gate_proj", "up_proj", "down_proj"].iter().map(|proj| self.whole(&w(proj))).collect::<Result<Vec<_>>>()?;
            self.jobs.push(Job { srcs, work: Work::Shared16 { entry: shared, slot: 0 } });
        } else if src == DenseSrc::Fp8Channel {
            // T8 tiles of the unchanged codes with block scales 1 (`mtp_pack_expert` on a buffer of BF16 ones), and
            // the row scales in `{e}.shared_rowscales` (gate rows, up rows, down rows), applied by moe_experts.
            let srcs = ["gate_proj", "up_proj", "down_proj"].iter().map(|proj| self.whole(&w(proj))).collect::<Result<Vec<_>>>()?;
            self.jobs.push(Job { srcs, work: Work::T8Codes { entry: shared, slot: 0 } });
            let rs = self.m.add(format!("{e}.shared{ROWSCALES_SUFFIX}"), Region::Dense, (T8_RS_FLOATS * 4) as u64);
            self.t8_rowscales(rs, 0, &w("gate_proj"), &w("up_proj"), &w("down_proj"))?;
        } else if src == DenseSrc::Mxfp8 {
            let mut srcs = Vec::with_capacity(6);
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                srcs.push(self.whole(&w(proj))?);
                srcs.push(self.whole(&format!("{}_scale", w(proj)))?);
            }
            self.jobs.push(Job { srcs, work: Work::SharedMx { entry: shared } });
        } else {
            let srcs = ["gate_proj", "up_proj", "down_proj"].iter().map(|proj| self.whole(&w(proj))).collect::<Result<Vec<_>>>()?;
            self.jobs.push(Job { srcs, work: Work::Shared { entry: shared, slot: 0 } });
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
        // NVFP4 MTP experts (FP4-Local) pack as the target layers' T4 tiles; FP8 with 128 x 128 block scales
        // (`weight_scale_inv`, nvidia Qwen3.8 NVFP4) as the shared expert's T8 layout. FP8 per channel (RedHatAI
        // Qwen4: `weight_scale` [N][1]) as T8 codes with block scales 1 plus row scales; anything else is refused.
        if self.index.get(&format!("{p}mlp.experts.gate_up_proj")).is_some() {
            return self.mtp_fused_bf16_experts(p, experts).and_then(|()| self.draft_head());
        }
        let q = format!("{p}mlp.experts.{}.gate_proj.", experts.start);
        let dtype = format!("{:?}", self.tensor(&format!("{q}weight")).or_else(|_| self.tensor(&format!("{q}weight_packed")))?.dtype);
        if self.dense == DenseFormat::Bf16 && dtype != "U8" {
            // The T16 MTP experts come only from fused BF16 tensors; FP8 ones would stay T8 beside a bf16 dispatch.
            return Err(Error::Tensor(format!("{q}weight"), format!("bf16 dense: MTP routed experts must be fused BF16 or NVFP4, not {dtype}")));
        }
        if dtype == "U8" {
            self.nvfp4_experts("mtp.L0.moe", &format!("{p}mlp."), Region::MtpExperts, experts)?;
        } else if dtype == "F8_E4M3" && self.index.get(&format!("{q}weight_scale_inv")).is_some() {
            self.mtp_fp8_experts(p, experts)?;
        } else if self.dense_src(&format!("{q}weight"))? == DenseSrc::Fp8Channel {
            // T8 tiles of the unchanged codes, block scales 1; row scales per expert in `{entry}_rowscales`.
            let entry = self.m.add("mtp.L0.moe.experts", Region::MtpExperts, (experts.len() * dgx_moe::SHARED_BYTES) as u64);
            let rs = self.m.add(format!("mtp.L0.moe.experts{ROWSCALES_SUFFIX}"), Region::Dense, (experts.len() * T8_RS_FLOATS * 4) as u64);
            for x in experts.clone() {
                let w = |proj: &str| format!("{p}mlp.experts.{x}.{proj}.weight");
                for proj in ["up_proj", "down_proj"] {
                    if self.dense_src(&w(proj))? != DenseSrc::Fp8Channel {
                        return Err(Error::Tensor(w(proj), "MTP expert projections differ in format from gate_proj".into()));
                    }
                }
                let srcs = ["gate_proj", "up_proj", "down_proj"].iter().map(|proj| self.whole(&w(proj))).collect::<Result<Vec<_>>>()?;
                let slot = x - experts.start;
                self.jobs.push(Job { srcs, work: Work::T8Codes { entry, slot } });
                self.t8_rowscales(rs, (slot * T8_RS_FLOATS * 4) as u64, &w("gate_proj"), &w("up_proj"), &w("down_proj"))?;
            }
        } else {
            return Err(Error::Tensor(format!("{q}weight"), format!("MTP routed expert of unsupported format ({dtype})")));
        }
        self.draft_head()
    }

    /// The MTP layer's routed experts from fused BF16 tensors (nvidia/Qwen4-35B-NVFP4): `experts.gate_up_proj`
    /// [E][2 x INTER][HIDDEN] (per expert: the INTER gate rows, then the INTER up rows; HF layout, the split of
    /// a generator not distributed with this release) and `experts.down_proj` [E][HIDDEN][INTER]. Each expert is three byte
    /// ranges of those tensors, packed exactly as the shared expert is ([`Work::Shared`]: FP8 T8 tiles, block scales
    /// from the values) into slot `x - experts.start` of `mtp.L0.moe.experts`. No row scales and no scale2: the
    /// kernels take a null pointer for both (the MTP head's `experts_scale2` and `experts_rs` are 0).
    fn mtp_fused_bf16_experts(&mut self, p: &str, experts: &std::ops::Range<usize>) -> Result<()> {
        let (gu_name, dn_name) = (format!("{p}mlp.experts.gate_up_proj"), format!("{p}mlp.experts.down_proj"));
        let (inter, hidden) = (dgx_moe::INTER, dgx_moe::HIDDEN);
        for (name, rows, cols) in [(&gu_name, 2 * inter, hidden), (&dn_name, hidden, inter)] {
            let e = self.tensor(name)?;
            let d = format!("{:?}", e.dtype);
            if d != "BF16" || e.shape.len() != 3 || e.shape[1..] != [rows, cols] || e.shape[0] < experts.end {
                return Err(Error::Tensor(
                    name.clone(),
                    format!("fused MTP experts: expected BF16 [>= {}][{rows}][{cols}], found {d} {:?}", experts.end, e.shape),
                ));
            }
        }
        // Bf16: T16 tiles of the BF16 values (moe_pack_bf16), read by moe_experts_t16.
        let bf = self.dense == DenseFormat::Bf16;
        let per = if bf { dgx_moe::SHARED16_BYTES } else { dgx_moe::SHARED_BYTES };
        let entry = self.m.add("mtp.L0.moe.experts", Region::MtpExperts, (experts.len() * per) as u64);
        let (part, gu, dn) = ((inter * hidden * 2) as u64, (2 * inter * hidden * 2) as u64, (hidden * inter * 2) as u64);
        for x in experts.clone() {
            let (g0, d0) = (x as u64 * gu, x as u64 * dn);
            let srcs = vec![
                Src { tensor: gu_name.clone(), start: g0, len: part },
                Src { tensor: gu_name.clone(), start: g0 + part, len: part },
                Src { tensor: dn_name.clone(), start: d0, len: dn },
            ];
            let slot = x - experts.start;
            let work = if bf { Work::Shared16 { entry, slot } } else { Work::Shared { entry, slot } };
            self.jobs.push(Job { srcs, work });
        }
        Ok(())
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
        let row = dgx_shapes::HIDDEN * 2;
        let src = self.dense_src("lm_head.weight")?;
        if src == DenseSrc::Fp8Channel {
            return Err(Error::Tensor("lm_head.weight".into(), "per-channel FP8 lm_head: the draft head has no pack path for it".into()));
        }
        for (first, n, at0) in [(0, DRAFT_BASE, 0u64), (SPECIAL0, N_SPECIAL, (DRAFT_BASE * row) as u64)] {
            if src == DenseSrc::Mxfp8 {
                let k = dgx_shapes::HIDDEN;
                for r0 in (0..n).step_by(FP8_PIECE_ROWS) {
                    let rows = FP8_PIECE_ROWS.min(n - r0);
                    let f = first + r0;
                    let srcs = vec![
                        Src { tensor: "lm_head.weight".into(), start: (f * k) as u64, len: (rows * k) as u64 },
                        Src { tensor: "lm_head.weight_scale".into(), start: (f * k / 32) as u64, len: (rows * k / 32) as u64 },
                    ];
                    self.jobs.push(Job { srcs, work: Work::DraftRowsMx { at: at0 + (r0 * row) as u64, rows } });
                }
                continue;
            }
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
    if dense == DenseFormat::Bf16 {
        b.m.add(DENSE_BF16_MARKER, Region::Dense, 4);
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
            // PleKv tiles BF16 weights. Per-channel FP8 (RedHatAI Qwen4): the E4M3 codes widened to BF16 (exact),
            // tiled the same way, and the row scales in `L{l}.ple.kv_rowscales` ([key rows; value rows] f32), applied
            // by ple_kv / ple_pf_kv. Anything else (MXFP8, mixed formats) is refused.
            let (kt, vt) = (format!("{q}key_proj.weight"), format!("{q}value_proj.weight"));
            let src = b.dense_src(&kt)?;
            if b.dense_src(&vt)? != src || !matches!(src, DenseSrc::Bf16 | DenseSrc::Fp8Channel) {
                return Err(Error::Tensor(vt, format!("PLE key/value: only both BF16 or both FP8 per channel have a pack path (key {src:?})")));
            }
            let fp8 = src == DenseSrc::Fp8Channel;
            let srcs = vec![b.whole(&kt)?, b.whole(&vt)?];
            // BF16 tiles: 2 bytes a weight, from 1-byte FP8 codes or 2-byte BF16 sources.
            let bytes = srcs.iter().map(|s| s.len).sum::<u64>() * if fp8 { 2 } else { 1 };
            let entry = b.m.add(format!("L{l}.ple.kv"), Region::Dense, bytes);
            b.jobs.push(Job { srcs, work: Work::PleKv { entry, fp8 } });
            if fp8 {
                let (nk, nv) = (b.tensor(&kt)?.shape[0], b.tensor(&vt)?.shape[0]);
                let rs = b.m.add(format!("L{l}.ple.kv{ROWSCALES_SUFFIX}"), Region::Dense, ((nk + nv) * 4) as u64);
                for (t, n, at) in [(&kt, nk, 0), (&vt, nv, nk * 4)] {
                    let srcs = vec![Src { tensor: format!("{t}_scale"), start: 0, len: (n * 2) as u64 }];
                    b.jobs.push(Job { srcs, work: Work::RowScalesBf16 { entry: rs, at: at as u64 } });
                }
            }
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
        // gemv_lm_head is row-scale free.
        b.no_row_scales("lm_head", &["lm_head.weight".to_string()])?;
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
