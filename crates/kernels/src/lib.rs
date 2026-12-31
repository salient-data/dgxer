//! The engine's CUDA kernels, compiled by `build.rs` into sm_121a fatbins
//! and embedded in the binary: one for Qwen3.8, two for Qwen4, one for Muse Glimmer ([`MODULES`]). Load the one for the context
//! ([`module_for`]) with `cuModuleLoadData` and resolve kernels by the `extern "C"` names in [`names`].

#[cfg(dgx_muse)]
pub mod muse;
pub mod qsa_union_ref;

#[repr(C, align(64))]
struct Aligned<T: ?Sized>(T);

/// The kernels compiled for contexts up to [`max_ctx`](Self::max_ctx) tokens, with every size of theirs that depends on
/// that limit. Code that launches such a kernel takes the size from the record of the module it loaded ([`module_of`]):
/// `dgx_shapes::MAX_CTX` is only the longest context the build serves.
pub struct KernelModule {
    /// The longest context these kernels serve (MAX_CTX in their build).
    pub max_ctx: usize,
    /// Dynamic shared memory of `qsa_attend_kv8*` and `qsa_attend_kv16*`; set like [`GDN_STEP_SMEM`].
    pub attend_kv8_smem: u32,
    pub attend_kv16_smem: u32,
    /// Dynamic shared memory of `qsa_pf_topk_sb` (SB_SMEM in qsa_prefill.cu): SB_CAP 2816 u64 candidate slots, the
    /// SB_WORDS = MAX_CTX / 4 / 32 mask words, 260 histogram ints, 8 warp ints and 64 bytes.
    pub pf_topk_sb_smem: u32,
    /// Whether the prefill selects blocks with `qsa_pf_topk_sb` unless `DGX_PF_TOPK` says otherwise. Both selectors write
    /// the same masks. The one-pass one is the default only where a measurement of whole prompts showed it faster.
    pub pf_topk_sb: bool,
    /// Whether the module holds the union's test kernels (`qsa_union_test`, `qsa_union_bitmap_test`,
    /// `qsa_union_bitmap_1m_test`): only with the 32-bit attend (qsa.cu, DGX_QSA_U16_IDS).
    pub union_tests: bool,
    image: &'static Aligned<[u8]>,
}

impl KernelModule {
    const fn new(max_ctx: usize, image: &'static Aligned<[u8]>) -> Self {
        let m = Self {
            max_ctx,
            attend_kv8_smem: qsa_attend_smem(1, max_ctx) as u32,
            attend_kv16_smem: qsa_attend_smem(2, max_ctx) as u32,
            pf_topk_sb_smem: (2816 * 8 + (max_ctx / 4 / 32) * 4 + 260 * 4 + 8 * 4 + 64) as u32,
            pf_topk_sb: !dgx_shapes::IS_MUSE,
            union_tests: !dgx_shapes::IS_MUSE && max_ctx > U16_IDS_CTX,
            image,
        };
        assert!(
            m.attend_kv8_smem <= SMEM_OPTIN && m.attend_kv16_smem <= SMEM_OPTIN && m.pf_topk_sb_smem <= SMEM_OPTIN,
            "a dynamic shared memory size above the per-block opt-in limit"
        );
        m
    }

    /// The fatbin image, 64-byte aligned as `cuModuleLoadData` expects.
    pub fn image(&self) -> &'static [u8] {
        &self.image.0
    }

    /// What the server logs and `/health` names.
    pub fn describe(&self) -> String {
        format!("{} up to {} tokens", dgx_shapes::MODEL, self.max_ctx)
    }

    /// Whether an engine with a context of `max_ctx` tokens can run on this module, where `has_union_test` says whether
    /// the module the driver loaded holds `qsa_union_test`. The kernels and their sizes come in pairs, and a kernel
    /// launched with the other module's sizes would write past its shared memory: so an engine checks this at start.
    pub fn check(&self, max_ctx: usize, has_union_test: bool) -> Result<(), String> {
        if has_union_test != self.union_tests {
            return Err(format!("the loaded kernels are not the ones for {} (their sizes would be wrong)", self.describe()));
        }
        if max_ctx > self.max_ctx {
            return Err(format!("max_ctx {max_ctx} is above what the loaded kernels serve ({})", self.describe()));
        }
        Ok(())
    }
}

include!(concat!(env!("OUT_DIR"), "/modules.rs"));

/// The module with the longest context: every kernel this build has, tests included.
pub static CEILING: &KernelModule = MODULES.last().unwrap();
/// [`CEILING`]'s image, for the packer and the benchmarks. Tests load [`under_test`].
pub static FATBIN: &[u8] = &CEILING.image.0;

/// The module that a test of the kernels loads, and whose sizes it takes: [`CEILING`], or the one that `DGX_TEST_CONTEXT`
/// names by its context. A default server runs a shorter one than [`CEILING`], so the release tests run on both. Says on
/// stderr which one it is; the script that runs the tests looks for that line.
pub fn under_test() -> &'static KernelModule {
    static M: std::sync::OnceLock<&KernelModule> = std::sync::OnceLock::new();
    M.get_or_init(|| {
        let m = match std::env::var("DGX_TEST_CONTEXT") {
            Err(std::env::VarError::NotPresent) => CEILING,
            v => v.ok().and_then(|v| by_context(&v)).expect("DGX_TEST_CONTEXT: the context of one of this build's modules"),
        };
        eprintln!("dgx-kernels: the tests load {}", m.describe());
        m
    })
}

/// The module whose longest context is exactly `v` tokens.
fn by_context(v: &str) -> Option<&'static KernelModule> {
    let n: usize = v.parse().ok()?;
    MODULES.iter().find(|m| m.max_ctx == n)
}

/// The module for a context of `max_ctx` tokens: the shortest that serves it. None above `dgx_shapes::MAX_CTX`.
pub fn module_for(max_ctx: usize) -> Option<&'static KernelModule> {
    MODULES.iter().find(|m| max_ctx <= m.max_ctx)
}

/// The record of the module loaded from the image at address `image` (`dgx_gpu::Module::image`). None: the image is none
/// of this build's.
pub fn module_of(image: usize) -> Option<&'static KernelModule> {
    MODULES.iter().find(|m| m.image.0.as_ptr() as usize == image)
}

/// The record of a loaded module for an engine with a context of `max_ctx` tokens: [`module_of`] its image's address,
/// then [`KernelModule::check`] against the module the driver holds (`has_union_test`).
pub fn loaded(image: usize, has_union_test: bool, max_ctx: usize) -> Result<&'static KernelModule, String> {
    let m = module_of(image).ok_or("the loaded kernels are not one of this build's modules")?;
    m.check(max_ctx, has_union_test)?;
    Ok(m)
}

/// The longest context the attend with 16-bit block ids serves: 65,536 blocks of 4 tokens (qsa.cu, DGX_QSA_U16_IDS).
const U16_IDS_CTX: usize = 262_144;

/// Dynamic shared memory of `gdn_step`, above the 48 KB default: set it with
/// `Function::set_max_dynamic_shared_mem` once after loading.
pub const GDN_STEP_SMEM: u32 = 74752;
/// Dynamic shared memory of the QSA prefill kernels (qsa_prefill.cu: SC_SMEM, AttLayout<KV>::SMEM).
pub const QSA_PF_SCORE_SMEM: u32 = 52224;

/// `AttLayout<KV>::SMEM` of qsa_prefill.cu for `rows` query rows per CTA (AttCfg::ROWS) and `esz` bytes per KV
/// element: Q_BYTES + K_BYTES + V_BYTES + 4096, with Q_BYTES = rows * GROUP * (HEAD_DIM + 8) * 2,
/// K_BYTES = 64 * (HEAD_DIM * esz + 16) and V_BYTES = HEAD_DIM * (64 * esz + 16).
const fn qsa_pf_attend_smem(rows: usize, esz: usize) -> usize {
    let hd = dgx_shapes::HEAD_DIM;
    rows * dgx_shapes::GROUP * (hd + 8) * 2 + 64 * (hd * esz + 16) + hd * (64 * esz + 16) + 1024 * 4
}
/// FP8 KV (ROWS 8, 1 byte): Qwen3.8 50688 + 17408 + 20480 + 4096 = 92672; Qwen4 33792 + 17408 + 20480 + 4096 = 75776.
pub const QSA_PF_ATTEND_KV8_SMEM: u32 = qsa_pf_attend_smem(dgx_shapes::T_QSA_PF_ROWS_KV8, 1) as u32;
/// BF16 KV (ROWS 4, 2 bytes): Qwen3.8 25344 + 33792 + 36864 + 4096 = 100096; Qwen4 16896 + 33792 + 36864 + 4096 = 91648.
pub const QSA_PF_ATTEND_KV16_SMEM: u32 = qsa_pf_attend_smem(dgx_shapes::T_QSA_PF_ROWS_KV16, 2) as u32;
const _: () = assert!(dgx_shapes::IS_MUSE || QSA_PF_ATTEND_KV8_SMEM == if dgx_shapes::IS_QWEN4 { 75776 } else { 92672 }, "qsa_pf_attend (fp8) shared memory mirror");
const _: () = assert!(dgx_shapes::IS_MUSE || QSA_PF_ATTEND_KV16_SMEM == if dgx_shapes::IS_QWEN4 { 91648 } else { 100096 }, "qsa_pf_attend (bf16) shared memory mirror");
/// Dynamic shared memory of `ple_pf_kv` (ple_pf::SMEM in ple_prefill.cu).
pub const PLE_PF_KV_SMEM: u32 = 67584;
/// Dynamic shared memory of `gdn_chunk_fwd` (SMEM in gdn_chunk.cu).
pub const GDN_CHUNK_SMEM: u32 = 89856;
/// `AttendSmem<KV>::BYTES` of qsa.cu for `kv_bytes` bytes per KV element (1: FP8, BATCH 192, 3 stages; 2: BF16,
/// BATCH 96, 2 stages), field by field: the staged K | V tokens, the P and ALPHA tables (LMT m-tiles of 16 rows,
/// P_STRIDE 40), the ATT_ROWS x 512 selected block ids, and the per-batch tables. The ids are u32 and the union's
/// bitmap lives in the staging ring (see [`qsa_union_ref`]), except in kernels for `max_ctx` up to [`U16_IDS_CTX`]
/// tokens, whose attend has u16 ids and a bitmap of max_ctx / 4 / 32 words after them (qsa_attend_u16.cuh).
/// Bytes for FP8 and BF16: Qwen3.8 (LMT 7, u16 ids) 90140 and 99820; Qwen4 (LMT 5) 87452 and 97132 with u16 ids, 88476
/// and 98156 with u32 ids.
const fn qsa_attend_smem(kv_bytes: usize, max_ctx: usize) -> usize {
    let (batch, stages) = if kv_bytes == 1 { (192, 3) } else { (96, 2) };
    let rowb = 2 * dgx_shapes::HEAD_DIM * kv_bytes + 16;
    let lmt = QSA_QROWS.div_ceil(16);
    let p = stages * 32 * rowb;
    let alpha = p + lmt * 16 * 40 * 2;
    let sel = alpha + lmt * 16 * 4;
    let ublk = if max_ctx <= U16_IDS_CTX {
        sel + QSA_ATTEND_ROWS * 512 * 2 + max_ctx / 4 / 32 * 4
    } else {
        sel + QSA_ATTEND_ROWS * 512 * 4
    };
    let off = ublk + batch * 4;
    let tmask = off + batch * 4 * 8;
    let tm = tmask + batch * 4 * 2;
    let key = tm + batch * 4 * 2;
    let order = key + batch * 4;
    let cmask = order + batch * 4;
    let page = cmask + batch * 4 / 32 * 4;
    let rows = page + batch * 4;
    let warp = rows + 3 * QSA_ATTEND_ROWS * 4;
    warp + 33 * 4 + 12
}
const _: () = assert!(qsa_union_ref::ATT_ROWS == QSA_ATTEND_ROWS, "the union model's rows are the attend's");
/// The ring (the staged K | V tokens, the first region of the attend's shared memory) holds the union's bitmap and
/// split tables between the Q fragment loads and the first batch: FP8 3 x 32 x 528 = 50688, BF16 2 x 32 x 1040 = 66560.
const _: () = assert!(dgx_shapes::IS_MUSE || 3 * 32 * (2 * dgx_shapes::HEAD_DIM + 16) >= qsa_union_ref::UNION_RING_BYTES
    && 2 * 32 * (4 * dgx_shapes::HEAD_DIM + 16) >= qsa_union_ref::UNION_RING_BYTES, "the union fits the idle ring");
/// Dynamic shared memory of `qsa_union_test`: the ids, the union's ring bytes, the row constants and the scan.
pub const QSA_UNION_TEST_SMEM: u32 = (qsa_union_ref::ATT_ROWS * 512 * 4 + qsa_union_ref::UNION_RING_BYTES + 240) as u32;
/// Dynamic shared memory of `qsa_union_bitmap_test`: the ids (in the earlier harness's ATT_ROWS x 512 + 16 slots), the
/// MAX_CTX / 4 / 32 word bitmap, two 256-entry batch tables, the row constants and the scan.
pub const QSA_UNION_BITMAP_TEST_SMEM: u32 = ((qsa_union_ref::ATT_ROWS * 512 + 16) * 4 + dgx_shapes::MAX_CTX / 4 / 32 * 4 + 2288) as u32;
/// Dynamic shared memory of `qsa_union_bitmap_1m_test`: the ids, the 1M-token bitmap, the batch tables, the row
/// constants and the scan.
pub const QSA_UNION_BITMAP_1M_TEST_SMEM: u32 = (qsa_union_ref::ATT_ROWS * 512 * 4 + qsa_union_ref::UNION_MAP_WORDS * 4 + 2288) as u32;
/// GB10's per-block opt-in shared memory (CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN; `pf_gemm_*` sets
/// exactly this much). A kernel's static shared memory counts against it too. tests/smem_fit.rs adds it on the CPU
/// from `cuobjdump -res-usage` for every kernel of [`raised_smem`]; tests/smem_limits.rs reads both from the device
/// and is the authority (gs_live's static list put qsa_attend_kv16_gs over on Qwen3.8). These asserts catch a
/// dynamic size that cannot fit at all.
pub const SMEM_OPTIN: u32 = 101_376;
const _: () = assert!(
    GDN_STEP_SMEM <= SMEM_OPTIN
        && GDN_CHUNK_SMEM <= SMEM_OPTIN && QSA_PF_SCORE_SMEM <= SMEM_OPTIN && QSA_PF_ATTEND_KV8_SMEM <= SMEM_OPTIN
        && QSA_PF_ATTEND_KV16_SMEM <= SMEM_OPTIN && PLE_PF_KV_SMEM <= SMEM_OPTIN
        && QSA_SELECT_SCORE_IX8_SMEM <= SMEM_OPTIN && QSA_SELECT_SCORE_IX16_SMEM <= SMEM_OPTIN,
    "a dynamic shared memory size above the per-block opt-in limit"
);
/// Shared memory the device reserves per block (CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK on GB10).
/// `cuobjdump -res-usage` counts it in a kernel's SHARED figure; the driver's static size
/// (CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES) and [`SMEM_OPTIN`] leave it out.
pub const SMEM_RESERVED: u32 = 1024;
/// The `cuobjdump` of the toolkit that compiled [`FATBIN`].
pub const CUOBJDUMP: &str = env!("DGX_KERNELS_CUOBJDUMP");

/// Every kernel of `m` whose dynamic shared memory the engine raises above the 48 KB default, with the size the engine
/// sets. Both KV formats are listed, whichever one the engine runs. Sizes the engine computes from its options
/// (hc_pre, the decode ple_kv kernels) are not listed: an engine load covers them. tests/smem_fit.rs checks each
/// against [`SMEM_OPTIN`] on the CPU, tests/smem_limits.rs on the device.
pub fn raised_smem(m: &KernelModule) -> Vec<(&'static std::ffi::CStr, u32)> {
    // Every kernel below belongs to a Qwen layer; a Muse build has none of them.
    #[cfg(dgx_muse)]
    if dgx_shapes::IS_MUSE {
        return muse::raised_smem();
    }
    use prefill as pfk;
    let mut list = vec![
        (names::GDN_STEP, GDN_STEP_SMEM),
        (names::GDN_STEP_GS, GDN_STEP_SMEM),
        (names::QSA_SELECT_SCORE_IX8, QSA_SELECT_SCORE_IX8_SMEM),
        (names::QSA_SELECT_SCORE_IX16, QSA_SELECT_SCORE_IX16_SMEM),
        (names::GDN_CHUNK_FWD, GDN_CHUNK_SMEM),
        (names::QSA_PF_SCORE_IX8, QSA_PF_SCORE_SMEM),
        (names::QSA_PF_SCORE_IX16, QSA_PF_SCORE_SMEM),
        (names::QSA_PF_ATTEND_KV8, QSA_PF_ATTEND_KV8_SMEM),
        (names::QSA_PF_ATTEND_KV16, QSA_PF_ATTEND_KV16_SMEM),
        (names::QSA_PF_TOPK_SB, m.pf_topk_sb_smem),
        (names::PF_GEMM_BF16, pfk::GEMM_SMEM_BYTES),
        (names::PF_GEMM_SWIGLU, pfk::GEMM_SMEM_BYTES),
        (names::PF_HC_DOWN, pfk::GEMM_SMEM_BYTES),
        (names::PF_HC_UP, pfk::UP_SMEM_BYTES),
        (names::PLE_PF_KV, PLE_PF_KV_SMEM),
    ];
    for (kv8, kv16) in [
        (names::QSA_ATTEND_KV8, names::QSA_ATTEND_KV16),
        (names::QSA_ATTEND_KV8_P2, names::QSA_ATTEND_KV16_P2),
        (names::QSA_ATTEND_KV8_P4, names::QSA_ATTEND_KV16_P4),
        (names::QSA_ATTEND_KV8_GS, names::QSA_ATTEND_KV16_GS),
    ] {
        list.push((kv8, m.attend_kv8_smem));
        list.push((kv16, m.attend_kv16_smem));
    }
    if !dgx_shapes::PLE_BF16 {
        list.push((names::PLE_PF_KV_NVFP4, PLE_PF_KV_SMEM));
    }
    if dgx_shapes::IS_QWEN4 {
        list.push((names::PLE_PF_KV_F8, PLE_PF_KV_SMEM));
    }
    list
}
/// Ints of `qsa_select_topk` scratch per row; zero it once, each launch leaves it zeroed.
pub const QSA_TOPK_SCRATCH_PER_ROW: usize = 4096 + 2 * 8 + 1 + 8192;
/// Floats of `qsa_attend_*` scratch per sequence: NKV kv heads x 24 splits x QROWS (ATT_ROWS x GROUP) query
/// rows x (HEAD_DIM / 2 + 2) (qsa.cu PART_ROW). Qwen3.8: 2 x 24 x 108 x 130.
pub const QSA_ATTEND_PART_PER_SEQ: usize =
    dgx_shapes::NKV * 24 * (QSA_ATTEND_ROWS * dgx_shapes::GROUP) * (dgx_shapes::HEAD_DIM / 2 + 2);
/// Positions whose raw indexer keys the `qsa_prep_*` ring holds per lane: position p in slot p % this (qsa::RING). More than
/// a round's most rows and the open group before it, so a rejected row overwrites no key that is still needed.
pub const QSA_RING_ROWS: usize = 64;
/// Verify rows of one sequence that `qsa_attend_*` serves in one piece (qsa::ATT_ROWS).
pub const QSA_ATTEND_ROWS: usize = 9;
/// Query rows per kv head of `qsa_attend_*` (qsa.cu QROWS = ATT_ROWS x GROUP): the merge grid's x.
pub const QSA_QROWS: usize = QSA_ATTEND_ROWS * dgx_shapes::GROUP;

/// Attention pieces per sequence for forwards of up to `seq_rows` rows of one sequence:
/// 1 (the plain `qsa_attend_*`), 2 (`_p2`, up to 18 rows) or 4 (`_p4`, up to 36 rows).
pub const fn qsa_pieces(seq_rows: usize) -> usize {
    if seq_rows > 2 * QSA_ATTEND_ROWS {
        4
    } else if seq_rows > QSA_ATTEND_ROWS {
        2
    } else {
        1
    }
}
/// Dynamic shared memory of `qsa_select_score_ix8` and `qsa_select_score_ix16`.
pub const QSA_SELECT_SCORE_IX8_SMEM: u32 = 62464;
pub const QSA_SELECT_SCORE_IX16_SMEM: u32 = 95232;

/// Kernel symbol names, as NUL-terminated strings for `cuModuleGetFunction`.
pub mod names {
    use std::ffi::CStr;

    /// `dgx_fill_iota_u32(uint32_t* out, uint32_t value, uint32_t n)`
    pub const FILL_IOTA_U32: &CStr = c"dgx_fill_iota_u32";
    /// `dgx_affine_u32(const uint32_t* in, uint32_t* out, uint32_t mul, uint32_t add, uint32_t n)`
    pub const AFFINE_U32: &CStr = c"dgx_affine_u32";
    /// Tests of the early launch: `dgx_late_copy_u32(const uint32_t* in, uint32_t* out, uint32_t n, uint32_t cycles)`
    /// lets the next kernel start, spins, then writes; `dgx_early_copy_u32(const uint32_t* in, uint32_t* out,
    /// uint32_t n)` reads without a wait, as the control.
    pub const LATE_COPY_U32: &CStr = c"dgx_late_copy_u32";
    pub const EARLY_COPY_U32: &CStr = c"dgx_early_copy_u32";
    /// `dgx_stream_read(const uint4* src, uint64_t n_vec, uint32_t* sink)`; sink holds one u32 per block.
    pub const STREAM_READ: &CStr = c"dgx_stream_read";
    /// Conditional-node toys (kernels/graphcond.cu): `dgx_cond_set(u64 handle, const u32* value)`;
    /// `dgx_cond_while_step(u64 handle, u32* counter, u32* log, const u32* limit, f32* cum, f32 factor, const f32* stop)`;
    /// `dgx_cond_mark(u32* out, u32 idx, u32 val)`; `dgx_cond_store(u32* out, u32 val)`.
    /// One block of 32 threads each.
    pub const COND_SET: &CStr = c"dgx_cond_set";
    pub const COND_WHILE_STEP: &CStr = c"dgx_cond_while_step";
    pub const COND_MARK: &CStr = c"dgx_cond_mark";
    pub const COND_STORE: &CStr = c"dgx_cond_store";

    // FP8 weight-streaming GEMVs and hc_pre (kernels/gemv.cu, kernels/hc.cu); launch
    // shapes, variants and scratch sizes in [`crate::dense`]; weight layout in kernels/stream.cuh.
    /// `gemv_pack_fp8(const bf16* src, int rows, int K, i64 lds, uint4* dst, f32* scales, int strip0)`;
    /// grid (ceil(rows/128), ceil(K/128)) x 256.
    pub const GEMV_PACK_FP8: &CStr = c"gemv_pack_fp8";
    /// `gemv_pack_fp8_pow2`: as `gemv_pack_fp8` with power-of-two block scales (MXFP8 sources).
    pub const GEMV_PACK_FP8_POW2: &CStr = c"gemv_pack_fp8_pow2";
    /// `gemv_pack_fp8_codes(const u8* src, int rows, int K, i64 lds, uint4* dst, f32* scales, int strip0)`: per-channel
    /// FP8 codes into the strip layout unchanged, block scales 1 (the row scales are applied by the kernels). Grid and
    /// block as `gemv_pack_fp8`. Built only for Qwen4 (DGX_MODEL=2).
    pub const GEMV_PACK_FP8_CODES: &CStr = c"gemv_pack_fp8_codes";
    /// `mxfp8_to_bf16(const u8* w, const u8* scales, i64 n, bf16* out)`: E4M3 values with one
    /// UE8M0 scale per 32 elements, expanded exactly to BF16.
    pub const MXFP8_TO_BF16: &CStr = c"mxfp8_to_bf16";
    /// `gemv_in_m{8,16,32}(w, scales, int strips, const bf16* x, int ldx, int M, bf16* out, int ldo)`; K = 2560.
    pub const GEMV_IN: [&CStr; 3] = [c"gemv_in_m8", c"gemv_in_m16", c"gemv_in_m32"];
    /// `gemv_in_m64g8`: [`GEMV_IN`] for M <= 64 rows in one weight pass (the two 32-row halves of each group of 8
    /// strips back to back, the second reading the weight from L2); each row bit-identical to `gemv_in_m32`. FP8 only.
    pub const GEMV_IN_M64G8: &CStr = c"gemv_in_m64g8";
    /// `gemv_proj_out_m{8,16,32}(w, scales, const bf16* x, int ldx, int M, bf16* X, int ldX, const bf16* inj,
    /// int ldinj, f32* partial, u32* counters)`; K = 6144, N = 2560.
    pub const GEMV_PROJ_OUT: [&CStr; 3] = [c"gemv_proj_out_m8", c"gemv_proj_out_m16", c"gemv_proj_out_m32"];
    /// `gemv_lm_head_m{8,16,32}(w, scales, int vocab, const bf16* x, int ldx, int M, f32* logits, int ldl,
    /// u32* cand_key, u32* cand_idx, float2* stats, u32* counter, f32* top_logit, u32* top_idx, f32* lse,
    /// int real_vocab)`. Logit columns >= `real_vocab` (<= `vocab`; the tokenizer's id limit) are stored as -inf, so
    /// they rank last in the top-64 and add nothing to `lse`; pass `vocab` for none.
    pub const GEMV_LM_HEAD: [&CStr; 3] = [c"gemv_lm_head_m8", c"gemv_lm_head_m16", c"gemv_lm_head_m32"];
    /// `hc_pre_m{8,16,32}(const bf16* X, int ldX, int M, const bf16* norm_w, wd, sd, int down_strips, wu, su,
    /// bf16* block_in, int ldb, bf16* inj, f32 eps, f32* P, f32* rrms, bf16* act, u32* barrier)`.
    pub const HC_PRE: [&CStr; 3] = [c"hc_pre_m8", c"hc_pre_m16", c"hc_pre_m32"];

    // FP8x2 weights, the BF16-dense option (layout in kernels/stream.cuh and
    // [`crate::dense::x2`]): the lo term follows the hi term in the same buffers.
    /// `gemv_pack_fp8x2(const bf16* src, int rows, int K, i64 lds, uint4* dst, f32* scales, uint4* dst_lo,
    /// f32* scales_lo, int strip0)`; grid and block as `gemv_pack_fp8`.
    pub const GEMV_PACK_FP8X2: &CStr = c"gemv_pack_fp8x2";
    /// The FP8x2 variants of [`GEMV_IN`], [`GEMV_PROJ_OUT`], [`GEMV_LM_HEAD`] and [`HC_PRE`]: the same
    /// arguments and launch shapes; `hc_pre_x2_*` takes
    /// [`HC_PRE_X2_SMEM_BYTES`](crate::dense::HC_PRE_X2_SMEM_BYTES) of dynamic shared memory.
    pub const GEMV_IN_X2: [&CStr; 3] = [c"gemv_in_x2_m8", c"gemv_in_x2_m16", c"gemv_in_x2_m32"];
    pub const GEMV_PROJ_OUT_X2: [&CStr; 3] = [c"gemv_proj_out_x2_m8", c"gemv_proj_out_x2_m16", c"gemv_proj_out_x2_m32"];
    pub const GEMV_LM_HEAD_X2: [&CStr; 3] = [c"gemv_lm_head_x2_m8", c"gemv_lm_head_x2_m16", c"gemv_lm_head_x2_m32"];
    pub const HC_PRE_X2: [&CStr; 3] = [c"hc_pre_x2_m8", c"hc_pre_x2_m16", c"hc_pre_x2_m32"];

    // Native BF16 weights, the bf16 dense mode (layout in kernels/stream.cuh and [`crate::dense::bf16w`]).
    /// `gemv_pack_bf16(const bf16* src, int rows, int K, i64 lds, uint4* dst, int strip0)`; grid and block as
    /// `gemv_pack_fp8`. Copies the BF16 values bit for bit into the BF16 strip layout.
    pub const GEMV_PACK_BF16: &CStr = c"gemv_pack_bf16";
    /// The BF16-weight variants of [`GEMV_IN`], [`GEMV_IN_M64G8`], [`GEMV_PROJ_OUT`], [`GEMV_LM_HEAD`] and
    /// [`HC_PRE`]: the same arguments and launch shapes; the scale pointers are not read (pass any pointer, or 0).
    /// `hc_pre_bf16_*` takes [`HC_PRE_SMEM_BYTES`](crate::dense::HC_PRE_SMEM_BYTES), as `hc_pre_*`.
    pub const GEMV_IN_BF16: [&CStr; 3] = [c"gemv_in_bf16_m8", c"gemv_in_bf16_m16", c"gemv_in_bf16_m32"];
    pub const GEMV_IN_BF16_M64G8: &CStr = c"gemv_in_bf16_m64g8";
    pub const GEMV_PROJ_OUT_BF16: [&CStr; 3] = [c"gemv_proj_out_bf16_m8", c"gemv_proj_out_bf16_m16", c"gemv_proj_out_bf16_m32"];
    pub const GEMV_LM_HEAD_BF16: [&CStr; 3] = [c"gemv_lm_head_bf16_m8", c"gemv_lm_head_bf16_m16", c"gemv_lm_head_bf16_m32"];
    pub const HC_PRE_BF16: [&CStr; 3] = [c"hc_pre_bf16_m8", c"hc_pre_bf16_m16", c"hc_pre_bf16_m32"];

    // FP8 prefill GEMMs (kernels/prefill.cu); shapes, sizes and tensor maps in [`crate::prefill`].
    /// `pf_quant(const bf16* x, int ldx, int M, int K, u8* q, f32* sx, int ldsx)`; grid ceil(M * ceil(K/128) / 8) x 256.
    pub const PF_QUANT: &CStr = c"pf_quant";
    /// `pf_scales_t(const f32* scales /*[S][KSB]*/, int S, int KSB, f32* swT /*[2][KSB][ldsw]*/, int ldsw)`.
    pub const PF_SCALES_T: &CStr = c"pf_scales_t";
    /// `pf_gemm_bf16(CUtensorMap a, CUtensorMap b, sx, ldsx, M, K, swT, ldsw, S, bf16* out, ldo, band)`.
    pub const PF_GEMM_BF16: &CStr = c"pf_gemm_bf16";
    /// `pf_proj_out(a, b, sx, ldsx, M, K, swT, ldsw, S, bf16* X, ldX, const bf16* inj, ldinj, band)`.
    pub const PF_PROJ_OUT: &CStr = c"pf_proj_out";
    /// `pf_hc_norm_quant(const bf16* X, ldX, M, const bf16* norm_w, f32 eps, u8* q, f32* sx, ldsx, f32* rrms)`; grid M x 256.
    pub const PF_HC_NORM_QUANT: &CStr = c"pf_hc_norm_quant";
    /// `pf_hc_combine_norm_quant(bf16* X, ldX, M, const bf16* b /*[M][2560]*/, ldb, const bf16* inj /*[M][4] or null*/,
    /// const bf16* norm_w, f32 eps, u8* q, f32* sx, ldsx, f32* rrms)`: X += b * 2 sigmoid(inj / 4), then as PF_HC_NORM_QUANT.
    pub const PF_HC_COMBINE_NORM_QUANT: &CStr = c"pf_hc_combine_norm_quant";
    /// `pf_moe_finalize_hc(const bf16* y, const i32* pos_of, const f32* w, const bf16* shared_y, ld_shared,
    /// const f32* shared_w, bf16* X, ldX, M, const bf16* inj, const bf16* norm_w, f32 eps, u8* q, f32* sx, ldsx,
    /// f32* rrms)`: moe_pf_finalize's y_moe computed per row in shared memory, then as PF_HC_COMBINE_NORM_QUANT
    /// in the same launch. Grid M blocks of 256.
    pub const PF_MOE_FINALIZE_HC: &CStr = c"pf_moe_finalize_hc";
    /// `pf_hc_down(a, b, sx, ldsx, M, swT, ldsw, S, bf16* act, ldact, bf16* inj, band)`.
    pub const PF_HC_DOWN: &CStr = c"pf_hc_down";
    /// `pf_hc_up(a, b, sx, ldsx, M, swT, ldsw, const bf16* X, ldX, const f32* rrms, const bf16* norm_w, bf16* block_in, ldb, band)`.
    pub const PF_HC_UP: &CStr = c"pf_hc_up";
    /// `pf_gemm_swiglu(a, b /*box 16 strips*/, sx, ldsx, M, K, swT, ldsw, S, bf16* h, ldh, band)`: shared expert;
    /// the weight is gate_proj (S/2 strips) then up_proj; h = bf16(silu(g) * u) [M][S/2 * 8]; grid `prefill::swiglu_grid`.
    pub const PF_GEMM_SWIGLU: &CStr = c"pf_gemm_swiglu";
    /// Experimental, off by default: `pf_hc_up_q(a, b, sx, ldsx, M, swT, ldsw, const u8* qx /*FP8 xn [M][10240]*/,
    /// const f32* sxx /*its scales, stride ldsx*/, bf16* block_in, ldb, band)`: the mix uses the FP8 xn.
    pub const PF_HC_UP_Q: &CStr = c"pf_hc_up_q";
    // BF16-weight prefill GEMMs (gemm_tile's BF mode): x [M][K] BF16 through `prefill::act_map_bf16`, the
    // weight packed by GEMV_PACK_BF16 through `prefill::weight_map_bf16`; no activation or weight scales.
    /// `pf_gemm_bf16_w16(a, b, M, K, S, bf16* out, ldo, band)`: as PF_GEMM_BF16.
    pub const PF_GEMM_BF16_W16: &CStr = c"pf_gemm_bf16_w16";
    /// `pf_proj_out_w16(a, b, M, K, S, bf16* X, ldX, const bf16* inj, ldinj, band)`: as PF_PROJ_OUT.
    pub const PF_PROJ_OUT_W16: &CStr = c"pf_proj_out_w16";
    /// `pf_gemm_swiglu_w16(a, b /*box 16 strips*/, M, K, S, bf16* h, ldh, band)`: as PF_GEMM_SWIGLU.
    pub const PF_GEMM_SWIGLU_W16: &CStr = c"pf_gemm_swiglu_w16";
    /// `pf_hc_norm_w16(const bf16* X, ldX, M, const bf16* norm_w, f32 eps, bf16* xn /*[M][10240]*/, f32* rrms)`: as
    /// PF_HC_NORM_QUANT with xn stored as BF16; grid M x 256.
    pub const PF_HC_NORM_W16: &CStr = c"pf_hc_norm_w16";
    /// `pf_hc_combine_norm_w16(bf16* X, ldX, M, const bf16* b, ldb, const bf16* inj, const bf16* norm_w, f32 eps,
    /// bf16* xn, f32* rrms)`: as PF_HC_COMBINE_NORM_QUANT with xn stored as BF16.
    pub const PF_HC_COMBINE_NORM_W16: &CStr = c"pf_hc_combine_norm_w16";
    /// `pf_moe_finalize_hc_w16(y, pos_of, w, shared_y, ld_shared, shared_w, bf16* X, ldX, M, inj, norm_w, f32 eps,
    /// bf16* xn, f32* rrms)`: as PF_MOE_FINALIZE_HC with xn stored as BF16.
    pub const PF_MOE_FINALIZE_HC_W16: &CStr = c"pf_moe_finalize_hc_w16";
    /// `pf_hc_down_w16(a /*xn [M][10240] BF16*/, b, M, S, bf16* act, ldact, bf16* inj, band)`: as PF_HC_DOWN.
    pub const PF_HC_DOWN_W16: &CStr = c"pf_hc_down_w16";
    /// `pf_hc_up_w16(a /*act [M][320] BF16, 64-row boxes*/, b /*box 8 strips*/, M, const bf16* X, ldX, const f32* rrms,
    /// const bf16* norm_w, bf16* block_in, ldb, band)`: as PF_HC_UP; grid `prefill::up_grid`, UP_SMEM_BYTES.
    pub const PF_HC_UP_W16: &CStr = c"pf_hc_up_w16";

    // PLE layer (kernels/ple.cu). Rows R <= 32; C = 10240, H = 2560; BF16 as u16.
    /// `ple_gather(const uint4* cache, const u32* slots /*[R][16]*/, uint4* e8 /*[R][2560] fp8*/)`; grid R x 160 threads.
    /// At Qwen4 the rows are BF16: `e8` is [R][4096] bytes and the grid R x 256 threads (`dgx_shapes::PLE_ROW_BYTES`).
    pub const PLE_GATHER: &CStr = c"ple_gather";
    /// `ple_gather_nvfp4(cache, slots, uint4* e4 /*[R][1536] NVFP4 rows*/)`; grid R x 96 threads. Qwen3.8 build only
    /// (not compiled at Qwen4, so never look it up there).
    pub const PLE_GATHER_NVFP4: &CStr = c"ple_gather_nvfp4";
    /// `ple_kv_nvfp4`: as `ple_kv` on `ple_gather_nvfp4` output, `scale` = weight_scale_2;
    /// dynamic shared memory ceil(R/8) * 8 * 1552 bytes. Qwen3.8 build only.
    pub const PLE_KV_NVFP4: &CStr = c"ple_kv_nvfp4";
    /// `ple_gather_nvfp4_bf16(const u8* cache, const u32* slots /*[R][16]*/, uint4* e8 /*[R][4096] BF16*/, float scale2)`;
    /// grid R x 256 threads, 80-byte cache slots. NVFP4 PLE rows in a Qwen4 build (FP4-Local), expanded to the BF16
    /// tokens of [`PLE_GATHER`], which `ple_kv` and `ple_pf_kv` read. Qwen4 build only.
    pub const PLE_GATHER_NVFP4_BF16: &CStr = c"ple_gather_nvfp4_bf16";
    /// `ple_gather_f8(cache, slots, uint4* e8 /*[R][2048] FP8*/)`; grid R x 128 threads, 128-byte cache slots.
    /// FP8 E4M3 PLE rows in a Qwen4 build (NVIDIA checkpoint). Qwen4 build only (not compiled at Qwen3.8).
    pub const PLE_GATHER_F8: &CStr = c"ple_gather_f8";
    /// `ple_kv_f8`: as `ple_kv` on `ple_gather_f8` output; `scale` = the table scale (BF16-exact), value =
    /// bf16_rne(f32(e4m3) * scale); no dynamic shared memory. Qwen4 build only.
    pub const PLE_KV_F8: &CStr = c"ple_kv_f8";
    /// `ple_kv(const u8* e8, float scale, const uint4* w_tiled, bf16* key /*[R][C]*/, bf16* value /*[R][H]*/, u32 rows)`;
    /// weights tiled by `dgx_ple::kv_weights::tile`; grid 48 x 544 threads, dynamic smem `ceil(R/8) * 8 * 2624` bytes.
    /// At Qwen4 (BF16 rows, `scale` unused): grid 48 x 448 threads, no dynamic shared memory.
    pub const PLE_KV: &CStr = c"ple_kv";
    /// `ple_gate(key, value, x, norm_key, norm_query, norm_conv, bf16* gated, bf16* normed, float eps)`; grid (R, 4) x 256.
    pub const PLE_GATE: &CStr = c"ple_gate";
    /// `ple_conv(normed, gated, hist /*[slots][9][C]*/, conv_w /*[C][4]*/, const u32* row_seq, const u32* seq_row_start,
    /// const u32* seq_hist_slot, bf16* x)`; grid (R, 20) x 256. Adds the layer output to x in place.
    pub const PLE_CONV: &CStr = c"ple_conv";
    /// `ple_commit(normed, const u32* seq_row_start, const u32* seq_hist_slot, const u32* commit_rows, bf16* hist)`; grid (S, 20) x 256.
    pub const PLE_COMMIT: &CStr = c"ple_commit";
    /// `ple_round_done(u32* table /*mapped round table*/, u32 expected_n)`; grid 1 x 32, after ple_gather.
    /// Resets the ready counter and publishes the consumed round (crates/ple/src/round.rs).
    pub const PLE_ROUND_DONE: &CStr = c"ple_round_done";

    // Sampling and acceptance (kernels/sample.cu); struct layouts in dgx_spec::sample.
    /// `sample_prep(const SampleSeq* seqs, const u32* row_seq, const f32* cand_logit, const i32* cand_id, i32 nc,
    /// const f32* full_logits, i32 vocab, const u32* mask, SampleRow* out)`; grid R x 512 threads.
    pub const SAMPLE_PREP: &CStr = c"sample_prep";
    /// `sample_accept(const SampleSeq* seqs, const SampleRow* rows, SampleDraft q, const f32* full_logits, i32 vocab,
    /// const u32* mask, u32* n_emitted, i32* last_token, SampleOut* ring, const u32* tag, u32 ring_depth)`; grid S x 512
    /// threads; round *tag goes to ring entries [(*tag % ring_depth) * S + s].
    pub const SAMPLE_ACCEPT: &CStr = c"sample_accept";

    // MTP head (kernels/mtp.cu); see dgx_spec::mtp for the draft vocabulary and buffers.
    /// `mtp_pre_fc(const i32* tokens, embed, w_e, hidden /*[M][10240]*/, w_h, float eps, bf16* out_e /*[M][2560]*/,
    /// bf16* out_h /*[4M][2560]*/)`; grid M x 256.
    pub const MTP_PRE_FC: &CStr = c"mtp_pre_fc";
    /// `mtp_combine(fe /*[M][2560]*/, fh /*[4M][2560]*/, bf16* x /*[M][10240]*/)`; grid (M, 10) x 256.
    pub const MTP_COMBINE: &CStr = c"mtp_combine";
    /// `mtp_pack_experts(uint4* dst, const u8* src, int n_experts, long long stride)`: checkpoint FP8 experts stored
    /// back to back (gate, up, down weights, then their scales) -> T8, `dgx_moe::SHARED_BYTES` each.
    pub const MTP_PACK_EXPERTS: &CStr = c"mtp_pack_experts";
    /// `mtp_pack_expert(uint4* dst, const u8* gate, const u8* up, const u8* down, const bf16* s_gate,
    /// const bf16* s_up, const bf16* s_down)`: one expert from separate tensors -> T8.
    pub const MTP_PACK_EXPERT: &CStr = c"mtp_pack_expert";
    /// `mtp_head_amax(const bf16* rows /*[65569][2560], draft order*/, u32* amax)`, then
    /// `mtp_head_quant(rows, amax, u8* w4, u8* s4, f32* gscale)`; then `moe_pack_nvfp4` into 2050 slices.
    pub const MTP_HEAD_AMAX: &CStr = c"mtp_head_amax";
    pub const MTP_HEAD_QUANT: &CStr = c"mtp_head_quant";
    /// `mtp_head_m{16,32}(w, const f32* gscale, x, int M, f32* logits, u32* cand_key, u32* cand_idx, u32* counter,
    /// f32* top_logit, i32* top_id)`; grid 48 x 256.
    pub const MTP_HEAD: [&CStr; 2] = [c"mtp_head_m16", c"mtp_head_m32"];
    /// `mtp_draft_pick(seqs, rows, const i32* step, i32* tokens, i32* q_ids, f32* q_p, i32* next_tok, f32* cum_q,
    /// i32* ring, int ring_stride, const u32* skip /*null: none; skip[s] != 0: no draft (copied)*/)`; grid S x 64.
    pub const MTP_DRAFT_PICK: &CStr = c"mtp_draft_pick";

    /// `nonfinite_scan(const u8* base, u64 bytes_per_region, const u32* regions, u32 n_regions, u32 kind /*0 FP8 E4M3,
    /// 1 BF16*/, u32* flag)`: sets *flag if any element of the listed regions is non-finite (kernels/nonfinite.cu;
    /// the prefix cache's insert check). Grid (n_regions, any) x 256.
    pub const NONFINITE_SCAN: &CStr = c"nonfinite_scan";

    // Copy drafts (kernels/copy.cu, copy.cuh; host side dgx_engine::copy_index).
    /// `copy_index_clear(u32* table, i64 words)`; any grid.
    pub const COPY_INDEX_CLEAR: &CStr = c"copy_index_clear";
    /// `copy_index_build(const u32* hist, u32* table, u32* hlen, int lane, int n, int ctx_max, int k, int nb_log2)`:
    /// indexes a lane's first n history tokens and sets `hlen[lane] = n`; any grid (grid-stride).
    pub const COPY_INDEX_BUILD: &CStr = c"copy_index_build";
    /// `copy_append(u32* hist, u32* table, u32* hlen, const i32* toks, const u32* n_new, int tok_stride, int lanes,
    /// int ctx_max, int k, int nb_log2)`; grid 1 x 32.
    pub const COPY_APPEND: &CStr = c"copy_append";
    /// `copy_propose(const u32* hist, const u32* table, const u32* hlen, const u32* width, int lanes, int ctx_max,
    /// int k, int nb_log2, u32 c_min, i32* out_tok /*[lanes][32]*/, u32* out_n, u32* out_pos, u32* out_len)`;
    /// grid 1 x 32.
    pub const COPY_PROPOSE: &CStr = c"copy_propose";

    // Speculative round glue (kernels/round.cu); state layout in dgx_spec::round::RoundState.
    pub const ROUND_LAYOUT: &CStr = c"round_layout";
    /// `round_prep(RoundState*, const SampleSeq* params, u64 switch_a, u64 switch_b)`; grid 1 x 32.
    pub const ROUND_PREP: &CStr = c"round_prep";
    pub const ROUND_LANES: &CStr = c"round_lanes";
    pub const ROUND_DRAFT_CONF: &CStr = c"round_draft_conf";
    pub const ROUND_MASK_ROWS: &CStr = c"round_mask_rows";
    pub const ROUND_LOGPROBS: &CStr = c"round_logprobs";
    pub const ROUND_PLE_COMMIT_INPUTS: &CStr = c"round_ple_commit_inputs";
    /// `round_commit(RoundState*, u64 while_handle, i32* draft_ring /*mapped [n][32] + header*/, const u32* caps /*mapped*/)`;
    /// grid 1 x 32.
    pub const ROUND_COMMIT: &CStr = c"round_commit";
    /// `round_copy(RoundState*, u64 while_handle, i32* draft_ring, u32* hist, u32* table, u32* hlen, int ctx_max,
    /// int k, int nb_log2, u32 width, u32 wide, u32 c_min, u32 seq_max, const u32* room /*mapped [32]*/)`: copy
    /// drafts after the commit; grid 1 x 32.
    pub const ROUND_COPY: &CStr = c"round_copy";
    /// `round_draft_continue(RoundState*, u64 while_handle)`; grid 1 x 32.
    pub const ROUND_DRAFT_CONTINUE: &CStr = c"round_draft_continue";
    /// `round_draft_inputs(const RoundState*, i32* tokens, int4* seqs)`; grid 1 x 32 (each draft step).
    pub const ROUND_DRAFT_INPUTS: &CStr = c"round_draft_inputs";
    /// `round_gather_x(const RoundState*, const bf16* x_src, int ld_src, bf16* x_dst)`; grid (S, 40) x 256.
    pub const ROUND_GATHER_X: &CStr = c"round_gather_x";
    /// MTP catch-up: `round_catchup_inputs(RoundState*, i32* tokens, int4* seqs, u64 switch_handle)` (1 x 32);
    /// `round_catchup_x(const RoundState*, const bf16* x_src, int ld_src, bf16* x_dst)` ((max(32, max_rows), 40) x 256);
    /// `round_catchup_out(const RoundState*, const f32* top_logit, const i32* top_id, f32* dcand_l, i32* dcand_i,
    /// const bf16* x, bf16* x_tmp)` ((S, 40) x 256); `round_catchup_x_back(const bf16* x_tmp, bf16* x)` ((S, 40) x 256);
    /// `round_if_step(const RoundState*, u64 if_handle)` (1 x 32).
    pub const ROUND_CATCHUP_INPUTS: &CStr = c"round_catchup_inputs";
    pub const ROUND_CATCHUP_X: &CStr = c"round_catchup_x";
    pub const ROUND_CATCHUP_OUT: &CStr = c"round_catchup_out";
    pub const ROUND_CATCHUP_X_BACK: &CStr = c"round_catchup_x_back";
    pub const ROUND_IF_STEP: &CStr = c"round_if_step";
    /// Compacted draft rows (MultiRound's draft loop runs the MTP head over the running lanes only; lane s at row
    /// k = its rank among them): `round_catchup_out_rows`, with `round_catchup_out`'s arguments ((S, 40) x 256);
    /// `round_draft_inputs_rows(const RoundState*, i32* tokens, int4* seqs, u64 switch_handle /*= K running lanes*/)`
    /// (1 x 32); `round_draft_out_rows(RoundState*, const f32* logits, int ld, const f32* top_logit,
    /// const i32* top_id, f32* dcand_l, i32* dcand_i)` (S x 256).
    pub const ROUND_CATCHUP_OUT_ROWS: &CStr = c"round_catchup_out_rows";
    pub const ROUND_DRAFT_INPUTS_ROWS: &CStr = c"round_draft_inputs_rows";
    pub const ROUND_DRAFT_OUT_ROWS: &CStr = c"round_draft_out_rows";
    /// `round_engine_inputs(const RoundState*, i32* tokens, i32* gdn_seqs, i32* qsa_seqs, u32* ple_seq)`: the engine
    /// forward's per-step inputs (one sequence) from the round state; grid 1 x 32.
    pub const ROUND_ENGINE_INPUTS: &CStr = c"round_engine_inputs";
    /// `round_publish(const RoundState*, NextRound* out /*mapped*/)`; grid 1 x 32.
    pub const ROUND_PUBLISH: &CStr = c"round_publish";
    /// `round_stamp(const RoundState*, u64* log, u32 idx, u32 depth)`; grid 1 x 32.
    pub const ROUND_STAMP: &CStr = c"round_stamp";
    /// Toy models: `round_stub_target(const RoundState*, f32* cand_logit, i32* cand_id, int vocab)`, grid R x 64;
    /// `round_stub_draft(const RoundState*, f32*, i32*, int vocab, int wrong_pct, u64 spin_ns)`, grid S x 64.
    pub const ROUND_STUB_TARGET: &CStr = c"round_stub_target";
    pub const ROUND_STUB_DRAFT: &CStr = c"round_stub_draft";
    /// `round_stub_draft_periodic(const RoundState*, f32*, i32*, int vocab, int n_periodic, int period, int base)`, grid
    /// S x 64: on periodic sequences the draft is round_stub_target_periodic's next token (copy shadow-probe tests).
    pub const ROUND_STUB_DRAFT_PERIODIC: &CStr = c"round_stub_draft_periodic";
    /// `round_stub_target_periodic(const RoundState*, f32*, i32*, int vocab, int n_periodic, int period, int base)`:
    /// the first n_periodic sequences' greedy token at position q is base + q % period; grid R x 64.
    pub const ROUND_STUB_TARGET_PERIODIC: &CStr = c"round_stub_target_periodic";

    // Gated DeltaNet (kernels/gdn.cu). BF16 as u16. Per sequence `int4 {row_start, n_rows, slot, n_replay}`;
    // n_replay <= 16, n_rows <= 16 (<= 32 - n_replay with commit).
    /// `gdn_step(const bf16* proj, int proj_stride, const int4* seqs, int commit, bf16* state /*[slots][48][128][128]*/,
    /// bf16* conv /*[slots][3][10240]*/, bf16* pend /*[slots][32][10336]*/, const bf16* conv_w /*[10240][4]*/,
    /// const bf16* A_log, const bf16* dt_bias, const bf16* norm_w, bf16* out /*[rows][6144]*/)`;
    /// grid (48, n_seq) x 256 threads, cluster (3, 1, 1) compiled in, [`GDN_STEP_SMEM`](super::GDN_STEP_SMEM) bytes
    /// of dynamic shared memory. `proj` columns: x 0..10240 | z | a | b.
    pub const GDN_STEP: &CStr = c"gdn_step";
    /// [`GDN_STEP`] with a trailing `int n_seq`: grid (48, G) for any 1 <= G <= n_seq, block row y runs
    /// sequences y, y + G, ... < n_seq in turn (rc48-l64w: the round's few-row forwards launch G = min(rows,
    /// lanes) instead of one block row per configured lane).
    pub const GDN_STEP_GS: &CStr = c"gdn_step_gs";
    /// Chunked GDN prefill of one sequence (gdn_chunk.cu): grid 48 x 256 threads, cluster (3, 1, 1)
    /// compiled in, [`GDN_CHUNK_SMEM`](super::GDN_CHUNK_SMEM) bytes
    pub const GDN_CHUNK_FWD: &CStr = c"gdn_chunk_fwd";
    /// PLE key/value projection for prefill (ple_prefill.cu): `(e8, scale, rows, w_tiled, key, value)`,
    /// grid (ceil(rows / 256), 100) x 256, [`PLE_PF_KV_SMEM`](super::PLE_PF_KV_SMEM) bytes
    pub const PLE_PF_KV: &CStr = c"ple_pf_kv";
    /// `ple_pf_kv_f8`: as `ple_pf_kv` on `ple_gather_f8` output ([rows][2048] FP8), `scale` = the table scale. Qwen4 build only.
    pub const PLE_PF_KV_F8: &CStr = c"ple_pf_kv_f8";
    /// `ple_pf_kv_nvfp4`: as `ple_pf_kv` on `ple_gather_nvfp4` output, `scale` = weight_scale_2. Qwen3.8 build only.
    pub const PLE_PF_KV_NVFP4: &CStr = c"ple_pf_kv_nvfp4";
    /// QSA prefill (qsa_prefill.cu), one sequence: grid (ceil(T / 16), ceil(vis_max / 128)) x 256,
    /// [`QSA_PF_SCORE_SMEM`](super::QSA_PF_SCORE_SMEM) bytes
    pub const QSA_PF_SCORE_IX16: &CStr = c"qsa_pf_score_ix16";
    pub const QSA_PF_SCORE_IX8: &CStr = c"qsa_pf_score_ix8";
    /// grid T x 256
    pub const QSA_PF_TOPK: &CStr = c"qsa_pf_topk";
    /// One-pass variant of `qsa_pf_topk` ([`KernelModule::pf_topk_sb`](super::KernelModule::pf_topk_sb)): the same masks; grid T x 256,
    /// [`KernelModule::pf_topk_sb_smem`](super::KernelModule::pf_topk_sb_smem) bytes
    pub const QSA_PF_TOPK_SB: &CStr = c"qsa_pf_topk_sb";
    /// grid (ceil(T / 8), 2) x 256, [`QSA_PF_ATTEND_KV8_SMEM`](super::QSA_PF_ATTEND_KV8_SMEM) bytes
    pub const QSA_PF_ATTEND_KV8: &CStr = c"qsa_pf_attend_kv8";
    /// grid (ceil(T / 4), 2) x 256, [`QSA_PF_ATTEND_KV16_SMEM`](super::QSA_PF_ATTEND_KV16_SMEM) bytes
    pub const QSA_PF_ATTEND_KV16: &CStr = c"qsa_pf_attend_kv16";

    // QSA sparse attention (kernels/qsa.cu); layouts in the file header. Per sequence
    // `int4 {row_start, n_rows, pos0, ring_slot}`. `kv8`/`kv16`: FP8 E4M3 / BF16 KV cache;
    // `ix8`/`ix16`: FP8 / BF16 indexer query and compressed keys.
    /// `qsa_prep_*(const bf16* proj, int stride, const int4* seqs, int n_seq, const int* table, int table_width,
    /// const bf16* cos_sin /*[pos][64]*/, q_norm, k_norm, iq_norm, ik_norm, float k_scale, float v_scale,
    /// bf16* q_out /*[rows][24][256]*/, IX* iq_out /*[rows][4][128]*/, KV* kv, IX* ck, bf16* ring)`;
    /// grid n_seq + rows x 256 threads.
    pub const QSA_PREP_KV8_IX8: &CStr = c"qsa_prep_kv8_ix8";
    pub const QSA_PREP_KV8_IX16: &CStr = c"qsa_prep_kv8_ix16";
    pub const QSA_PREP_KV16_IX8: &CStr = c"qsa_prep_kv16_ix8";
    pub const QSA_PREP_KV16_IX16: &CStr = c"qsa_prep_kv16_ix16";
    /// `qsa_prep_mm_*`: the `qsa_prep_*` parameters, then `const int4* lanes`, one entry per sequence: {address of the
    /// ready rotary rows (low word, high word), slots they cover, delta}. For prompts with pictures; an entry of zeros
    /// gives the rows of `qsa_prep_*`.
    pub const QSA_PREP_MM_KV8_IX8: &CStr = c"qsa_prep_mm_kv8_ix8";
    pub const QSA_PREP_MM_KV8_IX16: &CStr = c"qsa_prep_mm_kv8_ix16";
    pub const QSA_PREP_MM_KV16_IX8: &CStr = c"qsa_prep_mm_kv16_ix8";
    pub const QSA_PREP_MM_KV16_IX16: &CStr = c"qsa_prep_mm_kv16_ix16";
    /// `fwd_embed_media(const bf16* src /*[n][HIDDEN]*/, bf16* X /*[n][ldX]*/, int ldX)`; grid (n, HC) x HIDDEN / 8
    /// (kernels/media.cu). A picture's rows over the token embeddings, after `fwd_embed`.
    pub const FWD_EMBED_MEDIA: &CStr = c"fwd_embed_media";
    /// `qsa_select_score_*(const IX* iq, const int4* seqs, int n_seq, const int* table, int table_width,
    /// const IX* ck, float* scores /*[rows][score_stride]*/, int score_stride)`; any grid (multiple of 48) x 256,
    /// [`QSA_SELECT_SCORE_IX8_SMEM`](super::QSA_SELECT_SCORE_IX8_SMEM) / `_IX16_SMEM` bytes of dynamic shared memory.
    pub const QSA_SELECT_SCORE_IX8: &CStr = c"qsa_select_score_ix8";
    pub const QSA_SELECT_SCORE_IX16: &CStr = c"qsa_select_score_ix16";
    /// `qsa_select_topk(const float* scores, int score_stride, const int4* seqs, int n_seq, int* sel /*[rows][512]*/,
    /// int* n_sel, int* scratch /*[rows][QSA_TOPK_SCRATCH_PER_ROW], zeroed once*/)`; grid (8, rows) x 256,
    /// cluster (8, 1, 1) compiled in. Selected blocks in ascending order.
    pub const QSA_SELECT_TOPK: &CStr = c"qsa_select_topk";
    /// `qsa_attend_*(const bf16* q, const bf16* proj /*gate*/, int stride, const int4* seqs, const int* table,
    /// int table_width, const KV* kv, const int* sel, const int* n_sel, float k_scale, float v_scale,
    /// float* part /*QSA_ATTEND_PART_PER_SEQ floats per sequence*/, bf16* out)`; grid (24, 2, n_seq) x 256,
    /// [`KernelModule::attend_kv8_smem`](super::KernelModule::attend_kv8_smem) / `attend_kv16_smem`
    /// bytes of dynamic shared memory. At most 9 rows per sequence; reads each block of the union of the rows'
    /// selections once per kv head and writes 24 partial results; `qsa_attend_merge` finishes into `out`.
    pub const QSA_ATTEND_KV8: &CStr = c"qsa_attend_kv8";
    pub const QSA_ATTEND_KV16: &CStr = c"qsa_attend_kv16";
    /// `qsa_attend_*` over [`FWD_QSA_PIECES`] descriptors: grid (24, 2, 2 n_seq), piece p of sequence p / 2
    /// (whose page-table row it reads), `part` per piece; the merge runs on the same pieces. Up to 18 rows
    /// per sequence (draft depth 9-15).
    pub const QSA_ATTEND_KV8_P2: &CStr = c"qsa_attend_kv8_p2";
    pub const QSA_ATTEND_KV16_P2: &CStr = c"qsa_attend_kv16_p2";
    /// As the `_p2` entry points over four pieces per sequence: grid (24, 2, 4 n_seq). Up to 36 rows per
    /// sequence (copy windows up to 31 drafts).
    pub const QSA_ATTEND_KV8_P4: &CStr = c"qsa_attend_kv8_p4";
    pub const QSA_ATTEND_KV16_P4: &CStr = c"qsa_attend_kv16_p4";
    /// Test entry points of the attend's union: `(const int* sel /*[R][512]*/, const int* n_sel, int R, int pos0,
    /// int* out /*[1 + U]*/, u64* clk /*[4] or null*/)`, 256 threads, any grid (CTA x takes split x % 24; y == z == 0
    /// writes), positions up to 1M tokens. `qsa_union_test` is the union qsa_attend runs (dynamic shared memory
    /// [`QSA_UNION_TEST_SMEM`]); `_bitmap_test` is the union it ran before, with its MAX_CTX map, for equality and
    /// timing below MAX_CTX ([`QSA_UNION_BITMAP_TEST_SMEM`]); `_bitmap_1m_test` is the same union with a 1M-token map
    /// ([`QSA_UNION_BITMAP_1M_TEST_SMEM`]). Raise a function's limit before launching it above 48 KiB.
    pub const QSA_UNION_TEST: &CStr = c"qsa_union_test";
    pub const QSA_UNION_BITMAP_1M_TEST: &CStr = c"qsa_union_bitmap_1m_test";
    pub const QSA_UNION_BITMAP_TEST: &CStr = c"qsa_union_bitmap_test";
    /// `qsa_attend_merge(const float* part, const bf16* proj /*gate*/, int stride, const int4* seqs, float v_scale,
    /// bf16* out /*[rows][24][256]*/)`; grid (108, 2, n_seq) x 256. Runs after `qsa_attend_*` on the same `part`.
    pub const QSA_ATTEND_MERGE: &CStr = c"qsa_attend_merge";
    /// Grid-stride forms (rc48-l64w) of `qsa_attend_kv8`, `qsa_attend_kv16` and `qsa_attend_merge`, one descriptor per
    /// sequence, with a trailing `int nz` (the descriptors): grid z = G for any 1 <= G <= nz, CTA z serves z, z + G, ...
    pub const QSA_ATTEND_KV8_GS: &CStr = c"qsa_attend_kv8_gs";
    pub const QSA_ATTEND_KV16_GS: &CStr = c"qsa_attend_kv16_gs";
    pub const QSA_ATTEND_MERGE_GS: &CStr = c"qsa_attend_merge_gs";

    // Forward-pass glue (kernels/fwd.cu).
    /// `fwd_embed(const i32* tokens, const bf16* embed /*[vocab][2560]*/, bf16* X, int ldX)`; grid (rows, 4) x 160.
    /// Writes the embedding of each token into all 4 hyper-connection streams.
    pub const FWD_EMBED: &CStr = c"fwd_embed";
    /// `fwd_combine(bf16* X, int ldX, const f32* y /*[rows][2560]*/, const bf16* inj, int ldinj)`; grid (rows, 10) x 256.
    /// `X_s = bf16(X_s + bf16(y) * 2 sigmoid(inj_s / 4))`: the hyper-connection combine of the MoE output.
    pub const FWD_COMBINE: &CStr = c"fwd_combine";
    /// Debug: QSA descriptors expanded per row, `(const int4* seqs, int n_seq, int4* out)`, grid 1 x 32.
    pub const FWD_QSA_ROWS: &CStr = c"fwd_qsa_rows";
    /// QSA descriptors split in `pieces` (2 or 4) pieces of at most 9 rows each for `qsa_attend_*_p2` /
    /// `_p4`, `(const int4* seqs, int n_seq, int pieces, int4* out /*[pieces n_seq]*/)`, grid 1 x 32.
    pub const FWD_QSA_PIECES: &CStr = c"fwd_qsa_pieces";
    /// Sets a 2-way SWITCH to 1 when some QSA sequence of the round has more than
    /// `max_rows` rows (pieces), else 0 (fused): `(const int4* seqs, int n_seq, int max_rows,
    /// cudaGraphConditionalHandle h)`, grid 1 x 32.
    pub const FWD_QSA_CHOOSE: &CStr = c"fwd_qsa_choose";
    /// Prefix-cache snapshot rows in a prefill pass (ring, PLE history):
    /// `(src, ld, col0, width, pos0, snap_every, snap_slot, rows, ring_mod, dst, dst_stride)`,
    /// grid (boundaries, rows) x 128.
    pub const FWD_SNAP_ROWS: &CStr = c"fwd_snap_rows";

    // The vision tower (kernels/vision.cu); shapes and grids in [`crate::vision`].
    /// `vit_pos(const bf16* table, const u32* ids, int rows, f32 h_scale, f32 w_scale, bf16* out)`;
    /// grid [`elem_grid`](crate::vision::elem_grid)`(rows x 1152)` x 256. ids[m] = row | column << 16.
    pub const VIT_POS: &CStr = c"vit_pos";
    /// [`VIT_POS`] with each partial sum rounded to BF16; the same arguments and grid.
    pub const VIT_POS_STEPS: &CStr = c"vit_pos_steps";
    /// `vit_norm(const bf16* x, const bf16* w, const bf16* b, int rows, bf16* y)`; grid ceil(rows / 8) x 256.
    pub const VIT_NORM: &CStr = c"vit_norm";
    /// `vit_rope(bf16* qkv, const u32* ids, const bf16* table, int max_pos, int rows)`; grid
    /// [`elem_grid`](crate::vision::elem_grid)`(rows x 1152)` x 256.
    pub const VIT_ROPE: &CStr = c"vit_rope";
    /// `vit_attend(const bf16* qkv, int seg0, int n, int q0, int q1, bf16* out)`; grid (ceil((q1 - q0) / 64), 16) x 128.
    pub const VIT_ATTEND: &CStr = c"vit_attend";
    /// `vit_gemm(const bf16* x, const bf16* w, const bf16* bias, const bf16* res, bf16* y, int M, int K, int N,
    /// int mode)`; grid (ceil(M / 128), ceil(N / 64)) x 256; K % 8 == 0.
    pub const VIT_GEMM: &CStr = c"vit_gemm";
}

pub mod dense;
pub mod prefill;
pub mod vision;

/// The bf16 dense mode's dispatch log: the first call with each `kernel` prints
/// `bf16 dispatch reached: {kernel}` to stderr. A smoke run then shows that every BF16 kernel it expects was
/// launched, or captured into a graph. Callers pass the name the launched handle was loaded from (with its row
/// variant, e.g. `gemv_in_bf16_m8`), never a separate string. Only the bf16 dense mode calls it, so the default
/// paths print nothing new.
pub fn bf16_reached(kernel: &'static std::ffi::CStr) {
    static SEEN: std::sync::Mutex<Vec<&'static std::ffi::CStr>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&kernel) {
        seen.push(kernel);
        eprintln!("bf16 dispatch reached: {}", kernel.to_string_lossy());
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn fatbin_is_embedded() {
        // Fatbin wrapper magic 0xBA55ED50, little-endian.
        for m in super::MODULES {
            assert_eq!(&m.image()[..4], &[0x50, 0xED, 0x55, 0xBA], "{}", m.describe());
        }
    }

    /// The shared memory each module's kernels are compiled for: the numbers of the static_asserts in kernels/qsa.cu
    /// and kernels/qsa_prefill.cu.
    #[test]
    #[cfg(not(dgx_muse))]
    fn module_records_hold_the_kernels_sizes() {
        let got: Vec<_> = super::MODULES.iter().map(|m| (m.max_ctx, m.attend_kv8_smem, m.attend_kv16_smem, m.pf_topk_sb_smem, m.pf_topk_sb, m.union_tests)).collect();
        let want: &[(usize, u32, u32, u32, bool, bool)] = if dgx_shapes::IS_QWEN4 {
            &[(262_144, 87_452, 97_132, 31_856, true, false), (1_048_576, 88_476, 98_156, 56_432, true, true)]
        } else {
            &[(262_144, 90_140, 99_820, 31_856, true, false)]
        };
        assert_eq!(got, want);
        assert_eq!(super::CEILING.max_ctx, dgx_shapes::MAX_CTX);
    }

    /// The sizes of the attends in the record belong to no kernel of a Muse build. Its own kernels have a fixed size, the one of the static_assert
    /// in kernels/muse/gemv.cu for each of four stages, in kernels/muse/attend.cuh and in kernels/muse/prompt.cu.
    #[test]
    #[cfg(dgx_muse)]
    fn muse_has_one_module_and_its_kernels_have_a_fixed_size() {
        let got: Vec<_> = super::MODULES.iter().map(|m| (m.max_ctx, m.union_tests)).collect();
        assert_eq!(got, [(1_048_576, false)]);
        assert_eq!(super::CEILING.max_ctx, dgx_shapes::MAX_CTX);
        let raised: Vec<_> = super::raised_smem(super::CEILING).into_iter().map(|(n, b)| (n.to_str().unwrap(), b)).collect();
        let mut want = ["muse_gemv", "muse_gemv_swiglu", "muse_gemv_swiglu_exit"].map(|n| (n, 4 * 20_992)).to_vec();
        want.extend(["muse_attend", "muse_attend_pf", "muse_attend_pf_exit", "muse_draft_attend", "muse_draft_attend_exit"].map(|n| (n, 67_584)));
        want.push(("muse_gemm16", 4 * 21_504));
        want.extend(["muse_gemm4", "muse_gemm4_swiglu", "muse_gemm4_swiglu_exit"].map(|n| (n, 3 * 29_696)));
        assert_eq!(raised, want);
    }

    #[test]
    #[cfg(dgx_muse)]
    fn every_context_of_muse_picks_its_one_module() {
        let one = &super::MODULES[0];
        for ctx in [1, 4096, 262_144, 262_145, 1_048_576] {
            assert!(std::ptr::eq(super::module_for(ctx).unwrap(), one), "context {ctx}");
        }
        assert!(super::module_for(1_048_577).is_none());
        assert!(std::ptr::eq(super::module_of(one.image().as_ptr() as usize).unwrap(), one));
        assert!(super::module_of(super::FATBIN.as_ptr() as usize + 64).is_none());
    }

    #[test]
    #[cfg(not(dgx_muse))]
    fn the_context_picks_the_module() {
        let pick = |ctx: usize| super::module_for(ctx).map(|m| m.max_ctx);
        for ctx in [1, 4096, 262_143, 262_144] {
            assert_eq!(pick(ctx), Some(262_144), "context {ctx}");
        }
        let above = dgx_shapes::IS_QWEN4.then_some(1_048_576);
        assert_eq!((pick(262_145), pick(1_048_576), pick(1_048_577)), (above, above, None));
        // The record follows the image, wherever the module came from; an image of another build has none.
        for m in super::MODULES {
            assert!(std::ptr::eq(super::module_of(m.image().as_ptr() as usize).unwrap(), m));
        }
        assert!(super::module_of(super::FATBIN.as_ptr() as usize + 64).is_none());
    }

    /// The value of DGX_TEST_CONTEXT must be a module's own context: a smaller one would quietly pick another module.
    #[test]
    fn a_test_context_names_a_module_exactly() {
        for m in super::MODULES {
            assert!(std::ptr::eq(super::by_context(&m.max_ctx.to_string()).unwrap(), m));
        }
        for v in ["", "0", "4096", "262143", "262145", "1048577", "long"] {
            assert!(super::by_context(v).is_none(), "{v:?}");
        }
    }

    #[test]
    fn a_module_with_the_others_sizes_is_refused() {
        for m in super::MODULES {
            assert_eq!(m.check(m.max_ctx, m.union_tests), Ok(()));
            let e = m.check(m.max_ctx, !m.union_tests).unwrap_err();
            assert!(e.contains("their sizes would be wrong") && e.contains(&m.describe()), "{e}");
            let e = m.check(m.max_ctx + 1, m.union_tests).unwrap_err();
            assert!(e.contains(&format!("max_ctx {} is above", m.max_ctx + 1)), "{e}");
            let image = m.image().as_ptr() as usize;
            assert!(std::ptr::eq(super::loaded(image, m.union_tests, m.max_ctx).unwrap(), m));
            assert!(super::loaded(image, !m.union_tests, m.max_ctx).is_err() && super::loaded(image, m.union_tests, m.max_ctx + 1).is_err());
        }
        assert!(super::loaded(1, true, 4096).is_err_and(|e| e.contains("not one of this build's modules")));
    }
}
