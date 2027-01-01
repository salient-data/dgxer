//! Sizes and launch rules of Muse Glimmer's own kernels (kernels/muse). Only a build with DGX_MODEL=muse has them.

use std::ffi::CStr;

/// Rows and inputs of a packed NVFP4 tile, and its bytes: 2,048 of codes, then 256 of scales.
pub const TILE_ROWS: usize = 32;
pub const TILE_K: usize = 128;
pub const TILE_BYTES: usize = 2304;

/// Most activation rows of one `muse_gemv*` launch (MUSE_GEMV_ROWS).
pub const GEMV_ROWS: usize = 64;
/// Threads in a block, and blocks of a launch: one for each SM.
pub const GEMV_THREADS: u32 = 256;
pub const GEMV_GRID: u32 = 48;

/// Blocks of a `muse_gemv*` launch by the matrix's outputs and the activation rows. The bits do not depend on it.
///
/// A block takes units of 64 outputs. attn.out and mlp.out have 104 of them, so 48 blocks leave 8 units to a last wave, in which 8 blocks run alone, and
/// one block alone reads only a small part of what the memory gives. With up to 32 rows fewer blocks are faster (take 5n). Measured are 1, 16, 32 and
/// 64 rows; 2 to 15 and 17 to 31 rows take the number of 16 and 32, and above 32 rows today's 48 stay.
pub const fn gemv_grid(outputs: usize, rows: usize) -> u32 {
    match (outputs / (2 * TILE_ROWS), rows) {
        (104, 1) => 40,
        (104, 2..=32) => 36,
        _ => GEMV_GRID,
    }
}
/// Dynamic shared memory of `muse_gemv*`: four stages of two tiles (2 x 2304) and 64 rows of 128 BF16 activations (16384).
pub const GEMV_SMEM_BYTES: u32 = 4 * (2 * TILE_BYTES + GEMV_ROWS * TILE_K * 2) as u32;
const _: () = assert!(GEMV_SMEM_BYTES == 83_968 && GEMV_SMEM_BYTES <= crate::SMEM_OPTIN, "musegemv::Stage of kernels/muse/gemv.cu");

/// `muse_gemv(w, int tile_rows, int tiles, float scale2, const bf16* x, int ldx, int rows, f32* y, int ldy)`: the sums before any rounding.
pub const GEMV: &CStr = c"muse_gemv";
/// `muse_gemv_swiglu`, same arguments, y in BF16: silu(gate) x up, rounded once.
pub const GEMV_SWIGLU: &CStr = c"muse_gemv_swiglu";
/// `muse_gemv_swiglu_exit`, y [3][rows][ldy] FP32: gate sums, up sums, product. For the tests only.
pub const GEMV_SWIGLU_EXIT: &CStr = c"muse_gemv_swiglu_exit";

/// `muse_norm(const bf16* h, int ldh, const bf16* w, int whole, bf16* x, int ldx)`, grid (rows): x = RMS(h, 1e-5) x gain. `whole`: w is the gain
/// itself (the final norm), else 1 + w.
pub const NORM: &CStr = c"muse_norm";
/// `muse_norm_add(bf16* h, int ldh, const f32* a, int lda, const bf16* w, const bf16* w2, int whole2, bf16* x, int ldx)`, grid (rows):
/// h += RMS(a, 1e-8) x (1 + w), then x = RMS(h, 1e-5) x gain 2.
pub const NORM_ADD: &CStr = c"muse_norm_add";
/// `muse_embed(const int* tokens, const u8* codes, const u8* scales, float scale2, bf16* x, int ldx)`, grid (rows).
pub const EMBED: &CStr = c"muse_embed";
pub const NORM_THREADS: u32 = 416;

/// `muse_prep(const f32* y, int ldy, const int4* seqs, int n_seq, const int* table, int width, const float2* turn, bf16* q, bf16* kv)`, grid (rows).
/// `turn` is null in a global layer, else [`turn_table`] on the device.
pub const PREP: &CStr = c"muse_prep";
pub const PREP_THREADS: u32 = 544;
/// Tokens of a page, and the BF16 values of one token in it: K and V of both heads.
pub const PAGE: usize = 64;
pub const TOKEN_VALUES: usize = 512;

/// `muse_attend(const bf16* q, const int4* seqs, int n_seq, const int* table, int width, const bf16* kv, int window, f32* part)`, any grid.
pub const ATTEND: &CStr = c"muse_attend";
pub const ATTEND_THREADS: u32 = 256;
/// Four stages of 32 keys, each with its value and 16 bytes of padding.
pub const ATTEND_SMEM_BYTES: u32 = 4 * 32 * (2 * 128 * 2 + 16);
/// Floats of one partial result, and those of a row: two key-value heads, 64 segments.
pub const PART: usize = 2080;
pub const PART_ROW: usize = 2 * 64 * PART;
/// `muse_attend_merge(const f32* part, const f32* gate, int ldg, const int4* seqs, int n_seq, int window, bf16* y, int ldy)`, grid (rows, 2).
pub const ATTEND_MERGE: &CStr = c"muse_attend_merge";
/// `muse_attend_merge_exit`, same arguments, y in FP32 before its rounding. For the tests only.
pub const ATTEND_MERGE_EXIT: &CStr = c"muse_attend_merge_exit";
pub const MERGE_THREADS: u32 = 512;
/// `muse_attend_pf(const bf16* q, const f32* gate, int ldg, const int4* seqs, int n_seq, const int* table, int width, const bf16* kv, int window,
/// f32* scratch, bf16* y, int ldy)`: the bits of [`ATTEND`] and [`ATTEND_MERGE`] for up to [`GEMM_ROWS`] rows, any grid, [`ATTEND_THREADS`],
/// [`ATTEND_SMEM_BYTES`].
pub const ATTEND_PF: &CStr = c"muse_attend_pf";
/// `muse_attend_pf_exit`, same arguments, y in FP32 before its rounding. For the tests only.
pub const ATTEND_PF_EXIT: &CStr = c"muse_attend_pf_exit";

/// Floats of the scratch area of a launch: 8 rows of 64 segments for each block. Two blocks share an area, so an odd grid counts one more.
pub const fn attend_pf_scratch(grid: u32) -> usize {
    grid.next_multiple_of(2) as usize * 8 * 64 * PART
}

/// `muse_head(f32* z, int ldz, int rows, int vocab, int real, u32* cand_key, u32* cand_id, float2* stats, u32* counter, f32* top_logit, u32* top_id,
/// f32* lse)`, grid [`GEMV_GRID`]: caps the sums in place, top 64 and log-sum-exp of each row.
pub const HEAD: &CStr = c"muse_head";
pub const HEAD_THREADS: u32 = 256;
pub const TOP: usize = 64;

/// Most rows of one launch of the prompt's products, and the threads of their blocks.
pub const GEMM_ROWS: usize = 4096;
pub const GEMM_THREADS: u32 = 512;
/// Dynamic shared memory of `muse_gemm16`: four stages of the codes of four tiles for 64 inputs with their scales, and 128 rows of 64 BF16 values.
pub const GEMM16_SMEM_BYTES: u32 = 4 * (4 * (1024 + 256) + 128 * 64 * 2);
/// And of `muse_gemm4*`: three stages of eight tiles and 128 rows of 128 codes (padded to 80 bytes) with 8 scales.
pub const GEMM4_SMEM_BYTES: u32 = 3 * (8 * TILE_BYTES as u32 + 128 * (80 + 8));
const _: () = assert!(GEMM16_SMEM_BYTES == 4 * 21_504 && GEMM16_SMEM_BYTES <= crate::SMEM_OPTIN, "musepf::w4a16::Stage of kernels/muse/prompt.cu");
const _: () = assert!(GEMM4_SMEM_BYTES == 3 * 29_696 && GEMM4_SMEM_BYTES <= crate::SMEM_OPTIN, "musepf::w4a4::Stage of kernels/muse/prompt.cu");

/// `muse_gemm16`, the arguments, the outputs and the bits of [`GEMV`] for up to [`GEMM_ROWS`] rows; any grid.
pub const GEMM16: &CStr = c"muse_gemm16";
/// `muse_quant(const bf16* x, int ldx, int rows, int n, u8* xq, u8* xs, f32* in)`, grid (rows): each row in NVFP4 with a scale of its own.
/// xq `[rows][n / 2]`, xs `[rows][n / 16]`, in `[rows]`.
pub const QUANT: &CStr = c"muse_quant";
pub const QUANT_THREADS: u32 = 256;
/// `muse_gemm4(w, int tile_rows, int tiles, float scale2, const u8* xq, const u8* xs, const f32* in, int rows, f32* y, int ldy)`: the sums before any
/// further rounding; any grid.
pub const GEMM4: &CStr = c"muse_gemm4";
/// `muse_gemm4_swiglu`, same arguments, y in BF16: silu(gate) x up, rounded once.
pub const GEMM4_SWIGLU: &CStr = c"muse_gemm4_swiglu";
/// `muse_gemm4_swiglu_exit`, y [3][rows][ldy] FP32: gate sums, up sums, product. For the tests only.
pub const GEMM4_SWIGLU_EXIT: &CStr = c"muse_gemm4_swiglu_exit";

pub mod vision;

/// The drafter's kernels that move data (kernels/muse/draft.cu).
pub mod draft {
    use std::ffi::CStr;

    /// Layers of the big model whose state the drafter reads, each behind its MLP.
    pub const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
    pub const LAYERS: usize = 5;
    pub const KV_HEADS: usize = 8;
    /// Tokens of a session that the ring holds, places of a block, and its drafts.
    pub const RING: usize = 2048;
    pub const BLOCK: usize = 16;
    pub const DRAFTS: usize = BLOCK - 1;
    /// Most blocks of a round.
    pub const LANES: usize = 8;

    /// The places of a block, behind its first one, whose drafts a round can use when `blocks` sessions draft: 15 up to four sessions, then 12, 10, 9
    /// and 7. A round has [`super::GEMV_ROWS`] rows, one of each session is its own token, and the rest is shared evenly.
    pub const fn places(blocks: usize) -> usize {
        let share = (super::GEMV_ROWS - blocks).div_ceil(blocks);
        if share < DRAFTS { share } else { DRAFTS }
    }
    /// The token at the places of a block that have none yet.
    pub const MASK: i32 = 201_818;
    /// BF16 values of one token in the ring: key and value of 128 for each head of each layer. And those of a lane.
    pub const TOKEN: usize = LAYERS * KV_HEADS * 256;
    pub const LANE: usize = TOKEN * RING;

    /// `muse_draft_taps(const bf16* h, bf16* out)`, grid (rows): out is the tap's first value in `[rows][5 x 6656]`.
    pub const TAKE: &CStr = c"muse_draft_taps";
    pub const TAKE_THREADS: u32 = 416;
    /// `muse_draft_wide(const bf16* x, int ldx, f32* out, int ldo)`, grid (rows), [`TAKE_THREADS`].
    pub const WIDE: &CStr = c"muse_draft_wide";
    /// `muse_draft_keep(const bf16* waiting, const int4* list, int n, const u32* take, bf16* ring)`, grid (rows). `waiting` `[rows][TOKEN]`.
    pub const KEEP: &CStr = c"muse_draft_keep";
    pub const KEEP_THREADS: u32 = 256;
    /// `muse_draft_blocks(const u32* active, const u32* len, const i32* last_token, int n, u32 limit, handle, int4* list, u32* count, i32* tokens)`.
    pub const BLOCKS: &CStr = c"muse_draft_blocks";
    pub const BLOCKS_THREADS: u32 = 32;
    /// `muse_draft_store(const int4* list, const u32* count, const i32* drafts, int n, const u32* cap, const u32* room, const u32* emitted_total,
    /// u32* active, u32* n_drafts, i32* draft_tok, i32* draft_q_ids, f32* draft_q_p, i32* ring)`.
    pub const STORE: &CStr = c"muse_draft_store";
    pub const STORE_THREADS: u32 = 512;

    /// Values of a convolution's coefficients: two sides of two taps for 416 groups of 16 values. And of one side.
    pub const CONV: usize = 1664;
    pub const SIDE: usize = CONV / 2;
    /// Sums of the product of keys, values and queries, and of the first two alone.
    pub const ATTN_IN: usize = 6144;
    pub const KV_IN: usize = 2048;
    /// Candidates of a place, and values of a place's vector in the selector.
    pub const TOP: usize = 16;
    pub const RANK: usize = 256;
    pub const VOCAB: usize = 202_048;

    /// `muse_draft_embed(const i32* tokens, const u8* codes, const u8* scales, float scale2, bf16* x, int ldx)`, grid (rows).
    pub const EMBED: &CStr = c"muse_draft_embed";
    /// `muse_draft_norm(const f32* v, int ldv, int rounded, const bf16* w, bf16* x, int ldx, bf16* h, int ldh)`, grid (rows).
    pub const NORM: &CStr = c"muse_draft_norm";
    /// `muse_draft_conv(const bf16* x, int ldx, const bf16* base, const bf16* d, int ldd, bf16* y, int ldy)`, grid (rows).
    pub const CONVOLVE: &CStr = c"muse_draft_conv";
    /// `muse_draft_conv_add(const f32* x, int ldx, const bf16* base, const bf16* d, int ldd, const bf16* h, int ldh, f32* out, int ldo)`, grid (rows).
    pub const CONVOLVE_ADD: &CStr = c"muse_draft_conv_add";
    /// `muse_draft_silu(const f32* y, int ldy, bf16* x, int ldx)`, grid (rows).
    pub const SILU: &CStr = c"muse_draft_silu";
    /// Threads of the five kernels above.
    pub const ROW_THREADS: u32 = 416;
    /// `muse_draft_heads(const f32* y, int ldy, const int4* list, int n, int blocks, const float2* turn, const bf16* w, bf16* q, bf16* kv, int ldkv)`,
    /// grid (rows).
    pub const HEADS: &CStr = c"muse_draft_heads";
    pub const HEADS_THREADS: u32 = 640;
    /// `muse_draft_gemm(const bf16* x, int ldx, int rows, const bf16* w, int inputs, bf16* y, int ldy)`, grid (outputs / 64, rows / 64 rounded up).
    pub const GEMM: &CStr = c"muse_draft_gemm";
    pub const GEMM_THREADS: u32 = 128;
    /// `muse_draft_top(const f32* z, int ldz, i32* top, bf16* value)`, grid (rows).
    pub const TOP16: &CStr = c"muse_draft_top";
    pub const TOP16_THREADS: u32 = 1024;
    /// `muse_draft_walk(const i32* top, const bf16* value, const bf16* s, const bf16* pred, const bf16* succ, const int4* list, int places,
    /// i32* out, f32* scores)`, grid (blocks).
    pub const WALK: &CStr = c"muse_draft_walk";
    pub const WALK_THREADS: u32 = 512;

    /// `muse_draft_attend(const bf16* q, const bf16* own, const bf16* ring, int layer, const int4* list, bf16* y, int ldy)`, grid (blocks, 8),
    /// [`super::ATTEND_SMEM_BYTES`].
    pub const ATTEND: &CStr = c"muse_draft_attend";
    /// `muse_draft_attend_exit`, same arguments, y in FP32 before its rounding. For the tests only.
    pub const ATTEND_EXIT: &CStr = c"muse_draft_attend_exit";
    pub const ATTEND_THREADS: u32 = 256;

    /// Checks rows that a kernel here reads or writes 16 bytes at a time: their address, the values from one to the next, and how many it takes of each.
    /// `size`: bytes of a value.
    ///
    /// # Panics
    /// On rows that would be read or written at a wrong place.
    pub fn check_rows(what: &str, at: u64, ld: usize, n: usize, size: usize) {
        assert!(at != 0 && at.is_multiple_of(16) && (ld * size).is_multiple_of(16) && ld >= n, "{what} at {at:#x}, {ld} values from one row to the next, {n} used");
    }

    /// Checks the sizes of a `muse_draft_gemm` launch and gives its grid.
    ///
    /// # Panics
    /// On a matrix that is not in whole tiles.
    pub fn gemm_grid(outputs: usize, inputs: usize, rows: usize) -> (u32, u32) {
        assert!(outputs > 0 && outputs.is_multiple_of(64) && inputs > 0 && inputs.is_multiple_of(32) && rows > 0, "a matrix of {outputs} x {inputs}, {rows} rows");
        ((outputs / 64) as u32, rows.div_ceil(64) as u32)
    }

    /// Checks a list that the host writes for `muse_draft_keep`: {first row, rows, position of the first row, lane}. Rows of one launch that share a slot
    /// would be written in no order.
    ///
    /// # Panics
    /// On a launch that would read or write a wrong place.
    pub fn check_keep(list: &[[usize; 4]], rows: usize, lanes: usize) {
        let mut seen = Vec::new();
        for (i, &[row, n, pos, lane]) in list.iter().enumerate() {
            assert!(row + n <= rows && n <= RING && lane < lanes, "session {i}: {n} rows from {row} on of {rows}, lane {lane} of {lanes}");
            assert!(pos + n <= dgx_shapes::MAX_CTX && !seen.contains(&lane), "session {i}: position {pos}, lane {lane} twice or behind the context");
            seen.push(lane);
        }
        let mut parts: Vec<_> = list.iter().filter(|p| p[1] > 0).map(|p| (p[0], p[0] + p[1])).collect();
        parts.sort_unstable();
        assert!(parts.windows(2).all(|p| p[0].1 <= p[1].0), "a row of the launch belongs to two sessions: {parts:?}");
    }
}

/// The window layers' two tables of cosine and sine: `[2][1024][64][2]` FP32, the angles position x 500000^(-j / 64) of the positions 1024 i, then of
/// the positions i. `muse_prep` adds the two angles by the addition theorem. Computed in f64 and rounded once.
pub fn turn_table() -> Vec<f32> {
    let mut v = Vec::with_capacity(2 * 1024 * 64 * 2);
    for step in [1024.0f64, 1.0] {
        for i in 0..1024 {
            for j in 0..64 {
                let (s, c) = (step * i as f64 * 500_000f64.powf(-(j as f64) / 64.0)).sin_cos();
                v.extend([c as f32, s as f32]);
            }
        }
    }
    v
}

/// Muse's part of [`crate::raised_smem`].
pub fn raised_smem() -> Vec<(&'static CStr, u32)> {
    let mut list = [GEMV, GEMV_SWIGLU, GEMV_SWIGLU_EXIT].map(|n| (n, GEMV_SMEM_BYTES)).to_vec();
    list.extend([ATTEND, ATTEND_PF, ATTEND_PF_EXIT, draft::ATTEND, draft::ATTEND_EXIT].map(|n| (n, ATTEND_SMEM_BYTES)));
    list.push((GEMM16, GEMM16_SMEM_BYTES));
    list.extend([GEMM4, GEMM4_SWIGLU, GEMM4_SWIGLU_EXIT].map(|n| (n, GEMM4_SMEM_BYTES)));
    list
}

/// Values that a kernel writes for one activation row: the matrix's rows, or half of them for the SwiGLU forms, where gate and up make one value.
fn row_outputs(kernel: &CStr, outputs: usize) -> usize {
    if [GEMV_SWIGLU, GEMV_SWIGLU_EXIT, GEMM4_SWIGLU, GEMM4_SWIGLU_EXIT].contains(&kernel) { outputs / 2 } else { outputs }
}

/// Checks what `muse_gemv*` takes for granted; its copies are 16 bytes long, and a block issues three steps before it looks at their count. `x`: the
/// activations' device address, `ldx`: values in a row, `outputs`: the matrix's rows, gate and up together for the SwiGLU forms, `ldy`: values from one
/// output row to the next.
///
/// # Panics
/// On a launch that would read or write a wrong place.
#[allow(clippy::too_many_arguments)]
pub fn check_gemv(kernel: &CStr, x: u64, ldx: usize, rows: usize, outputs: usize, inputs: usize, ldy: usize) {
    assert!((1..=GEMV_ROWS).contains(&rows), "muse_gemv: {rows} rows, allowed are 1 to {GEMV_ROWS}");
    assert!(x.is_multiple_of(16) && ldx.is_multiple_of(8) && ldx >= inputs, "muse_gemv: activations at {x:#x} with rows of {ldx} values for {inputs} inputs");
    assert!(inputs >= 3 * TILE_K && inputs.is_multiple_of(TILE_K) && outputs > 0 && outputs.is_multiple_of(2 * TILE_ROWS), "muse_gemv: a matrix of {outputs} x {inputs}");
    assert!(ldy >= row_outputs(kernel, outputs), "{kernel:?}: rows of {ldy} for {} outputs", row_outputs(kernel, outputs));
}

/// Checks what `muse_gemm16` takes for granted: [`check_gemv`]'s rules, but up to [`GEMM_ROWS`] rows and whole groups of four tiles.
/// It writes two outputs at once, 8 bytes.
///
/// # Panics
/// On a launch that would read or write a wrong place.
#[allow(clippy::too_many_arguments)]
pub fn check_gemm16(x: u64, ldx: usize, rows: usize, outputs: usize, inputs: usize, y: u64, ldy: usize) {
    assert!((1..=GEMM_ROWS).contains(&rows), "muse_gemm16: {rows} rows, allowed are 1 to {GEMM_ROWS}");
    assert!(x.is_multiple_of(16) && ldx.is_multiple_of(8) && ldx >= inputs, "muse_gemm16: activations at {x:#x} with rows of {ldx} values for {inputs} inputs");
    assert!(inputs >= 2 * TILE_K && inputs.is_multiple_of(TILE_K) && outputs > 0 && outputs.is_multiple_of(4 * TILE_ROWS), "muse_gemm16: a matrix of {outputs} x {inputs}");
    assert!(y.is_multiple_of(8) && ldy.is_multiple_of(2) && ldy >= outputs, "muse_gemm16: outputs at {y:#x} with rows of {ldy} for {outputs}");
}

/// Checks what `muse_quant` takes for granted: it reads 16 bytes at a time and writes 8 bytes of codes for each 16 values.
///
/// # Panics
/// On a launch that would read or write a wrong place.
pub fn check_quant(x: u64, ldx: usize, rows: usize, n: usize, xq: u64) {
    assert!((1..=GEMM_ROWS).contains(&rows), "muse_quant: {rows} rows, allowed are 1 to {GEMM_ROWS}");
    assert!(n > 0 && n.is_multiple_of(16) && ldx >= n && ldx.is_multiple_of(8), "muse_quant: {n} values of rows of {ldx}");
    assert!(x.is_multiple_of(16) && xq.is_multiple_of(8), "muse_quant: values at {x:#x}, codes at {xq:#x}");
}

/// Checks what `muse_gemm4*` takes for granted. `xq` and `xs`: the device addresses of the codes and of the block scales, `outputs`:
/// the matrix's rows, gate and up together for the SwiGLU forms. The copies are 16 bytes of codes and 8 of scales.
///
/// # Panics
/// On a launch that would read or write a wrong place.
#[allow(clippy::too_many_arguments)]
pub fn check_gemm4(kernel: &CStr, xq: u64, xs: u64, rows: usize, outputs: usize, inputs: usize, y: u64, ldy: usize) {
    assert!((1..=GEMM_ROWS).contains(&rows), "muse_gemm4: {rows} rows, allowed are 1 to {GEMM_ROWS}");
    assert!(xq.is_multiple_of(16) && xs.is_multiple_of(8), "muse_gemm4: codes at {xq:#x}, scales at {xs:#x}");
    let n = row_outputs(kernel, outputs);
    assert!(y.is_multiple_of(8) && ldy.is_multiple_of(2) && ldy >= n, "{kernel:?}: outputs at {y:#x} with rows of {ldy} for {n}");
    assert!(inputs >= 2 * TILE_K && inputs.is_multiple_of(TILE_K) && outputs > 0 && outputs.is_multiple_of(8 * TILE_ROWS), "muse_gemm4: a matrix of {outputs} x {inputs}");
}

/// Checks what `muse_attend_pf` takes for granted: it copies keys and reads the gate 16 bytes at a time, and writes four outputs at once.
/// `y` counts for both forms; the FP32 form writes 16 bytes.
///
/// # Panics
/// On a launch that would read or write a wrong place.
#[allow(clippy::too_many_arguments)]
pub fn check_attend_pf(rows: usize, q: u64, gate: u64, ldg: usize, kv: u64, scratch: u64, y: u64, ldy: usize) {
    assert!((1..=GEMM_ROWS).contains(&rows), "muse_attend_pf: {rows} rows, allowed are 1 to {GEMM_ROWS}");
    assert!(q.is_multiple_of(4) && kv.is_multiple_of(16) && scratch.is_multiple_of(16), "muse_attend_pf: queries at {q:#x}, keys at {kv:#x}, scratch at {scratch:#x}");
    assert!(gate.is_multiple_of(16) && ldg.is_multiple_of(4) && ldg >= 4096, "muse_attend_pf: gate at {gate:#x} with rows of {ldg}");
    assert!(y.is_multiple_of(16) && ldy.is_multiple_of(4) && ldy >= 4096, "muse_attend_pf: outputs at {y:#x} with rows of {ldy}");
}

/// Checks what `muse_norm` takes for granted: it reads and writes a row 16 bytes at a time. `h`, `w` and `x` are device addresses.
///
/// # Panics
/// On a launch that would read or write a wrong place.
pub fn check_norm(h: u64, ldh: usize, w: u64, x: u64, ldx: usize) {
    for (what, p, ld) in [("rows", h, ldh), ("outputs", x, ldx)] {
        assert!(p.is_multiple_of(16) && ld.is_multiple_of(8) && ld >= dgx_shapes::HIDDEN, "muse_norm: {what} at {p:#x}, {ld} values from one to the next");
    }
    assert!(w.is_multiple_of(2), "muse_norm: weights at {w:#x}");
}

/// Checks what `muse_norm_add` takes for granted: [`check_norm`]'s rules, and `a` in FP32, 16 bytes at a time.
///
/// # Panics
/// On a launch that would read or write a wrong place.
#[allow(clippy::too_many_arguments)]
pub fn check_norm_add(h: u64, ldh: usize, a: u64, lda: usize, w: u64, w2: u64, x: u64, ldx: usize) {
    check_norm(h, ldh, w, x, ldx);
    assert!(a.is_multiple_of(16) && lda.is_multiple_of(4) && lda >= dgx_shapes::HIDDEN, "muse_norm_add: sums at {a:#x}, {lda} values from one row to the next");
    assert!(w2.is_multiple_of(2), "muse_norm_add: second weights at {w2:#x}");
}

/// Checks what `muse_embed` takes for granted: it reads 8 bytes of codes and writes 16 bytes at a time. The tokens themselves must lie below the
/// vocabulary's size; they stand on the device, so nothing here sees them.
///
/// # Panics
/// On a launch that would read or write a wrong place.
pub fn check_embed(tokens: u64, codes: u64, x: u64, ldx: usize) {
    assert!(tokens.is_multiple_of(4) && codes.is_multiple_of(8), "muse_embed: tokens at {tokens:#x}, codes at {codes:#x}");
    assert!(x.is_multiple_of(16) && ldx.is_multiple_of(8) && ldx >= dgx_shapes::HIDDEN, "muse_embed: outputs at {x:#x} with rows of {ldx}");
}

/// Checks the list of sequences that `muse_prep`, `muse_attend*` and `muse_attend_pf*` read. `list`: {first row, rows, position of the first row} of
/// each sequence, `width`: pages in a sequence's row of the table, `rows`: the rows of the launch. No row may belong to two sequences.
///
/// # Panics
/// On a launch that would read or write a wrong place.
pub fn check_seqs(seqs: u64, table: u64, list: &[[usize; 3]], width: usize, rows: usize) {
    assert!(seqs.is_multiple_of(16) && table.is_multiple_of(4), "sequences at {seqs:#x}, table at {table:#x}");
    let mut taken = vec![false; rows];
    for (i, &[row, n, pos]) in list.iter().enumerate() {
        assert!(n > 0 && row + n <= rows, "sequence {i}: {n} rows from {row} on in a launch of {rows}");
        assert!(pos + n <= dgx_shapes::MAX_CTX && (pos + n - 1) / PAGE < width, "sequence {i}: positions {pos} to {} with {width} pages", pos + n - 1);
        assert!(!taken[row..row + n].contains(&true), "sequence {i}: a row of another sequence");
        taken[row..row + n].fill(true);
    }
}

/// [`check_seqs`] for a captured round. Its list is written on the device before each launch, so only its shape can be checked here: `lanes` sequences
/// with any number of rows or none, `rows` of them together or fewer. The kernels skip a sequence without rows and a row without a sequence.
///
/// # Panics
/// On a launch that would read or write a wrong place.
pub fn check_lanes(seqs: u64, table: u64, lanes: usize, width: usize, rows: usize) {
    assert!(seqs.is_multiple_of(16) && table.is_multiple_of(4), "sequences at {seqs:#x}, table at {table:#x}");
    assert!((1..=GEMV_ROWS).contains(&rows) && (1..=GEMV_ROWS).contains(&lanes) && width > 0, "a round of {rows} rows for {lanes} lanes with {width} pages");
}

/// Checks what `muse_prep` takes for granted, beside [`check_seqs`]. A row of `y` holds the queries, keys and values, 4,608 sums. `turn`: 0 in a global
/// layer. The keys must lie where the attention can copy them 16 bytes at a time.
///
/// # Panics
/// On a launch that would read or write a wrong place.
pub fn check_prep(y: u64, ldy: usize, turn: u64, q: u64, kv: u64) {
    assert!(y.is_multiple_of(4) && ldy >= 4096 + TOKEN_VALUES, "muse_prep: sums at {y:#x} with rows of {ldy}");
    assert!(turn.is_multiple_of(8) && q.is_multiple_of(4) && kv.is_multiple_of(16), "muse_prep: turns at {turn:#x}, queries at {q:#x}, keys at {kv:#x}");
}

/// Checks what `muse_attend` takes for granted, beside [`check_seqs`]: `part` is read 16 bytes at a time by the merge.
///
/// # Panics
/// On a launch that would read or write a wrong place.
pub fn check_attend(q: u64, kv: u64, part: u64) {
    assert!(q.is_multiple_of(4) && kv.is_multiple_of(16) && part.is_multiple_of(16), "muse_attend: queries at {q:#x}, keys at {kv:#x}, partial results at {part:#x}");
}

/// Checks what `muse_attend_merge*` takes for granted, beside [`check_seqs`]: it writes four outputs at once, 8 bytes, or 16 in the FP32 form.
///
/// # Panics
/// On a launch that would read or write a wrong place.
pub fn check_attend_merge(kernel: &CStr, part: u64, gate: u64, ldg: usize, y: u64, ldy: usize) {
    let bytes = if kernel == ATTEND_MERGE_EXIT { 16 } else { 8 };
    assert!(part.is_multiple_of(16), "{kernel:?}: partial results at {part:#x}");
    assert!(gate.is_multiple_of(16) && ldg.is_multiple_of(4) && ldg >= 4096, "{kernel:?}: gate at {gate:#x} with rows of {ldg}");
    assert!(y.is_multiple_of(bytes) && ldy.is_multiple_of(4) && ldy >= 4096, "{kernel:?}: outputs at {y:#x} with rows of {ldy}");
}

/// Checks what `muse_head` takes for granted. A block keeps its slice of the logits in shared memory, at least 64 and at most 5,184 of them, in whole
/// groups of 8; the last block to finish keeps 64 candidates of every block in the same place. `real`: the tokens that exist, `grid`: the blocks.
///
/// # Panics
/// On a launch that would read or write a wrong place, or leave logits out.
pub fn check_head(ldz: usize, vocab: usize, real: usize, grid: u32) {
    const SLICE_MAX: usize = 5184;
    let grid = grid as usize;
    assert!(vocab.is_multiple_of(8) && (1..=vocab).contains(&real) && ldz >= vocab, "muse_head: {real} tokens of {vocab} in rows of {ldz}");
    assert!(grid > 0 && grid * TOP <= SLICE_MAX, "muse_head: {grid} blocks");
    let (least, most) = (vocab / 8 / grid * 8, (vocab / 8).div_ceil(grid) * 8);
    assert!(least >= TOP && most <= SLICE_MAX, "muse_head: slices of {least} to {most} logits for {grid} blocks");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each launch in turn with one argument wrong: the check must refuse it. Without the wrong argument it must not.
    #[test]
    fn blocks_of_a_product() {
        // attn.out and mlp.out, at each number of rows where the choice changes.
        assert_eq!([1, 2, 16, 32, 33, 64].map(|rows| gemv_grid(6656, rows)), [40, 36, 36, 36, 48, 48]);
        // attn.in, mlp.in and the head keep one block for each SM.
        for outputs in [8704, 39_936, 202_048] {
            assert!((1..=GEMV_ROWS).all(|rows| gemv_grid(outputs, rows) == GEMV_GRID));
        }
    }

    #[test]
    fn the_checks_refuse_each_wrong_launch() {
        let refuses = |f: &(dyn Fn() + std::panic::RefUnwindSafe)| std::panic::catch_unwind(f).is_err();
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let mut wrong = Vec::new();
        let mut see = |name: &str, want: bool, f: &(dyn Fn() + std::panic::RefUnwindSafe)| if refuses(f) != want { wrong.push(name.to_string()) };

        // attn.in: 8,704 outputs; mlp.in: 39,936 rows of the matrix, 19,968 outputs.
        see("gemv", false, &|| check_gemv(GEMV, 0x1000, 6656, 64, 8704, 6656, 8704));
        see("gemv, short output row", true, &|| check_gemv(GEMV, 0x1000, 6656, 64, 8704, 6656, 8703));
        see("gemv, output rows of 0", true, &|| check_gemv(GEMV, 0x1000, 6656, 64, 8704, 6656, 0));
        for k in [GEMV_SWIGLU, GEMV_SWIGLU_EXIT] {
            see("swiglu", false, &|| check_gemv(k, 0x1000, 6656, 64, 39_936, 6656, 19_968));
            see("swiglu, short output row", true, &|| check_gemv(k, 0x1000, 6656, 64, 39_936, 6656, 19_967));
        }
        see("gemv is no swiglu", true, &|| check_gemv(GEMV, 0x1000, 6656, 64, 39_936, 6656, 19_968));

        see("gemm16", false, &|| check_gemm16(0x1000, 6656, 4096, 8704, 6656, 0x1008, 8704));
        see("gemm16, y at 4 bytes", true, &|| check_gemm16(0x1000, 6656, 4096, 8704, 6656, 0x1004, 8704));
        see("gemm16, odd output row", true, &|| check_gemm16(0x1000, 6656, 4096, 8704, 6656, 0x1008, 8705));
        see("gemm16, short output row", true, &|| check_gemm16(0x1000, 6656, 4096, 8704, 6656, 0x1008, 8702));

        see("gemm4", false, &|| check_gemm4(GEMM4, 0x1000, 0x1000, 4096, 6656, 19_968, 0x1008, 6656));
        see("gemm4, short output row", true, &|| check_gemm4(GEMM4, 0x1000, 0x1000, 4096, 6656, 19_968, 0x1008, 6654));
        for k in [GEMM4_SWIGLU, GEMM4_SWIGLU_EXIT] {
            see("gemm4 swiglu", false, &|| check_gemm4(k, 0x1000, 0x1000, 4096, 39_936, 6656, 0x1008, 19_968));
            see("gemm4 swiglu, short output row", true, &|| check_gemm4(k, 0x1000, 0x1000, 4096, 39_936, 6656, 0x1008, 19_966));
        }

        see("keep", false, &|| draft::check_keep(&[[3, 5, 100, 1], [0, 3, 0, 0], [2, 0, 9, 2]], 8, 3));
        see("keep, a row for two sessions", true, &|| draft::check_keep(&[[2, 5, 100, 1], [0, 3, 0, 0]], 8, 3));
        see("keep, the same rows twice", true, &|| draft::check_keep(&[[0, 3, 100, 1], [0, 3, 0, 0]], 8, 3));
        see("keep, a lane twice", true, &|| draft::check_keep(&[[0, 3, 100, 1], [3, 3, 0, 1]], 8, 3));

        see("head", false, &|| check_head(202_048, 202_048, 202_048, GEMV_GRID));
        for grid in [39, 81] {
            see("head, the smallest and the largest grid", false, &|| check_head(202_048, 202_048, 202_048, grid));
        }
        for grid in [0, 38, 82] {
            see("head, grid", true, &|| check_head(202_048, 202_048, 202_048, grid));
        }
        see("head, columns left over", true, &|| check_head(202_052, 202_052, 202_048, GEMV_GRID));
        see("head, more tokens than logits", true, &|| check_head(202_048, 202_048, 202_049, GEMV_GRID));
        see("head, short row", true, &|| check_head(202_040, 202_048, 202_048, GEMV_GRID));
        see("head, slices under 64", true, &|| check_head(2048, 2048, 2048, GEMV_GRID));

        see("attend_pf", false, &|| check_attend_pf(4096, 0x1004, 0x1000, 4096, 0x1000, 0x1000, 0x1000, 4096));
        see("attend_pf, y at 8 bytes", true, &|| check_attend_pf(4096, 0x1004, 0x1000, 4096, 0x1000, 0x1000, 0x1008, 4096));
        see("attend_pf, short output row", true, &|| check_attend_pf(4096, 0x1004, 0x1000, 4096, 0x1000, 0x1000, 0x1000, 4092));

        see("norm", false, &|| check_norm(0x1010, 6664, 0x1002, 0x1010, 6656));
        see("norm, rows at 8 bytes", true, &|| check_norm(0x1008, 6664, 0x1002, 0x1010, 6656));
        see("norm, rows 4 values off", true, &|| check_norm(0x1010, 6660, 0x1002, 0x1010, 6656));
        see("norm, short row", true, &|| check_norm(0x1010, 6648, 0x1002, 0x1010, 6656));
        see("norm, outputs at 8 bytes", true, &|| check_norm(0x1010, 6664, 0x1002, 0x1008, 6656));
        see("norm, short output row", true, &|| check_norm(0x1010, 6664, 0x1002, 0x1010, 6648));
        see("norm, weights at an odd byte", true, &|| check_norm(0x1010, 6664, 0x1001, 0x1010, 6656));
        see("norm_add", false, &|| check_norm_add(0x1010, 6656, 0x1010, 6660, 0x1002, 0x1002, 0x1010, 6656));
        see("norm_add, short row of h", true, &|| check_norm_add(0x1010, 6648, 0x1010, 6660, 0x1002, 0x1002, 0x1010, 6656));
        see("norm_add, sums at 8 bytes", true, &|| check_norm_add(0x1010, 6656, 0x1008, 6660, 0x1002, 0x1002, 0x1010, 6656));
        see("norm_add, sums 2 values off", true, &|| check_norm_add(0x1010, 6656, 0x1010, 6658, 0x1002, 0x1002, 0x1010, 6656));
        see("norm_add, short sums", true, &|| check_norm_add(0x1010, 6656, 0x1010, 6652, 0x1002, 0x1002, 0x1010, 6656));
        see("norm_add, second weights at an odd byte", true, &|| check_norm_add(0x1010, 6656, 0x1010, 6660, 0x1002, 0x1001, 0x1010, 6656));
        see("embed", false, &|| check_embed(0x1004, 0x1008, 0x1010, 6656));
        see("embed, tokens at 2 bytes", true, &|| check_embed(0x1002, 0x1008, 0x1010, 6656));
        see("embed, codes at 4 bytes", true, &|| check_embed(0x1004, 0x1004, 0x1010, 6656));
        see("embed, outputs at 8 bytes", true, &|| check_embed(0x1004, 0x1008, 0x1008, 6656));
        see("embed, short output row", true, &|| check_embed(0x1004, 0x1008, 0x1010, 6648));

        // Two sequences with a free row between them; the second one ends on the last place of page 32.
        see("sequences", false, &|| check_seqs(0x1010, 0x1004, &[[0, 2, 0], [3, 64, 2048]], 33, 67));
        see("sequences at 8 bytes", true, &|| check_seqs(0x1008, 0x1004, &[[0, 2, 0], [3, 64, 2048]], 33, 67));
        see("a page too few", true, &|| check_seqs(0x1010, 0x1004, &[[0, 2, 0], [3, 64, 2049]], 33, 67));
        see("a row behind the launch", true, &|| check_seqs(0x1010, 0x1004, &[[0, 2, 0], [3, 64, 2048]], 33, 66));
        see("a row in two sequences", true, &|| check_seqs(0x1010, 0x1004, &[[0, 4, 0], [3, 64, 2048]], 33, 67));
        see("a sequence without rows", true, &|| check_seqs(0x1010, 0x1004, &[[0, 0, 5]], 33, 67));
        see("the last position", false, &|| check_seqs(0x1010, 0x1004, &[[0, 1, 1_048_575]], 20_000, 1));
        see("behind the last position", true, &|| check_seqs(0x1010, 0x1004, &[[0, 1, 1_048_576]], 20_000, 1));

        see("a round, one lane of eight", false, &|| check_lanes(0x1010, 0x1004, 8, 33, 1));
        see("a round, every lane", false, &|| check_lanes(0x1010, 0x1004, 8, 33, 8));
        see("a round without rows", true, &|| check_lanes(0x1010, 0x1004, 8, 33, 0));
        see("a round, drafts of one lane", false, &|| check_lanes(0x1010, 0x1004, 1, 33, 16));
        see("a round, every row", false, &|| check_lanes(0x1010, 0x1004, 8, 33, 64));
        see("a round, too many rows", true, &|| check_lanes(0x1010, 0x1004, 8, 33, 65));
        see("a round, sequences at 8 bytes", true, &|| check_lanes(0x1008, 0x1004, 8, 33, 1));
        see("a round, table at 2 bytes", true, &|| check_lanes(0x1010, 0x1002, 8, 33, 1));
        see("a round without pages", true, &|| check_lanes(0x1010, 0x1004, 8, 0, 1));

        see("prep", false, &|| check_prep(0x1004, 4608, 0, 0x1004, 0x1010));
        see("prep, short row", true, &|| check_prep(0x1004, 4607, 0, 0x1004, 0x1010));
        see("prep, turns at 4 bytes", true, &|| check_prep(0x1004, 4608, 0x1004, 0x1004, 0x1010));
        see("prep, queries at 2 bytes", true, &|| check_prep(0x1004, 4608, 0, 0x1002, 0x1010));
        see("prep, keys at 4 bytes", true, &|| check_prep(0x1004, 4608, 0, 0x1004, 0x1004));
        see("attend", false, &|| check_attend(0x1004, 0x1010, 0x1010));
        see("attend, keys at 8 bytes", true, &|| check_attend(0x1004, 0x1008, 0x1010));
        see("attend, partial results at 8 bytes", true, &|| check_attend(0x1004, 0x1010, 0x1008));
        see("merge", false, &|| check_attend_merge(ATTEND_MERGE, 0x1010, 0x1010, 4100, 0x1008, 4096));
        see("merge, outputs at 4 bytes", true, &|| check_attend_merge(ATTEND_MERGE, 0x1010, 0x1010, 4100, 0x1004, 4096));
        see("merge in FP32, outputs at 8 bytes", true, &|| check_attend_merge(ATTEND_MERGE_EXIT, 0x1010, 0x1010, 4100, 0x1008, 4096));
        see("merge, gate at 8 bytes", true, &|| check_attend_merge(ATTEND_MERGE, 0x1010, 0x1008, 4100, 0x1008, 4096));
        see("merge, short gate", true, &|| check_attend_merge(ATTEND_MERGE, 0x1010, 0x1010, 4092, 0x1008, 4096));
        see("merge, short output row", true, &|| check_attend_merge(ATTEND_MERGE, 0x1010, 0x1010, 4100, 0x1008, 4092));
        std::panic::set_hook(hook);
        assert!(wrong.is_empty(), "judged wrongly: {wrong:?}");
    }
}
