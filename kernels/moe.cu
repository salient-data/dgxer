// MoE routing and expert kernels (family prefix `moe_`).
//
// One MoE block per layer is two launches:
//
//   moe_route    router GEMV over 513 outputs (512 experts + the shared-expert
//                gate); after a grid barrier, softmax, top-10, renormalise and
//                sigmoid of the shared gate, one warp per row; then the last
//                block builds a plan that lists every distinct expert once with
//                its rows. It also zeroes the counters moe_experts uses, so the
//                pair needs no host work and can be captured in a graph.
//   moe_experts  every planned expert (and the shared expert) for all of its
//                rows: gate-up GEMV, SwiGLU, down GEMV, and a fixed-order
//                weighted sum into the output.
//
// moe_plan_from_topk builds the same plan from given top-k ids and weights
// (tests, benchmarks, prefill). moe_pack_nvfp4, moe_fp8_block_scales and
// moe_pack_fp8 write the weight layouts described below.
//
// ---------------------------------------------------------------------------
// Fragment convention (all GEMVs here)
//
// mma.sync m16n8k16 BF16: A = activations (16 rows), B = weights (8 outputs).
// Within each 32-wide K chunk, lane t (= lane & 3) owns physical K positions
// 8t .. 8t+7: mma step 0 uses 8t .. 8t+3, step 1 uses 8t+4 .. 8t+7, and the
// pairs (8t+4s, 8t+4s+1) and (8t+4s+2, 8t+4s+3) play the roles of the logical
// k pairs (2t, 2t+1) and (2t+8, 2t+9). A and B use the same permutation, so
// the product is unchanged, and one 16-byte load of a BF16 activation row
// feeds both steps. Lane g (= lane >> 2) owns output row g of each 8-row n-tile.
//
// ---------------------------------------------------------------------------
// NVFP4 tile ("T4"): 32 output rows x 128 K, 144 uint4 = 2304 bytes.
//
//   uint4 [q*32 + lane], q = 0..3 (the 32-wide K chunk), lane = 4g + t:
//     u32 word j (n-tile 0..3) holds the 8 E2M1 codes of tile row 8j+g at
//     tile K positions 32q + 8t + i, i = 0..7, code i at bit 4*P[i] with
//     P = {0,4,1,5,2,6,3,7}: codes i and i+1 of each mma half sit 16 bits
//     apart, so one shift-mask-FMA turns a pair into BF16x2.
//   uint4 [128 + 2g + h], h = 0..1: byte 4q + j is the E4M3 block scale of
//     tile row 8j+g for K group 2q + h (16 K per group). Lane (g, t) reads
//     entry 2g + (t >> 1).
//
// The block scale multiplies the E2M1 value in BF16 before the mma; the
// product has at most 6 significant bits, so it is exact. weight_scale_2
// (one FP32 per projection per expert) multiplies the FP32 sums at the end.
//
// Routed experts of one layer, expert e at uint4 offset e * MOE_EXP_U4:
//   gate-up: 40 slices x 20 K tiles (slice-major, K tiles contiguous). Slice s
//            holds gate rows 16s .. 16s+15 as tile rows 0..15 and up rows
//            16s .. 16s+15 as tile rows 16..31, so a lane holds the gate and
//            up sums of the same intermediate index and SwiGLU needs no shuffle.
//   down:    80 slices x 5 K tiles at offset MOE_EXP_GU_U4; slice s = rows
//            32s .. 32s+31 of down_proj [2560, 640].
// Scale-2 table: float s2[e*3 + {0,1,2}] = gate, up, down weight_scale_2.
// Bytes per expert are exactly the checkpoint's: 2,764,800.
//
// FP8 tile ("T8"), the shared expert: 32 output rows x 64 K, 129 uint4.
//   uint4 [i*32 + lane], i = 2q + p (q = 32-wide K chunk 0..1, p = n-tile
//     pair 0..1): u32 word 2jj + s holds tile row 8(2p+jj)+g at tile K
//     positions 32q + 8t + 4s + {0,1,2,3}, stored as bytes {0,2,1,3} so that
//     bytes 0 and 2 form the first BF16x2 and bytes 1 and 3 the second.
//   uint4 [128]: the FP32 block scales of n-tiles 0..3 (one 128x128 block
//     covers each n-tile's 8 rows and the tile's 64 K).
// Shared expert: gate-up 40 slices x 40 K tiles (same gate/up interleave),
// then down 80 slices x 10 K tiles at offset MOE_SH_GU_U4.
// FP8 quantisation: per 128x128 block, scale = amax / 448, q = RNE(w / scale)
// clamped to +-448 (scale 1 for an all-zero block).
//
// ---------------------------------------------------------------------------
// moe_experts work decomposition
//
// Units, numbered in this order, one warp each:
//   A units: item i, slice s (40 per item): gate-up + SwiGLU for 16
//            intermediate values of all the item's rows -> hbuf (BF16).
//            A routed NVFP4 slice is two units, one per K half; the half
//            that arrives second adds the first's FP32 partial to its own
//            before SwiGLU (the shared expert's slices are split into 4 K
//            quarters, summed in quarter order).
//   B units: item i, slice s (80 per item): down rows 32s..32s+31 for all the
//            item's rows -> part[row][rank][...] (FP32, weight_scale_2 applied).
// Warp w takes unit w first, then units from an atomic counter. Every A unit
// is handed out before any B unit, and A units never wait, so the B units'
// waits on their item's A count cannot deadlock. Splitting the 46 KB routed
// gate-up slices keeps the last units of a layer short: with one row, the
// layer's tail is set by the units still running when the counter runs out. A B unit issues its first
// weight loads before it waits. The B unit that finishes a slice last (per
// slice counter) sums that slice for every row in a fixed order:
//   out[r][c] = sum_{k=0..9} w[r][k] * part[r][k][c], then + sg[r] * part[r][10][c].
// The order depends only on the row's own top-k ranks, so results do not
// depend on batch composition or on which warp ran what.

#include "common.cuh"
#include "stream.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stddef.h>

#include "shapes.cuh"

// The shared expert is laid out and run like a routed one (same slices, same hbuf stride).
static_assert(dgx_shape::SHARED_INTER == dgx_shape::INTER, "the shared expert shares MOE_INTER's slice counts");

#define MOE_HID (dgx_shape::HIDDEN)
#define MOE_INTER (dgx_shape::INTER)
#define MOE_NEXP (dgx_shape::NEXP)
#define MOE_TOPK (dgx_shape::TOPK)
#define MOE_RANKS (dgx_shape::TOPK + 1)  // routed ranks, then the shared expert
#define MOE_NLOGIT (dgx_shape::NEXP + 1)  // experts, then the shared-expert gate
#define MOE_LOGIT_STRIDE ((MOE_NLOGIT + 7) / 8 * 8)  // a logits row, rounded up to 8 floats (520)
// Rows per moe_experts / moe_experts_t8 launch. The *_w64 instances take
// up to MOE_MAX_ROWS_WIDE rows (the host uses them only above MOE_MAX_ROWS).
#define MOE_MAX_ROWS 32
#define MOE_MAX_ROWS_WIDE 64
#define MOE_ROUTE_MAX_ROWS 2048
#define MOE_MAX_ITEMS (MOE_NEXP + 1)  // the shared expert and every routed expert
#define MOE_MAX_MEMBERS (MOE_ROUTE_MAX_ROWS * MOE_RANKS)
#define MOE_SHARED MOE_NEXP
#define MOE_A_UNITS (MOE_INTER / 16)  // gate-up slices: 16 intermediate values each (40)
#define MOE_B_UNITS (MOE_HID / 32)    // down slices: 32 output rows each (80)
#define MOE_T4_U4 144
#define MOE_T8_U4 129
// K tiles of a gate-up slice (input HID) and of a down slice (input INTER): 128 K per T4 tile, 64 per T8 tile.
#define MOE_KT4_GU (MOE_HID / 128)    // 20
#define MOE_KT4_DN (MOE_INTER / 128)  // 5
#define MOE_KT8_GU (MOE_HID / 64)     // 40
#define MOE_KT8_DN (MOE_INTER / 64)   // 10
// The shared expert's gate-up runs as 4 K quarters of MOE_KT8_GU / 4 tiles; its prefetch treats them like a down slice's tiles.
static_assert(MOE_KT8_GU / 4 == MOE_KT8_DN, "a shared gate-up K quarter and a shared down slice have the same tile count");
#define MOE_EXP_GU_U4 (MOE_A_UNITS * MOE_KT4_GU * MOE_T4_U4)
#define MOE_EXP_DN_U4 (MOE_B_UNITS * MOE_KT4_DN * MOE_T4_U4)
#define MOE_EXP_U4 (MOE_EXP_GU_U4 + MOE_EXP_DN_U4)
#define MOE_SH_GU_U4 (MOE_A_UNITS * MOE_KT8_GU * MOE_T8_U4)
#define MOE_SH_DN_U4 (MOE_B_UNITS * MOE_KT8_DN * MOE_T8_U4)
// BF16 T16 tiles (bf16 dense mode): 32 rows x 32 K, 128 uint4, no scales. The shared expert, and each T16 routed
// expert, in the T8 slice order: gate-up MOE_A_UNITS slices x MOE_KT16_GU tiles, then down MOE_B_UNITS x MOE_KT16_DN.
#define MOE_T16_U4 128
#define MOE_KT16_GU (MOE_HID / 32)
#define MOE_KT16_DN (MOE_INTER / 32)
static_assert(MOE_KT16_GU / 4 == MOE_KT16_DN, "a T16 shared gate-up K quarter and a T16 down slice have the same tile count");
static_assert(MOE_HID % 128 == 0 && MOE_INTER % 32 == 0, "T16 K quarters and slices are whole tiles");
#define MOE_SH16_GU_U4 (MOE_A_UNITS * MOE_KT16_GU * MOE_T16_U4)
#define MOE_SH16_DN_U4 (MOE_B_UNITS * MOE_KT16_DN * MOE_T16_U4)
#define MOE_ROUTE_THREADS 128
#define MOE_HO_BLOCKS 48  // moe_experts grid size
// Not-yet-written marker for logits and hand-off words (a NaN no
// computation produces). Readers poll the data itself until no word holds it.
#define MOE_EMPTY 0xFFFFFFFFu
__device__ __forceinline__ unsigned long long moe_tag(unsigned v, int seq) {
    return ((unsigned long long)(unsigned)seq << 32) | v;
}
// Tuning (shapes.def T_MOE_ROUTE_NB): MOE_ROUTE_NB * 48 blocks >= MOE_NLOGIT, and MOE_ROUTE_NB <= 16
// (the router rows are the 16-row mma A operand). The smallest value that holds is chosen, to keep the
// router's shared memory (and so the SM's room beside moe_experts) small.
// Qwen3.8: ceil(513 / 48) = ceil(10.69) = 11. Qwen4: ceil(257 / 48) = ceil(5.35) = 6 (6 * 48 = 288 >= 257).
#define MOE_ROUTE_NB (dgx_shape::T_MOE_ROUTE_NB)  // router outputs per block (48 blocks)
#define MOE_ROUTE_SROW (MOE_HID + 32)  // shared-memory row stride in BF16: HID + 64 B pad (conflict-free)
#define MOE_ROUTE_XR 4        // activation rows staged per chunk
// Qwen3.8: (11 + 4) * 2592 * 2 = 77760. Qwen4: (6 + 4) * 2080 * 2 = 41600.
#define MOE_ROUTE_SMEM ((MOE_ROUTE_NB + MOE_ROUTE_XR) * MOE_ROUTE_SROW * 2)
static_assert(MOE_ROUTE_NB * 48 >= MOE_NLOGIT, "moe_route: 48 blocks of MOE_ROUTE_NB outputs must cover the router outputs");
static_assert(MOE_ROUTE_NB <= 16, "moe_route: the router rows are the 16-row mma A operand");
// A router row is read with 16-byte loads by 8 lanes (g) a row apart: the row stride must be 16 words
// (mod 32), which holds when HID / 2 is a multiple of 32 words (HID % 64 == 0) and the pad is 16 words.
// Qwen3.8: 2592 * 2 / 4 = 1296 = 16 (mod 32). Qwen4: 2080 * 2 / 4 = 1040 = 16 (mod 32).
static_assert(MOE_ROUTE_SROW * 2 / 4 % 32 == 16, "moe_route: the router row stride is conflict-free only at 16 words (mod 32)");
static_assert(MOE_HID / (MOE_ROUTE_THREADS / 32) % 32 == 0, "moe_route: each warp's K range is a whole number of 32-wide mma steps");
#ifndef MOE_EXPERT_STAGES
#define MOE_EXPERT_STAGES 3
#endif
#ifndef MOE_EXPERT_REGS
#define MOE_EXPERT_REGS 224
#endif
// K parts per routed NVFP4 gate-up slice: 1 (whole slices) or 2 (unit_a_part).
// crates/moe mirrors it (A_SPLIT) to size the shp scratch buffer.
#define MOE_A_SPLIT 2
static_assert(MOE_A_SPLIT == 1 || MOE_A_SPLIT == 2, "unit_a_part pairs two K halves");
// shp scratch of an instance for R rows: shared gate-up partials
// [4][40][R][32], then the routed gate-up partials [R * 10 members][40]
// [MOE_A_SPLIT][32], then one counter and one flag per (routed item, slice)
// (R * 10 of each per slice). The host gives each instance its own region
// (the 64-row region follows the 32-row one), so neither instance's counters
// overlap the other's partials. crates/moe mirrors these sizes.
#define MOE_SHP_FLOATS_R(R) (4 * MOE_A_UNITS * (R) * 32)
#define MOE_APART_FLOATS_R(R) ((R) * MOE_TOPK * MOE_A_UNITS * MOE_A_SPLIT * 32)
#define MOE_SHP_CTRS_R(R) ((R) * MOE_TOPK * MOE_A_UNITS)
#define MOE_SHP_TOTAL_R(R) (MOE_SHP_FLOATS_R(R) + MOE_APART_FLOATS_R(R) + 2 * MOE_SHP_CTRS_R(R))
#define MOE_SHP_FLOATS MOE_SHP_FLOATS_R(MOE_MAX_ROWS)
#define MOE_APART_FLOATS MOE_APART_FLOATS_R(MOE_MAX_ROWS)

// Written by moe_route / moe_plan_from_topk, read by moe_experts.
struct MoePlan {
    int n_items;    // 1 (shared) + distinct routed experts
    int n_members;  // rows * 11
    int rows;
    int pad0;
    int item_expert[MOE_MAX_ITEMS];  // item 0 is MOE_SHARED, then ascending expert id
    int item_start[MOE_MAX_ITEMS];   // first member of the item
    int item_count[MOE_MAX_ITEMS];
    int pad1[3];
    int topk_id[MOE_ROUTE_MAX_ROWS * MOE_TOPK];      // [row][rank], descending probability
    float topk_w[MOE_ROUTE_MAX_ROWS * MOE_TOPK];     // renormalised
    float shared_w[MOE_ROUTE_MAX_ROWS];              // sigmoid(shared_expert_gate . x)
    int member_row[MOE_MAX_MEMBERS];                 // members of an item in ascending row order
    int member_rank[MOE_MAX_MEMBERS];                // 0..9 routed, 10 shared
};

// Counters. moe_route and moe_plan_from_topk zero everything except
// route_done and route_done2, which moe_route returns to zero itself. Zero
// once at allocation.
struct MoeSync {
    // Counters that are spun on or hammered by atomics each get their own
    // 128-byte line.
    int unit_ctr;
    int pad0[31];
    int route_done;   // moe_route grid barrier
    int pad1[31];
    int route_done2;  // moe_route plan hand-off
    int pad2[31];
    int x_ready;  // the layer's sequence number once the counters are zeroed
                  // and x is complete; 0 while moe_route is starting
    int seq;      // last sequence number issued (never 0)
    int pad2c[30];
    int ready[MOE_MAX_ITEMS + 3];
    int pad3[32];
    int sh_done[MOE_A_UNITS];  // K quarters done per shared gate-up slice
    int pad4[64 - MOE_A_UNITS];  // sh_done + pad4 = 64 ints, so slice_done starts on a 128-byte line (24)
    int slice_done[MOE_B_UNITS];
    // One copy of plan.topk_* (rows < 32) per moe_experts block (blocks b
    // and b + 48 share copy b when the grid has 96 blocks), each word
    // tagged with the layer's sequence number in its high half: block b
    // polls copy b until every word carries the current tag, so stale words
    // from earlier layers are never mistaken for new ones and nothing needs
    // resetting. plan.topk_* stays for readers.
    unsigned long long ho_id[MOE_HO_BLOCKS][MOE_MAX_ROWS * MOE_TOPK];
    unsigned long long ho_w[MOE_HO_BLOCKS][MOE_MAX_ROWS * MOE_TOPK];
    unsigned long long ho_sw[MOE_HO_BLOCKS][MOE_MAX_ROWS];
    // The same for rows 32 .. 63 (read only by the *_w64 instances). They
    // follow the arrays above, so the layout the 32-row instances use is
    // unchanged.
    unsigned long long ho_id_hi[MOE_HO_BLOCKS][(MOE_MAX_ROWS_WIDE - MOE_MAX_ROWS) * MOE_TOPK];
    unsigned long long ho_w_hi[MOE_HO_BLOCKS][(MOE_MAX_ROWS_WIDE - MOE_MAX_ROWS) * MOE_TOPK];
    unsigned long long ho_sw_hi[MOE_HO_BLOCKS][MOE_MAX_ROWS_WIDE - MOE_MAX_ROWS];
};

// Hand-off words of copy b: top-k entry i (= row * 10 + rank) and row r's
// shared weight, for rows < MOE_MAX_ROWS_WIDE.
__device__ __forceinline__ unsigned long long* moe_ho_id(MoeSync* S, int b, int i) {
    return i < MOE_MAX_ROWS * MOE_TOPK ? &S->ho_id[b][i] : &S->ho_id_hi[b][i - MOE_MAX_ROWS * MOE_TOPK];
}
__device__ __forceinline__ unsigned long long* moe_ho_w(MoeSync* S, int b, int i) {
    return i < MOE_MAX_ROWS * MOE_TOPK ? &S->ho_w[b][i] : &S->ho_w_hi[b][i - MOE_MAX_ROWS * MOE_TOPK];
}
__device__ __forceinline__ unsigned long long* moe_ho_sw(MoeSync* S, int b, int r) {
    return r < MOE_MAX_ROWS ? &S->ho_sw[b][r] : &S->ho_sw_hi[b][r - MOE_MAX_ROWS];
}

// Spin guard: a wait that lasts 2 s is a bug (a lost signal or a deadlock);
// trap so the launch fails instead of hanging the GPU.
__device__ __forceinline__ unsigned long long moe_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
#define GUARD_INIT const unsigned long long guard_t0 = moe_now();
#define GUARD() if (moe_now() - guard_t0 > 2000000000ull) __trap();

namespace moe {

__device__ __forceinline__ uint32_t comp(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// a * b + (-0) on BF16 pairs: an exact product when the result fits.
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
    return r;
}

// E2M1 codes at bits s..s+3 and s+16..s+19 of w -> BF16x2 (low, high).
// The 3 magnitude bits land in the BF16 exponent/mantissa and 2^126 rebiases.
__device__ __forceinline__ uint32_t fp4x2(uint32_t w, int s) {
    const uint32_t v = w >> s;
    return bmul2(((v & 0x00070007u) << 6) | ((v & 0x00080008u) << 12), 0x7E807E80u);
}

// E4M3 bytes 0 and 2 of w -> BF16x2 (exact; 2^120 rebiases).
__device__ __forceinline__ uint32_t fp8x2(uint32_t w) {
    return bmul2(((w & 0x007F007Fu) << 4) | ((w & 0x00800080u) << 8), 0x7B807B80u);
}

__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Activation loads. CG: data written earlier in this kernel (L2). Otherwise
// data a previous kernel wrote: asm volatile so it is never hoisted above a
// griddepcontrol.wait, and .cg so no stale L1 line is used.
template <bool CG>
__device__ __forceinline__ uint4 ldx(const uint16_t* p) {
    if (CG) return __ldcg(reinterpret_cast<const uint4*>(p));
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_act_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Release/acquire fence for flag hand-offs. Lighter than __threadfence()
// (fence.sc.gpu), which stalls for microseconds behind a saturated memory
// system; message passing needs only acq_rel (paired with ld_acquire or this
// fence on the reading side).
__device__ __forceinline__ void fence_ar() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

// Relaxed poll of a flag; follow a successful poll with fence_ar().
__device__ __forceinline__ int ld_flag(const int* p) {
    int v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long ld_flag64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_flag(int* p, int v) {
    asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ int ld_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(g));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

__device__ __forceinline__ void prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p));
}

// One row's routing, one warp: lane i holds logits of experts i + 32j in
// l[j] (clobbered), z the shared-expert gate logit. Softmax in FP32 over the
// 512 experts, top-10 with ties to the lower id, renormalised. Lane k < 10
// gets rank k's expert and weight; sw = sigmoid(z) everywhere.
__device__ __forceinline__ void topk_warp(float (&l)[dgx_shape::EXP_PER_LANE], float z, int lane, int& ik, float& wk, float& sw) {
    float m = l[0];
#pragma unroll
    for (int i = 1; i < dgx_shape::EXP_PER_LANE; ++i) m = fmaxf(m, l[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < dgx_shape::EXP_PER_LANE; ++i) {
        l[i] = expf(l[i] - m);
        sum += l[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    // H3: a NaN or +Inf router logit makes sum non-finite (the same value in every lane after the xor
    // reduction, so the whole warp leaves together). The selection below would then pick expert 0 ten times (no
    // probability exceeds -1), leaving nine plan slots unwritten. Route the row to the distinct experts 0..9 at equal
    // weight instead: the plan stays complete and the row's output stays non-finite (its input is), so the sampler
    // fails that request alone (sample_prep STATUS_NONFINITE). Used by moe_route and moe_pf_topk alike.
    if (!isfinite(sum)) {
        ik = lane < MOE_TOPK ? lane : 0;
        wk = 1.f / MOE_TOPK;
        sw = 1.f / (1.f + expf(-z));
        return;
    }
#pragma unroll
    for (int i = 0; i < dgx_shape::EXP_PER_LANE; ++i) l[i] = l[i] / sum;
    // Top-10, ties to the lower expert id. Each lane keeps its own best
    // and rescans only after it wins a round.
    float bv = -1.f;
    int bi = 0;
#pragma unroll
    for (int i = 0; i < dgx_shape::EXP_PER_LANE; ++i)
        if (l[i] > bv) bv = l[i], bi = lane + 32 * i;
    float pk = 0.f, tot = 0.f;
    ik = 0;
    for (int k = 0; k < MOE_TOPK; ++k) {
        float wv = bv;
        int wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) wv = ov, wi = oi;
        }
        if (wi == bi) {
            bv = -1.f;
#pragma unroll
            for (int i = 0; i < dgx_shape::EXP_PER_LANE; ++i) {
                if (lane + 32 * i == wi) l[i] = -2.f;
                if (l[i] > bv) bv = l[i], bi = lane + 32 * i;
            }
        }
        if (lane == k) pk = wv, ik = wi;
        tot += wv;
    }
    sw = 1.f / (1.f + expf(-z));
    wk = pk / tot;
}

struct Stage {
    uint4 w[4];
    uint4 s;
};

// NVFP4 T4 tiles.
struct Fp4 {
    static constexpr int TU4 = MOE_T4_U4;
    static constexpr int KT = 128;
    __device__ __forceinline__ static void load(Stage& st, const uint4* tile, int lane) {
#pragma unroll
        for (int q = 0; q < 4; ++q) st.w[q] = ld_stream_u4(tile + q * 32 + lane);
        st.s = ld_stream_u4(tile + 128 + (lane >> 2) * 2 + ((lane & 3) >> 1));
    }
    template <int RT, bool CG>
    __device__ __forceinline__ static void compute(float (&acc)[RT][4][4], const Stage& st,
                                                   const uint16_t* const (&xp)[RT][2], int kt, int lane) {
        const int koff = kt * KT + 8 * (lane & 3);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 xa[RT][2];
#pragma unroll
            for (int r = 0; r < RT; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    xa[r][h] = xp[r][h] ? ldx<CG>(xp[r][h] + koff + 32 * q) : make_uint4(0, 0, 0, 0);
            const uint32_t sw = comp(st.s, q);
            const uint32_t sa = fp8x2(sw), sb = fp8x2(sw >> 8);
            const uint32_t sc[4] = {__byte_perm(sa, 0, 0x1010), __byte_perm(sb, 0, 0x1010),
                                    __byte_perm(sa, 0, 0x3232), __byte_perm(sb, 0, 0x3232)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t w = comp(st.w[q], j);
                const uint32_t b0 = bmul2(fp4x2(w, 0), sc[j]), b1 = bmul2(fp4x2(w, 4), sc[j]);
                const uint32_t b2 = bmul2(fp4x2(w, 8), sc[j]), b3 = bmul2(fp4x2(w, 12), sc[j]);
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    mma(acc[r][j], xa[r][0].x, xa[r][1].x, xa[r][0].y, xa[r][1].y, b0, b1);
                    mma(acc[r][j], xa[r][0].z, xa[r][1].z, xa[r][0].w, xa[r][1].w, b2, b3);
                }
            }
        }
    }
};

// FP8 T8 tiles (128x128 FP32 block scales applied per tile to FP32 partials).
struct Fp8 {
    static constexpr int TU4 = MOE_T8_U4;
    static constexpr int KT = 64;
    __device__ __forceinline__ static void load(Stage& st, const uint4* tile, int lane) {
#pragma unroll
        for (int i = 0; i < 4; ++i) st.w[i] = ld_stream_u4(tile + i * 32 + lane);
        st.s = ld_stream_u4(tile + 128);
    }
    template <int RT, bool CG>
    __device__ __forceinline__ static void compute(float (&acc)[RT][4][4], const Stage& st,
                                                   const uint16_t* const (&xp)[RT][2], int kt, int lane) {
        const int koff = kt * KT + 8 * (lane & 3);
        float p[RT][4][4];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < 4; ++j) p[r][j][0] = p[r][j][1] = p[r][j][2] = p[r][j][3] = 0.f;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint4 xa[RT][2];
#pragma unroll
            for (int r = 0; r < RT; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    xa[r][h] = xp[r][h] ? ldx<CG>(xp[r][h] + koff + 32 * q) : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 wv = st.w[q * 2 + (j >> 1)];
                const uint32_t w0 = comp(wv, 2 * (j & 1)), w1 = comp(wv, 2 * (j & 1) + 1);
                const uint32_t b0 = fp8x2(w0), b1 = fp8x2(w0 >> 8), b2 = fp8x2(w1), b3 = fp8x2(w1 >> 8);
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    mma(p[r][j], xa[r][0].x, xa[r][1].x, xa[r][0].y, xa[r][1].y, b0, b1);
                    mma(p[r][j], xa[r][0].z, xa[r][1].z, xa[r][0].w, xa[r][1].w, b2, b3);
                }
            }
        }
        const float sc[4] = {__uint_as_float(st.s.x), __uint_as_float(st.s.y), __uint_as_float(st.s.z),
                             __uint_as_float(st.s.w)};
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[r][j][i] = fmaf(sc[j], p[r][j][i], acc[r][j][i]);
    }
};

// BF16 T16 tiles (the bf16 dense mode: the shared expert, and the MTP head's routed experts, as native BF16; no
// scales). 32 output rows x 32 K, 128 uint4: uint4 [j*32 + lane] holds tile row 8j+g (n-tile j) at tile K positions
// 8t .. 8t+7 as plain BF16 (x: 8t, 8t+1; y: 8t+2, 8t+3; z, w: 8t+4 .. 8t+7), the activations' own physical order, so
// x and y are the first mma step's B pair and z and w the second's (Fragment convention above). Stage.s is unused.
struct Bf16 {
    static constexpr int TU4 = MOE_T16_U4;
    static constexpr int KT = 32;
    __device__ __forceinline__ static void load(Stage& st, const uint4* tile, int lane) {
#pragma unroll
        for (int i = 0; i < 4; ++i) st.w[i] = ld_stream_u4(tile + i * 32 + lane);
    }
    template <int RT, bool CG>
    __device__ __forceinline__ static void compute(float (&acc)[RT][4][4], const Stage& st,
                                                   const uint16_t* const (&xp)[RT][2], int kt, int lane) {
        const int koff = kt * KT + 8 * (lane & 3);
        uint4 xa[RT][2];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) xa[r][h] = xp[r][h] ? ldx<CG>(xp[r][h] + koff) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 wv = st.w[j];
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                mma(acc[r][j], xa[r][0].x, xa[r][1].x, xa[r][0].y, xa[r][1].y, wv.x, wv.y);
                mma(acc[r][j], xa[r][0].z, xa[r][1].z, xa[r][0].w, xa[r][1].w, wv.z, wv.w);
            }
        }
    }
};

// Streams nk tiles of one 32-row slice and accumulates all rows' products.
// The first D tiles are requested before the optional wait on `flag`.
template <class F, int RT, bool CG, int D>
__device__ __forceinline__ void run(float (&acc)[RT][4][4], const uint4* __restrict__ tiles, int nk,
                                    const uint16_t* const (&xp)[RT][2], const int* flag, int lane) {
    Stage st[D];
#pragma unroll
    for (int d = 0; d < D; ++d)
        if (d < nk) F::load(st[d], tiles + d * F::TU4, lane);
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
    if (flag) {
        // One lane polls, with backoff, so waiting warps do not flood the L2
        // line; .cg loads of the data after the wait read L2 directly.
        if (lane == 0) {
            unsigned ns = 64;
            GUARD_INIT
            while (ld_flag(flag) < MOE_A_UNITS) {
                GUARD()
                __nanosleep(ns);
                ns = min(ns * 2, 1024u);
            }
            fence_ar();
        }
        __syncwarp();
    }
    for (int k0 = 0; k0 < nk; k0 += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int k = k0 + d;
            if (k < nk) {
                F::template compute<RT, CG>(acc, st[d], xp, k, lane);
                if (k + D < nk) F::load(st[d], tiles + (k + D) * F::TU4, lane);
            }
        }
    }
}

// Signal after this warp's global writes.
__device__ __forceinline__ int warp_signal(int* ctr, int lane) {
    moe::fence_ar();
    __syncwarp();
    int old = 0;
    if (lane == 0) old = atomicAdd(ctr, 1);
    return __shfl_sync(0xffffffffu, old, 0);
}

// Storage types of BlockPlan<MAXR>. The 32-row plan keeps int fields and a
// 32-bit row mask per expert. The 64-row plan needs a 64-bit mask; it stores
// item fields (< 1024) as short and member rows and ranks (< 64) as bytes so
// that it stays small enough for a moe_route block to fit beside a
// moe_experts block on one SM (see the static_asserts below).
template <int MAXR> struct BlockPlanTypes;
template <> struct BlockPlanTypes<MOE_MAX_ROWS> {
    using Item = int;
    using Member = int;
    using Mask = unsigned;
};
template <> struct BlockPlanTypes<MOE_MAX_ROWS_WIDE> {
    using Item = short;
    using Member = unsigned char;
    using Mask = unsigned long long;
};

// The plan as one moe_experts block sees it, built in shared memory by the
// first warp that needs it, from the top-k lists alone (rows <= MAXR). The
// routed experts appear in ascending id order and their members in ascending
// row order, as in MoePlan.
template <int MAXR>
struct BlockPlan {
    using Item = typename BlockPlanTypes<MAXR>::Item;
    using Member = typename BlockPlanTypes<MAXR>::Member;
    using Mask = typename BlockPlanTypes<MAXR>::Mask;
    // Items: the shared expert plus at most min(MAXR * 10, 512) routed experts.
    static constexpr int ITEMS = (MAXR * MOE_TOPK < MOE_NEXP ? MAXR * MOE_TOPK : MOE_NEXP) + 1;
    int state;  // 0 not built, 1 building, 2 ready
    int rows, n_items, seq;
    Item item_expert[ITEMS], item_start[ITEMS], item_count[ITEMS];
    Member member_row[MAXR * MOE_RANKS], member_rank[MAXR * MOE_RANKS];
    float topk_w[MAXR * MOE_TOPK], shared_w[MAXR];
    int ids[MAXR * MOE_TOPK];
    int cnt[MOE_NEXP], base[MOE_NEXP];
    Mask mask[MOE_NEXP];
};
// moe_route (73 KB of dynamic shared memory at 4+ rows) must fit beside a
// moe_experts block in the SM's 100 KB, with 1 KB reserved per block. The
// 32-row plan is unchanged at 15.5 KB.
// The 32-row size depends on NEXP and TOPK (all fields 4 bytes, so no padding):
//   ITEMS = min(32 * TOPK, NEXP) + 1; bytes = 16 (state, rows, n_items, seq) + 3 * ITEMS * 4 (item_*)
//   + 2 * 32 * (TOPK + 1) * 4 (member_row, member_rank) + 32 * TOPK * 4 (topk_w) + 32 * 4 (shared_w)
//   + 32 * TOPK * 4 (ids) + 3 * NEXP * 4 (cnt, base, mask).
// Qwen3.8 (TOPK 10, NEXP 512): ITEMS = min(320, 512) + 1 = 321; 16 + 3852 + 2816 + 1280 + 128 + 1280 + 6144 = 15516.
// Qwen4   (TOPK 8,  NEXP 256): ITEMS = min(256, 256) + 1 = 257; 16 + 3084 + 2304 + 1024 + 128 + 1024 + 3072 = 10652
//   (16 + 3084 = 3100; + 2304 = 5404; + 1024 = 6428; + 128 = 6556; + 1024 = 7580; + 3072 = 10652).
static_assert(sizeof(BlockPlan<MOE_MAX_ROWS>) == (DGX_MODEL == DGX_MODEL_QWEN38 ? 15516 : 10652), "the 32-row BlockPlan layout");
// The 64-row plan (short items, byte members, a 64-bit mask; 8-aligned):
// Qwen3.8: ITEMS = min(640, 512) + 1 = 513: 16 + 3078 + 1408 = 4502, topk_w at 4504, + 2560 + 256 + 2560 + 2048 + 2048 = 13976,
//   mask (8-aligned at 13976) + 4096 = 18072. Qwen4: ITEMS = min(512, 256) + 1 = 257: 16 + 1542 + 1152 = 2710, topk_w at
//   2712, + 2048 + 256 + 2048 + 1024 + 1024 = 9112, mask (8-aligned at 9112) + 2048 = 11160.
static_assert(sizeof(BlockPlan<MOE_MAX_ROWS_WIDE>) <= 20 * 1024, "64-row BlockPlan must leave room for moe_route");

template <int MAXR_>
struct ExpertArgs {
    static constexpr int MAXR = MAXR_;
    const uint16_t* x;
    const MoePlan* plan;
    MoeSync* sync;
    const uint4* wexp;
    const float* s2;
    const uint4* wsh;
    uint16_t* hbuf;
    float* part;
    float* shp;  // this instance's region, laid out as MOE_SHP_TOTAL_R(MAXR) describes
    float* out;
    BlockPlan<MAXR>* bp;
    // Per-channel FP8 row scales (Qwen4 builds; shapes.cuh DGX_RS_*), each [2 * MOE_INTER + MOE_HID] f32 (gate rows,
    // up rows, down rows) or null: rs_sh for the shared expert, rs_exp for T8 routed expert e at e * that stride.
    DGX_RS_ONLY(const float* rs_sh; const float* rs_exp;)
};
// Row scales per T8 expert: gate rows, up rows, down rows.
constexpr int MOE_RS_STRIDE = 2 * MOE_INTER + MOE_HID;

// Member m of an item: its row and rank. The shared expert (item 0) has
// member r = row r, rank 10, known before the plan exists.
template <class A>
__device__ __forceinline__ int member_row(const A& a, bool shared, int ms, int m) {
    return shared ? ms + m : a.bp->member_row[ms + m];
}
template <class A>
__device__ __forceinline__ int member_rank(const A& a, bool shared, int ms, int m) {
    return shared ? MOE_TOPK : a.bp->member_rank[ms + m];
}

// Member chunks (64-row instances). A warp holds accumulators for at most
// 32 members (two 16-row mma tiles), so a unit whose item has more members
// runs them in chunks of 32: MOE_CHUNKS(mc) body runs body with m0 = the
// chunk's first member and n = its member count. Chunks always use two
// tiles (a tile without members multiplies zeros), so only one tile-count
// instance is compiled per unit kind. A member's arithmetic does not depend
// on which chunk or how many tiles it runs in, so chunking changes no
// result. Items with at most 32 members take the 32-row code. The 32-row
// instances compile to the same SASS as before the 64-row variant existed.
#define MOE_CHUNKS(mc) for (int m0 = 0, n = min(32, (mc)); m0 < (mc); m0 += 32, n = min(32, (mc) - m0))

// SwiGLU of one slice's gate and up sums -> hbuf (BF16).
template <int RT, class A>
__device__ __forceinline__ void swiglu_store(const A& a, const float (&acc)[RT][4][4], float sg, float su,
                                             int ms, int mc, int s, int lane DGX_RS_PARAM) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + 8 * h + g;
            if (m >= mc) continue;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float hv[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    // Row scales (Qwen4, per-channel FP8): gate row c and up row MOE_INTER + c of this slice's
                    // K-complete sums, before SwiGLU and the BF16 store.
                    const float gv = DGX_RS_APPLY(acc[r][j][2 * h + i] * sg, 16 * s + 8 * j + 2 * t + i),
                                uv = DGX_RS_APPLY(acc[r][j + 2][2 * h + i] * su, MOE_INTER + 16 * s + 8 * j + 2 * t + i);
                    hv[i] = gv / (1.f + expf(-gv)) * uv;
                }
                const __nv_bfloat162 b = __floats2bfloat162_rn(hv[0], hv[1]);
                *reinterpret_cast<__nv_bfloat162*>(a.hbuf + (size_t)(ms + m) * MOE_INTER + 16 * s + 8 * j + 2 * t) = b;
            }
        }
}

// Gate-up + SwiGLU for one slice of one routed item.
template <class F, int RT, class A>
__device__ __forceinline__ void unit_a(const A& a, const uint4* tiles, int nk, float sg, float su,
                                       int ms, int mc, int s, int lane DGX_RS_PARAM) {
    const int g = lane >> 2;
    const uint16_t* xp[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + 8 * h + g;
            xp[r][h] = m < mc ? a.x + (size_t)member_row(a, false, ms, m) * MOE_HID : nullptr;
        }
    float acc[RT][4][4];
    run<F, RT, false, MOE_EXPERT_STAGES>(acc, tiles, nk, xp, nullptr, lane);
    swiglu_store<RT>(a, acc, sg, su, ms, mc, s, lane DGX_RS_ARG);
}

// Gate-up K half h of slice s of one routed NVFP4 item. A per-slice counter
// (returned to zero by atomicInc's wrap) orders the two halves' arrival; the
// first stores its FP32 partials and raises a flag tagged with the layer's
// sequence number, the second adds them to its own and applies SwiGLU.
// Returns true for the second.
template <int RT, class A>
__device__ __forceinline__ bool unit_a_part(const A& a, const uint4* tiles, float sg, float su, int item,
                                            int ms, int mc, int s, int h, int lane) {
    constexpr int NK = MOE_KT4_GU / MOE_A_SPLIT;  // K tiles per part
    const int g = lane >> 2, t = lane & 3;
    const uint16_t* xp[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = 16 * r + 8 * hh + g;
            xp[r][hh] = m < mc ? a.x + (size_t)member_row(a, false, ms, m) * MOE_HID + h * NK * Fp4::KT : nullptr;
        }
    float acc[RT][4][4];
    run<Fp4, RT, false, MOE_EXPERT_STAGES>(acc, tiles + (size_t)h * NK * MOE_T4_U4, NK, xp, nullptr, lane);
    float* ap = a.shp + MOE_SHP_FLOATS_R(A::MAXR);
    unsigned* ctr = reinterpret_cast<unsigned*>(ap + MOE_APART_FLOATS_R(A::MAXR));
    // Routed members are numbered from `rows` (members 0 .. rows-1 are the
    // shared expert's), so ms + m - rows < rows * 10.
    auto at = [&](int hq, int m, int j) {
        return ap + (((size_t)(ms + m - a.bp->rows) * MOE_A_UNITS + s) * MOE_A_SPLIT + hq) * 32 + 8 * j + 2 * t;
    };
    // The first part to arrive publishes its partial; the second waits for
    // it (the first never waits, so this cannot deadlock) and adds it to its
    // own. FP32 addition of two terms is commutative, so the sum is the same
    // whichever part arrives first.
    const size_t ci = (size_t)(item - 1) * MOE_A_UNITS + s;
    unsigned old = 0;
    if (lane == 0) old = atomicInc(ctr + ci, MOE_A_SPLIT - 1);
    int* flag = reinterpret_cast<int*>(ctr + MOE_SHP_CTRS_R(A::MAXR)) + ci;
    if (__shfl_sync(0xffffffffu, old, 0) == 0) {
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int m = 16 * r + 8 * hh + g;
                if (m >= mc) continue;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    __stcg(reinterpret_cast<float2*>(at(0, m, j)), make_float2(acc[r][j][2 * hh], acc[r][j][2 * hh + 1]));
            }
        fence_ar();
        __syncwarp();
        if (lane == 0) st_flag(flag, a.bp->seq);
        return false;
    }
    if (lane == 0) {
        GUARD_INIT
        while (ld_flag(flag) != a.bp->seq) {
            GUARD()
            __nanosleep(32);
        }
        fence_ar();
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = 16 * r + 8 * hh + g;
            if (m >= mc) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 v = __ldcg(reinterpret_cast<const float2*>(at(0, m, j)));
                acc[r][j][2 * hh] += v.x;
                acc[r][j][2 * hh + 1] += v.y;
            }
        }
    swiglu_store<RT>(a, acc, sg, su, ms, mc, s, lane DGX_RS_NULL);  // NVFP4 routed: no row scales
    return true;
}

// Routed gate-up partial slot hq of item member m (counted from the item's
// first member ms), n-tile j, for lane t: [member][slice][part][32].
template <class A>
__device__ __forceinline__ float* apart_at(const A& a, int ms, int m, int s, int hq, int j, int t) {
    float* ap = a.shp + MOE_SHP_FLOATS_R(A::MAXR);
    return ap + (((size_t)(ms + m - a.bp->rows) * MOE_A_UNITS + s) * MOE_A_SPLIT + hq) * 32 + 8 * j + 2 * t;
}

// Gate-up K half h of members m0 .. m0+n-1 (n <= 32) of one routed NVFP4
// item: FP32 partials into slot h.
template <int RT, class A>
__device__ __forceinline__ void a_part_store(const A& a, const uint4* tiles, int ms, int m0, int n, int s, int h,
                                             int lane) {
    constexpr int NK = MOE_KT4_GU / MOE_A_SPLIT;  // K tiles per part
    const int g = lane >> 2, t = lane & 3;
    const uint16_t* xp[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = 16 * r + 8 * hh + g;
            xp[r][hh] = m < n ? a.x + (size_t)member_row(a, false, ms, m0 + m) * MOE_HID + h * NK * Fp4::KT : nullptr;
        }
    float acc[RT][4][4];
    run<Fp4, RT, false, MOE_EXPERT_STAGES>(acc, tiles + (size_t)h * NK * MOE_T4_U4, NK, xp, nullptr, lane);
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = 16 * r + 8 * hh + g;
            if (m >= n) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                __stcg(reinterpret_cast<float2*>(apart_at(a, ms, m0 + m, s, h, j, t)),
                       make_float2(acc[r][j][2 * hh], acc[r][j][2 * hh + 1]));
        }
}

// Sums both K halves' partials of members m0 .. m0+n-1 (own half h plus the
// other; FP32 addition of two terms is commutative, so this equals
// unit_a_part's acc += other) and applies SwiGLU.
template <int RT, class A>
__device__ __forceinline__ void a_part_finish(const A& a, float sg, float su, int ms, int m0, int n, int s, int h,
                                              int lane) {
    const int g = lane >> 2, t = lane & 3;
    float acc[RT][4][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = 16 * r + 8 * hh + g;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 v = make_float2(0.f, 0.f);
                if (m < n) {
                    const float2 own = __ldcg(reinterpret_cast<const float2*>(apart_at(a, ms, m0 + m, s, h, j, t)));
                    const float2 oth = __ldcg(reinterpret_cast<const float2*>(apart_at(a, ms, m0 + m, s, 1 - h, j, t)));
                    v = make_float2(own.x + oth.x, own.y + oth.y);
                }
                acc[r][j][2 * hh] = v.x;
                acc[r][j][2 * hh + 1] = v.y;
            }
        }
    swiglu_store<RT>(a, acc, sg, su, ms + m0, n, s, lane DGX_RS_NULL);  // NVFP4 routed: no row scales
}

// unit_a_part for an item with more than 32 members (64-row instances only).
// The members run in chunks of 32, so the partials cannot wait in registers
// until the arrival order is known. Instead both halves store their partials
// to their own slot, then count; the half that counts second sums the two
// slots. A fence before and after the count orders the slots with it, and
// the counter returns to zero by atomicInc's wrap. Returns true for the
// second.
template <class A>
__device__ bool unit_a_part_wide(const A& a, const uint4* tiles, float sg, float su, int item, int ms, int mc, int s,
                                 int h, int lane) {
    static_assert(MOE_A_SPLIT == 2, "two K halves");
    MOE_CHUNKS(mc) a_part_store<2>(a, tiles, ms, m0, n, s, h, lane);
    unsigned* ctr = reinterpret_cast<unsigned*>(a.shp + MOE_SHP_FLOATS_R(A::MAXR) + MOE_APART_FLOATS_R(A::MAXR));
    const size_t ci = (size_t)(item - 1) * MOE_A_UNITS + s;
    fence_ar();
    __syncwarp();
    unsigned old = 0;
    if (lane == 0) old = atomicInc(ctr + ci, MOE_A_SPLIT - 1);
    if (__shfl_sync(0xffffffffu, old, 0) == 0) return false;
    fence_ar();
    MOE_CHUNKS(mc) a_part_finish<2>(a, sg, su, ms, m0, n, s, h, lane);
    return true;
}

// Shared expert gate-up, slice s, K quarter q (640 inputs, 10 FP8 tiles).
// Each quarter stores FP32 partials; the quarter that finishes the slice
// sums the four in order q = 0..3 and applies SwiGLU, so the result does not
// depend on which warp ran what. RT 16-row tiles cover all rows (<= 32).
template <int RT, class A>
__device__ __forceinline__ void unit_shared_a(const A& a, int q, int s, int rows, int lane) {
    const int g = lane >> 2, t = lane & 3;
    const uint4* tiles = a.wsh + (size_t)s * MOE_KT8_GU * MOE_T8_U4 + (size_t)q * (MOE_KT8_GU / 4) * MOE_T8_U4;
    const uint16_t* xp[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + 8 * h + g;
            xp[r][h] = m < rows ? a.x + (size_t)m * MOE_HID + q * (MOE_HID / 4) : nullptr;
        }
    float acc[RT][4][4];
    run<Fp8, RT, false, MOE_EXPERT_STAGES>(acc, tiles, MOE_KT8_GU / 4, xp, nullptr, lane);
    auto at = [&](int qq, int m, int j) { return a.shp + ((size_t)(qq * MOE_A_UNITS + s) * A::MAXR + m) * 32 + 8 * j + 2 * t; };
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + 8 * h + g;
            if (m >= rows) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                __stcg(reinterpret_cast<float2*>(at(q, m, j)), make_float2(acc[r][j][2 * h], acc[r][j][2 * h + 1]));
        }
    if (warp_signal(&a.sync->sh_done[s], lane) != 3) return;
    moe::fence_ar();
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + 8 * h + g;
            if (m >= rows) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 v = __ldcg(reinterpret_cast<const float2*>(at(0, m, j)));
#pragma unroll
                for (int qq = 1; qq < 4; ++qq) {
                    const float2 w = __ldcg(reinterpret_cast<const float2*>(at(qq, m, j)));
                    v.x += w.x;
                    v.y += w.y;
                }
                acc[r][j][2 * h] = v.x;
                acc[r][j][2 * h + 1] = v.y;
            }
        }
    swiglu_store<RT>(a, acc, 1.f, 1.f, 0, rows, s, lane DGX_RS_PASS(a.rs_sh));
    warp_signal(&a.sync->ready[0], lane);
}

// unit_shared_a for more than 32 rows (64-row instances), in chunks of 32
// rows, with one sh_done and one ready signal per unit as above. Always two
// 16-row tiles (a tile without rows multiplies zeros): one instance of the
// tile loop keeps the 64-row kernels' register use down, and a row's
// arithmetic does not depend on the tile count.
template <class A>
__device__ __forceinline__ void unit_shared_a_wide(const A& a, int q, int s, int rows, int lane) {
    constexpr int RT = 2;
    const int g = lane >> 2, t = lane & 3;
    const uint4* tiles = a.wsh + (size_t)s * MOE_KT8_GU * MOE_T8_U4 + (size_t)q * (MOE_KT8_GU / 4) * MOE_T8_U4;
    auto at = [&](int qq, int m, int j) { return a.shp + ((size_t)(qq * MOE_A_UNITS + s) * A::MAXR + m) * 32 + 8 * j + 2 * t; };
    for (int m0 = 0; m0 < rows; m0 += 32) {
        const uint16_t* xp[RT][2];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m0 + 16 * r + 8 * h + g;
                xp[r][h] = m < rows ? a.x + (size_t)m * MOE_HID + q * (MOE_HID / 4) : nullptr;
            }
        float acc[RT][4][4];
        run<Fp8, RT, false, MOE_EXPERT_STAGES>(acc, tiles, MOE_KT8_GU / 4, xp, nullptr, lane);
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m0 + 16 * r + 8 * h + g;
                if (m >= rows) continue;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    __stcg(reinterpret_cast<float2*>(at(q, m, j)), make_float2(acc[r][j][2 * h], acc[r][j][2 * h + 1]));
            }
    }
    if (warp_signal(&a.sync->sh_done[s], lane) != 3) return;
    moe::fence_ar();
    for (int m0 = 0; m0 < rows; m0 += 32) {
        float acc[RT][4][4];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m0 + 16 * r + 8 * h + g;
                if (m >= rows) continue;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 v = __ldcg(reinterpret_cast<const float2*>(at(0, m, j)));
#pragma unroll
                    for (int qq = 1; qq < 4; ++qq) {
                        const float2 w = __ldcg(reinterpret_cast<const float2*>(at(qq, m, j)));
                        v.x += w.x;
                        v.y += w.y;
                    }
                    acc[r][j][2 * h] = v.x;
                    acc[r][j][2 * h + 1] = v.y;
                }
            }
        swiglu_store<RT>(a, acc, 1.f, 1.f, m0, min(32, rows - m0), s, lane DGX_RS_PASS(a.rs_sh));
    }
    warp_signal(&a.sync->ready[0], lane);
}

// unit_shared_a and unit_shared_a_wide for a T16 (BF16) shared expert (bf16 dense mode): the same K quarters,
// partials, sh_done / ready signals and quarter-order sum; MOE_KT16_GU / 4 tiles per quarter, no row scales.
// Separate copies, so the FP8 units' code is unchanged.
template <int RT, class A>
__device__ __forceinline__ void unit_shared_a_w16(const A& a, int q, int s, int rows, int lane) {
    const int g = lane >> 2, t = lane & 3;
    const uint4* tiles = a.wsh + (size_t)s * MOE_KT16_GU * MOE_T16_U4 + (size_t)q * (MOE_KT16_GU / 4) * MOE_T16_U4;
    const uint16_t* xp[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + 8 * h + g;
            xp[r][h] = m < rows ? a.x + (size_t)m * MOE_HID + q * (MOE_HID / 4) : nullptr;
        }
    float acc[RT][4][4];
    run<Bf16, RT, false, MOE_EXPERT_STAGES>(acc, tiles, MOE_KT16_GU / 4, xp, nullptr, lane);
    auto at = [&](int qq, int m, int j) { return a.shp + ((size_t)(qq * MOE_A_UNITS + s) * A::MAXR + m) * 32 + 8 * j + 2 * t; };
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + 8 * h + g;
            if (m >= rows) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                __stcg(reinterpret_cast<float2*>(at(q, m, j)), make_float2(acc[r][j][2 * h], acc[r][j][2 * h + 1]));
        }
    if (warp_signal(&a.sync->sh_done[s], lane) != 3) return;
    moe::fence_ar();
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + 8 * h + g;
            if (m >= rows) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 v = __ldcg(reinterpret_cast<const float2*>(at(0, m, j)));
#pragma unroll
                for (int qq = 1; qq < 4; ++qq) {
                    const float2 w = __ldcg(reinterpret_cast<const float2*>(at(qq, m, j)));
                    v.x += w.x;
                    v.y += w.y;
                }
                acc[r][j][2 * h] = v.x;
                acc[r][j][2 * h + 1] = v.y;
            }
        }
    swiglu_store<RT>(a, acc, 1.f, 1.f, 0, rows, s, lane DGX_RS_NULL);
    warp_signal(&a.sync->ready[0], lane);
}

template <class A>
__device__ __forceinline__ void unit_shared_a_w16_wide(const A& a, int q, int s, int rows, int lane) {
    constexpr int RT = 2;
    const int g = lane >> 2, t = lane & 3;
    const uint4* tiles = a.wsh + (size_t)s * MOE_KT16_GU * MOE_T16_U4 + (size_t)q * (MOE_KT16_GU / 4) * MOE_T16_U4;
    auto at = [&](int qq, int m, int j) { return a.shp + ((size_t)(qq * MOE_A_UNITS + s) * A::MAXR + m) * 32 + 8 * j + 2 * t; };
    for (int m0 = 0; m0 < rows; m0 += 32) {
        const uint16_t* xp[RT][2];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m0 + 16 * r + 8 * h + g;
                xp[r][h] = m < rows ? a.x + (size_t)m * MOE_HID + q * (MOE_HID / 4) : nullptr;
            }
        float acc[RT][4][4];
        run<Bf16, RT, false, MOE_EXPERT_STAGES>(acc, tiles, MOE_KT16_GU / 4, xp, nullptr, lane);
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m0 + 16 * r + 8 * h + g;
                if (m >= rows) continue;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    __stcg(reinterpret_cast<float2*>(at(q, m, j)), make_float2(acc[r][j][2 * h], acc[r][j][2 * h + 1]));
            }
    }
    if (warp_signal(&a.sync->sh_done[s], lane) != 3) return;
    moe::fence_ar();
    for (int m0 = 0; m0 < rows; m0 += 32) {
        float acc[RT][4][4];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m0 + 16 * r + 8 * h + g;
                if (m >= rows) continue;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 v = __ldcg(reinterpret_cast<const float2*>(at(0, m, j)));
#pragma unroll
                    for (int qq = 1; qq < 4; ++qq) {
                        const float2 w = __ldcg(reinterpret_cast<const float2*>(at(qq, m, j)));
                        v.x += w.x;
                        v.y += w.y;
                    }
                    acc[r][j][2 * h] = v.x;
                    acc[r][j][2 * h + 1] = v.y;
                }
            }
        swiglu_store<RT>(a, acc, 1.f, 1.f, m0, min(32, rows - m0), s, lane DGX_RS_NULL);
    }
    warp_signal(&a.sync->ready[0], lane);
}

// Down projection for one 32-row output slice of one item, members
// ms .. ms+mc-1 (mc <= 32; the shared expert's member m is row m).
template <class F, int RT, class A>
__device__ __forceinline__ void unit_b(const A& a, const uint4* tiles, int nk, float sd, int item, bool shared,
                                       int ms, int mc, int s, int lane DGX_RS_PARAM) {
    const int g = lane >> 2, t = lane & 3;
    const uint16_t* xp[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + 8 * h + g;
            xp[r][h] = m < mc ? a.hbuf + (size_t)(ms + m) * MOE_INTER : nullptr;
        }
    float acc[RT][4][4];
    run<F, RT, true, MOE_EXPERT_STAGES>(acc, tiles, nk, xp, &a.sync->ready[item], lane);
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + 8 * h + g;
            if (m >= mc) continue;
            const int row = member_row(a, shared, ms, m), rank = member_rank(a, shared, ms, m);
            float* dst = a.part + ((size_t)row * MOE_RANKS + rank) * MOE_HID + 32 * s + 2 * t;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                // Row scales (Qwen4, per-channel FP8; rowscale = the item's down rows): output row 32s + 8j + 2t.
                __stcg(reinterpret_cast<float2*>(dst + 8 * j),
                       make_float2(DGX_RS_APPLY(acc[r][j][2 * h] * sd, 32 * s + 8 * j + 2 * t),
                                   DGX_RS_APPLY(acc[r][j][2 * h + 1] * sd, 32 * s + 8 * j + 2 * t + 1)));
        }
}

// Fixed-order sum of one 32-column output slice over every row's 11 parts.
template <class A>
__device__ __forceinline__ void finish_slice(const A& a, int rows, int s, int lane) {
    moe::fence_ar();
    const int c = 32 * s + lane;
    for (int r = 0; r < rows; ++r) {
        const float* p = a.part + (size_t)r * MOE_RANKS * MOE_HID + c;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < MOE_TOPK; ++k)
            sum = fmaf(a.bp->topk_w[r * MOE_TOPK + k], __ldcg(p + k * MOE_HID), sum);
        sum = fmaf(a.bp->shared_w[r], __ldcg(p + MOE_TOPK * MOE_HID), sum);
        a.out[(size_t)r * MOE_HID + c] = sum;
    }
}

__device__ __forceinline__ int popc_mask(unsigned m) { return __popc(m); }
__device__ __forceinline__ int popc_mask(unsigned long long m) { return __popcll(m); }

// One warp: waits for moe_route's top-k (S->topk_ready) and builds bp.
template <int MAXR>
__device__ void build_block_plan(BlockPlan<MAXR>& bp, const MoePlan* P, MoeSync* S, int lane) {
    using Mask = typename BlockPlan<MAXR>::Mask;
    const int rows = bp.rows, n = rows * MOE_TOPK;
    const int hb = blockIdx.x % MOE_HO_BLOCKS;
    {
        // Poll this block's copy until every word carries this layer's tag.
        GUARD_INIT
        for (;;) {
            bool ok = true;
            for (int i = lane; i < n; i += 32) {
                const unsigned long long id = ld_flag64(MAXR <= MOE_MAX_ROWS ? &S->ho_id[hb][i] : moe_ho_id(S, hb, i));
                const unsigned long long w = ld_flag64(MAXR <= MOE_MAX_ROWS ? &S->ho_w[hb][i] : moe_ho_w(S, hb, i));
                bp.ids[i] = (int)(unsigned)id;
                bp.topk_w[i] = __uint_as_float((unsigned)w);
                ok &= (int)(id >> 32) == bp.seq && (int)(w >> 32) == bp.seq;
            }
            for (int i = lane; i < rows; i += 32) {
                const unsigned long long w = ld_flag64(MAXR <= MOE_MAX_ROWS ? &S->ho_sw[hb][i] : moe_ho_sw(S, hb, i));
                bp.shared_w[i] = __uint_as_float((unsigned)w);
                ok &= (int)(w >> 32) == bp.seq;
            }
            if (__all_sync(0xffffffffu, ok)) break;
            GUARD()
            __nanosleep(64);
        }
    }
    for (int e = lane; e < MOE_NEXP; e += 32) bp.cnt[e] = 0, bp.mask[e] = 0;
    __syncwarp();
    for (int i = lane; i < n; i += 32) {
        atomicAdd(&bp.cnt[bp.ids[i]], 1);
        atomicOr(&bp.mask[bp.ids[i]], (Mask)1 << (i / MOE_TOPK));
    }
    __syncwarp();
    // Lane l scans experts 16l .. 16l+15: member base and item index.
    int c = 0, z = 0;
    for (int e = dgx_shape::EXP_PER_LANE * lane; e < dgx_shape::EXP_PER_LANE * lane + dgx_shape::EXP_PER_LANE; ++e) c += bp.cnt[e], z += bp.cnt[e] > 0;
    int ci = c, zi = z;
    for (int o = 1; o < 32; o <<= 1) {
        const int cu = __shfl_up_sync(0xffffffffu, ci, o), zu = __shfl_up_sync(0xffffffffu, zi, o);
        if (lane >= o) ci += cu, zi += zu;
    }
    int cb = rows + ci - c, zb = 1 + zi - z;
    for (int e = dgx_shape::EXP_PER_LANE * lane; e < dgx_shape::EXP_PER_LANE * lane + dgx_shape::EXP_PER_LANE; ++e) {
        bp.base[e] = cb;
        if (bp.cnt[e] > 0) {
            bp.item_expert[zb] = e;
            bp.item_start[zb] = cb;
            bp.item_count[zb] = bp.cnt[e];
            ++zb;
        }
        cb += bp.cnt[e];
    }
    if (lane == 31) bp.n_items = zb;
    if (lane == 0) {
        bp.item_expert[0] = MOE_SHARED;
        bp.item_start[0] = 0;
        bp.item_count[0] = rows;
    }
    for (int r = lane; r < rows; r += 32) bp.member_row[r] = r, bp.member_rank[r] = MOE_TOPK;
    __syncwarp();
    for (int i = lane; i < n; i += 32) {
        const int e = bp.ids[i], r = i / MOE_TOPK;
        const int pos = bp.base[e] + popc_mask(bp.mask[e] & (((Mask)1 << r) - 1));
        bp.member_row[pos] = r;
        bp.member_rank[pos] = i - r * MOE_TOPK;
    }
    __syncwarp();
}

// Returns once this block's plan is ready; the first warp to ask builds it.
template <int MAXR>
__device__ __forceinline__ void get_plan(BlockPlan<MAXR>& bp, const MoePlan* P, MoeSync* S, int lane) {
    // The plan is published by a flag, not a barrier (warps reach this
    // point at different times): the builder fences then sets state = 2;
    // a reader sees state == 2, then fences before reading the plan.
    // (compute-sanitizer racecheck does not model this and reports it.)
    if (*static_cast<volatile int*>(&bp.state) == 2) {
        __threadfence_block();
        return;
    }
    int mine = 0;
    if (lane == 0) mine = atomicCAS(&bp.state, 0, 1) == 0;
    if (__shfl_sync(0xffffffffu, mine, 0)) {
        build_block_plan(bp, P, S, lane);
        __threadfence_block();
        if (lane == 0) *static_cast<volatile int*>(&bp.state) = 2;
        __syncwarp();
        return;
    }
    if (lane == 0) {
        GUARD_INIT
        while (*static_cast<volatile int*>(&bp.state) != 2) { GUARD() __nanosleep(64); }
    }
    __syncwarp();
    __threadfence_block();
}

// Unit order: the shared expert's 160 gate-up K-quarters and 80 down
// slices, which need only the row count and so run while moe_route is still
// planning; then routed gate-up units (40 * MOE_A_SPLIT per NVFP4 item, 40
// per T8 item) and routed down units (80 per item) in plan order. Routed
// units wait for the plan first (get_plan). The unit numbering and the
// signals do not depend on MAXR: in the 64-row instances a unit whose item
// has more than 32 members runs them in chunks of 32 (MOE_CHUNKS); the
// 32-row instances keep their single-call code.
#define MOE_SH_UNITS (4 * MOE_A_UNITS + MOE_B_UNITS)
template <bool T8>
__device__ __forceinline__ constexpr int routed_a_units() { return T8 ? MOE_A_UNITS : MOE_A_UNITS * MOE_A_SPLIT; }
// Routed weights: T4 (NVFP4 checkpoint experts) or, for T8 = true, the FP8
// T8 layout of the shared expert per routed expert (the MTP head's experts),
// stride MOE_SH_GU_U4 + MOE_SH_DN_U4, s2 optional (null: scale 1).
template <bool T8, class A>
__device__ void expert_unit(const A& a, int u, int lane) {
    constexpr int MAXR = A::MAXR;
    BlockPlan<MAXR>& bp = *a.bp;
    if (u < 4 * MOE_A_UNITS) {
        if constexpr (MAXR > 32) {
            if (bp.rows > 32) {
                unit_shared_a_wide(a, u / MOE_A_UNITS, u % MOE_A_UNITS, bp.rows, lane);
                return;
            }
        }
        if (bp.rows > 16) unit_shared_a<2>(a, u / MOE_A_UNITS, u % MOE_A_UNITS, bp.rows, lane);
        else unit_shared_a<1>(a, u / MOE_A_UNITS, u % MOE_A_UNITS, bp.rows, lane);
        return;
    }
    if (u < MOE_SH_UNITS) {
        const int s = u - 4 * MOE_A_UNITS;
        const uint4* tiles = a.wsh + MOE_SH_GU_U4 + (size_t)s * MOE_KT8_DN * MOE_T8_U4;
        DGX_RS_ONLY(const float* rs_shd = a.rs_sh ? a.rs_sh + 2 * MOE_INTER : nullptr;)  // the down rows
        if (MAXR > 32 && bp.rows > 32) MOE_CHUNKS(bp.rows) unit_b<Fp8, 2>(a, tiles, MOE_KT8_DN, 1.f, 0, true, m0, n, s, lane DGX_RS_PASS(rs_shd));
        else if (bp.rows > 16) unit_b<Fp8, 2>(a, tiles, MOE_KT8_DN, 1.f, 0, true, 0, bp.rows, s, lane DGX_RS_PASS(rs_shd));
        else unit_b<Fp8, 1>(a, tiles, MOE_KT8_DN, 1.f, 0, true, 0, bp.rows, s, lane DGX_RS_PASS(rs_shd));
        const int old = warp_signal(&a.sync->slice_done[s], lane);
        get_plan(bp, a.plan, a.sync, lane);
        if (old == bp.n_items - 1) finish_slice(a, bp.rows, s, lane);
        return;
    }
    get_plan(bp, a.plan, a.sync, lane);
    constexpr int AU = routed_a_units<T8>();
    const int nr = bp.n_items - 1, v = u - MOE_SH_UNITS;
    if (v < AU * nr) {
        const int item = 1 + v / AU, s = (v % AU) / (AU / MOE_A_UNITS), part = v % (AU / MOE_A_UNITS);
        const int e = bp.item_expert[item], ms = bp.item_start[item], mc = bp.item_count[item];
        const float sg = a.s2 ? a.s2[e * 3] : 1.f, su = a.s2 ? a.s2[e * 3 + 1] : 1.f;
        if constexpr (T8) {
            const uint4* tiles = a.wexp + (size_t)e * (MOE_SH_GU_U4 + MOE_SH_DN_U4) + (size_t)s * MOE_KT8_GU * MOE_T8_U4;
            DGX_RS_ONLY(const float* rs_e = a.rs_exp ? a.rs_exp + (size_t)e * MOE_RS_STRIDE : nullptr;)
            if (MAXR > 32 && mc > 32) MOE_CHUNKS(mc) unit_a<Fp8, 2>(a, tiles, MOE_KT8_GU, sg, su, ms + m0, n, s, lane DGX_RS_PASS(rs_e));
            else if (mc > 16) unit_a<Fp8, 2>(a, tiles, MOE_KT8_GU, sg, su, ms, mc, s, lane DGX_RS_PASS(rs_e));
            else unit_a<Fp8, 1>(a, tiles, MOE_KT8_GU, sg, su, ms, mc, s, lane DGX_RS_PASS(rs_e));
        } else {
            const uint4* tiles = a.wexp + (size_t)e * MOE_EXP_U4 + (size_t)s * MOE_KT4_GU * MOE_T4_U4;
            if constexpr (MOE_A_SPLIT == 1) {
                if (MAXR > 32 && mc > 32) MOE_CHUNKS(mc) unit_a<Fp4, 2>(a, tiles, MOE_KT4_GU, sg, su, ms + m0, n, s, lane DGX_RS_NULL);
                else if (mc > 16) unit_a<Fp4, 2>(a, tiles, MOE_KT4_GU, sg, su, ms, mc, s, lane DGX_RS_NULL);
                else unit_a<Fp4, 1>(a, tiles, MOE_KT4_GU, sg, su, ms, mc, s, lane DGX_RS_NULL);
            } else {
                bool last;
                if constexpr (MAXR > 32) {
                    if (mc > 32) last = unit_a_part_wide(a, tiles, sg, su, item, ms, mc, s, part, lane);
                    else last = mc > 16 ? unit_a_part<2>(a, tiles, sg, su, item, ms, mc, s, part, lane)
                                        : unit_a_part<1>(a, tiles, sg, su, item, ms, mc, s, part, lane);
                } else {
                    last = mc > 16 ? unit_a_part<2>(a, tiles, sg, su, item, ms, mc, s, part, lane)
                                   : unit_a_part<1>(a, tiles, sg, su, item, ms, mc, s, part, lane);
                }
                if (!last) return;
            }
        }
        warp_signal(&a.sync->ready[item], lane);
        return;
    }
    const int w = v - AU * nr;
    const int item = 1 + w / MOE_B_UNITS, s = w % MOE_B_UNITS;
    const int e = bp.item_expert[item], ms = bp.item_start[item], mc = bp.item_count[item];
    const float sd = a.s2 ? a.s2[e * 3 + 2] : 1.f;
    if constexpr (T8) {
        const uint4* tiles =
            a.wexp + (size_t)e * (MOE_SH_GU_U4 + MOE_SH_DN_U4) + MOE_SH_GU_U4 + (size_t)s * MOE_KT8_DN * MOE_T8_U4;
        DGX_RS_ONLY(const float* rs_ed = a.rs_exp ? a.rs_exp + (size_t)e * MOE_RS_STRIDE + 2 * MOE_INTER : nullptr;)
        if (MAXR > 32 && mc > 32) MOE_CHUNKS(mc) unit_b<Fp8, 2>(a, tiles, MOE_KT8_DN, sd, item, false, ms + m0, n, s, lane DGX_RS_PASS(rs_ed));
        else if (mc > 16) unit_b<Fp8, 2>(a, tiles, MOE_KT8_DN, sd, item, false, ms, mc, s, lane DGX_RS_PASS(rs_ed));
        else unit_b<Fp8, 1>(a, tiles, MOE_KT8_DN, sd, item, false, ms, mc, s, lane DGX_RS_PASS(rs_ed));
    } else {
        const uint4* tiles = a.wexp + (size_t)e * MOE_EXP_U4 + MOE_EXP_GU_U4 + (size_t)s * MOE_KT4_DN * MOE_T4_U4;
        if (MAXR > 32 && mc > 32) MOE_CHUNKS(mc) unit_b<Fp4, 2>(a, tiles, MOE_KT4_DN, sd, item, false, ms + m0, n, s, lane DGX_RS_NULL);
        else if (mc > 16) unit_b<Fp4, 2>(a, tiles, MOE_KT4_DN, sd, item, false, ms, mc, s, lane DGX_RS_NULL);
        else unit_b<Fp4, 1>(a, tiles, MOE_KT4_DN, sd, item, false, ms, mc, s, lane DGX_RS_NULL);
    }
    if (warp_signal(&a.sync->slice_done[s], lane) == bp.n_items - 1) finish_slice(a, bp.rows, s, lane);
}

// expert_unit for the bf16 dense mode: a T16 (BF16) shared expert, and routed experts in T4 (T16 = false: NVFP4,
// moe_experts_w16) or T16 (T16 = true: BF16 in the shared expert's T16 layout, MOE_SH16_GU_U4 + MOE_SH16_DN_U4 uint4
// per expert, s2 optional; the MTP head's, moe_experts_t16). Unit numbering, signals and summation order are
// expert_unit's; no row scales. A separate copy, so expert_unit's code is unchanged.
template <bool T16, class A>
__device__ void expert_unit_w16(const A& a, int u, int lane) {
    constexpr int MAXR = A::MAXR;
    BlockPlan<MAXR>& bp = *a.bp;
    if (u < 4 * MOE_A_UNITS) {
        if constexpr (MAXR > 32) {
            if (bp.rows > 32) {
                unit_shared_a_w16_wide(a, u / MOE_A_UNITS, u % MOE_A_UNITS, bp.rows, lane);
                return;
            }
        }
        if (bp.rows > 16) unit_shared_a_w16<2>(a, u / MOE_A_UNITS, u % MOE_A_UNITS, bp.rows, lane);
        else unit_shared_a_w16<1>(a, u / MOE_A_UNITS, u % MOE_A_UNITS, bp.rows, lane);
        return;
    }
    if (u < MOE_SH_UNITS) {
        const int s = u - 4 * MOE_A_UNITS;
        const uint4* tiles = a.wsh + MOE_SH16_GU_U4 + (size_t)s * MOE_KT16_DN * MOE_T16_U4;
        if (MAXR > 32 && bp.rows > 32) MOE_CHUNKS(bp.rows) unit_b<Bf16, 2>(a, tiles, MOE_KT16_DN, 1.f, 0, true, m0, n, s, lane DGX_RS_NULL);
        else if (bp.rows > 16) unit_b<Bf16, 2>(a, tiles, MOE_KT16_DN, 1.f, 0, true, 0, bp.rows, s, lane DGX_RS_NULL);
        else unit_b<Bf16, 1>(a, tiles, MOE_KT16_DN, 1.f, 0, true, 0, bp.rows, s, lane DGX_RS_NULL);
        const int old = warp_signal(&a.sync->slice_done[s], lane);
        get_plan(bp, a.plan, a.sync, lane);
        if (old == bp.n_items - 1) finish_slice(a, bp.rows, s, lane);
        return;
    }
    get_plan(bp, a.plan, a.sync, lane);
    constexpr int AU = routed_a_units<T16>();
    const int nr = bp.n_items - 1, v = u - MOE_SH_UNITS;
    if (v < AU * nr) {
        const int item = 1 + v / AU, s = (v % AU) / (AU / MOE_A_UNITS), part = v % (AU / MOE_A_UNITS);
        const int e = bp.item_expert[item], ms = bp.item_start[item], mc = bp.item_count[item];
        const float sg = a.s2 ? a.s2[e * 3] : 1.f, su = a.s2 ? a.s2[e * 3 + 1] : 1.f;
        if constexpr (T16) {
            const uint4* tiles = a.wexp + (size_t)e * (MOE_SH16_GU_U4 + MOE_SH16_DN_U4) + (size_t)s * MOE_KT16_GU * MOE_T16_U4;
            if (MAXR > 32 && mc > 32) MOE_CHUNKS(mc) unit_a<Bf16, 2>(a, tiles, MOE_KT16_GU, sg, su, ms + m0, n, s, lane DGX_RS_NULL);
            else if (mc > 16) unit_a<Bf16, 2>(a, tiles, MOE_KT16_GU, sg, su, ms, mc, s, lane DGX_RS_NULL);
            else unit_a<Bf16, 1>(a, tiles, MOE_KT16_GU, sg, su, ms, mc, s, lane DGX_RS_NULL);
        } else {
            const uint4* tiles = a.wexp + (size_t)e * MOE_EXP_U4 + (size_t)s * MOE_KT4_GU * MOE_T4_U4;
            if constexpr (MOE_A_SPLIT == 1) {
                if (MAXR > 32 && mc > 32) MOE_CHUNKS(mc) unit_a<Fp4, 2>(a, tiles, MOE_KT4_GU, sg, su, ms + m0, n, s, lane DGX_RS_NULL);
                else if (mc > 16) unit_a<Fp4, 2>(a, tiles, MOE_KT4_GU, sg, su, ms, mc, s, lane DGX_RS_NULL);
                else unit_a<Fp4, 1>(a, tiles, MOE_KT4_GU, sg, su, ms, mc, s, lane DGX_RS_NULL);
            } else {
                bool last;
                if constexpr (MAXR > 32) {
                    if (mc > 32) last = unit_a_part_wide(a, tiles, sg, su, item, ms, mc, s, part, lane);
                    else last = mc > 16 ? unit_a_part<2>(a, tiles, sg, su, item, ms, mc, s, part, lane)
                                        : unit_a_part<1>(a, tiles, sg, su, item, ms, mc, s, part, lane);
                } else {
                    last = mc > 16 ? unit_a_part<2>(a, tiles, sg, su, item, ms, mc, s, part, lane)
                                   : unit_a_part<1>(a, tiles, sg, su, item, ms, mc, s, part, lane);
                }
                if (!last) return;
            }
        }
        warp_signal(&a.sync->ready[item], lane);
        return;
    }
    const int w = v - AU * nr;
    const int item = 1 + w / MOE_B_UNITS, s = w % MOE_B_UNITS;
    const int e = bp.item_expert[item], ms = bp.item_start[item], mc = bp.item_count[item];
    const float sd = a.s2 ? a.s2[e * 3 + 2] : 1.f;
    if constexpr (T16) {
        const uint4* tiles =
            a.wexp + (size_t)e * (MOE_SH16_GU_U4 + MOE_SH16_DN_U4) + MOE_SH16_GU_U4 + (size_t)s * MOE_KT16_DN * MOE_T16_U4;
        if (MAXR > 32 && mc > 32) MOE_CHUNKS(mc) unit_b<Bf16, 2>(a, tiles, MOE_KT16_DN, sd, item, false, ms + m0, n, s, lane DGX_RS_NULL);
        else if (mc > 16) unit_b<Bf16, 2>(a, tiles, MOE_KT16_DN, sd, item, false, ms, mc, s, lane DGX_RS_NULL);
        else unit_b<Bf16, 1>(a, tiles, MOE_KT16_DN, sd, item, false, ms, mc, s, lane DGX_RS_NULL);
    } else {
        const uint4* tiles = a.wexp + (size_t)e * MOE_EXP_U4 + MOE_EXP_GU_U4 + (size_t)s * MOE_KT4_DN * MOE_T4_U4;
        if (MAXR > 32 && mc > 32) MOE_CHUNKS(mc) unit_b<Fp4, 2>(a, tiles, MOE_KT4_DN, sd, item, false, ms + m0, n, s, lane DGX_RS_NULL);
        else if (mc > 16) unit_b<Fp4, 2>(a, tiles, MOE_KT4_DN, sd, item, false, ms, mc, s, lane DGX_RS_NULL);
        else unit_b<Fp4, 1>(a, tiles, MOE_KT4_DN, sd, item, false, ms, mc, s, lane DGX_RS_NULL);
    }
    if (warp_signal(&a.sync->slice_done[s], lane) == bp.n_items - 1) finish_slice(a, bp.rows, s, lane);
}

// Zeroes the counters moe_experts uses, issues the layer's sequence number
// (prev_seq + 1, never 0) and raises S->x_ready to it. Called after
// griddepcontrol.wait by one block of the kernel that precedes moe_experts
// (moe_route or moe_plan_from_topk), so x_ready also means x is complete.
// Returns the sequence number. prev_seq is the value the caller's prologue
// swapped out of S->x_ready: the last sequence number issued, which x_ready
// holds from one layer to the next. Taking it from that swap instead of
// reading S->seq here keeps a DRAM round trip off the routing path when the
// scratch is no longer in L2.
__device__ __forceinline__ int prepare_experts(MoePlan* P, MoeSync* S, int rows, int prev_seq) {
    __shared__ int seq_s;
    for (int i = threadIdx.x; i < MOE_MAX_ITEMS + 3; i += blockDim.x) S->ready[i] = 0;
    for (int i = threadIdx.x; i < MOE_B_UNITS; i += blockDim.x) S->slice_done[i] = 0;
    for (int i = threadIdx.x; i < MOE_A_UNITS; i += blockDim.x) S->sh_done[i] = 0;
    if (threadIdx.x == 0) {
        S->unit_ctr = 0;
        P->rows = rows;
        int seq = prev_seq + 1;
        if (seq == 0) seq = 1;
        S->seq = seq;
        seq_s = seq;
    }
    fence_ar();
    __syncthreads();
    if (threadIdx.x == 0) st_flag(&S->x_ready, seq_s);
    return seq_s;
}

// ---------------------------------------------------------------------------
// Plan construction (one block). topk_id / topk_w / shared_w for `rows` rows
// must already be in P and visible to the block.
// sm: 4 * 512 ints of shared memory.
__device__ void build_plan(MoePlan* P, MoeSync* S, int rows, int* sm) {
    int *cnt = sm, *base = sm + MOE_NEXP, *item_of = sm + 2 * MOE_NEXP;
    unsigned* mask = reinterpret_cast<unsigned*>(sm + 3 * MOE_NEXP);
    const int tid = threadIdx.x, nt = blockDim.x;
    for (int e = tid; e < MOE_NEXP; e += nt) cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < rows * MOE_TOPK; i += nt) atomicAdd(&cnt[__ldcg(&P->topk_id[i])], 1);
    __syncthreads();
    if (tid < 32) {
        // Lane l scans experts 16l .. 16l+15.
        int c = 0, z = 0;
        for (int e = dgx_shape::EXP_PER_LANE * tid; e < dgx_shape::EXP_PER_LANE * tid + dgx_shape::EXP_PER_LANE; ++e) c += cnt[e], z += cnt[e] > 0;
        int ci = c, zi = z;
        for (int o = 1; o < 32; o <<= 1) {
            const int cu = __shfl_up_sync(0xffffffffu, ci, o), zu = __shfl_up_sync(0xffffffffu, zi, o);
            if (tid >= o) ci += cu, zi += zu;
        }
        int cb = rows + ci - c, zb = 1 + zi - z;
        for (int e = dgx_shape::EXP_PER_LANE * tid; e < dgx_shape::EXP_PER_LANE * tid + dgx_shape::EXP_PER_LANE; ++e) {
            base[e] = cb;
            item_of[e] = zb;
            cb += cnt[e];
            zb += cnt[e] > 0;
        }
        if (tid == 31) {
            P->n_items = zb;
            P->n_members = cb;
            P->rows = rows;
            P->item_expert[0] = MOE_SHARED;
            P->item_start[0] = 0;
            P->item_count[0] = rows;
        }
    }
    __syncthreads();
    for (int e = tid; e < MOE_NEXP; e += nt)
        if (cnt[e] > 0) {
            P->item_expert[item_of[e]] = e;
            P->item_start[item_of[e]] = base[e];
            P->item_count[item_of[e]] = cnt[e];
        }
    for (int r = tid; r < rows; r += nt) {
        P->member_row[r] = r;
        P->member_rank[r] = MOE_TOPK;
    }
    // Routed members in ascending row order, 32 rows at a time.
    for (int r0 = 0; r0 < rows; r0 += 32) {
        const int n = min(32, rows - r0) * MOE_TOPK;
        for (int e = tid; e < MOE_NEXP; e += nt) mask[e] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += nt) atomicOr(&mask[__ldcg(&P->topk_id[r0 * MOE_TOPK + i])], 1u << (i / MOE_TOPK));
        __syncthreads();
        for (int i = tid; i < n; i += nt) {
            const int e = __ldcg(&P->topk_id[r0 * MOE_TOPK + i]), rr = i / MOE_TOPK;
            const int pos = base[e] + __popc(mask[e] & ((1u << rr) - 1u));
            P->member_row[pos] = r0 + rr;
            P->member_rank[pos] = i - rr * MOE_TOPK;
        }
        __syncthreads();
        for (int e = tid; e < MOE_NEXP; e += nt) base[e] += __popc(mask[e]);
        __syncthreads();
    }
}

}  // namespace moe

// ---------------------------------------------------------------------------
// moe_route(x [rows][2560] bf16, rows, w_router [512][2560] bf16,
//           w_shared_gate [2560] bf16, logits [rows][520] f32 scratch, plan, sync)
// Grid: 48 blocks of 128 threads, (MOE_ROUTE_NB + min(MOE_ROUTE_XR, rows)) *
// MOE_ROUTE_SROW * 2 bytes of dynamic shared memory. rows <= 2048 (decode:
// <= 64). The top-k hand-off copies cover rows < MOE_MAX_ROWS_WIDE.
//
// Block b owns router outputs 11b .. 11b+10 (output 512 is the shared-expert
// gate) over the full K. Before griddepcontrol.wait it copies those 11 rows
// (55 KB) into shared memory with cp.async, so under PDL the whole router read
// overlaps the preceding kernel; the block is small (128 threads, ~64 KB
// shared memory) so it fits beside a running moe_experts block. After the
// wait, warp w multiplies K range 640w .. 640w+639 for every row; the four
// warp partials are summed in a fixed order, so logits do not depend on the
// batch. A grid barrier then hands each row to one warp for softmax and top-k.
// 64 registers: with a moe_experts block (256 x 224) that fills the 64K file.
extern "C" __global__ void __maxnreg__(64)
moe_route(const uint16_t* __restrict__ x, int rows, const uint16_t* __restrict__ wr,
          const uint16_t* __restrict__ wsg, float* __restrict__ logits, MoePlan* __restrict__ P,
          MoeSync* __restrict__ S) {
    extern __shared__ __align__(16) uint8_t moe_route_smem[];
    uint16_t* ws = reinterpret_cast<uint16_t*>(moe_route_smem);
    // min(MOE_ROUTE_XR, rows) activation rows; the launch sizes the dynamic
    // shared memory to match, so a one-row moe_route leaves room for two
    // 128-thread moe_experts blocks beside it.
    uint16_t* xs = ws + MOE_ROUTE_NB * MOE_ROUTE_SROW;
    float* red = reinterpret_cast<float*>(xs);  // reused after each chunk's products
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int gw = blockIdx.x * (MOE_ROUTE_THREADS / 32) + warp;
    const int n0 = blockIdx.x * MOE_ROUTE_NB, nn = max(0, min(MOE_ROUTE_NB, MOE_NLOGIT - n0));
    for (int c = threadIdx.x; c < nn * (MOE_HID / 8); c += MOE_ROUTE_THREADS) {
        const int r = c / (MOE_HID / 8), k = 8 * (c - r * (MOE_HID / 8));
        const uint16_t* src = (n0 + r < MOE_NEXP ? wr + (size_t)(n0 + r) * MOE_HID : wsg) + k;
        moe::cp_async16(ws + r * MOE_ROUTE_SROW + k, src);
    }
    moe::cp_async_commit();
    // moe_experts may launch now; it waits for S->x_ready, which block 0
    // lowers here and raises after its wait. (The previous moe_experts has
    // read x_ready already: it lets this kernel launch only after that.)
    int prev_seq = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        prev_seq = atomicExch(&S->x_ready, 0);
        moe::fence_ar();  // visible before moe_experts can launch
    }
    __syncthreads();
    pdl_launch_dependents();
    stream::pdl_wait_after_issue();
    int seq = 0;
    if (blockIdx.x == 0) seq = moe::prepare_experts(P, S, rows, prev_seq);
    moe::cp_async_wait_all();
    __syncthreads();
    // Logits for 8 rows at a time: the rows are copied to shared memory in
    // one batch (one L2 round trip), then warp w multiplies K range
    // 640w .. 640w+639 with the router rows as the mma A operand (16 outputs,
    // 11 used) and the activation rows as B (8 rows).
    constexpr int KW = MOE_HID / (MOE_ROUTE_THREADS / 32);  // K per warp
    const uint16_t* wa0 = g < nn ? ws + g * MOE_ROUTE_SROW + warp * KW + 8 * t : nullptr;
    const uint16_t* wa1 = g + 8 < nn ? ws + (g + 8) * MOE_ROUTE_SROW + warp * KW + 8 * t : nullptr;
    const int xr = min(MOE_ROUTE_XR, rows);
    for (int r0 = 0; r0 < rows; r0 += xr) {
        const int nr = min(xr, rows - r0);
        for (int c = threadIdx.x; c < nr * (MOE_HID / 8); c += MOE_ROUTE_THREADS) {
            const int r = c / (MOE_HID / 8), k = 8 * (c - r * (MOE_HID / 8));
            moe::cp_async16(xs + r * MOE_ROUTE_SROW + k, x + (size_t)(r0 + r) * MOE_HID + k);
        }
        moe::cp_async_commit();
        moe::cp_async_wait_all();
        __syncthreads();
        const uint16_t* xb = g < nr ? xs + g * MOE_ROUTE_SROW + warp * KW + 8 * t : nullptr;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int c = 0; c < KW / 32; ++c) {
            const uint4 z = make_uint4(0, 0, 0, 0);
            const uint4 a0 = wa0 ? *reinterpret_cast<const uint4*>(wa0 + 32 * c) : z;
            const uint4 a1 = wa1 ? *reinterpret_cast<const uint4*>(wa1 + 32 * c) : z;
            const uint4 bx = xb ? *reinterpret_cast<const uint4*>(xb + 32 * c) : z;
            moe::mma(acc, a0.x, a1.x, a0.y, a1.y, bx.x, bx.y);
            moe::mma(acc, a0.z, a1.z, a0.w, a1.w, bx.z, bx.w);
        }
        __syncthreads();  // every warp is done with xs; red aliases it
        // acc: outputs g and g+8, rows 2t and 2t+1.
        float* rw = red + warp * 16 * 8;
        rw[g * 8 + 2 * t] = acc[0];
        rw[g * 8 + 2 * t + 1] = acc[1];
        rw[(g + 8) * 8 + 2 * t] = acc[2];
        rw[(g + 8) * 8 + 2 * t + 1] = acc[3];
        __syncthreads();
        {
            const int i = threadIdx.x, m = i >> 3, n = i & 7;  // 128 threads = 16 outputs x 8 rows
            if (m < nn && n < nr) {
                float v = 0.f;
#pragma unroll
                for (int w = 0; w < MOE_ROUTE_THREADS / 32; ++w) v += red[(w * 16 + m) * 8 + n];
                __stcg(logits + (size_t)(r0 + n) * MOE_LOGIT_STRIDE + n0 + m, v);
            }
            // Block 0 passes the sequence number to the top-k warps in a spare
            // logits slot.
            if (blockIdx.x == 0 && m == 15 && n < nr)
                __stcg(logits + (size_t)(r0 + n) * MOE_LOGIT_STRIDE + MOE_NLOGIT, __int_as_float(seq));
        }
        __syncthreads();
    }
    // No barrier: a row's top-k warp polls the logits themselves (MOE_EMPTY
    // until written). Under PDL the memory system is saturated by
    // moe_experts and every extra round trip (fence, atomic, flag) costs
    // microseconds on the routing critical path.
    // Softmax, top-10 and renormalisation: one warp per row.
    const int nwarps = gridDim.x * (MOE_ROUTE_THREADS / 32);
    for (int r = gw; r < rows; r += nwarps) {
        float* lr = logits + (size_t)r * MOE_LOGIT_STRIDE;
        float l[dgx_shape::EXP_PER_LANE], z;
        int tag;
        {
            GUARD_INIT
            for (;;) {
                bool ok = true;
#pragma unroll
                for (int i = 0; i < dgx_shape::EXP_PER_LANE; ++i) {
                    l[i] = __uint_as_float(moe::ld_flag(reinterpret_cast<const int*>(lr + lane + 32 * i)));
                    ok &= __float_as_uint(l[i]) != MOE_EMPTY;
                }
                z = __uint_as_float(moe::ld_flag(reinterpret_cast<const int*>(lr + MOE_NEXP)));
                ok &= __float_as_uint(z) != MOE_EMPTY;
                tag = moe::ld_flag(reinterpret_cast<const int*>(lr + MOE_NLOGIT));
                ok &= (unsigned)tag != MOE_EMPTY;
                if (__all_sync(0xffffffffu, ok)) break;
                GUARD()
                __nanosleep(32);
            }
#pragma unroll
            for (int i = 0; i < dgx_shape::EXP_PER_LANE; ++i) __stcg(lr + lane + 32 * i, __uint_as_float(MOE_EMPTY));
            if (lane == 0) __stcg(lr + MOE_NEXP, __uint_as_float(MOE_EMPTY));
            if (lane == 1) __stcg(lr + MOE_NLOGIT, __uint_as_float(MOE_EMPTY));
        }
        float wk, sw;
        int ik;
        moe::topk_warp(l, z, lane, ik, wk, sw);

        if (lane < MOE_TOPK) {
            P->topk_id[r * MOE_TOPK + lane] = ik;
            P->topk_w[r * MOE_TOPK + lane] = wk;
        }
        if (lane == 0) P->shared_w[r] = sw;
        if (r < MOE_MAX_ROWS_WIDE) {
            // Lane l < 10 holds rank l; spread the 48 copies over the warp.
            for (int b = 0; b < MOE_HO_BLOCKS; ++b)
                if (lane < MOE_TOPK) {
                    __stcg(moe_ho_id(S, b, r * MOE_TOPK + lane), moe_tag((unsigned)ik, tag));
                    __stcg(moe_ho_w(S, b, r * MOE_TOPK + lane), moe_tag(__float_as_uint(wk), tag));
                } else if (lane == MOE_TOPK) {
                    __stcg(moe_ho_sw(S, b, r), moe_tag(__float_as_uint(sw), tag));
                }
        }
    }
    // The last block to finish builds the plan.
    __shared__ int last;
    moe::fence_ar();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&S->route_done2, 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    moe::fence_ar();
    // The global plan, for MoePlan readers (tests, prefill); moe_experts
    // builds its own from the top-k lists.
    moe::build_plan(P, S, rows, reinterpret_cast<int*>(ws));  // the router rows are no longer needed
    if (threadIdx.x == 0) {
        S->route_done2 = 0;
    }
}

// moe_plan_from_topk(ids [rows][10], w [rows][10], shared_w [rows], rows, plan, sync)
// One block of 256 threads. Copies the routing into the plan and builds it.
extern "C" __global__ void __launch_bounds__(256)
moe_plan_from_topk(const int* __restrict__ ids, const float* __restrict__ w, const float* __restrict__ sw,
                   int rows, MoePlan* __restrict__ P, MoeSync* __restrict__ S) {
    int prev_seq = 0;
    if (threadIdx.x == 0) {
        prev_seq = atomicExch(&S->x_ready, 0);
        moe::fence_ar();  // visible before moe_experts can launch
    }
    __syncthreads();
    pdl_launch_dependents();
    pdl_wait();
    const int seq = moe::prepare_experts(P, S, rows, prev_seq);
    for (int i = threadIdx.x; i < rows * MOE_TOPK; i += blockDim.x) {
        const int id = (int)moe::ld_act_u32(ids + i);
        const float wi = __uint_as_float(moe::ld_act_u32(w + i));
        P->topk_id[i] = id;
        P->topk_w[i] = wi;
        if (i < MOE_MAX_ROWS_WIDE * MOE_TOPK)
            for (int b = 0; b < MOE_HO_BLOCKS; ++b)
                *moe_ho_id(S, b, i) = moe_tag((unsigned)id, seq), *moe_ho_w(S, b, i) = moe_tag(__float_as_uint(wi), seq);
    }
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        const float v = __uint_as_float(moe::ld_act_u32(sw + i));
        P->shared_w[i] = v;
        if (i < MOE_MAX_ROWS_WIDE)
            for (int b = 0; b < MOE_HO_BLOCKS; ++b) *moe_ho_sw(S, b, i) = moe_tag(__float_as_uint(v), seq);
    }
    moe::fence_ar();
    __syncthreads();

    __shared__ int sm[4 * MOE_NEXP];
    moe::build_plan(P, S, rows, sm);
}

// moe_experts(x [rows][2560] bf16, plan, sync, w_experts (packed routed, one
//             layer), s2 [512*3] f32, w_shared (packed FP8), hbuf
//             [rows*11][640] bf16 scratch, part [rows][11][2560] f32 scratch,
//             shp (MOE_SHP_TOTAL_R(32) f32, zeroed once) scratch, out
//             [rows][2560] f32, rows)
// Launch right after moe_route or moe_plan_from_topk for the same rows (with
// or without PDL).
// Grid: 48 blocks of 256 threads, or (one row) 96 blocks of 128 threads.
// rows <= 32. Registers are capped at MOE_EXPERT_REGS so one moe_route block
// (128 threads) fits beside each SM's 256 moe_experts threads: under PDL the
// next kernel's prologue can then run while this one streams. Two 128-thread
// blocks per SM leave it in halves at the end of a layer, so the next layer's
// blocks start (and prefetch) sooner.
namespace moe {
template <bool T8, int MAXR>
__device__ __forceinline__ void experts_body(const uint16_t* __restrict__ x, const MoePlan* __restrict__ P, MoeSync* __restrict__ S,
            const uint4* __restrict__ wexp, const float* __restrict__ s2, const uint4* __restrict__ wsh,
            uint16_t* __restrict__ hbuf, float* __restrict__ part, float* __restrict__ shp, float* __restrict__ out,
            int rows DGX_RS_ONLY(, const float* __restrict__ rs_sh, const float* __restrict__ rs_exp)) {
    const int lane = threadIdx.x & 31;
    const int nw = gridDim.x * (blockDim.x / 32);
    // Warp numbering interleaves blocks, so the first units (the shared
    // expert's MOE_A_UNITS gate-up slices, the only work before the plan exists) land
    // on MOE_A_UNITS different SMs (40 for Qwen3.8, 32 for Qwen4).
    const int gw = (threadIdx.x >> 5) * gridDim.x + blockIdx.x;
    // Warps gw < MOE_SH_UNITS (240 for Qwen3.8, 4 * 32 + 64 = 192 for Qwen4) start with a shared-expert unit (unit gw). With one row,
    // request all of its tiles towards L2 now: the block starts while the
    // previous layer's last blocks finish, so the shared expert streams in
    // that tail and while moe_route plans, instead of after it. With more
    // rows, only the first 4 tiles of the gate-up quarters (measured no
    // better with more).
    {
        const uint4* t = nullptr;
        if (gw < 4 * MOE_A_UNITS) t = wsh + ((size_t)(gw % MOE_A_UNITS) * MOE_KT8_GU + (gw / MOE_A_UNITS) * (MOE_KT8_GU / 4)) * MOE_T8_U4;
        else if (rows == 1 && gw < MOE_SH_UNITS) t = wsh + MOE_SH_GU_U4 + (size_t)(gw - 4 * MOE_A_UNITS) * MOE_KT8_DN * MOE_T8_U4;
        if (t)
            for (int i = lane; i < (rows == 1 ? MOE_KT8_DN : 4) * MOE_T8_U4 * 16 / 128; i += 32) prefetch_l2(reinterpret_cast<const char*>(t) + i * 128);
    }
    // No griddepcontrol.wait here: moe_route (or moe_plan_from_topk) raises
    // S->x_ready once x is complete and our counters are zeroed, and the
    // shared expert needs nothing else. The routed units need the top-k
    // lists: each block builds its plan from them once moe_route raises
    // S->topk_ready (get_plan).
    __shared__ BlockPlan<MAXR> bp;
    if (threadIdx.x == 0) {
        bp.state = 0;
        bp.rows = rows;
    }
    __syncthreads();
    if (lane == 0) {
        unsigned ns = 32;
        GUARD_INIT
        int seq;
        while ((seq = ld_flag(&S->x_ready)) == 0) {
            GUARD()
            __nanosleep(ns);
            ns = min(ns * 2, 256u);
        }
        fence_ar();
        if (threadIdx.x == 0) bp.seq = seq;
    }
    __syncwarp();
    const ExpertArgs<MAXR> a{x, P, S, wexp, s2, wsh, hbuf, part, shp, out, &bp DGX_RS_ONLY(, rs_sh, rs_exp)};
    // The next kernel (normally the next layer's moe_route) may start its
    // prologue now: its router copy then overlaps this kernel's stream. Every
    // warp of the block has passed its x_ready wait (moe_route lowers it in
    // its prologue).
    __syncthreads();
    pdl_launch_dependents();
    int u = gw;
    for (;;) {
        if (u >= MOE_SH_UNITS) {
            get_plan(bp, P, S, lane);
            if (u >= MOE_SH_UNITS + (bp.n_items - 1) * (routed_a_units<T8>() + MOE_B_UNITS)) break;
        }
        expert_unit<T8>(a, u, lane);
        int nx = 0;
        if (lane == 0) nx = nw + atomicAdd(&S->unit_ctr, 1);
        u = __shfl_sync(0xffffffffu, nx, 0);
    }
    // moe_route may still be writing its global plan; finish after it, so
    // that this kernel's completion implies moe_route's.
    stream::pdl_wait_after_issue();

}

// experts_body for the bf16 dense mode (moe_experts_w16, moe_experts_t16 and their 64-row instances): a T16 shared
// expert and expert_unit_w16; the prefetch takes T16 tiles. Otherwise experts_body's code, a separate copy.
template <bool T16, int MAXR>
__device__ __forceinline__ void experts_body_w16(const uint16_t* __restrict__ x, const MoePlan* __restrict__ P, MoeSync* __restrict__ S,
            const uint4* __restrict__ wexp, const float* __restrict__ s2, const uint4* __restrict__ wsh,
            uint16_t* __restrict__ hbuf, float* __restrict__ part, float* __restrict__ shp, float* __restrict__ out,
            int rows DGX_RS_ONLY(, const float* __restrict__ rs_sh, const float* __restrict__ rs_exp)) {
    const int lane = threadIdx.x & 31;
    const int nw = gridDim.x * (blockDim.x / 32);
    const int gw = (threadIdx.x >> 5) * gridDim.x + blockIdx.x;
    // As experts_body: with one row, all of a shared unit's tiles towards L2; with more, the first 4.
    {
        const uint4* t = nullptr;
        if (gw < 4 * MOE_A_UNITS) t = wsh + ((size_t)(gw % MOE_A_UNITS) * MOE_KT16_GU + (gw / MOE_A_UNITS) * (MOE_KT16_GU / 4)) * MOE_T16_U4;
        else if (rows == 1 && gw < MOE_SH_UNITS) t = wsh + MOE_SH16_GU_U4 + (size_t)(gw - 4 * MOE_A_UNITS) * MOE_KT16_DN * MOE_T16_U4;
        if (t)
            for (int i = lane; i < (rows == 1 ? MOE_KT16_DN : 4) * MOE_T16_U4 * 16 / 128; i += 32) prefetch_l2(reinterpret_cast<const char*>(t) + i * 128);
    }
    __shared__ BlockPlan<MAXR> bp;
    if (threadIdx.x == 0) {
        bp.state = 0;
        bp.rows = rows;
    }
    __syncthreads();
    if (lane == 0) {
        unsigned ns = 32;
        GUARD_INIT
        int seq;
        while ((seq = ld_flag(&S->x_ready)) == 0) {
            GUARD()
            __nanosleep(ns);
            ns = min(ns * 2, 256u);
        }
        fence_ar();
        if (threadIdx.x == 0) bp.seq = seq;
    }
    __syncwarp();
    // No row scales in this mode: the pointers are accepted (one host launch path) and not used.
    const ExpertArgs<MAXR> a{x, P, S, wexp, s2, wsh, hbuf, part, shp, out, &bp DGX_RS_ONLY(, nullptr, nullptr)};
    __syncthreads();
    pdl_launch_dependents();
    int u = gw;
    for (;;) {
        if (u >= MOE_SH_UNITS) {
            get_plan(bp, P, S, lane);
            if (u >= MOE_SH_UNITS + (bp.n_items - 1) * (routed_a_units<T16>() + MOE_B_UNITS)) break;
        }
        expert_unit_w16<T16>(a, u, lane);
        int nx = 0;
        if (lane == 0) nx = nw + atomicAdd(&S->unit_ctr, 1);
        u = __shfl_sync(0xffffffffu, nx, 0);
    }
    stream::pdl_wait_after_issue();
}
}  // namespace moe

extern "C" __global__ void __maxnreg__(MOE_EXPERT_REGS)
moe_experts(const uint16_t* __restrict__ x, const MoePlan* __restrict__ P, MoeSync* __restrict__ S,
            const uint4* __restrict__ wexp, const float* __restrict__ s2, const uint4* __restrict__ wsh,
            uint16_t* __restrict__ hbuf, float* __restrict__ part, float* __restrict__ shp, float* __restrict__ out,
            int rows DGX_RS_ONLY(, const float* __restrict__ rs_sh, const float* __restrict__ rs_exp)) {
    moe::experts_body<false, MOE_MAX_ROWS>(x, P, S, wexp, s2, wsh, hbuf, part, shp, out, rows DGX_RS_ONLY(, rs_sh, rs_exp));
}

// moe_experts_t8: as moe_experts, with T8 (FP8, 128x128 block-scaled) routed
// experts, laid out like the shared expert, MOE_SH_GU_U4 + MOE_SH_DN_U4 uint4
// per expert; s2 may be null (scale 1). Used for the MTP head's experts.
extern "C" __global__ void __maxnreg__(MOE_EXPERT_REGS)
moe_experts_t8(const uint16_t* __restrict__ x, const MoePlan* __restrict__ P, MoeSync* __restrict__ S,
            const uint4* __restrict__ wexp, const float* __restrict__ s2, const uint4* __restrict__ wsh,
            uint16_t* __restrict__ hbuf, float* __restrict__ part, float* __restrict__ shp, float* __restrict__ out,
            int rows DGX_RS_ONLY(, const float* __restrict__ rs_sh, const float* __restrict__ rs_exp)) {
    moe::experts_body<true, MOE_MAX_ROWS>(x, P, S, wexp, s2, wsh, hbuf, part, shp, out, rows DGX_RS_ONLY(, rs_sh, rs_exp));
}

// moe_experts_w64 / moe_experts_t8_w64: moe_experts / moe_experts_t8 for up
// to MOE_MAX_ROWS_WIDE rows (the host launches them only for 33 or more).
// Same grid and register cap; shp points at the 64-row region
// (MOE_SHP_TOTAL_R(MOE_MAX_ROWS_WIDE) floats, separate from the 32-row
// instances' region). Items with more than 32 members run in chunks of 32
// members (MOE_CHUNKS); each row's arithmetic and summation order
// are those of the 32-row instances, so each row's output is bit-identical to
// running it in a launch of at most 32 rows.
extern "C" __global__ void __maxnreg__(MOE_EXPERT_REGS)
moe_experts_w64(const uint16_t* __restrict__ x, const MoePlan* __restrict__ P, MoeSync* __restrict__ S,
                const uint4* __restrict__ wexp, const float* __restrict__ s2, const uint4* __restrict__ wsh,
                uint16_t* __restrict__ hbuf, float* __restrict__ part, float* __restrict__ shp, float* __restrict__ out,
                int rows DGX_RS_ONLY(, const float* __restrict__ rs_sh, const float* __restrict__ rs_exp)) {
    moe::experts_body<false, MOE_MAX_ROWS_WIDE>(x, P, S, wexp, s2, wsh, hbuf, part, shp, out, rows DGX_RS_ONLY(, rs_sh, rs_exp));
}

extern "C" __global__ void __maxnreg__(MOE_EXPERT_REGS)
moe_experts_t8_w64(const uint16_t* __restrict__ x, const MoePlan* __restrict__ P, MoeSync* __restrict__ S,
                   const uint4* __restrict__ wexp, const float* __restrict__ s2, const uint4* __restrict__ wsh,
                   uint16_t* __restrict__ hbuf, float* __restrict__ part, float* __restrict__ shp,
                   float* __restrict__ out, int rows DGX_RS_ONLY(, const float* __restrict__ rs_sh, const float* __restrict__ rs_exp)) {
    moe::experts_body<true, MOE_MAX_ROWS_WIDE>(x, P, S, wexp, s2, wsh, hbuf, part, shp, out, rows DGX_RS_ONLY(, rs_sh, rs_exp));
}

// bf16 dense mode: the instances above, each with a T16 (BF16, moe_pack_bf16) shared expert. moe_experts_w16 and
// moe_experts_w16_w64 take NVFP4 routed experts as moe_experts does; moe_experts_t16 and moe_experts_t16_w64 take T16
// routed experts (the MTP head's, MOE_SH16_GU_U4 + MOE_SH16_DN_U4 uint4 per expert; s2 may be null). Same parameters
// as moe_experts (row scales accepted and ignored), grid, block, plan, scratch and summation order.
extern "C" __global__ void __maxnreg__(MOE_EXPERT_REGS)
moe_experts_w16(const uint16_t* __restrict__ x, const MoePlan* __restrict__ P, MoeSync* __restrict__ S,
                const uint4* __restrict__ wexp, const float* __restrict__ s2, const uint4* __restrict__ wsh,
                uint16_t* __restrict__ hbuf, float* __restrict__ part, float* __restrict__ shp, float* __restrict__ out,
                int rows DGX_RS_ONLY(, const float* __restrict__ rs_sh, const float* __restrict__ rs_exp)) {
    moe::experts_body_w16<false, MOE_MAX_ROWS>(x, P, S, wexp, s2, wsh, hbuf, part, shp, out, rows DGX_RS_ONLY(, rs_sh, rs_exp));
}

extern "C" __global__ void __maxnreg__(MOE_EXPERT_REGS)
moe_experts_w16_w64(const uint16_t* __restrict__ x, const MoePlan* __restrict__ P, MoeSync* __restrict__ S,
                    const uint4* __restrict__ wexp, const float* __restrict__ s2, const uint4* __restrict__ wsh,
                    uint16_t* __restrict__ hbuf, float* __restrict__ part, float* __restrict__ shp, float* __restrict__ out,
                    int rows DGX_RS_ONLY(, const float* __restrict__ rs_sh, const float* __restrict__ rs_exp)) {
    moe::experts_body_w16<false, MOE_MAX_ROWS_WIDE>(x, P, S, wexp, s2, wsh, hbuf, part, shp, out, rows DGX_RS_ONLY(, rs_sh, rs_exp));
}

extern "C" __global__ void __maxnreg__(MOE_EXPERT_REGS)
moe_experts_t16(const uint16_t* __restrict__ x, const MoePlan* __restrict__ P, MoeSync* __restrict__ S,
                const uint4* __restrict__ wexp, const float* __restrict__ s2, const uint4* __restrict__ wsh,
                uint16_t* __restrict__ hbuf, float* __restrict__ part, float* __restrict__ shp, float* __restrict__ out,
                int rows DGX_RS_ONLY(, const float* __restrict__ rs_sh, const float* __restrict__ rs_exp)) {
    moe::experts_body_w16<true, MOE_MAX_ROWS>(x, P, S, wexp, s2, wsh, hbuf, part, shp, out, rows DGX_RS_ONLY(, rs_sh, rs_exp));
}

extern "C" __global__ void __maxnreg__(MOE_EXPERT_REGS)
moe_experts_t16_w64(const uint16_t* __restrict__ x, const MoePlan* __restrict__ P, MoeSync* __restrict__ S,
                    const uint4* __restrict__ wexp, const float* __restrict__ s2, const uint4* __restrict__ wsh,
                    uint16_t* __restrict__ hbuf, float* __restrict__ part, float* __restrict__ shp, float* __restrict__ out,
                    int rows DGX_RS_ONLY(, const float* __restrict__ rs_sh, const float* __restrict__ rs_exp)) {
    moe::experts_body_w16<true, MOE_MAX_ROWS_WIDE>(x, P, S, wexp, s2, wsh, hbuf, part, shp, out, rows DGX_RS_ONLY(, rs_sh, rs_exp));
}

// ---------------------------------------------------------------------------
// Packing kernels (boot time).

// moe_pack_nvfp4(dst, w_lo [N][K/2] u8, s_lo [N][K/16] e4m3, w_hi, s_hi, n_slices, K)
// With w_hi != null (gate-up), slice s takes rows 16s.. of lo then 16s.. of hi;
// otherwise rows 32s.. of lo. One thread per output uint4.
extern "C" __global__ void moe_pack_nvfp4(uint4* __restrict__ dst, const uint8_t* __restrict__ w_lo,
                                          const uint8_t* __restrict__ s_lo, const uint8_t* __restrict__ w_hi,
                                          const uint8_t* __restrict__ s_hi, int n_slices, int K) {
    const int kt4 = K / 128;
    const size_t total = (size_t)n_slices * kt4 * MOE_T4_U4;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int idx = i % MOE_T4_U4;
        const int tile = i / MOE_T4_U4, kt = tile % kt4, s = tile / kt4;
        auto src = [&](int r, const uint8_t*& w, const uint8_t*& sc) {
            int row;
            if (w_hi) {
                row = 16 * s + (r & 15);
                w = r < 16 ? w_lo : w_hi;
                sc = r < 16 ? s_lo : s_hi;
            } else {
                row = 32 * s + r;
                w = w_lo;
                sc = s_lo;
            }
            w += (size_t)row * (K / 2);
            sc += (size_t)row * (K / 16);
        };
        uint32_t o[4] = {0, 0, 0, 0};
        if (idx < 128) {
            const int q = idx / 32, l = idx % 32, g = l >> 2, t = l & 3;
            for (int j = 0; j < 4; ++j) {
                const uint8_t *w, *sc;
                src(8 * j + g, w, sc);
                const uint32_t v = *reinterpret_cast<const uint32_t*>(w + (kt * 128 + 32 * q + 8 * t) / 2);
                const int P[8] = {0, 4, 1, 5, 2, 6, 3, 7};
                for (int e = 0; e < 8; ++e) o[j] |= ((v >> (4 * e)) & 0xFu) << (4 * P[e]);
            }
        } else {
            const int m = idx - 128, g = m >> 1, h = m & 1;
            for (int q = 0; q < 4; ++q)
                for (int j = 0; j < 4; ++j) {
                    const uint8_t *w, *sc;
                    src(8 * j + g, w, sc);
                    o[q] |= (uint32_t)sc[kt * 8 + 2 * q + h] << (8 * j);
                }
        }
        dst[i] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// moe_fp8_block_scales(w [N][K] bf16, N, K, scales [N/128][K/128] f32)
// Grid (K/128, N/128), 256 threads. scale = amax / 448, or 1 for a zero block.
// POW2 (moe_fp8_block_scales_pow2, for MXFP8 checkpoint weights): the smallest
// power of two p with amax / p <= 448, so FP8 values repack exactly.
template <bool POW2>
__device__ __forceinline__ void fp8_block_scales_body(const uint16_t* __restrict__ w, int N, int K,
                                                      float* __restrict__ scales) {
    const int bk = blockIdx.x, bn = blockIdx.y;
    float m = 0.f;
    for (int i = threadIdx.x; i < 128 * 128; i += 256) {
        const int r = i / 128, c = i % 128;
        const uint16_t b = w[(size_t)(bn * 128 + r) * K + bk * 128 + c];
        m = fmaxf(m, fabsf(__uint_as_float((uint32_t)b << 16)));
    }
    __shared__ float red[8];
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
        float sc = m > 0.f ? m / 448.f : 1.f;
        if (POW2 && m > 0.f) {
            int e;
            const float f = frexpf(m / 448.f, &e);
            sc = ldexpf(1.f, f == 0.5f ? e - 1 : e);
        }
        scales[bn * (K / 128) + bk] = sc;
    }
}

extern "C" __global__ void __launch_bounds__(256)
moe_fp8_block_scales(const uint16_t* __restrict__ w, int N, int K, float* __restrict__ scales) {
    fp8_block_scales_body<false>(w, N, K, scales);
}

extern "C" __global__ void __launch_bounds__(256)
moe_fp8_block_scales_pow2(const uint16_t* __restrict__ w, int N, int K, float* __restrict__ scales) {
    fp8_block_scales_body<true>(w, N, K, scales);
}

// moe_pack_fp8(dst, w_lo [N][K] bf16, sc_lo, w_hi, sc_hi, n_slices, K)
// Slices as in moe_pack_nvfp4; scales from moe_fp8_block_scales.
extern "C" __global__ void moe_pack_fp8(uint4* __restrict__ dst, const uint16_t* __restrict__ w_lo,
                                        const float* __restrict__ sc_lo, const uint16_t* __restrict__ w_hi,
                                        const float* __restrict__ sc_hi, int n_slices, int K) {
    const int kt8 = K / 64;
    const size_t total = (size_t)n_slices * kt8 * MOE_T8_U4;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int idx = i % MOE_T8_U4;
        const int tile = i / MOE_T8_U4, kt = tile % kt8, s = tile / kt8;
        auto src = [&](int r, const uint16_t*& w, float& scale) {
            int row;
            const float* sc;
            if (w_hi) {
                row = 16 * s + (r & 15);
                w = r < 16 ? w_lo : w_hi;
                sc = r < 16 ? sc_lo : sc_hi;
            } else {
                row = 32 * s + r;
                w = w_lo;
                sc = sc_lo;
            }
            scale = sc[(row / 128) * (K / 128) + (kt * 64) / 128];
            w += (size_t)row * K;
        };
        uint32_t o[4] = {0, 0, 0, 0};
        if (idx < 128) {
            const int ii = idx / 32, l = idx % 32, g = l >> 2, t = l & 3, q = ii >> 1, p = ii & 1;
            for (int jj = 0; jj < 2; ++jj) {
                const uint16_t* w;
                float scale;
                src(8 * (2 * p + jj) + g, w, scale);
                for (int st = 0; st < 2; ++st) {
                    const int k = kt * 64 + 32 * q + 8 * t + 4 * st;
                    uint32_t f[4];
                    for (int e = 0; e < 4; ++e) {
                        const float v = fminf(fmaxf(__uint_as_float((uint32_t)w[k + e] << 16) / scale, -448.f), 448.f);
                        f[e] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
                    }
                    o[2 * jj + st] = f[0] | (f[2] << 8) | (f[1] << 16) | (f[3] << 24);
                }
            }
        } else {
            for (int j = 0; j < 4; ++j) {
                const uint16_t* w;
                float scale;
                src(8 * j, w, scale);
                o[j] = __float_as_uint(scale);
            }
        }
        dst[i] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// moe_pack_bf16(dst, w_lo [N][K] bf16, w_hi, n_slices, K): BF16 weights into T16 tiles (bf16 dense mode), the values
// unchanged. With w_hi != null (gate-up), slice s takes rows 16s.. of lo as tile rows 0..15 and rows 16s.. of hi as
// 16..31; otherwise rows 32s.. of lo. Tile kt of slice s is uint4 (s * K/32 + kt) * 128 onward; uint4 [j*32 + lane]
// = tile row 8j + (lane >> 2), K positions 32 kt + 8 (lane & 3) .. +7. One thread per output uint4.
extern "C" __global__ void moe_pack_bf16(uint4* __restrict__ dst, const uint16_t* __restrict__ w_lo,
                                         const uint16_t* __restrict__ w_hi, int n_slices, int K) {
    const int kt16 = K / 32;
    const size_t total = (size_t)n_slices * kt16 * MOE_T16_U4;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int idx = i % MOE_T16_U4;
        const int tile = i / MOE_T16_U4, kt = tile % kt16, s = tile / kt16;
        const int j = idx / 32, l = idx % 32, r = 8 * j + (l >> 2), k = kt * 32 + 8 * (l & 3);
        const uint16_t* w;
        if (w_hi) w = (r < 16 ? w_lo : w_hi) + (size_t)(16 * s + (r & 15)) * K;
        else w = w_lo + (size_t)(32 * s + r) * K;
        dst[i] = *reinterpret_cast<const uint4*>(w + k);
    }
}

// moe_layout(out): sizes and offsets the host mirrors (11 ints).
extern "C" __global__ void moe_layout(int* out) {
    out[0] = sizeof(MoePlan);
    out[1] = offsetof(MoePlan, topk_id);
    out[2] = offsetof(MoePlan, member_row);
    out[3] = sizeof(MoeSync);
    out[4] = offsetof(MoeSync, ready);
    out[5] = offsetof(MoeSync, slice_done);
    out[6] = offsetof(MoeSync, ho_id);
    out[7] = offsetof(MoeSync, ho_id_hi);
    out[8] = MOE_SHP_TOTAL_R(MOE_MAX_ROWS);
    out[9] = MOE_SHP_TOTAL_R(MOE_MAX_ROWS_WIDE);
    out[10] = MOE_MAX_ROWS_WIDE;
}

// moe_bench_read(src, n_vec, sink): the bare streaming read the MoE kernels
// are measured against (benchmarks only). 16-byte no-allocate loads, 4 in
// flight per thread; with PDL it lets the next launch start at once and waits
// only before its (never taken) store, so consecutive reads overlap fully.
extern "C" __global__ void __launch_bounds__(512) moe_bench_read(const uint4* __restrict__ src, unsigned long long n_vec,
                                                                 uint32_t* __restrict__ sink) {
    pdl_launch_dependents();
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t acc = 0;
    for (; i + 3 * stride < n_vec; i += 4 * stride) {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) v[u] = ld_stream_u4(src + i + u * stride);
#pragma unroll
        for (int u = 0; u < 4; ++u) acc ^= v[u].x ^ v[u].w;
    }
    for (; i < n_vec; i += stride) acc ^= ld_stream_u4(src + i).x;
    stream::pdl_wait_after_issue();
    if (acc == 0x9E3779B9u) sink[0] = acc;
}

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda_bf16.h>, <cuda_fp8.h>.
 * Salient Data licenses its contributions to dgxer under Apache License 2.0. NVIDIA retains its rights in
 * incorporated CUDA Toolkit material; THIRD_PARTY_NOTICES.md identifies that material and its terms. The
 * headers' license requires the following Disclaimer and U.S. Government End Users Notice in the user
 * documentation and in internal comments to the code. They are reproduced verbatim from the headers.
 *
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
 * SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE.  IT IS
 * PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
 * NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
 * DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
 * NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
 * SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
 * DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
 * ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THESE LICENSED DELIVERABLES.
 *
 * U.S. Government End Users.  These Licensed Deliverables are a
 * "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
 * 1995), consisting of "commercial computer software" and "commercial
 * computer software documentation" as such terms are used in 48
 * C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government
 * only as a commercial end item.  Consistent with 48 C.F.R.12.212 and
 * 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
 * U.S. Government End Users acquire the Licensed Deliverables with
 * only those rights set forth herein.
 */
