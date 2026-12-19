// MTP head kernels (family prefix `mtp_`): the pieces of a draft step that no
// other family provides.
//
// A draft step for M sequences (one row each):
//
//   mtp_pre_fc     e = GemmaRMS(embed[token]) (2560), h_s = GemmaRMS(H)_s (the
//                  4 x 2560 multi-stream state, one norm over all 10240)
//   gemv_in        fc_embedding(e) -> fe [M][2560]; fc_hidden(h) -> fh [4M][2560]
//   mtp_combine    X_s = bf16(fh_s + fe): the hyper-connection combine with
//                  no injection, the embedding added to every stream
//   ...            the QSA + MoE decoder layer and the final mixer, as in the
//                  target model; the routed experts run in moe_experts_t8 on
//                  weights packed by mtp_pack_expert (at load)
//   mtp_head       logits over the draft vocabulary (NVFP4) and their top 64
//   sample_prep    the draft distribution q as a candidate list
//   mtp_draft_pick the draft token, written with q where sample_accept reads
//                  them (SampleDraft, sparse form, q_k = 64)
//
// Draft vocabulary: draft rows 0..65535 are token ids 0..65535. The draft
// vocabulary also holds the 33 added tokens, ids 248044..248076
// (both EOS ids, <think>, </think>, <tool_call>, </tool_call>, <tool_response>
// ...), as draft rows 65536..65568, and pads to 65600 rows (2050 tiles of 32);
// pad rows are never candidates.
//
// This file uses device code from moe.cu (moe::Fp4, moe::run: the NVFP4 tile
// format and its streaming loop) and gemv.cu (gemv::LmSmem,
// gemv::block_select_topk: the lm_head top-64), which build.rs includes
// earlier in the same translation unit.
#include "common.cuh"
#include "sample.cuh"
#include "stream.cuh"
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include "shapes.cuh"

namespace mtp {

constexpr int H = dgx_shape::HIDDEN;
constexpr int HC = dgx_shape::HC;
constexpr int DRAFT_BASE = 65536;   // draft rows [0, 65536) are token ids [0, 65536)
constexpr int SPECIAL0 = 248044;    // first added token
constexpr int N_SPECIAL = 33;       // 248044 .. 248076
constexpr int DRAFT_VALID = DRAFT_BASE + N_SPECIAL;
constexpr int DRAFT_ROWS = 65600;   // padded to whole 32-row slices
constexpr int SLICES = DRAFT_ROWS / 32;
constexpr int KT = H / 128;         // NVFP4 K tiles per slice
constexpr int HEAD_THREADS = 256;   // = gemv::LM_THREADS (block_select_topk's block)
constexpr int TOPK = 64;

__host__ __device__ __forceinline__ int draft_to_token(int d) { return d < DRAFT_BASE ? d : SPECIAL0 + (d - DRAFT_BASE); }

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <int NW>
__device__ __forceinline__ float block_sum(float v, float* sm) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += sm[w];
    return s;
}

}  // namespace mtp

// ---------------------------------------------------------------------------
// Draft-step activations

// out_e[m] = GemmaRMS(embed[tokens[m]]; w_e), out_h[4m + s] = stream s of
// GemmaRMS(hidden[m]; w_h) where the norm runs over all 10240 values
// (pre_fc_norm_hidden is a plain GemmaRMSNorm of width 4 x 2560).
// GemmaRMS(x; w) = bf16(x * rsqrt(mean(x^2) + eps) * (1 + w)), in FP32.
// Grid M blocks of 256 threads.
extern "C" __global__ void __launch_bounds__(256)
mtp_pre_fc(const int32_t* tokens, const __nv_bfloat16* __restrict__ embed, const __nv_bfloat16* __restrict__ w_e,
           const __nv_bfloat16* hidden, const __nv_bfloat16* __restrict__ w_h, float eps,
           __nv_bfloat16* __restrict__ out_e, __nv_bfloat16* __restrict__ out_h) {
    using namespace mtp;
    __shared__ float sm[8];
    pdl_wait();
    const int m = blockIdx.x;
    const int tok = (int)stream::ld_act_u32(tokens + m);
    const __nv_bfloat16* e = embed + (size_t)tok * H;  // weights: never written by a kernel
    float ev[H / 256], s = 0.f;
#pragma unroll
    for (int i = 0; i < H / 256; ++i) {
        ev[i] = __bfloat162float(e[threadIdx.x + 256 * i]);
        s += ev[i] * ev[i];
    }
    const float re = rsqrtf(block_sum<8>(s, sm) / H + eps);
#pragma unroll
    for (int i = 0; i < H / 256; ++i) {
        const int c = threadIdx.x + 256 * i;
        out_e[(size_t)m * H + c] = __float2bfloat16_rn(ev[i] * re * (1.f + __bfloat162float(w_e[c])));
    }
    float hv[HC * H / 256];
    s = 0.f;
#pragma unroll
    for (int i = 0; i < HC * H / 256; ++i) {
        hv[i] = stream::ld_act_bf16(hidden + (size_t)m * HC * H + threadIdx.x + 256 * i);
        s += hv[i] * hv[i];
    }
    const float rh = rsqrtf(block_sum<8>(s, sm) / (HC * H) + eps);
    pdl_launch_dependents();
#pragma unroll
    for (int i = 0; i < HC * H / 256; ++i) {
        const int c = threadIdx.x + 256 * i;  // stream c / 2560, column c % 2560: row 4m + s is contiguous
        out_h[(size_t)m * HC * H + c] = __float2bfloat16_rn(hv[i] * rh * (1.f + __bfloat162float(w_h[c])));
    }
}

// x[m][s*2560 + c] = bf16(fh[4m + s][c] + fe[m][c]) (the hyper-connection combine with no
// injection: the fc_embedding output is the block output added to every
// stream). Grid (M, 10) of 256 threads.
extern "C" __global__ void __launch_bounds__(256)
mtp_combine(const __nv_bfloat16* fe, const __nv_bfloat16* fh, __nv_bfloat16* __restrict__ x) {
    using namespace mtp;
    pdl_wait();
    const int m = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    const float e = stream::ld_act_bf16(fe + (size_t)m * H + c);
    float v[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) v[s] = stream::ld_act_bf16(fh + ((size_t)m * HC + s) * H + c);
    pdl_launch_dependents();
#pragma unroll
    for (int s = 0; s < HC; ++s) x[(size_t)m * HC * H + s * H + c] = __float2bfloat16_rn(v[s] + e);
}

// ---------------------------------------------------------------------------
// Routed experts: checkpoint FP8 -> T8 (moe.cu header), unchanged values.

namespace mtp {

// One expert: gate, up ([640][2560] E4M3), down ([2560][640] E4M3) and their
// weight_scale_inv (BF16 128x128 block scales: [5][20], [5][20], [20][5]) ->
// MOE_SH_GU_U4 + MOE_SH_DN_U4 uint4 of T8 at dst. Each T8 word takes the
// checkpoint's FP8 bytes as they are and each block scale its BF16 value as
// FP32 (exact). Work items i in [0, EXPERT_T8_U4), grid-strided by the caller.
constexpr int EI = dgx_shape::INTER;
constexpr int GU_TILES = (EI / 16) * (H / 64), DN_TILES = (H / 32) * (EI / 64);  // slices x K tiles
constexpr size_t EXPERT_T8_U4 = (size_t)(GU_TILES + DN_TILES) * MOE_T8_U4;

__device__ __forceinline__ uint4 pack_expert_u4(size_t r, const uint8_t* gate, const uint8_t* up, const uint8_t* down,
                                                const uint16_t* s_gate, const uint16_t* s_up, const uint16_t* s_down) {
    const bool gu = r < (size_t)GU_TILES * MOE_T8_U4;
    const size_t rr = gu ? r : r - (size_t)GU_TILES * MOE_T8_U4;
    const int K = gu ? H : EI, kt8 = K / 64;
    const int idx = rr % MOE_T8_U4, tile = (int)(rr / MOE_T8_U4), kt = tile % kt8, s = tile / kt8;
    // Tile row -> (weight row, matrix, scales) as moe_pack_fp8 slices them.
    auto src_row = [&](int tr, const uint8_t*& w, const uint16_t*& scl, int& row) {
        if (gu) {
            row = 16 * s + (tr & 15);
            w = tr < 16 ? gate : up;
            scl = tr < 16 ? s_gate : s_up;
        } else {
            row = 32 * s + tr;
            w = down;
            scl = s_down;
        }
    };
    uint32_t o[4] = {0, 0, 0, 0};
    if (idx < 128) {
        const int ii = idx / 32, l = idx % 32, g = l >> 2, t = l & 3, q = ii >> 1, p = ii & 1;
        for (int jj = 0; jj < 2; ++jj) {
            const uint8_t* w;
            const uint16_t* scl;
            int row;
            src_row(8 * (2 * p + jj) + g, w, scl, row);
            for (int st = 0; st < 2; ++st) {
                const uint8_t* b = w + (size_t)row * K + kt * 64 + 32 * q + 8 * t + 4 * st;
                o[2 * jj + st] = b[0] | (b[2] << 8) | (b[1] << 16) | ((uint32_t)b[3] << 24);
            }
        }
    } else {
        for (int j = 0; j < 4; ++j) {
            const uint8_t* w;
            const uint16_t* scl;
            int row;
            src_row(8 * j, w, scl, row);
            o[j] = (uint32_t)scl[(row / 128) * (K / 128) + (kt * 64) / 128] << 16;
        }
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

}  // namespace mtp

// One expert from six separate tensors (the loader's staging slots).
extern "C" __global__ void mtp_pack_expert(uint4* __restrict__ dst, const uint8_t* __restrict__ gate,
                                           const uint8_t* __restrict__ up, const uint8_t* __restrict__ down,
                                           const uint16_t* __restrict__ s_gate, const uint16_t* __restrict__ s_up,
                                           const uint16_t* __restrict__ s_down) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < mtp::EXPERT_T8_U4; i += (size_t)gridDim.x * blockDim.x)
        dst[i] = mtp::pack_expert_u4(i, gate, up, down, s_gate, s_up, s_down);
}

// n_experts experts stored back to back at `stride` bytes, each as gate, up,
// down weights then their three scale tensors (the checkpoint's bytes in
// that order), into n_experts x EXPERT_T8_U4 uint4 at dst.
extern "C" __global__ void mtp_pack_experts(uint4* __restrict__ dst, const uint8_t* __restrict__ src,
                                            int n_experts, long long stride) {
    using namespace mtp;
    constexpr size_t W_GU = (size_t)EI * H, W_DN = (size_t)H * EI;
    const size_t total = (size_t)n_experts * EXPERT_T8_U4;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int e = (int)(i / EXPERT_T8_U4);
        const uint8_t* base = src + (size_t)e * stride;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(base + 2 * W_GU + W_DN);
        dst[i] = pack_expert_u4(i % EXPERT_T8_U4, base, base + W_GU, base + 2 * W_GU, sc, sc + (EI / 128) * (H / 128), sc + 2 * (EI / 128) * (H / 128));
    }
}

// ---------------------------------------------------------------------------
// Draft head weights: lm_head rows of the draft vocabulary -> NVFP4.

// rows: the BF16 lm_head rows of the draft vocabulary in draft order,
// [65569][2560] (rows[d] = lm_head[draft_to_token(d)]; the loader reads them
// from the checkpoint, since the engine keeps lm_head only in FP8).

// amax[0] = max |rows| (as float bits; zero before the launch).
// Grid-stride, 256 threads per block.
extern "C" __global__ void mtp_head_amax(const uint16_t* __restrict__ rows, unsigned* __restrict__ amax) {
    using namespace mtp;
    float m = 0.f;
    const size_t total = (size_t)DRAFT_VALID * H;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
        m = fmaxf(m, fabsf(__uint_as_float((uint32_t)rows[i] << 16)));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(amax, __float_as_uint(m));
}

// NVFP4 quantisation of the draft rows (modelopt's scheme): global scale
// g = amax / (6 * 448); per 16 inputs, s = e4m3_rn(amax16 / 6 / g); codes =
// e2m1_rn(w / (s * g)). w4 [65600][1280] (two codes per byte, even k in the
// low nibble), s4 [65600][160] E4M3; pad rows are zero. *gscale = g.
// One thread per 16-input group.
extern "C" __global__ void mtp_head_quant(const uint16_t* __restrict__ rows, const unsigned* __restrict__ amax,
                                          uint8_t* __restrict__ w4, uint8_t* __restrict__ s4, float* __restrict__ gscale) {
    using namespace mtp;
    const float g = __uint_as_float(*amax) / (6.f * 448.f);
    const size_t groups = (size_t)DRAFT_ROWS * (H / 16);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < groups; i += (size_t)gridDim.x * blockDim.x) {
        if (i == 0) *gscale = g;
        const int d = (int)(i / (H / 16)), k0 = (int)(i % (H / 16)) * 16;
        float v[16], a = 0.f;
        for (int j = 0; j < 16; ++j) {
            v[j] = d < DRAFT_VALID ? __uint_as_float((uint32_t)rows[(size_t)d * H + k0 + j] << 16) : 0.f;
            a = fmaxf(a, fabsf(v[j]));
        }
        const __nv_fp8_storage_t sq = __nv_cvt_float_to_fp8(a / 6.f / g, __NV_SATFINITE, __NV_E4M3);
        const float sf = __half2float(__half(__nv_cvt_fp8_to_halfraw(sq, __NV_E4M3))) * g;
        s4[i] = sq;
        for (int j = 0; j < 16; j += 2) {
            const float2 f = sf > 0.f ? make_float2(v[j] / sf, v[j + 1] / sf) : make_float2(0.f, 0.f);
            w4[(size_t)d * (H / 2) + (k0 + j) / 2] = __nv_cvt_float2_to_fp4x2(f, __NV_E2M1, cudaRoundNearest);
        }
    }
}

// ---------------------------------------------------------------------------
// Draft head GEMV + top-64

namespace mtp {

// logits[m][d] for every draft row (pad rows: -inf) and, per row, the 64
// largest as (logit, target token id), descending, ties by lower id.
// Slices of 32 rows are split over the 48 blocks; in each block, warp pair p
// takes every 4th slice, and its two warps take K halves whose FP32 sums
// are added in a fixed order (low half + high half).
template <int RT>
__device__ void head_body(const uint4* w, float gscale, const uint16_t* x, int M, float* logits,
                          uint32_t* cand_key, uint32_t* cand_idx, unsigned* counter, float* top_logit,
                          int32_t* top_id) {
    __shared__ float part[4][RT * 16][32];
    __shared__ gemv::LmSmem sm;
    __shared__ bool last;
    const int G = gridDim.x, b = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, pair = warp >> 1, kh = warp & 1;
    const int g = lane >> 2, t = lane & 3;
    const int sb = stream::split_begin(SLICES, b, G), se = stream::split_begin(SLICES, b + 1, G);

    // Prefetch this pair's first slice-half into L2 before the wait.
    if (sb + pair < se) {
        const uint4* tiles = w + ((size_t)(sb + pair) * KT + kh * (KT / 2)) * MOE_T4_U4;
        for (int i = lane; i < (KT / 2) * MOE_T4_U4 / 8; i += 32) moe::prefetch_l2(tiles + i * 8);
    }
    stream::pdl_wait_after_issue();

    const uint16_t* xp[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = 16 * r + g + 8 * h;
            xp[r][h] = m < M ? x + (size_t)m * H + kh * (H / 2) : nullptr;
        }
    for (int s = sb + pair; s < se; s += 4) {
        float acc[RT][4][4];
        moe::run<moe::Fp4, RT, false, 3>(acc, w + ((size_t)s * KT + kh * (KT / 2)) * MOE_T4_U4, KT / 2, xp,
                                         nullptr, lane);
        if (kh == 1) {
#pragma unroll
            for (int r = 0; r < RT; ++r)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int i = 0; i < 4; ++i) part[pair][r * 16 + j * 4 + i][lane] = acc[r][j][i];
        }
        asm volatile("bar.sync %0, 64;" ::"r"(1 + pair) : "memory");
        if (kh == 0) {
#pragma unroll
            for (int r = 0; r < RT; ++r)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int m = 16 * r + g + 8 * (i >> 1);
                        const int d = s * 32 + 8 * j + 2 * t + (i & 1);
                        const float v = (acc[r][j][i] + part[pair][r * 16 + j * 4 + i][lane]) * gscale;
                        if (m < M) logits[(size_t)m * DRAFT_ROWS + d] = d < DRAFT_VALID ? v : -INFINITY;
                    }
        }
        asm volatile("bar.sync %0, 64;" ::"r"(1 + pair) : "memory");
    }
    __syncthreads();

    // Per row: this block's top 64 (lm_head's block stage).
    const int n0 = sb * 32, nn = (se - sb) * 32;
    for (int m = 0; m < M; ++m) {
        const float* row = logits + (size_t)m * DRAFT_ROWS + n0;
        for (int i = tid; i < nn; i += HEAD_THREADS) sm.key[i] = gemv::fkey(__ldcg(row + i));
        __syncthreads();
        gemv::block_select_topk(nn, sm);
        if (tid < TOPK) {
            const uint32_t p = sm.top_pos[tid];
            cand_key[((size_t)m * G + b) * TOPK + tid] = sm.key[p];
            cand_idx[((size_t)m * G + b) * TOPK + tid] = n0 + p;
        }
        __syncthreads();
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = atomicAdd(counter, 1u) == (unsigned)G - 1;
        if (last) *counter = 0;
    }
    __syncthreads();
    pdl_launch_dependents();
    if (!last) return;
    __threadfence();

    for (int m = 0; m < M; ++m) {
        const uint32_t* ck = cand_key + (size_t)m * G * TOPK;
        const uint32_t* ci = cand_idx + (size_t)m * G * TOPK;
        for (int i = tid; i < G * TOPK; i += HEAD_THREADS) sm.key[i] = __ldcg(ck + i);
        __syncthreads();
        gemv::block_select_topk(G * TOPK, sm);
        if (tid < TOPK) sm.top_id[tid] = __ldcg(ci + sm.top_pos[tid]);
        __syncthreads();
        if (tid < TOPK) {
            const uint32_t kj = sm.key[sm.top_pos[tid]], ij = sm.top_id[tid];
            int rank = 0;
            for (int i = 0; i < TOPK; ++i) {
                const uint32_t ki = sm.key[sm.top_pos[i]], ii = sm.top_id[i];
                rank += ki > kj || (ki == kj && ii < ij);
            }
            top_logit[m * TOPK + rank] = gemv::kfloat(kj);
            top_id[m * TOPK + rank] = draft_to_token((int)ij);
        }
        __syncthreads();
    }
}

}  // namespace mtp

// mtp_head_m{16,32}(w, gscale_ptr, x [M][2560] bf16, M, logits [M][65600] f32,
//   cand_key, cand_idx [32][48][64] u32 scratch, counter (one u32, zero, left
//   zero), top_logit [M][64] f32, top_id [M][64] i32 (target token ids))
// w: 2050 slices x 20 NVFP4 T4 tiles (moe_pack_nvfp4 of mtp_head_quant's
// output); gscale from mtp_head_quant. Grid 48 x 256 threads.
#define MTP_HEAD(MT)                                                                                         \
    extern "C" __global__ void __launch_bounds__(mtp::HEAD_THREADS, 1) mtp_head_m##MT(                     \
        const uint4* __restrict__ w, const float* __restrict__ gscale, const uint16_t* x, int M, float* logits, \
        uint32_t* cand_key, uint32_t* cand_idx, unsigned* counter, float* top_logit, int32_t* top_id) {    \
        mtp::head_body<MT / 16>(w, *gscale, x, M, logits, cand_key, cand_idx, counter, top_logit, top_id); \
    }
MTP_HEAD(16)
MTP_HEAD(32)

// ---------------------------------------------------------------------------
// Draft token

// For draft row s (one per sequence): draws the draft token from sample_prep's
// distribution rows[s] and publishes it for sample_accept and the PLE reader.
//   step: device word, the draft index j of this step (0 for the first);
//   seqs: the round's target SampleSeq (row_start, pos0, seed);
//   the draft token and its q go to target row r = row_start + j:
//     tokens[r], q_ids[r][0..64), q_p[r][0..64) (SampleDraft sparse, q_k 64);
//   next_tok[s] = the token (the next draft step's input);
//   cum_q[s] *= q(token) (the draft loop's stop test; set to 1 by the host);
//   ring[s * ring_stride + j] = token (device-mapped, for PLE prefetch; may be null).
// skip (may be null): a sequence with skip[s] != 0 drafts nothing (its drafts
// this round are copied, round_copy).
// The draw is the exponential race of sample_accept with Philox stream 2 at
// position pos0 + j: greedy rows take the argmax.
// Grid S blocks of 64 threads.
extern "C" __global__ void __launch_bounds__(64)
mtp_draft_pick(const SampleSeq* __restrict__ seqs, const SampleRow* rows, const int32_t* step,
               int32_t* __restrict__ tokens, int32_t* __restrict__ q_ids, float* __restrict__ q_p,
               int32_t* __restrict__ next_tok, float* __restrict__ cum_q, int32_t* ring, int ring_stride,
               const uint32_t* skip) {
    using namespace samp;
    __shared__ Best sm[2];
    pdl_wait();
    const int s = blockIdx.x, l = threadIdx.x;
    // The whole block leaves together, before any block-level sync.
    if (skip && stream::ld_act_u32(skip + s)) return;
    const SampleSeq sq = seqs[s];
    const int j = (int)stream::ld_act_u32(step);
    const SampleRow* d = rows + s;
    const int mode = (int)stream::ld_act_u32(&d->mode);
    const int n = mode == MODE_LIST ? (int)stream::ld_act_u32(&d->n) : 0;
    const uint32_t pos = sq.pos0 + j;
    const int r = sq.row_start + j;
    Best b{-1.f, -1};
    int id = -1;
    float p = 0.f;
    if (l < n) {
        id = (int)stream::ld_act_u32(&d->ids[l]);
        p = __uint_as_float(stream::ld_act_u32(&d->p[l]));
        if (p > 0.f) b = Best{p / -logf(uniform(sq.seed, pos, id, 2)), id};
    }
    b = block_best<64>(b, sm);
    int tok;
    float qtok;
    if (mode == MODE_LIST && b.id >= 0) {
        tok = b.id;
        q_ids[(size_t)r * MAX_CAND + l] = id;
        q_p[(size_t)r * MAX_CAND + l] = p;
        __shared__ float qs;
        if (id == tok) qs = p;
        __syncthreads();
        qtok = qs;
    } else {
        tok = (int)stream::ld_act_u32(&d->argmax);
        q_ids[(size_t)r * MAX_CAND + l] = l == 0 ? tok : -1;
        q_p[(size_t)r * MAX_CAND + l] = l == 0 ? 1.f : 0.f;
        qtok = 1.f;
    }
    pdl_launch_dependents();
    if (l == 0) {
        tokens[r] = tok;
        next_tok[s] = tok;
        cum_q[s] *= qtok;
        if (ring) {
            ring[(size_t)s * ring_stride + j] = tok;
            __threadfence_system();
        }
    }
}

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda_bf16.h>, <cuda_fp4.h>, <cuda_fp8.h>.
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
