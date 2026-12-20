// Weight-streaming template for FP8 decode GEMVs: the packed FP8 weight
// layout, its device-side decode, and the building blocks every streaming
// kernel uses. Owned by the gemv_/hc_ kernels (gemv.cu, hc.cu); other kernel
// families may include it.
//
// ---------------------------------------------------------------------------
// Packed FP8 weight layout ("strip layout", layout version 1)
// ---------------------------------------------------------------------------
// A linear layer y[m][n] = sum_k x[m][k] * W[n][k] with N outputs and K inputs
// (K a multiple of 64) is stored as:
//
//   * FP8 E4M3 (e4m3fn) codes, quantised from the checkpoint's BF16 weight
//     with one FP32 scale per 128 x 128 block (128 output rows x 128 inputs),
//     quantised online at weight load:
//       scale = max(amax(block), 1e-4) / 448,  q = e4m3_rn_sat(w * (1 / scale)).
//     A fused weight concatenates several checkpoint tensors ("segments") along
//     N. Each segment starts on a strip boundary and has its own 128-row block
//     grid (rows counted from the segment start), so blocks never mix tensors.
//     A segment whose row count is not a multiple of 8 is zero-padded to the
//     next strip. A last k-block of 64 inputs (K % 128 == 64) is a 128 x 64 block.
//
//   * Strips: rows 8s .. 8s+7 form strip s. Strip s is KCH = K / 64 chunks,
//     stored contiguously; chunk c covers inputs 64c .. 64c+63.
//
//   * Chunk: 512 bytes = one 16-byte vector per lane of a warp, laid out so a
//     warp loads it with one fully coalesced ld.global.v4 and each lane holds
//     exactly the mma.m16n8k16 B fragments (weights are the B operand, 8 wide
//     in n) for the chunk's four k16 steps. Lane L = 4g + q (g = L / 4,
//     q = L % 4) holds, for step t = 0..3, the 32-bit word t:
//       byte 4t+0: W[8s+g][64c + 16t + 2q    ]
//       byte 4t+1: W[8s+g][64c + 16t + 2q + 1]
//       byte 4t+2: W[8s+g][64c + 16t + 2q + 8]
//       byte 4t+3: W[8s+g][64c + 16t + 2q + 9]
//     Byte offset of (s, c, L, t, j) = ((s * KCH + c) * 32 + L) * 16 + 4t + j.
//
//   * Scales: float scales[s * KSB + c / 2], KSB = ceil(K / 128): the scale of
//     the 128 x 128 block holding strip s and chunk c (the block scale repeated
//     for each of its 16 strips). 1/512 of the FP8 bytes.
//
// gemv_pack_fp8 (gemv.cu) writes this layout from BF16 on the GPU; its test
// fixtures are described in crates/TEST-FIXTURES.md.
//
// ---------------------------------------------------------------------------
// FP8x2: BF16 weights as two FP8 terms (the BF16-dense option)
// ---------------------------------------------------------------------------
// A weight packed "x2" is two strip-layout weights back to back in one entry:
// the hi term (codes q_hi, scales s_hi) first, then the lo term (q_lo, s_lo)
// at byte strips * 8 * K of the codes and float strips * KSB of the scales:
//   s_hi = smallest power of two with amax(W block) / s_hi <= 448
//   q_hi = e4m3_rn(W / s_hi)
//   s_lo = smallest power of two with amax(R block) / s_lo <= 448,  R = W - s_hi * q_hi
//   q_lo = e4m3_rn(R / s_lo)
// For a BF16 W the residual R has at most 4 significant bits per element, so
// s_hi * q_hi + s_lo * q_lo equals W exactly for every element with
// |W| >= s_hi * 2^-6 (about 2^-14 of the block maximum); smaller elements keep
// an error of at most s_hi * 2^-14. The hi term alone is an ordinary FP8 weight
// (the prefill GEMMs read it as one); the x2 GEMVs add the lo term's chunk
// products with their own scales, in the same fixed order for every M.
// gemv_pack_fp8x2 (gemv.cu) writes both terms; the host reference is
// dgx_kernels::dense::x2.
//
// ---------------------------------------------------------------------------
// BF16 strip layout (native BF16 weights, the bf16 dense mode only)
// ---------------------------------------------------------------------------
// The checkpoint's BF16 values, unscaled and unquantised, in the same strips
// (rows 8s .. 8s+7) and 64-input chunks. A chunk is 1024 bytes: two halves of
// 512 bytes, each one fully coalesced ld.global.v4 per warp. Half h holds the
// mma.m16n8k16 B fragments of k16 steps t = 2h and 2h + 1: lane L = 4g + q
// holds, for u = 0, 1 and t = 2h + u, the 32-bit words
//   word 2u:     bf16x2 { W[8s+g][64c + 16t + 2q    ], W[8s+g][64c + 16t + 2q + 1] }  (b0)
//   word 2u + 1: bf16x2 { W[8s+g][64c + 16t + 2q + 8], W[8s+g][64c + 16t + 2q + 9] }  (b1)
// (low half first). Byte offset of (s, c, h, L) = (((s * KCH + c) * 2 + h) * 32 + L) * 16.
// No scales: a BF16 GEMV is launched with the FP8 kernel's arguments and
// ignores `scales`. Each chunk's product starts from zero and is added to the
// FP32 accumulator, as in the FP8 layout, so the summation order is again
// fixed by the layout alone. A weight of `strips` strips is strips * 8 * K * 2
// bytes, twice the FP8 codes. gemv_pack_bf16 (gemv.cu) writes it; the host
// reference is dgx_kernels::dense::bf16w.
//
// ---------------------------------------------------------------------------
// Decode and math
// ---------------------------------------------------------------------------
// FP8 pairs become BF16 pairs exactly (e4m3x2 -> f16x2 -> f32 -> bf16x2) in
// registers; the product runs on mma.sync.m16n8k16 (BF16 in, FP32 accumulate)
// with activations as the A operand (16 rows of x per mma) and an 8-row weight
// strip as B. Each chunk's product starts from zero and is added to the FP32
// accumulator times its block scale, so every output's summation order is
// fixed by the layout alone and never depends on M or on the other rows.
//
// ---------------------------------------------------------------------------
// Interface (namespace stream)
// ---------------------------------------------------------------------------
//   chunk_ptr(w, s, KCH, c)     the calling lane's 16 bytes of chunk c of strip s
//   ld_stream_u4 (common.cuh)   load it: ld.global.nc.L1::no_allocate.v4
//   AFrag<MT>, load_afrag       activation fragments of one chunk, MT = 8/16/32 rows
//   chunk_mma<MT>(acc, a, w, scale)
//                               acc += scale * (x . w) over one chunk
//   acc_m(mg, i), acc_n(i)      row and strip column of accumulator element i
//   Streamer<CPW, KS, MT, PF, TERMS>
//                               the whole loop: KS warps split K, PF strips of
//                               loads in flight, fixed-order cross-warp sum,
//                               a per-output epilogue callback; TERMS = 2
//                               streams an FP8x2 weight (hi and lo terms)
//   pdl_wait_after_issue()      griddepcontrol.wait that stays after the
//                               weight loads issued before it
//   ld_act_u32/u4/u16/bf16      loads of activations (data from the previous
//                               kernel); never hoisted above the wait
//   block_sync, grid_barrier, grid_barrier_release
//                               named-barrier and grid-wide barrier helpers
//
// Rules a streaming kernel follows: issue the first weight loads, then
// pdl_wait_after_issue(), then read activations with ld_act_* (a plain load
// through a const __restrict__ pointer may be compiled to ld.global.nc and
// scheduled before the wait); launch 48 blocks (or a multiple).
#pragma once
#include <stdint.h>
#include <cuda_bf16.h>
#include "common.cuh"

namespace stream {

constexpr int CHUNK_K = 64;       // inputs per chunk
constexpr int CHUNK_BYTES = 512;  // 8 rows x 64 inputs
constexpr int STRIP_ROWS = 8;
constexpr int SCALE_K = 128;      // inputs per scale block

__host__ __device__ constexpr int ksb(int K) { return (K + SCALE_K - 1) / SCALE_K; }

// Two e4m3 codes (low byte -> low half) to two bf16 values (low half first).
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t two_codes) {
    uint32_t h2;
    asm("{ .reg .b16 c; cvt.u16.u32 c, %1; cvt.rn.f16x2.e4m3x2 %0, c; }" : "=r"(h2) : "r"(two_codes));
    __half2 h = *reinterpret_cast<__half2*>(&h2);
    float2 f = __half22float2(h);
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<uint32_t*>(&b);
}

// D += A * B for one m16n8k16 tile, BF16 inputs, FP32 accumulate.
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// griddepcontrol.wait that ptxas cannot schedule above the weight loads
// issued before it: in one basic block ptxas otherwise hoists the wait to the
// top of the kernel, and the weight stream would start only after the
// previous kernel finishes. A call is a scheduling barrier.
__device__ __noinline__ void pdl_wait_after_issue() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Loads of activations, i.e. anything the previous kernel may have written.
// asm volatile keeps them after pdl_wait(): plain loads through a
// const __restrict__ pointer are compiled to ld.global.nc and may be hoisted
// above griddepcontrol.wait.
__device__ __forceinline__ uint32_t ld_act_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_act_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint16_t ld_act_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float ld_act_bf16(const __nv_bfloat16* p) {
    return __uint_as_float((uint32_t)ld_act_u16(p) << 16);
}

// Activation (A operand) fragments for one 64-input chunk and up to MT rows.
// For each k16 step t and each 16-row group, a lane holds 4 registers:
//   [0] row g      k 2q,2q+1     [1] row g+8 k 2q,2q+1
//   [2] row g      k 2q+8,2q+9   [3] row g+8 k 2q+8,2q+9
// With MT == 8 rows g+8 are zero and are not stored (2 registers per step).
template <int MT>
struct AFrag {
    static constexpr int MG = MT <= 16 ? 1 : 2;   // 16-row groups
    static constexpr int PER = MT == 8 ? 2 : 4;   // registers per step per group
    uint32_t r[4][MG][PER];
};

// Loads the A fragments of chunk `kc` (inputs 64kc ..) from row-major BF16
// x[M][ldx]; rows >= M are zero. Callers must have passed pdl_wait() if x is
// produced by the previous kernel.
template <int MT>
__device__ __forceinline__ void load_afrag(AFrag<MT>& a, const __nv_bfloat16* x, int ldx, int M, int kc) {
    const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int k = kc * CHUNK_K + t * 16 + 2 * q;
#pragma unroll
        for (int mg = 0; mg < AFrag<MT>::MG; ++mg) {
#pragma unroll
            for (int h = 0; h < (MT == 8 ? 1 : 2); ++h) {
                const int m = mg * 16 + g + h * 8;
                uint32_t lo = 0, hi = 0;
                if (m < M) {
                    const __nv_bfloat16* row = x + (size_t)m * ldx;
                    lo = ld_act_u32(row + k);
                    hi = ld_act_u32(row + k + 8);
                }
                if (MT == 8) {
                    a.r[t][mg][0] = lo;
                    a.r[t][mg][1] = hi;
                } else {
                    a.r[t][mg][h] = lo;
                    a.r[t][mg][2 + h] = hi;
                }
            }
        }
    }
}

// acc[mg] += scale * (x_chunk . w_chunk) for one chunk: 4 k16 steps x MG mmas.
// `w` is the lane's 16 bytes of the chunk.
template <int MT>
__device__ __forceinline__ void chunk_mma(float (&acc)[AFrag<MT>::MG][4], const AFrag<MT>& a, uint4 w, float scale) {
    constexpr int MG = AFrag<MT>::MG;
    float part[MG][4];
#pragma unroll
    for (int mg = 0; mg < MG; ++mg)
#pragma unroll
        for (int i = 0; i < 4; ++i) part[mg][i] = 0.f;
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t b0 = e4m3x2_to_bf16x2(words[t] & 0xffffu);
        const uint32_t b1 = e4m3x2_to_bf16x2(words[t] >> 16);
#pragma unroll
        for (int mg = 0; mg < MG; ++mg) {
            if (MT == 8)
                mma_bf16(part[mg], a.r[t][mg][0], 0u, a.r[t][mg][1], 0u, b0, b1);
            else
                mma_bf16(part[mg], a.r[t][mg][0], a.r[t][mg][1], a.r[t][mg][2], a.r[t][mg][3], b0, b1);
        }
    }
#pragma unroll
    for (int mg = 0; mg < MG; ++mg)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mg][i] = fmaf(scale, part[mg][i], acc[mg][i]);
}

// acc[mg] += x_chunk . w_chunk for one chunk of a BF16 strip-layout weight: `h0` and `h1` are the lane's 16
// bytes of the chunk's halves (steps 0-1, then 2-3). The product starts from zero, as chunk_mma's.
template <int MT>
__device__ __forceinline__ void chunk_mma_bf16(float (&acc)[AFrag<MT>::MG][4], const AFrag<MT>& a, uint4 h0, uint4 h1) {
    constexpr int MG = AFrag<MT>::MG;
    float part[MG][4];
#pragma unroll
    for (int mg = 0; mg < MG; ++mg)
#pragma unroll
        for (int i = 0; i < 4; ++i) part[mg][i] = 0.f;
    const uint32_t words[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t b0 = words[2 * t], b1 = words[2 * t + 1];
#pragma unroll
        for (int mg = 0; mg < MG; ++mg) {
            if (MT == 8)
                mma_bf16(part[mg], a.r[t][mg][0], 0u, a.r[t][mg][1], 0u, b0, b1);
            else
                mma_bf16(part[mg], a.r[t][mg][0], a.r[t][mg][1], a.r[t][mg][2], a.r[t][mg][3], b0, b1);
        }
    }
#pragma unroll
    for (int mg = 0; mg < MG; ++mg)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mg][i] += part[mg][i];
}

// Where accumulator element i of 16-row group mg lives: row m, strip column n.
__device__ __forceinline__ int acc_m(int mg, int i) { return mg * 16 + ((threadIdx.x & 31) >> 2) + (i >> 1) * 8; }
__device__ __forceinline__ int acc_n(int i) { return 2 * (threadIdx.x & 3) + (i & 1); }

// The lane's 16-byte vector of chunk `c` of strip `s` (KCH chunks per strip).
__device__ __forceinline__ const uint4* chunk_ptr(const uint4* w, int s, int KCH, int c) {
    return w + ((size_t)s * KCH + c) * 32 + (threadIdx.x & 31);
}

// The lane's 16-byte vector of half `h` of chunk `c` of strip `s` of a BF16 strip-layout weight.
__device__ __forceinline__ const uint4* bf16_chunk_ptr(const uint4* w, int s, int KCH, int c, int h) {
    return w + (((size_t)s * KCH + c) * 2 + h) * 32 + (threadIdx.x & 31);
}

// ---------------------------------------------------------------------------
// The streaming loop
// ---------------------------------------------------------------------------
//
// A block of KS warps computes strips [s_begin, s_end) over the chunk range
// [kc0, kc0 + KS * CPW). Warp w owns chunks kc0 + w*CPW .. + CPW - 1 for every
// strip, holds their activation fragments in registers for the whole kernel,
// and keeps PF strips of weight loads in flight. Each strip is one round: the
// KS warps' partial sums meet in shared memory and are summed in warp order,
// and epi(strip, n, m, value) runs once per output (m < M, n < 8).
//
// Before griddepcontrol.wait the block only issues weight loads; the
// activations are read after it.
//
// TERMS = 2 (FP8x2, see the layout notes above): w_lo / s_lo are the lo term
// of the same strips; each chunk's hi product, then its lo product, is added
// to the FP32 accumulator with its own scale. Callers halve PF so the bytes in
// flight (and the registers holding them) stay those of the FP8 kernel.
//
// BF = true (BF16 strip layout, see the layout notes above; TERMS must be 2):
// buf[p][0] and buf[p][1] hold a chunk's two halves, `scales`, `w_lo` and
// `s_lo` are not read, and each chunk's product is added unscaled. A BF16
// chunk is the bytes of an FP8x2 chunk pair, so callers use the x2 PF.
template <int CPW, int KS, int MT, int PF, int TERMS = 1, bool BF = false>
struct Streamer {
    static_assert(TERMS == 1 || TERMS == 2, "one FP8 term, or an FP8x2 pair");
    static_assert(!BF || TERMS == 2, "a BF16 chunk is two vectors per lane: TERMS = 2");
    static constexpr int MG = AFrag<MT>::MG;
    static constexpr int RED_FLOATS = 2 * KS * MT * 8;  // shared memory the caller provides

    template <class Epi>
    __device__ __forceinline__ static void run(const uint4* __restrict__ w, const float* __restrict__ scales,
                                               int KCH, int kc0, int s_begin, int s_end,
                                               const __nv_bfloat16* x, int ldx, int M, float* red,
                                               Epi&& epi, const uint4* __restrict__ w_lo = nullptr,
                                               const float* __restrict__ s_lo = nullptr) {
        const int warp = threadIdx.x >> 5;
        const int kcw = kc0 + warp * CPW;
        const int KSB = (KCH + 1) / 2;
        const int nr = s_end - s_begin;

        uint4 buf[PF][TERMS][CPW];
        float sc[PF][TERMS][CPW];
#pragma unroll
        for (int p = 0; p < PF; ++p)
            if (p < nr) load(w, scales, w_lo, s_lo, KCH, KSB, kcw, s_begin + p, buf[p], sc[p]);

        pdl_wait_after_issue();
        AFrag<MT> a[CPW];
#pragma unroll
        for (int c = 0; c < CPW; ++c) load_afrag<MT>(a[c], x, ldx, M, kcw + c);
        pdl_launch_dependents();

        for (int r0 = 0; r0 < nr; r0 += PF) {
#pragma unroll
            for (int p = 0; p < PF; ++p) {
                const int r = r0 + p;
                if (r >= nr) break;
                float acc[MG][4];
#pragma unroll
                for (int mg = 0; mg < MG; ++mg)
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[mg][i] = 0.f;
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    if constexpr (BF) {
                        chunk_mma_bf16<MT>(acc, a[c], buf[p][0][c], buf[p][1][c]);
                    } else {
                        chunk_mma<MT>(acc, a[c], buf[p][0][c], sc[p][0][c]);
                        if constexpr (TERMS == 2) chunk_mma<MT>(acc, a[c], buf[p][1][c], sc[p][1][c]);
                    }
                }
                if (r + PF < nr) load(w, scales, w_lo, s_lo, KCH, KSB, kcw, s_begin + r + PF, buf[p], sc[p]);

                float* rb = red + (r & 1) * KS * MT * 8;
#pragma unroll
                for (int mg = 0; mg < MG; ++mg)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (MT == 8 && i >= 2) continue;  // rows g + 8 do not exist
                        rb[(warp * MT + acc_m(mg, i)) * 8 + acc_n(i)] = acc[mg][i];
                    }
                __syncthreads();
                for (int e = threadIdx.x; e < M * 8; e += blockDim.x) {
                    const int m = e >> 3, n = e & 7;
                    float v = 0.f;
#pragma unroll
                    for (int k = 0; k < KS; ++k) v += rb[(k * MT + m) * 8 + n];
                    epi(s_begin + r, n, m, v);
                }
            }
        }
    }

    __device__ __forceinline__ static void load(const uint4* __restrict__ w, const float* __restrict__ scales,
                                                const uint4* __restrict__ w_lo, const float* __restrict__ s_lo,
                                                int KCH, int KSB, int kcw, int s, uint4 (&b)[TERMS][CPW],
                                                float (&sc)[TERMS][CPW]) {
        if constexpr (BF) {
#pragma unroll
            for (int c = 0; c < CPW; ++c) {
                b[0][c] = ld_stream_u4(bf16_chunk_ptr(w, s, KCH, kcw + c, 0));
                b[1][c] = ld_stream_u4(bf16_chunk_ptr(w, s, KCH, kcw + c, 1));
                sc[0][c] = sc[1][c] = 1.f;
            }
        } else {
#pragma unroll
            for (int c = 0; c < CPW; ++c) {
                b[0][c] = ld_stream_u4(chunk_ptr(w, s, KCH, kcw + c));
                sc[0][c] = __ldg(scales + (size_t)s * KSB + (kcw + c) / 2);
            }
            if constexpr (TERMS == 2) {
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    b[1][c] = ld_stream_u4(chunk_ptr(w_lo, s, KCH, kcw + c));
                    sc[1][c] = __ldg(s_lo + (size_t)s * KSB + (kcw + c) / 2);
                }
            }
        }
    }
};

// The lo term of an FP8x2 weight of `strips` strips and KCH chunks per strip
// (codes and scales; see the layout notes at the top of this file).
__device__ __forceinline__ const uint4* x2_lo_codes(const uint4* w, int strips, int KCH) {
    return w + (size_t)strips * KCH * 32;
}
__device__ __forceinline__ const float* x2_lo_scales(const float* scales, int strips, int KCH) {
    return scales + (size_t)strips * ksb(KCH * CHUNK_K);
}

// Strips owned by block b of G when S strips are split as evenly as possible.
__device__ __forceinline__ int split_begin(int S, int b, int G) { return (int)((long long)S * b / G); }

// Barrier over the first `nthreads` threads of the block (whole warps):
// __syncthreads() for the whole block, else named barrier 1.
__device__ __forceinline__ void block_sync(int nthreads) {
    if (nthreads == (int)blockDim.x)
        __syncthreads();
    else
        asm volatile("bar.sync 1, %0;" ::"r"(nthreads) : "memory");
}

// Grid-wide barrier for a grid whose blocks are all resident (one block per
// SM, grid <= SM count), joined by the first `nthreads` threads of each block.
// `counter` starts at 0; call with phase = 1, 2, ... in order, then
// grid_barrier_release(counter, nphases) once at the end so the counter
// returns to 0 for the next launch.
__device__ __forceinline__ void grid_barrier(unsigned* counter, unsigned phase, int nthreads) {
    block_sync(nthreads);
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(counter, 1u);
        const unsigned target = phase * gridDim.x;
        unsigned v;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(counter) : "memory");
        } while (v < target);
    }
    block_sync(nthreads);
}

// After the last grid_barrier: every block adds one more arrival; the block
// that completes the count resets the counter. No block reads it afterwards.
__device__ __forceinline__ void grid_barrier_release(unsigned* counter, unsigned nphases) {
    if (threadIdx.x == 0) {
        const unsigned total = (nphases + 1) * gridDim.x;
        if (atomicAdd(counter, 1u) == total - 1) atomicExch(counter, 0u);
    }
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

}  // namespace stream

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda_bf16.h>.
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
