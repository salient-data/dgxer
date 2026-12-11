// The PLE n-gram memory layer (layer 1 of the target model), as five kernels:
//
//   ple_gather  16 FP8 rows per token, by row-cache slot  -> e8[R][2560]
//   ple_kv      e = e8 * scale (BF16); key = e @ key_proj^T, value = e @ value_proj^T
//   ple_gate    per stream s: g_s = gate(RMS(key_s), RMS(X_s)); gated_s = g_s * value;
//               normed_s = RMS(gated_s) (the conv input)
//   ple_conv    X += gated + silu(depthwise dilated conv over [history, normed])
//   ple_commit  after acceptance: history <- last 9 positions of [history, accepted rows]
//
// The maths round to BF16 at every point the formulas in this file mark
// with bf16(); the kernels keep those rounding points exactly.
// All RMS norms here are Gemma-style, x * rsqrt(mean(x^2) + eps) * (1 + w),
// grouped per 2560-wide stream.
//
// Rows are the target forward's rows (R <= 32). A sequence owns a contiguous
// run of rows; row j of a sequence is its j-th position this round. The conv
// history of a sequence is the conv input (normed) of its last 9 committed
// positions, oldest first, in hist[slot][9][10240]. ple_conv reads it but does
// not change it, so rejected draft rows need no rollback; ple_commit advances it
// by the number of committed rows.
#include "common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace ple {

constexpr int H = 2560;                  // hidden size = width of one stream
constexpr int HC = 4;                    // hyper-connection streams
constexpr int C = H * HC;                // 10240 channels of the stream state X
constexpr int HEADS = 16;                // n-gram heads = rows per token
constexpr int ROW_U4 = 160 / 16;         // one 160-byte row = 10 uint4
constexpr int CONV_K = 4;
constexpr int DIL = 3;
constexpr int HIST = (CONV_K - 1) * DIL; // 9 history positions

// ple_kv tiling: one warp computes 16 output features over the full K = 2560
// for up to 32 rows with mma.m16n8k16 (BF16 in, FP32 accumulate).
constexpr int KV_TILES = (C + H) / 16;   // 800 tiles: 640 key + 160 value
constexpr int KV_WARPS = 17;             // 48 blocks x 17 warps = 816 >= 800
constexpr int KV_KB = H / 64;            // 40 k-blocks of 64
constexpr int KV_STAGES = 3;             // k-blocks of weights in flight per lane
// Shared-memory row stride for e8. 2624 bytes = 656 words = 16 (mod 32), so the
// eight lanes of a quarter-warp read 32 distinct banks with their uint4 loads.
constexpr int E8_STRIDE = H + 64;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Two FP8 E4M3 values (low byte first) -> two BF16 values of fp8 * scale,
// rounded once: bf16(fp8 * scale), scale a BF16 value. E4M3 is exact in
// FP16, and the product of a 4-bit and an 8-bit significand is exact in FP32.
__device__ __forceinline__ uint32_t fp8x2_dequant(uint32_t v16, float scale) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t)v16));
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&h2));
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x * scale, f.y * scale);
    return *reinterpret_cast<uint32_t*>(&b);
}

// NVFP4 PLE rows (FP4-Local checkpoint, repacked by tools/ple_repack_nvfp4.py):
// 80 bytes of E2M1 codes (low nibble first), the 10 E4M3 scales of its
// 16-value blocks, then 6 zero bytes. A value is
// bf16(e2m1 * (e4m3 * weight_scale_2)) with both products in FP32 and one
// rounding to BF16 at the end.
constexpr int NV_ROW = 96;
constexpr int NV_ROW_U4 = NV_ROW / 16;
constexpr int NV_TOKEN = HEADS * NV_ROW;  // 1536 bytes per token
// Shared-memory token stride of ple_kv_nvfp4 (uint4-aligned, off a 128-byte multiple).
constexpr int NV_STRIDE = NV_TOKEN + 16;

// E2M1 code (bits 0-3) as FP32: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
__device__ __forceinline__ float e2m1f(uint32_t c) {
    const uint32_t m = c & 7;
    uint32_t bits = m >= 2 ? ((126 + (m >> 1)) << 23) | ((m & 1) << 22) : (m == 1 ? 126u << 23 : 0u);
    return __uint_as_float(bits | ((c & 8) << 28));
}

__device__ __forceinline__ float e4m3f(uint32_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__half(h));
}

// One NVFP4 code byte (two values, low nibble first) times the block scale
// `sc` (= e4m3 * weight_scale_2) -> BF16x2.
__device__ __forceinline__ uint32_t nvfp4x2_dequant(uint32_t byte, float sc) {
    __nv_bfloat162 b = __floats2bfloat162_rn(e2m1f(byte & 15) * sc, e2m1f(byte >> 4) * sc);
    return *reinterpret_cast<uint32_t*>(&b);
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t u4_word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// The k ordering. mma's A fragment wants, for lane (g = lane/4, t = lane%4),
// logical columns {2t, 2t+1, 2t+8, 2t+9} of rows g and g+8. A dot product does
// not care about k order, so logical column c of k-step s in the 64-wide block
// kb maps to physical k = kb*64 + 16*((c%8)/2) + 4s + (c%2) + 2*(c/8). Lane t
// then needs physical k in [kb*64 + 16t, +16) for all four steps: two
// contiguous uint4 of each weight row, and one contiguous uint4 of e8 per
// token. B uses the same map, so the products pair up correctly.
//
// The weights are pre-tiled so that each warp's loads per k-block are one
// contiguous 2 KB run, and each load instruction one contiguous 512 B:
// w_tiled[tile][kb][j][lane] uint4, where tile covers output features
// 16*tile .. +16 of [key_proj; value_proj] and lane (g, t)'s uint4 j = 0..3
// are row g, k = kb*64 + 16t + [0, 8) and [8, 16), then row g + 8 likewise.
// dgx_ple::kv_weights::tile builds this layout.
//
// NV: e8s holds NVFP4 tokens (NV_STRIDE apart) and scale is weight_scale_2.
// Lane t's 16 values at k = kb*64 + 16t lie in one head and one scale block
// (160 and 64 are multiples of 16): 8 code bytes and one scale byte.
template <int NT, bool NV>
__device__ __forceinline__ void kv_tile(const uint8_t* __restrict__ e8s, float scale,
                                        const uint4* __restrict__ wl,
                                        uint4 (&a)[KV_STAGES][4], __nv_bfloat16* __restrict__ out,
                                        int out_stride, int feat0, uint32_t rows, int g, int t) {
    float c[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < KV_KB; ++kb) {
        uint4(&w)[4] = a[kb % KV_STAGES];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            uint4 q;
            float sc = scale;
            if constexpr (NV) {
                const int k0 = kb * 64 + t * 16, h = k0 / 160, i = k0 - h * 160;
                const uint8_t* row = e8s + (n * 8 + g) * NV_STRIDE + h * NV_ROW;
                const uint2 c = *reinterpret_cast<const uint2*>(row + i / 2);
                q = make_uint4(c.x, c.y, 0, 0);
                sc = e4m3f(row[80 + i / 16]) * scale;
            } else {
                q = *reinterpret_cast<const uint4*>(e8s + (n * 8 + g) * E8_STRIDE + kb * 64 + t * 16);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t b0, b1;
                if constexpr (NV) {
                    // Values 4s .. 4s+3 are code bytes 2s and 2s+1.
                    const uint32_t cw = u4_word(q, s >> 1) >> ((s & 1) * 16);
                    b0 = nvfp4x2_dequant(cw & 0xff, sc);
                    b1 = nvfp4x2_dequant((cw >> 8) & 0xff, sc);
                } else {
                    const uint32_t qb = u4_word(q, s);
                    b0 = fp8x2_dequant(qb & 0xffff, scale);
                    b1 = fp8x2_dequant(qb >> 16, scale);
                }
                // w[0], w[1]: row g elements 0-7, 8-15; w[2], w[3]: row g+8.
                const int wi = s >> 1, wo = (s & 1) * 2;
                mma_bf16(c[n], u4_word(w[wi], wo), u4_word(w[2 + wi], wo), u4_word(w[wi], wo + 1),
                         u4_word(w[2 + wi], wo + 1), b0, b1);
            }
        }
        if (kb + KV_STAGES < KV_KB) {
            const uint4* p = wl + (kb + KV_STAGES) * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = ld_stream_u4(p + 32 * j);
        }
    }

    // c[n][0..1]: feature g, tokens 8n + 2t, +1; c[n][2..3]: feature g + 8.
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t r = n * 8 + 2 * t + (i & 1);
            const int f = feat0 + g + (i >> 1) * 8;
            if (r < rows) out[(size_t)r * out_stride + f] = __float2bfloat16_rn(c[n][i]);
        }
    }
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

}  // namespace ple

// e8[r][h*160 + i] = cache[slots[r*16 + h]][i]: the 16 rows of token r, raw
// FP8, in head order. `cache` is the pinned row cache, 160 bytes per slot.
// Grid: R blocks of 160 threads.
extern "C" __global__ void __launch_bounds__(160)
ple_gather(const uint4* __restrict__ cache, const uint32_t* __restrict__ slots, uint4* __restrict__ e8) {
    pdl_wait();
    const int r = blockIdx.x, i = threadIdx.x;
    const uint32_t slot = slots[r * ple::HEADS + i / ple::ROW_U4];
    e8[r * (ple::HEADS * ple::ROW_U4) + i] = cache[(size_t)slot * ple::ROW_U4 + i % ple::ROW_U4];
    pdl_launch_dependents();
}

// ple_gather for NVFP4 rows: e4[r][h*96 + i] = cache[slots[r*16 + h]][i], i < 96
// (a slot keeps its 160 bytes; the row is the first 96). Grid: R blocks of 96 threads.
extern "C" __global__ void __launch_bounds__(96)
ple_gather_nvfp4(const uint4* __restrict__ cache, const uint32_t* __restrict__ slots, uint4* __restrict__ e4) {
    pdl_wait();
    const int r = blockIdx.x, i = threadIdx.x;
    const uint32_t slot = slots[r * ple::HEADS + i / ple::NV_ROW_U4];
    e4[r * (ple::HEADS * ple::NV_ROW_U4) + i] = cache[(size_t)slot * ple::ROW_U4 + i % ple::NV_ROW_U4];
    pdl_launch_dependents();
}

// key[r] = e[r] @ key_proj^T (10240), value[r] = e[r] @ value_proj^T (2560),
// with e = bf16(e8 * scale). w_tiled is [key_proj; value_proj] (BF16) in the
// tiled layout above. Output BF16 (key and value as one merged projection). rows <= 32.
// Grid: 48 blocks of 17 warps (544 threads); dynamic shared memory
// ceil(rows/8) * 8 * 2624 bytes.
template <bool NV>
__device__ __forceinline__ void kv_body(const uint8_t* __restrict__ e8, float scale, const uint4* __restrict__ w_tiled,
                                        __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value, uint32_t rows) {
    using namespace ple;
    extern __shared__ __align__(16) uint8_t e8s[];
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * KV_WARPS + (threadIdx.x >> 5);
    const bool active = tile < KV_TILES;
    const int nt = (int)(rows + 7) / 8;

    // This warp's tile; issue the first weight loads before waiting on the
    // previous kernel.
    const int feat_all = (active ? tile : 0) * 16;
    const bool is_key = feat_all < C;
    const int feat0 = is_key ? feat_all : feat_all - C;
    const uint4* wl = w_tiled + (size_t)(active ? tile : 0) * KV_KB * 128 + lane;
    uint4 a[KV_STAGES][4];
    if (active) {
#pragma unroll
        for (int s = 0; s < KV_STAGES; ++s) {
#pragma unroll
            for (int j = 0; j < 4; ++j) a[s][j] = ld_stream_u4(wl + s * 128 + 32 * j);
        }
    }

    pdl_wait();
    // Stage e8 for rows [0, nt*8), zero-padded past `rows`.
    constexpr int TOK_U4 = NV ? NV_TOKEN / 16 : H / 16, STRIDE = NV ? NV_STRIDE : E8_STRIDE;
    for (int i = threadIdx.x; i < nt * 8 * TOK_U4; i += blockDim.x) {
        const int r = i / TOK_U4, k = i % TOK_U4;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r < (int)rows) v = reinterpret_cast<const uint4*>(e8)[r * TOK_U4 + k];
        *reinterpret_cast<uint4*>(e8s + r * STRIDE + k * 16) = v;
    }
    __syncthreads();
    pdl_launch_dependents();
    if (!active) return;

    __nv_bfloat16* out = is_key ? key : value;
    const int stride = is_key ? C : H;
    switch (nt) {
        case 1: kv_tile<1, NV>(e8s, scale, wl, a, out, stride, feat0, rows, g, t); break;
        case 2: kv_tile<2, NV>(e8s, scale, wl, a, out, stride, feat0, rows, g, t); break;
        case 3: kv_tile<3, NV>(e8s, scale, wl, a, out, stride, feat0, rows, g, t); break;
        default: kv_tile<4, NV>(e8s, scale, wl, a, out, stride, feat0, rows, g, t); break;
    }
}

extern "C" __global__ void __launch_bounds__(ple::KV_WARPS * 32, 1)
ple_kv(const uint8_t* __restrict__ e8, float scale, const uint4* __restrict__ w_tiled, __nv_bfloat16* __restrict__ key,
       __nv_bfloat16* __restrict__ value, uint32_t rows) {
    kv_body<false>(e8, scale, w_tiled, key, value, rows);
}

// ple_kv on NVFP4 tokens from ple_gather_nvfp4; scale = weight_scale_2.
// Dynamic shared memory ceil(rows/8) * 8 * 1552 bytes.
extern "C" __global__ void __launch_bounds__(ple::KV_WARPS * 32, 1)
ple_kv_nvfp4(const uint8_t* __restrict__ e4, float scale2, const uint4* __restrict__ w_tiled,
             __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value, uint32_t rows) {
    kv_body<true>(e4, scale2, w_tiled, key, value, rows);
}

// ---------------------------------------------------------------------------
// ple_gate: per (row, stream) gate and RMS norm of the PLE layer.
//
// One block of 256 threads handles one (row, stream). Thread t owns elements
// j = t + 256*i for i = 0..9, so every per-thread partial sum folds its terms in
// ascending j, as the fixed reduction order requires. The arithmetic is written
// with explicit rounding intrinsics so that the bits do not depend on what the
// compiler chooses to contract.
// ---------------------------------------------------------------------------

namespace ple_gate_impl {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;            // 8 groups of 32 partials
constexpr int kPerThread = ple::H / kThreads;    // 10 elements per thread and stream
static_assert(ple::H % kThreads == 0, "stream width must split evenly over the block");
static_assert(kWarps == 8, "the reduction order assumes 8 warps");

// Raw bf16 bits -> fp32 (exact).
__device__ __forceinline__ float widen(unsigned short h) {
    return __uint_as_float(static_cast<unsigned int>(h) << 16);
}

// fp32 that already holds a bf16 value (the result of ple::bf) -> its bf16 bits.
__device__ __forceinline__ unsigned short top_half(float v) {
    return static_cast<unsigned short>(__float_as_uint(v) >> 16);
}

// Fixed-order block sum of one fp32 partial per thread.
//   1. Each warp combines its 32 partials in five xor rounds (16, 8, 4, 2, 1);
//      after them every lane holds the warp's value.
//   2. Lane 0 of each warp publishes the value in `slot[warp]`.
//   3. Every thread adds the eight warp values from +0.0 in ascending warp order,
//      so all threads get the same bits without a second broadcast.
// `slot` must not be reused by a later call without a barrier; callers give
// every reduction its own slot.
__device__ __forceinline__ float fixed_order_sum(float part, float* slot) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, d));
    }
    if ((threadIdx.x & 31u) == 0u) slot[threadIdx.x >> 5] = part;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) total = __fadd_rn(total, slot[w]);
    return total;
}

// RSQ(RN(RN(sum_sq / 2560) + eps)). The division is the IEEE one (2560 is not a
// power of two, so it must not become a multiply by a rounded reciprocal), the
// add is kept separate from it, and rsqrtf is the hardware approximation.
__device__ __forceinline__ float recip_rms(float sum_sq, float eps) {
    return rsqrtf(__fadd_rn(__fdiv_rn(sum_sq, 2560.0f), eps));
}

}  // namespace ple_gate_impl

extern "C" __global__ void __launch_bounds__(256)
ple_gate(const __nv_bfloat16* __restrict__ key,         // [R][10240]
         const __nv_bfloat16* __restrict__ value,       // [R][2560]
         const __nv_bfloat16* __restrict__ x,           // [R][10240], read only
         const __nv_bfloat16* __restrict__ norm_key,    // [10240]
         const __nv_bfloat16* __restrict__ norm_query,  // [10240]
         const __nv_bfloat16* __restrict__ norm_conv,   // [10240]
         __nv_bfloat16* __restrict__ gated,             // [R][10240], written
         __nv_bfloat16* __restrict__ normed,            // [R][10240], written
         float eps) {
    namespace gi = ple_gate_impl;  // local alias; no names leak to global scope

    // One 8-float slot per reduction: sum of squares of key, of x, the dot
    // product, and the sum of squares of the gated vector. Distinct slots mean
    // no barrier is needed between one reduction's reads and the next one's writes.
    __shared__ float red[4][gi::kWarps];

    const unsigned int t = threadIdx.x;
    const unsigned int stream = blockIdx.y;
    // 64-bit offsets: row * 10240 overflows 32 bits above 209,715 rows.
    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t act = row * ple::C + static_cast<size_t>(stream) * ple::H;  // key, x, gated, normed
    const size_t val_base = row * ple::H;                                     // value
    const size_t w_base = static_cast<size_t>(stream) * ple::H;              // norm weights

    const unsigned short* key_h = reinterpret_cast<const unsigned short*>(key) + act;
    const unsigned short* x_h = reinterpret_cast<const unsigned short*>(x) + act;
    const unsigned short* val_h = reinterpret_cast<const unsigned short*>(value) + val_base;
    const unsigned short* nk_h = reinterpret_cast<const unsigned short*>(norm_key) + w_base;
    const unsigned short* nq_h = reinterpret_cast<const unsigned short*>(norm_query) + w_base;
    const unsigned short* nc_h = reinterpret_cast<const unsigned short*>(norm_conv) + w_base;
    unsigned short* gated_h = reinterpret_cast<unsigned short*>(gated) + act;
    unsigned short* normed_h = reinterpret_cast<unsigned short*>(normed) + act;

    // The norm weights are constant, so they may be read before the grid
    // dependency wait. Keep (1 + w) rather than w: each is one fp32 rounding.
    float one_a[gi::kPerThread], one_b[gi::kPerThread], one_c[gi::kPerThread];
#pragma unroll
    for (int i = 0; i < gi::kPerThread; ++i) {
        const int j = static_cast<int>(t) + gi::kThreads * i;
        one_a[i] = __fadd_rn(1.0f, gi::widen(nk_h[j]));
        one_b[i] = __fadd_rn(1.0f, gi::widen(nq_h[j]));
        one_c[i] = __fadd_rn(1.0f, gi::widen(nc_h[j]));
    }

    // Everything below touches key, value, x, gated or normed.
    pdl_wait();

    float kv[gi::kPerThread], xv[gi::kPerThread];
    float sq_k = 0.0f, sq_x = 0.0f;
#pragma unroll
    for (int i = 0; i < gi::kPerThread; ++i) {
        const int j = static_cast<int>(t) + gi::kThreads * i;
        kv[i] = gi::widen(key_h[j]);
        xv[i] = gi::widen(x_h[j]);
        // Fused square-accumulate, one rounding per term (SPEC section 3).
        sq_k = fmaf(kv[i], kv[i], sq_k);
        sq_x = fmaf(xv[i], xv[i], sq_x);
    }

    // value is shared by the four streams of the row; load it while the
    // reductions run.
    float vv[gi::kPerThread];
#pragma unroll
    for (int i = 0; i < gi::kPerThread; ++i) vv[i] = gi::widen(val_h[static_cast<int>(t) + gi::kThreads * i]);

    const float alpha_k = gi::recip_rms(gi::fixed_order_sum(sq_k, red[0]), eps);
    const float alpha_x = gi::recip_rms(gi::fixed_order_sum(sq_x, red[1]), eps);

    // Normalised key and x, rounded to bf16, their bf16 product, plain-add partials.
    // Order: (element * alpha) first, then * (1 + weight); each product rounded.
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < gi::kPerThread; ++i) {
        const float kh = ple::bf(__fmul_rn(__fmul_rn(kv[i], alpha_k), one_a[i]));
        const float xh = ple::bf(__fmul_rn(__fmul_rn(xv[i], alpha_x), one_b[i]));
        dot = __fadd_rn(dot, ple::bf(__fmul_rn(kh, xh)));
    }
    const float dot_sum = gi::fixed_order_sum(dot, red[2]);

    // Score: round the sum to bf16 first, then IEEE-divide by fp32(sqrt(2560)).
    const float delta = ple::bf(__fdiv_rn(ple::bf(dot_sum), 50.59644317626953125f));

    // Gate. Ordered compares: +-0 and NaN fall through to a zero argument.
    // fmaxf returns the non-NaN operand, so a NaN |delta| clamps to 1e-6f.
    const float mag = ple::bf(__fsqrt_rn(fmaxf(fabsf(delta), 1e-6f)));
    const float z = (delta > 0.0f) ? mag : ((delta < 0.0f) ? -mag : 0.0f);
    const float gamma = ple::bf(ple::sigmoid(z));

    // Gated vector: g_j is stored as is and also feeds the second norm.
    float gv[gi::kPerThread];
    float sq_g = 0.0f;
#pragma unroll
    for (int i = 0; i < gi::kPerThread; ++i) {
        gv[i] = ple::bf(__fmul_rn(gamma, vv[i]));
        sq_g = fmaf(gv[i], gv[i], sq_g);
    }
    const float alpha_g = gi::recip_rms(gi::fixed_order_sum(sq_g, red[3]), eps);

    // No more global reads: the next kernel may start launching. It still waits
    // for this grid to finish before it reads gated or normed.
    pdl_launch_dependents();

#pragma unroll
    for (int i = 0; i < gi::kPerThread; ++i) {
        const int j = static_cast<int>(t) + gi::kThreads * i;
        gated_h[j] = gi::top_half(gv[i]);
        normed_h[j] = gi::top_half(ple::bf(__fmul_rn(__fmul_rn(gv[i], alpha_g), one_c[i])));
    }
}

// X[r] = bf16(X[r] + bf16(gated[r] + bf16(silu(bf16(conv))))), where for row
// j of its sequence conv = sum_k w[c][k] * u[j - 9 + 3k] over k = 0..3, and
// u[p] is normed[seq_row_start + p] for p >= 0, else hist[slot][9 + p]
// (a 4-tap depthwise causal conv, dilation 3). Two channels per thread.
// Grid (R, 10240 / 512) of 256 threads.
extern "C" __global__ void __launch_bounds__(256)
ple_conv(const __nv_bfloat16* __restrict__ normed, const __nv_bfloat16* __restrict__ gated,
         const __nv_bfloat16* __restrict__ hist, const __nv_bfloat16* __restrict__ conv_w,
         const uint32_t* __restrict__ row_seq, const uint32_t* __restrict__ seq_row_start,
         const uint32_t* __restrict__ seq_hist_slot, __nv_bfloat16* __restrict__ x) {
    using namespace ple;
    const int r = blockIdx.x;
    const int c = (blockIdx.y * 256 + threadIdx.x) * 2;
    // conv1d.weight [10240][1][4]: 8 values for two channels.
    const uint4 wv = *reinterpret_cast<const uint4*>(conv_w + c * CONV_K);
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    pdl_wait();

    const uint32_t seq = row_seq[r];
    const int start = (int)seq_row_start[seq];
    const int j = r - start;
    const __nv_bfloat16* h = hist + (size_t)seq_hist_slot[seq] * HIST * C;
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
    for (int k = 0; k < CONV_K; ++k) {
        const int p = j - HIST + DIL * k;
        const __nv_bfloat16* src = p >= 0 ? normed + (size_t)(start + p) * C : h + (size_t)(HIST + p) * C;
        const float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + c));
        acc0 = fmaf(__bfloat162float(wb[k]), u.x, acc0);
        acc1 = fmaf(__bfloat162float(wb[CONV_K + k]), u.y, acc1);
    }
    const size_t o = (size_t)r * C + c;
    const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gated + o));
    const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + o));
    const float a0 = bf(acc0), a1 = bf(acc1);
    const float y0 = bf(gv.x + bf(a0 * sigmoid(a0))), y1 = bf(gv.y + bf(a1 * sigmoid(a1)));
    pdl_launch_dependents();
    *reinterpret_cast<__nv_bfloat162*>(x + o) = __floats2bfloat162_rn(xv.x + y0, xv.y + y1);
}

// Advances each sequence's conv history past its committed rows: with
// n = commit_rows[seq], hist[slot] becomes the last 9 entries of
// [hist[slot][0..9], normed[seq_row_start + 0 .. n]]. n = 0 leaves it as is.
// Grid (S, 10240 / 512) of 256 threads; two channels per thread.
extern "C" __global__ void __launch_bounds__(256)
ple_commit(const __nv_bfloat16* __restrict__ normed, const uint32_t* __restrict__ seq_row_start,
           const uint32_t* __restrict__ seq_hist_slot, const uint32_t* __restrict__ commit_rows,
           __nv_bfloat16* __restrict__ hist) {
    using namespace ple;
    pdl_wait();
    const int seq = blockIdx.x;
    const int c = (blockIdx.y * 256 + threadIdx.x) * 2;
    const int n = (int)commit_rows[seq];
    const int start = (int)seq_row_start[seq];
    __nv_bfloat16* h = hist + (size_t)seq_hist_slot[seq] * HIST * C;
    if (n == 0) return;
    __nv_bfloat162 v[HIST];
#pragma unroll
    for (int p = 0; p < HIST; ++p) {
        const int q = n + p;
        const __nv_bfloat16* src = q < HIST ? h + (size_t)q * C : normed + (size_t)(start + q - HIST) * C;
        v[p] = *reinterpret_cast<const __nv_bfloat162*>(src + c);
    }
    pdl_launch_dependents();
#pragma unroll
    for (int p = 0; p < HIST; ++p) *reinterpret_cast<__nv_bfloat162*>(h + (size_t)p * C + c) = v[p];
}

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda_bf16.h>, <cuda_fp16.h>, <cuda_fp8.h>.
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
