// FP8 weight-streaming decode GEMVs (M <= 32 rows), the FP8 weight packer,
// and the lm_head top-k / log-sum-exp reduction. Layout and decode: stream.cuh.
//
// Symbols (each GEMV comes in _m8, _m16 and _m32 variants: the largest M it
// accepts; pick the smallest variant with M <= variant):
//   gemv_pack_fp8            BF16 segment -> packed FP8 strips + scales
//   gemv_pack_fp8x2          BF16 segment -> FP8x2 (hi and lo terms, stream.cuh)
//   gemv_in_m{8,16,32}       y = x W^T, K = 2560, BF16 out (gdn_in, qsa_in)
//   gemv_in_m64g8            the same for 33-64 rows in one weight pass (rows 0-31, then 32-63 from L2)
//   gemv_proj_out_m{8,16,32} K = 6144 -> 2560, epilogue updates the 4
//                            hyper-connection streams of the residual
//   gemv_lm_head_m{8,16,32}  K = 2560 -> vocab, FP32 logits, per-row top-64
//                            and log-sum-exp
//   gemv_{in,proj_out,lm_head}_x2_m{8,16,32}
//                            the same on an FP8x2 weight (the BF16-dense
//                            option): same arguments; the lo term
//                            follows the hi term in the same buffers
//
// Every GEMV is launched with 48 blocks (one per SM) and programmatic
// dependent launch: each block issues its first weight loads, then waits on
// griddepcontrol.wait before it reads anything the previous kernel wrote.
#include "stream.cuh"
#include <cuda_fp8.h>

namespace gemv {

using bf16 = __nv_bfloat16;
using namespace stream;

// ---------------------------------------------------------------------------
// Packer
// ---------------------------------------------------------------------------

// Smallest power of two p with amax / p <= 448 (1 for a zero block). FP8
// values scaled by a power of two keep their mantissa, so a weight that was
// FP8 with power-of-two scales (MXFP8) repacks exactly unless a value drops
// into the FP8 subnormal range.
__device__ __forceinline__ float pow2_fp8_scale(float amax) {
    if (amax <= 0.f) return 1.f;
    int e;
    const float m = frexpf(amax / 448.f, &e);
    return ldexpf(1.f, m == 0.5f ? e - 1 : e);
}

// Packs one segment: rows [0, rows) of the row-major BF16 matrix src (row
// stride lds elements, K columns, K % 64 == 0) into strips strip0 ..
// strip0 + ceil(rows / 8) - 1 of a packed weight with KCH = K / 64 chunks per
// strip, and writes those strips' scales. Rows past `rows` up to the strip
// boundary are zero. Grid (ceil(rows / 128), ceil(K / 128)), 256 threads.
// POW2: the block scale is pow2_fp8_scale(amax) instead of amax / 448.
template <bool POW2>
__device__ __forceinline__ void pack_fp8_body(const bf16* __restrict__ src, int rows, int K, long long lds,
                                              uint4* __restrict__ dst, float* __restrict__ scales, int strip0) {
    const int KCH = K / CHUNK_K, KSB = ksb(K);
    const int rb = blockIdx.x, kb = blockIdx.y;
    const int r0 = rb * 128, r1 = min(r0 + 128, rows);
    const int k0 = kb * SCALE_K, kw = min(SCALE_K, K - k0);

    float amax = 0.f;
    for (int i = threadIdx.x; i < (r1 - r0) * kw; i += blockDim.x) {
        const int r = r0 + i / kw, k = k0 + i % kw;
        amax = fmaxf(amax, fabsf(__bfloat162float(src[r * lds + k])));
    }
    __shared__ float red[8];
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, red[i]);
    // Block scale max(amax, 1e-4) / 448, then x * (1 / scale).
    const float scale = POW2 ? pow2_fp8_scale(amax) : fmaxf(amax, 1e-4f) / 448.f;
    const float inv = 1.f / scale;

    const int nstrips = (r1 - r0 + STRIP_ROWS - 1) / STRIP_ROWS, nch = kw / CHUNK_K;
    for (int v = threadIdx.x; v < nstrips * nch * 32; v += blockDim.x) {
        const int lane = v & 31, cc = (v >> 5) % nch, st = (v >> 5) / nch;
        const int g = lane >> 2, q = lane & 3;
        const int r = r0 + st * STRIP_ROWS + g;
        uint32_t words[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t word = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = k0 + cc * CHUNK_K + t * 16 + 2 * q + (j & 1) + (j >> 1) * 8;
                const float val = r < r1 ? __bfloat162float(src[r * lds + k]) * inv : 0.f;
                const uint32_t code = __nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3);
                word |= code << (8 * j);
            }
            words[t] = word;
        }
        const int s = strip0 + rb * (128 / STRIP_ROWS) + st;
        dst[((size_t)s * KCH + kb * 2 + cc) * 32 + lane] = make_uint4(words[0], words[1], words[2], words[3]);
    }
    for (int st = threadIdx.x; st < nstrips; st += blockDim.x)
        scales[(size_t)(strip0 + rb * (128 / STRIP_ROWS) + st) * KSB + kb] = scale;
}

extern "C" __global__ void __launch_bounds__(256)
gemv_pack_fp8(const bf16* __restrict__ src, int rows, int K, long long lds, uint4* __restrict__ dst,
              float* __restrict__ scales, int strip0) {
    pack_fp8_body<false>(src, rows, K, lds, dst, scales, strip0);
}

// As gemv_pack_fp8 with power-of-two block scales: for MXFP8 checkpoint weights
// expanded by mxfp8_to_bf16.
extern "C" __global__ void __launch_bounds__(256)
gemv_pack_fp8_pow2(const bf16* __restrict__ src, int rows, int K, long long lds, uint4* __restrict__ dst,
                   float* __restrict__ scales, int strip0) {
    pack_fp8_body<true>(src, rows, K, lds, dst, scales, strip0);
}

// ---------------------------------------------------------------------------
// FP8x2 packer (layout: stream.cuh, "FP8x2")
// ---------------------------------------------------------------------------

__device__ __forceinline__ float e4m3_value(uint32_t code) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)code, __NV_E4M3);
    return __half2float(__half(h));
}

// pow2_fp8_scale with a floor, so 1 / scale stays finite for any nonzero amax.
__device__ __forceinline__ float x2_scale(float amax) { return amax > 0.f ? pow2_fp8_scale(fmaxf(amax, 1e-30f)) : 1.f; }

// The hi code of w (hi scale s, inv = 1 / s, both powers of two) and the
// residual w - s * e4m3(code), exact in FP32.
__device__ __forceinline__ float x2_split(float w, float s, float inv, uint32_t& code) {
    code = __nv_cvt_float_to_fp8(w * inv, __NV_SATFINITE, __NV_E4M3);
    return w - e4m3_value(code) * s;
}

// Max over the 256 threads of the block (8 warps); red: 8 floats of shared memory.
__device__ __forceinline__ float block_amax_256(float a, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    a = red[0];
    for (int i = 1; i < 8; ++i) a = fmaxf(a, red[i]);
    __syncthreads();  // red is reused by the next reduction
    return a;
}

// Packs one BF16 segment as gemv_pack_fp8_pow2 does into dst / scales (the hi
// term), and the residual's FP8 codes with their own power-of-two block
// scales into dst_lo / scales_lo (the lo term, at the same strip and scale
// indices). Grid (ceil(rows / 128), ceil(K / 128)), 256 threads.
extern "C" __global__ void __launch_bounds__(256)
gemv_pack_fp8x2(const bf16* __restrict__ src, int rows, int K, long long lds, uint4* __restrict__ dst,
                float* __restrict__ scales, uint4* __restrict__ dst_lo, float* __restrict__ scales_lo, int strip0) {
    const int KCH = K / CHUNK_K, KSB = ksb(K);
    const int rb = blockIdx.x, kb = blockIdx.y;
    const int r0 = rb * 128, r1 = min(r0 + 128, rows);
    const int k0 = kb * SCALE_K, kw = min(SCALE_K, K - k0);
    __shared__ float red[8];

    float amax = 0.f;
    for (int i = threadIdx.x; i < (r1 - r0) * kw; i += blockDim.x) {
        const int r = r0 + i / kw, k = k0 + i % kw;
        amax = fmaxf(amax, fabsf(__bfloat162float(src[r * lds + k])));
    }
    amax = block_amax_256(amax, red);
    const float s_hi = x2_scale(amax), inv_hi = 1.f / s_hi;

    float amax_lo = 0.f;
    for (int i = threadIdx.x; i < (r1 - r0) * kw; i += blockDim.x) {
        const int r = r0 + i / kw, k = k0 + i % kw;
        uint32_t code;
        amax_lo = fmaxf(amax_lo, fabsf(x2_split(__bfloat162float(src[r * lds + k]), s_hi, inv_hi, code)));
    }
    amax_lo = block_amax_256(amax_lo, red);
    const float s_lo = x2_scale(amax_lo), inv_lo = 1.f / s_lo;

    const int nstrips = (r1 - r0 + STRIP_ROWS - 1) / STRIP_ROWS, nch = kw / CHUNK_K;
    for (int v = threadIdx.x; v < nstrips * nch * 32; v += blockDim.x) {
        const int lane = v & 31, cc = (v >> 5) % nch, st = (v >> 5) / nch;
        const int g = lane >> 2, q = lane & 3;
        const int r = r0 + st * STRIP_ROWS + g;
        uint32_t hi[4], lo[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t wh = 0, wl = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = k0 + cc * CHUNK_K + t * 16 + 2 * q + (j & 1) + (j >> 1) * 8;
                const float w = r < r1 ? __bfloat162float(src[r * lds + k]) : 0.f;
                uint32_t ch;
                const float res = x2_split(w, s_hi, inv_hi, ch);
                const uint32_t cl = __nv_cvt_float_to_fp8(res * inv_lo, __NV_SATFINITE, __NV_E4M3);
                wh |= ch << (8 * j);
                wl |= cl << (8 * j);
            }
            hi[t] = wh;
            lo[t] = wl;
        }
        const int s = strip0 + rb * (128 / STRIP_ROWS) + st;
        const size_t at = ((size_t)s * KCH + kb * 2 + cc) * 32 + lane;
        dst[at] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        dst_lo[at] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    }
    for (int st = threadIdx.x; st < nstrips; st += blockDim.x) {
        const size_t at = (size_t)(strip0 + rb * (128 / STRIP_ROWS) + st) * KSB + kb;
        scales[at] = s_hi;
        scales_lo[at] = s_lo;
    }
}

// mxfp8_to_bf16(w [n] E4M3, sc [n / 32] UE8M0, n, out [n] bf16): an MXFP8
// matrix (one power-of-two scale per 32 consecutive row elements, K % 32 == 0)
// expanded to BF16. Exact: an E4M3 value has 4 significant bits.
extern "C" __global__ void __launch_bounds__(256)
mxfp8_to_bf16(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, long long n, bf16* __restrict__ out) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const __half_raw h = __nv_cvt_fp8_to_halfraw(w[i], __NV_E4M3);
        out[i] = __float2bfloat16_rn(ldexpf(__half2float(__half(h)), (int)sc[i >> 5] - 127));
    }
}

// ---------------------------------------------------------------------------
// gemv_in: K = 2560, BF16 out
// ---------------------------------------------------------------------------
constexpr int IN_K = 2560, IN_KCH = IN_K / CHUNK_K, IN_KS = 8, IN_CPW = IN_KCH / IN_KS;

template <int MT, int TERMS = 1>
struct InCfg {
    // An FP8x2 strip is twice the bytes: one strip in flight keeps the FP8 kernel's bytes in flight.
    static constexpr int PF = (MT == 32 || TERMS == 2) ? 1 : 2;
    using S = Streamer<IN_CPW, IN_KS, MT, PF, TERMS>;
};

// out[m][n] = bf16(sum_k x[m][k] W[n][k]) for n < N (N = 8 * strips; the
// caller ignores padded rows). x: [M][ldx] BF16, out: [M][ldo] BF16.
// TERMS = 2: w / scales are an FP8x2 weight of `strips` strips (stream.cuh).
template <int MT, int TERMS = 1>
__device__ __forceinline__ void gemv_in_body(const uint4* w, const float* scales, int strips, const bf16* x,
                                             int ldx, int M, bf16* out, int ldo) {
    using S = typename InCfg<MT, TERMS>::S;
    __shared__ float red[S::RED_FLOATS];
    const int sb = split_begin(strips, blockIdx.x, gridDim.x), se = split_begin(strips, blockIdx.x + 1, gridDim.x);
    const uint4* w_lo = TERMS == 2 ? x2_lo_codes(w, strips, IN_KCH) : nullptr;
    const float* s_lo = TERMS == 2 ? x2_lo_scales(scales, strips, IN_KCH) : nullptr;
    S::run(w, scales, IN_KCH, 0, sb, se, x, ldx, M, red, [&](int s, int n, int m, float v) {
        out[(size_t)m * ldo + s * 8 + n] = __float2bfloat16_rn(v);
    }, w_lo, s_lo);
}

#define GEMV_IN(MT)                                                                                      \
    extern "C" __global__ void __launch_bounds__(IN_KS * 32, 1)                                          \
        gemv_in_m##MT(const uint4* __restrict__ w, const float* __restrict__ scales, int strips,         \
                      const bf16* x, int ldx, int M, bf16* out, int ldo) {     \
        gemv_in_body<MT>(w, scales, strips, x, ldx, M, out, ldo);                                        \
    }
GEMV_IN(8)
GEMV_IN(16)
GEMV_IN(32)

#define GEMV_IN_X2(MT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(IN_KS * 32, 1)                                          \
        gemv_in_x2_m##MT(const uint4* __restrict__ w, const float* __restrict__ scales, int strips,      \
                         const bf16* x, int ldx, int M, bf16* out, int ldo) {                            \
        gemv_in_body<MT, 2>(w, scales, strips, x, ldx, M, out, ldo);                                     \
    }
GEMV_IN_X2(8)
GEMV_IN_X2(16)
GEMV_IN_X2(32)

//
// gemv_in_m64g8 (rc48-l64iqa, F; F64 measured GS 4 / 8 / 12 / 16 and GS=8 was best on gdn_in and qsa_in): y = x W^T for M <= 64 rows with one DRAM pass
// over the weight. A block takes its strips in groups of GS; for each group it runs gemv_in_m32's Streamer twice,
// rows 0-31 then rows 32-63. The first run streams the group's weight chunks from DRAM; the second reads the same
// chunks again while they are still in L2 (GS strips x 20 KB x 48 blocks: 3.8 / 7.7 / 11.5 / 15.4 MB of the 24 MB
// L2). Each run reloads its 32 rows' activation fragments (x is 64 x 2560 BF16 = 320 KB, L2 resident).
// Each row's arithmetic is gemv_in_m32's (chunk products from zero, block scale, chunk order, warp-order sum), so
// every output is bit-identical to gemv_in_m32 on the same 32-row half.
// A __syncthreads separates consecutive runs: Streamer double-buffers `red` by strip parity within one run, and the
// next run's first strip writes red half 0 while the previous run's last epilogue may still read it.
template <int GS>
__device__ __forceinline__ void gemv_in_m64g_body(const uint4* w, const float* scales, int strips, const bf16* x,
                                                  int ldx, int M, bf16* out, int ldo) {
    using S = typename InCfg<32>::S;
    __shared__ float red[S::RED_FLOATS];
    const int sb = split_begin(strips, blockIdx.x, gridDim.x), se = split_begin(strips, blockIdx.x + 1, gridDim.x);
    for (int g0 = sb; g0 < se; g0 += GS) {
        const int g1 = min(g0 + GS, se);
        for (int h = 0; h < 2; ++h) {
            const int mh = min(32, M - 32 * h);
            if (mh <= 0) break;
            __syncthreads();
            bf16* oh = out + (size_t)(32 * h) * ldo;
            S::run(w, scales, IN_KCH, 0, g0, g1, x + (size_t)(32 * h) * ldx, ldx, mh, red,
                   [&](int s, int n, int m, float v) { oh[(size_t)m * ldo + s * 8 + n] = __float2bfloat16_rn(v); });
        }
    }
}

#define GEMV_IN_M64G(GS)                                                                                 \
    extern "C" __global__ void __launch_bounds__(IN_KS * 32, 1)                                          \
        gemv_in_m64g##GS(const uint4* __restrict__ w, const float* __restrict__ scales, int strips,      \
                         const bf16* x, int ldx, int M, bf16* out, int ldo) {                            \
        gemv_in_m64g_body<GS>(w, scales, strips, x, ldx, M, out, ldo);                                   \
    }
GEMV_IN_M64G(8)

// ---------------------------------------------------------------------------
// gemv_proj_out: 6144 -> 2560 with the hyper-connection residual epilogue
// ---------------------------------------------------------------------------
// Grid 48 = 16 row groups (20 strips = 160 outputs each) x 3 K-thirds (2048
// inputs each). Every block streams exactly 20 x 16 KB. The three partial
// sums of a row group meet in `partial`; the block that finishes a row group
// last adds them in K order and applies, for each stream s of 4,
//   y = bf16(p0 + p1 + p2)
//   X[m][s*2560 + n] = bf16(X + y * 2 * sigmoid(inj[m][s] / 4))
// which is the hyper-connection combine of the attention output.
constexpr int PO_K = 6144, PO_N = 2560, PO_KCH = PO_K / CHUNK_K, PO_KSPLIT = 3, PO_RG = 16;
constexpr int PO_KS = 16, PO_CPW = PO_KCH / PO_KSPLIT / PO_KS, PO_STRIPS = PO_N / 8 / PO_RG;

// TERMS = 2: w / scales are an FP8x2 weight of PO_N / 8 strips (stream.cuh).
template <int MT, int TERMS = 1>
__device__ __forceinline__ void proj_out_body(const uint4* w, const float* scales, const bf16* x, int ldx, int M,
                                              bf16* X, int ldX, const bf16* inj, int ldinj, float* partial,
                                              unsigned* counters) {
    using S = Streamer<PO_CPW, PO_KS, MT, TERMS == 2 ? 1 : 2, TERMS>;
    __shared__ float red[S::RED_FLOATS];
    __shared__ bool last;
    const int rg = blockIdx.x / PO_KSPLIT, kq = blockIdx.x % PO_KSPLIT;
    float* mine = partial + (size_t)kq * 32 * PO_N;
    const uint4* w_lo = TERMS == 2 ? x2_lo_codes(w, PO_N / 8, PO_KCH) : nullptr;
    const float* s_lo = TERMS == 2 ? x2_lo_scales(scales, PO_N / 8, PO_KCH) : nullptr;
    S::run(w, scales, PO_KCH, kq * PO_KS * PO_CPW, rg * PO_STRIPS, (rg + 1) * PO_STRIPS, x, ldx, M, red,
           [&](int s, int n, int m, float v) { mine[m * PO_N + s * 8 + n] = v; }, w_lo, s_lo);

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(counters + rg, 1u) == PO_KSPLIT - 1;
        if (last) counters[rg] = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int n0 = rg * PO_STRIPS * 8;
    for (int e = threadIdx.x; e < M * PO_STRIPS * 8; e += blockDim.x) {
        const int m = e / (PO_STRIPS * 8), n = n0 + e % (PO_STRIPS * 8);
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < PO_KSPLIT; ++k) v += __ldcg(partial + ((size_t)k * 32 + m) * PO_N + n);
        const float y = bf16_round(v);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float g = 2.f / (1.f + __expf(-ld_act_bf16(inj + m * ldinj + s) * 0.25f));
            bf16* p = X + (size_t)m * ldX + s * PO_N + n;
            *p = __float2bfloat16_rn(ld_act_bf16(p) + y * g);
        }
    }
}

// partial: FP32 scratch [3][32][2560]; counters: 16 u32, zero before the
// first launch and left zero by every launch.
#define GEMV_PROJ_OUT(MT)                                                                                     \
    extern "C" __global__ void __launch_bounds__(PO_KS * 32, 1)                                               \
        gemv_proj_out_m##MT(const uint4* __restrict__ w, const float* __restrict__ scales,                    \
                            const bf16* x, int ldx, int M, bf16* X, int ldX,       \
                            const bf16* inj, int ldinj, float* __restrict__ partial,            \
                            unsigned* __restrict__ counters) {                                                \
        proj_out_body<MT>(w, scales, x, ldx, M, X, ldX, inj, ldinj, partial, counters);                       \
    }
GEMV_PROJ_OUT(8)
GEMV_PROJ_OUT(16)
GEMV_PROJ_OUT(32)

#define GEMV_PROJ_OUT_X2(MT)                                                                                  \
    extern "C" __global__ void __launch_bounds__(PO_KS * 32, 1)                                               \
        gemv_proj_out_x2_m##MT(const uint4* __restrict__ w, const float* __restrict__ scales,                 \
                               const bf16* x, int ldx, int M, bf16* X, int ldX,                               \
                               const bf16* inj, int ldinj, float* __restrict__ partial,                       \
                               unsigned* __restrict__ counters) {                                             \
        proj_out_body<MT, 2>(w, scales, x, ldx, M, X, ldX, inj, ldinj, partial, counters);                    \
    }
GEMV_PROJ_OUT_X2(8)
GEMV_PROJ_OUT_X2(16)
GEMV_PROJ_OUT_X2(32)

// ---------------------------------------------------------------------------
// gemv_lm_head: logits, per-row top-64 and log-sum-exp
// ---------------------------------------------------------------------------
constexpr int TOPK = 64;

// Order-preserving map from float to u32: a > b <=> key(a) > key(b).
__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float kfloat(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

constexpr int LM_K = 2560, LM_KCH = LM_K / CHUNK_K, LM_KS = IN_KS;
constexpr int LM_THREADS = LM_KS * 32;
constexpr int LM_SLICE_MAX = 5184;  // >= 8 * ceil(31040 / 48) logits per block, and >= 48 * 64 candidates

struct LmSmem {
    uint32_t key[LM_SLICE_MAX];
    unsigned hist[256];
    unsigned scan[2][LM_KS];
    float red[LM_KS];
    uint32_t prefix;
    int want;
    uint32_t top_pos[TOPK];
    uint32_t top_id[TOPK];
};

// Block-wide max and sum in a fixed order (warp tree, then warps in order).
__device__ __forceinline__ float block_max(float v, LmSmem& sm) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) sm.red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = sm.red[0];
    for (int w = 1; w < LM_KS; ++w) v = fmaxf(v, sm.red[w]);
    __syncthreads();
    return v;
}
__device__ __forceinline__ float block_sum(float v, LmSmem& sm) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) sm.red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = sm.red[0];
    for (int w = 1; w < LM_KS; ++w) v += sm.red[w];
    __syncthreads();
    return v;
}

// Exclusive block scan of two per-thread counts.
__device__ __forceinline__ void block_scan2(unsigned a, unsigned b, unsigned& ea, unsigned& eb, LmSmem& sm) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned ia = a, ib = b;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned ta = __shfl_up_sync(0xffffffffu, ia, o), tb = __shfl_up_sync(0xffffffffu, ib, o);
        if (lane >= o) ia += ta, ib += tb;
    }
    if (lane == 31) sm.scan[0][warp] = ia, sm.scan[1][warp] = ib;
    __syncthreads();
    unsigned wa = 0, wb = 0;
    for (int w = 0; w < warp; ++w) wa += sm.scan[0][w], wb += sm.scan[1][w];
    ea = wa + ia - a;
    eb = wb + ib - b;
    __syncthreads();
}

// Positions of the TOPK largest of sm.key[0, n) (TOPK <= n), ties broken by
// lower position, written in ascending position order to sm.top_pos. Radix
// select on 8-bit digits, then an ordered gather.
__device__ void block_select_topk(int n, LmSmem& sm) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint32_t prefix = 0, mask = 0;
    int want = TOPK;  // rank of the threshold among keys matching prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        sm.hist[tid] = 0;
        __syncthreads();
        // Logits share their top bits, so most keys hit a few bins: one atomic
        // per distinct digit per warp keeps that from serialising.
        for (int base = 0; base < n; base += LM_THREADS) {
            const int i = base + tid;
            const uint32_t k = i < n ? sm.key[i] : 0u;
            const bool ok = i < n && (k & mask) == prefix;
            const unsigned d = ok ? (k >> shift) & 255u : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, d);
            if (ok && lane == __ffs(peers) - 1) atomicAdd(&sm.hist[d], __popc(peers));
        }
        __syncthreads();
        if (warp == 0) {
            // Lane l sums bins 255 - 8l .. 248 - 8l (descending digit order).
            unsigned c[8], tot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) tot += (c[j] = sm.hist[255 - 8 * lane - j]);
            unsigned incl = tot;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned t = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += t;
            }
            const unsigned excl = incl - tot;
            if (excl < (unsigned)want && incl >= (unsigned)want) {
                unsigned run = excl;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (run + c[j] >= (unsigned)want) {
                        sm.prefix = prefix | (uint32_t)(255 - 8 * lane - j) << shift;
                        sm.want = want - (int)run;
                        break;
                    }
                    run += c[j];
                }
            }
        }
        __syncthreads();
        prefix = sm.prefix;
        want = sm.want;
        mask |= 255u << shift;
    }
    // prefix is the threshold key: take every larger key and the first `want`
    // keys equal to it. Thread t owns positions [t*C, t*C + C).
    const int C = (n + LM_THREADS - 1) / LM_THREADS, i0 = min(n, tid * C), i1 = min(n, i0 + C);
    unsigned gt = 0, eq = 0;
    for (int i = i0; i < i1; ++i) gt += sm.key[i] > prefix, eq += sm.key[i] == prefix;
    unsigned egt, eeq;
    block_scan2(gt, eq, egt, eeq, sm);
    unsigned pos = egt + min(eeq, (unsigned)want), ties = eeq;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = sm.key[i];
        if (k > prefix || (k == prefix && ties++ < (unsigned)want)) sm.top_pos[pos++] = i;
    }
    __syncthreads();
}

// logits: FP32 [M][ldl] (always written: the full logits);
// cand_key/cand_idx: u32 scratch [32][gridDim.x][64]; stats: float2 scratch
// [32][gridDim.x]; counter: one u32, zero before the first launch and left
// zero. Outputs: top_logit [M][64] (descending, ties by lower token id),
// top_idx [M][64], lse [M].
// TERMS = 2: w / scales are an FP8x2 weight of vocab / 8 strips (stream.cuh).
template <int MT, int TERMS = 1>
__device__ __forceinline__ void lm_head_body(const uint4* w, const float* scales, int vocab, const bf16* x,
                                             int ldx, int M, float* logits, int ldl, uint32_t* cand_key,
                                             uint32_t* cand_idx, float2* stats, unsigned* counter,
                                             float* top_logit, uint32_t* top_idx, float* lse) {
    using S = typename InCfg<MT, TERMS>::S;
    __shared__ float red[S::RED_FLOATS];
    __shared__ LmSmem sm;
    __shared__ bool last;
    const int G = gridDim.x, b = blockIdx.x, tid = threadIdx.x;
    const int strips = vocab / 8;
    const int sb = split_begin(strips, b, G), se = split_begin(strips, b + 1, G);
    const uint4* w_lo = TERMS == 2 ? x2_lo_codes(w, strips, LM_KCH) : nullptr;
    const float* s_lo = TERMS == 2 ? x2_lo_scales(scales, strips, LM_KCH) : nullptr;
    S::run(w, scales, LM_KCH, 0, sb, se, x, ldx, M, red, [&](int s, int n, int m, float v) {
        logits[(size_t)m * ldl + s * 8 + n] = v;
    }, w_lo, s_lo);
    __syncthreads();

    // Block stage: per row, this block's vocabulary slice in shared memory.
    const int n0 = sb * 8, nn = (se - sb) * 8;
    for (int m = 0; m < M; ++m) {
        const float* row = logits + (size_t)m * ldl + n0;
        float mx = -INFINITY;
        for (int i = tid; i < nn; i += LM_THREADS) {
            const float v = __ldcg(row + i);
            sm.key[i] = fkey(v);
            mx = fmaxf(mx, v);
        }
        mx = block_max(mx, sm);
        float se_ = 0.f;
        for (int i = tid; i < nn; i += LM_THREADS) se_ += __expf(kfloat(sm.key[i]) - mx);
        se_ = block_sum(se_, sm);
        if (tid == 0) stats[m * G + b] = make_float2(mx, se_);
        block_select_topk(nn, sm);
        if (tid < TOPK) {
            const uint32_t p = sm.top_pos[tid];
            cand_key[((size_t)m * G + b) * TOPK + tid] = sm.key[p];
            cand_idx[((size_t)m * G + b) * TOPK + tid] = n0 + p;
        }
        __syncthreads();
    }

    // The last block to finish merges; the others exit so the next kernel's
    // blocks can start streaming on their SMs.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = atomicAdd(counter, 1u) == (unsigned)G - 1;
        if (last) *counter = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();

    // Merge stage: G * 64 candidates per row, in token order.
    for (int m = 0; m < M; ++m) {
        const uint32_t* ck = cand_key + (size_t)m * G * TOPK;
        const uint32_t* ci = cand_idx + (size_t)m * G * TOPK;
        for (int i = tid; i < G * TOPK; i += LM_THREADS) sm.key[i] = __ldcg(ck + i);
        if (tid == 0) {
            float gmax = -INFINITY, sum = 0.f;
            for (int i = 0; i < G; ++i) gmax = fmaxf(gmax, __ldcg(&stats[m * G + i].x));
            for (int i = 0; i < G; ++i) {
                const float2 st = __ldcg(&stats[m * G + i]);
                sum += st.y * __expf(st.x - gmax);
            }
            lse[m] = gmax + logf(sum);
        }
        __syncthreads();
        block_select_topk(G * TOPK, sm);
        if (tid < TOPK) sm.top_id[tid] = __ldcg(ci + sm.top_pos[tid]);
        __syncthreads();
        // Rank sort: descending key, ties by lower token id.
        if (tid < TOPK) {
            const uint32_t kj = sm.key[sm.top_pos[tid]], ij = sm.top_id[tid];
            int rank = 0;
            for (int i = 0; i < TOPK; ++i) {
                const uint32_t ki = sm.key[sm.top_pos[i]], ii = sm.top_id[i];
                rank += ki > kj || (ki == kj && ii < ij);
            }
            top_logit[m * TOPK + rank] = kfloat(kj);
            top_idx[m * TOPK + rank] = ij;
        }
        __syncthreads();
    }
}

#define GEMV_LM_HEAD(MT)                                                                                     \
    extern "C" __global__ void __launch_bounds__(LM_THREADS, 1) gemv_lm_head_m##MT(                          \
        const uint4* __restrict__ w, const float* __restrict__ scales, int vocab, const bf16* x, \
        int ldx, int M, float* logits, int ldl, uint32_t* __restrict__ cand_key,                \
        uint32_t* __restrict__ cand_idx, float2* __restrict__ stats, unsigned* __restrict__ counter,         \
        float* top_logit, uint32_t* top_idx, float* lse) {            \
        lm_head_body<MT>(w, scales, vocab, x, ldx, M, logits, ldl, cand_key, cand_idx, stats, counter,       \
                         top_logit, top_idx, lse);                                                           \
    }
GEMV_LM_HEAD(8)
GEMV_LM_HEAD(16)
GEMV_LM_HEAD(32)

#define GEMV_LM_HEAD_X2(MT)                                                                                  \
    extern "C" __global__ void __launch_bounds__(LM_THREADS, 1) gemv_lm_head_x2_m##MT(                       \
        const uint4* __restrict__ w, const float* __restrict__ scales, int vocab, const bf16* x,             \
        int ldx, int M, float* logits, int ldl, uint32_t* __restrict__ cand_key,                             \
        uint32_t* __restrict__ cand_idx, float2* __restrict__ stats, unsigned* __restrict__ counter,         \
        float* top_logit, uint32_t* top_idx, float* lse) {                                                   \
        lm_head_body<MT, 2>(w, scales, vocab, x, ldx, M, logits, ldl, cand_key, cand_idx, stats, counter,    \
                            top_logit, top_idx, lse);                                                        \
    }
GEMV_LM_HEAD_X2(8)
GEMV_LM_HEAD_X2(16)
GEMV_LM_HEAD_X2(32)

}  // namespace gemv

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda_fp8.h>.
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
