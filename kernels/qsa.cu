// Sparse full attention (QSA) for decode and speculative verify rows.
//
// Four launches per QSA layer:
//   qsa_prep          q/k Gemma RMSNorm, partial NeoX RoPE, KV-cache append,
//                     indexer query, indexer compressed-key update
//   qsa_select_score  indexer block scores sum_h relu(q_h . ck_b)
//   qsa_select_topk   top-512 blocks per row, ascending block order
//   qsa_attend        sparse split-KV attention over the selected blocks plus
//                     the open group's causal tail, fixed-order merge, gate
//
// Maths: the fused prepare (q/k norm, RoPE, KV append, indexer query and
// compressed keys), the indexer (scores, top-k, block expansion) and
// the sparse attention, as listed above. Text positions only: the mRoPE
// sections collapse to 1-D RoPE when all three position axes are equal.
//
// Layouts (all per layer):
//   proj      [rows][stride] bf16: q|gate interleaved per head (24 x (256 q, 256 gate)),
//             k 2x256, v 2x256, indexer q 4x128, indexer k 128 (13952 columns)
//   seqs      int4 {row_start, n_rows, pos0, ring_slot}; row r of a sequence is at
//             position pos0 + r
//   table     [n_seq][table_width] int32 physical page per 64-token logical page
//   kv        [pages][2 kv heads][64 tokens][K 256 | V 256], FP8 E4M3 or BF16
//   ck        [pages][16][128] indexer compressed keys; compressed block b
//             (tokens 4b..4b+3) lives in logical page b / 16, row b % 16
//   ring      [slots][16][128] bf16 raw indexer keys, slot p % 16 holds position p
//   cos_sin   [positions][64] bf16: cos of 32 frequencies, then sin (precomputed table)
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <type_traits>

#include "common.cuh"
#include "shapes.cuh"

namespace qsa {

// A per-launch descriptor (int4) written by the host or by an earlier kernel of the
// graph: read after griddepcontrol.wait with a cacheable load (asm volatile keeps it
// after the wait; a C volatile load would bypass the caches and cost a host-memory
// round trip per thread, since the descriptors live in host-mapped memory).
__device__ __forceinline__ int4 ld_desc(const int4* p) {
    int4 v;
    asm volatile("ld.global.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// rc48-l64iq: the live items of a grid-stride kernel, found in parallel. Every thread of the CTA calls it (blockDim a
// multiple of 32, at most 1024); thread i tests items i, i + blockDim, ... with `live(i)` (each test is one descriptor
// load, all of them in flight together), and the live items are listed in index order in shared memory, so every CTA of
// the grid builds the same list and CTA z takes list entries z, z + G, ... Replaces a serial scan in which each CTA
// loaded nz / G descriptors one after another (about 1 us each), most of them idle lanes'. Returns the list; n_live is
// the live count. A count above GS_CAP lists only the first GS_CAP: the caller then strides over all nz items as before.
constexpr int GS_CAP = 256;
template <typename Live>
__device__ __forceinline__ const int* gs_live(int nz, Live live, int& n_live) {
    __shared__ int s_list[GS_CAP];
    __shared__ int s_warp[32];
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, nw = blockDim.x >> 5;
    int base = 0;
    for (int c0 = 0; c0 < nz; c0 += blockDim.x) {
        const int i = c0 + tid;
        const bool p = i < nz && live(i);
        const unsigned m = __ballot_sync(0xffffffffu, p);
        if (l == 0) s_warp[w] = __popc(m);
        __syncthreads();
        int off = base, tot = 0;
        for (int k = 0; k < nw; ++k) {
            const int c = s_warp[k];
            off += k < w ? c : 0;
            tot += c;
        }
        const int pos = off + __popc(m & ((1u << l) - 1u));
        if (p && pos < GS_CAP) s_list[pos] = i;
        base += tot;
        __syncthreads();  // s_warp is rewritten by the next chunk; s_list is read by the caller
    }
    n_live = base;
    return s_list;
}

constexpr int NQ = dgx_shape::NQ, NKV = dgx_shape::NKV, HD = dgx_shape::HEAD_DIM, GROUP = dgx_shape::GROUP;
constexpr int K_OFF = NQ * 2 * HD;            // 12288
constexpr int V_OFF = K_OFF + NKV * HD;       // 12800
constexpr int IQ_OFF = V_OFF + NKV * HD;      // 13312
constexpr int IH = 4, ID = 128;
constexpr int IK_OFF = IQ_OFF + IH * ID;      // 13824
constexpr int CR = 4;                         // tokens per compressed block
constexpr int PAGE = 64;
constexpr int CK_PER_PAGE = PAGE / CR;        // 16
constexpr int RING = 16;
constexpr int TOPK = 512;                     // blocks
constexpr int ROT_HALF = 32;                  // RoPE pairs (d, d + 32) for d < 32
constexpr float EPS = 1e-6f;

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) x += __shfl_xor_sync(0xffffffffu, x, m);
    return x;
}

// Storage conversions. FP8 uses round-to-nearest with saturation, as Triton's
// fp32 -> float8e4nv cast does.
template <typename T> __device__ __forceinline__ T store_cvt(float x);
template <> __device__ __forceinline__ __nv_bfloat16 store_cvt<__nv_bfloat16>(float x) { return __float2bfloat16(x); }
template <> __device__ __forceinline__ __nv_fp8_e4m3 store_cvt<__nv_fp8_e4m3>(float x) {
    __nv_fp8_e4m3 r;
    r.__x = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    return r;
}
__device__ __forceinline__ float load_cvt(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float load_cvt(__nv_fp8_e4m3 x) { return float(x); }

// 16 bytes of storage -> floats: 16 FP8 values or 8 BF16 values.
template <typename T> struct Vec16;
template <> struct Vec16<__nv_fp8_e4m3> {
    static constexpr int N = 16;
    __device__ __forceinline__ static void cvt(uint4 v, float* f) {
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[i] & 0xffff), __NV_E4M3);
            __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[i] >> 16), __NV_E4M3);
            const float2 a = __half22float2(*reinterpret_cast<__half2*>(&lo));
            const float2 b = __half22float2(*reinterpret_cast<__half2*>(&hi));
            f[4 * i] = a.x;
            f[4 * i + 1] = a.y;
            f[4 * i + 2] = b.x;
            f[4 * i + 3] = b.y;
        }
    }
};
template <> struct Vec16<__nv_bfloat16> {
    static constexpr int N = 8;
    __device__ __forceinline__ static void cvt(uint4 v, float* f) {
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[2 * i] = __uint_as_float(w[i] << 16);
            f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
        }
    }
};

// Sequence that owns flattened row `row`.
__device__ __forceinline__ int find_seq(const int4* seqs, int n_seq, int row, int4& sd) {
    for (int s = 0; s < n_seq; ++s) {
        sd = seqs[s];
        if (row >= sd.x && row < sd.x + sd.y) return s;
    }
    return -1;
}

// One 256-dim head held by a warp, 8 contiguous dims per lane: Gemma RMSNorm
// (weight + 1) then NeoX RoPE on dims 0..63. Rounding:
// the rotated half is rounded to BF16 before the rotation, the rest stays
// FP32 until the store.
__device__ __forceinline__ void norm_rope_256(float (&x)[8], const __nv_bfloat16* w, const __nv_bfloat16* cs,
                                              int lane) {
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    const float inv = rsqrtf(warp_sum(ss) * (1.f / HD) + EPS);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] = x[e] * inv * (bf(w[lane * 8 + e]) + 1.f);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float r = bf16r(x[e]);
        const float p = __shfl_xor_sync(0xffffffffu, r, 4);  // dim +- 32 for lanes 0..7
        if (lane < 8) {
            const int i = (lane & 3) * 8 + e;
            const float c = bf(cs[i]), s = bf(cs[ROT_HALF + i]);
            x[e] = lane < 4 ? r * c - p * s : r * c + p * s;
        }
    }
}

// One 128-dim indexer head, 4 contiguous dims per lane: norm then RoPE (the
// normed head is rounded to BF16, RoPE on dims 0..63, result rounded to BF16).
__device__ __forceinline__ void norm_rope_128(float (&x)[4], const __nv_bfloat16* w, const __nv_bfloat16* cs,
                                              int lane) {
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) ss += x[e] * x[e];
    const float inv = rsqrtf(warp_sum(ss) * (1.f / ID) + EPS);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float y = bf16r(x[e] * inv * (bf(w[lane * 4 + e]) + 1.f));
        const float p = __shfl_xor_sync(0xffffffffu, y, 8);  // dim +- 32 for lanes 0..15
        if (lane < 16) {
            const int i = (lane & 7) * 4 + e;
            const float c = bf(cs[i]), s = bf(cs[ROT_HALF + i]);
            x[e] = bf16r(lane < 8 ? y * c - p * s : y * c + p * s);
        } else {
            x[e] = y;
        }
    }
}

template <typename KV, typename IX>
__device__ void prep(const __nv_bfloat16* proj, int stride, const int4* seqs, int n_seq,
                     const int* table, int table_width, const __nv_bfloat16* cos_sin,
                     const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                     const __nv_bfloat16* iq_norm, const __nv_bfloat16* ik_norm,
                     float k_scale, float v_scale, __nv_bfloat16* q_out, IX* iq_out,
                     KV* kv, IX* ck, __nv_bfloat16* ring) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    pdl_wait();
    pdl_launch_dependents();
    if ((int)blockIdx.x < n_seq) {
        // Compressed keys for every group this launch completes, then the raw-key ring.
        const int s = blockIdx.x;
        const int4 sd = seqs[s];
        const int pos0 = sd.z, n = sd.y;
        const __nv_bfloat16* rg = ring + (size_t)sd.w * RING * ID;
        const int first_end = (pos0 / CR) * CR + CR - 1;  // first group end >= pos0
        const int n_groups = n > 0 && first_end <= pos0 + n - 1 ? (pos0 + n - 1 - first_end) / CR + 1 : 0;
        for (int gi = warp; gi < n_groups; gi += nwarps) {
            const int e = first_end + gi * CR;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < CR; ++i) {
                const int p = e - (CR - 1) + i;
                const __nv_bfloat16* src = p >= pos0 ? proj + (size_t)(sd.x + p - pos0) * stride + IK_OFF
                                                     : rg + (p % RING) * ID;
                const uint2 w = *reinterpret_cast<const uint2*>(src + lane * 4);
                acc[0] += __uint_as_float(w.x << 16);
                acc[1] += __uint_as_float(w.x & 0xffff0000u);
                acc[2] += __uint_as_float(w.y << 16);
                acc[3] += __uint_as_float(w.y & 0xffff0000u);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = bf16r(acc[i] / CR);
            norm_rope_128(acc, ik_norm, cos_sin + (size_t)(e - (CR - 1)) * 64, lane);
            const int b = e / CR;
            const int page = table[(size_t)s * table_width + b / CK_PER_PAGE];
            IX* dst = ck + ((size_t)page * CK_PER_PAGE + b % CK_PER_PAGE) * ID + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = store_cvt<IX>(acc[i]);
        }
        __syncthreads();  // the ring reads above come before the ring writes below
        const int keep = min(n, RING);
        __nv_bfloat16* rw = ring + (size_t)sd.w * RING * ID;
        for (int i = threadIdx.x; i < keep * (ID / 8); i += blockDim.x) {
            const int r = n - keep + i / (ID / 8), c = (i % (ID / 8)) * 8;
            const int p = pos0 + r;
            *reinterpret_cast<uint4*>(rw + (p % RING) * ID + c) =
                *reinterpret_cast<const uint4*>(proj + (size_t)(sd.x + r) * stride + IK_OFF + c);
        }
        return;
    }

    const int row = blockIdx.x - n_seq;
    int4 sd;
    const int s = find_seq(seqs, n_seq, row, sd);
    if (s < 0) return;
    const int pos = sd.z + row - sd.x;
    const __nv_bfloat16* pr = proj + (size_t)row * stride;
    const __nv_bfloat16* cs = cos_sin + (size_t)pos * 64;
    // Jobs: 24 q heads, 2 kv heads, 4 indexer q heads.
    for (int job = warp; job < NQ + NKV + IH; job += nwarps) {
        if (job < NQ + NKV) {
            const bool is_k = job >= NQ;
            const int h = is_k ? job - NQ : job;
            const __nv_bfloat16* src = pr + (is_k ? K_OFF + h * HD : 2 * h * HD) + lane * 8;
            float x[8];
            {
                const uint4 v = *reinterpret_cast<const uint4*>(src);
                Vec16<__nv_bfloat16>::cvt(v, x);
            }
            norm_rope_256(x, is_k ? k_norm : q_norm, cs, lane);
            if (!is_k) {
                __nv_bfloat16* dst = q_out + ((size_t)row * NQ + h) * HD + lane * 8;
                uint4 o;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
                for (int e = 0; e < 4; ++e) op[e] = __floats2bfloat162_rn(x[2 * e], x[2 * e + 1]);
                *reinterpret_cast<uint4*>(dst) = o;
            } else {
                const int page = table[(size_t)s * table_width + pos / PAGE];
                KV* dst = kv + (((size_t)page * NKV + h) * PAGE + pos % PAGE) * (2 * HD);
                const __nv_bfloat16* vs = pr + V_OFF + h * HD + lane * 8;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    // Round to BF16 like the unfused path, then scale for the cache.
                    dst[lane * 8 + e] = store_cvt<KV>(bf16r(x[e]) / k_scale);
                    dst[HD + lane * 8 + e] = store_cvt<KV>(bf(vs[e]) / v_scale);
                }
            }
        } else {
            const int h = job - NQ - NKV;
            const __nv_bfloat16* src = pr + IQ_OFF + h * ID + lane * 4;
            const uint2 w = *reinterpret_cast<const uint2*>(src);
            float x[4] = {__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16),
                          __uint_as_float(w.y & 0xffff0000u)};
            norm_rope_128(x, iq_norm, cs, lane);
            IX* dst = iq_out + ((size_t)row * IH + h) * ID + lane * 4;
#pragma unroll
            for (int e = 0; e < 4; ++e) dst[e] = store_cvt<IX>(x[e]);
        }
    }
}

// ---------------------------------------------------------------- attention

// Each (sequence, kv head) splits the union of its rows' selected blocks into
// NSPLIT contiguous ranges, one CTA each: one SM streams a small share of DRAM bandwidth, so the
// KV bytes of one sequence must spread over the whole GPU. qsa_attend_merge
// combines the splits' partial softmax states in split order, so the reduction
// order is fixed and independent of the batch.
constexpr int NSPLIT = 24;
constexpr int CHUNK = 32;                         // tokens per pipeline stage

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// FP8 KV runs the dots in f16 (FP8 converts exactly; P is rounded to f16
// for the P V product with FP8 V); BF16 KV runs them in BF16.
template <typename KV> struct Mma;
template <> struct Mma<__nv_fp8_e4m3> {
    static constexpr int STAGES = 5;
    __device__ __forceinline__ static uint32_t pair(float a, float b) {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
    // Two consecutive cache elements (low address first) as an operand register.
    __device__ __forceinline__ static uint32_t load2(const unsigned char* p) {
        const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(p), __NV_E4M3);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
    __device__ __forceinline__ static uint32_t gather2(const unsigned char* lo, const unsigned char* hi) {
        const __nv_fp8x2_storage_t v = (__nv_fp8x2_storage_t)(*lo | (*hi << 8));
        const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(v, __NV_E4M3);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
    __device__ __forceinline__ static void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
};
template <> struct Mma<__nv_bfloat16> {
    static constexpr int STAGES = 2;
    __device__ __forceinline__ static uint32_t pair(float a, float b) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
    __device__ __forceinline__ static uint32_t load2(const unsigned char* p) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    __device__ __forceinline__ static uint32_t gather2(const unsigned char* lo, const unsigned char* hi) {
        return *reinterpret_cast<const uint16_t*>(lo) | ((uint32_t)*reinterpret_cast<const uint16_t*>(hi) << 16);
    }
    __device__ __forceinline__ static void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
};

// ---------------------------------------------------------------- scores

// One work item scores SC_KEYS compressed blocks against up to SC_ROWS rows of
// one sequence (4 heads each) with mma: keys are the M dimension, row-heads N.
constexpr int SC_KEYS = 128;
constexpr int SC_ROWS = 16;

template <typename IX> struct ScoreSmem {
    static constexpr int KROW = ID * (int)sizeof(IX) + 16;  // padded against bank conflicts
    static constexpr int QROW = ID * 2 + 16;                // 16-bit mma operands
    static constexpr int KBUF = SC_KEYS * KROW;
    static constexpr int STAGES = 2;  // key buffers: the next item's load overlaps this item's maths
    static constexpr int K = 0;
    static constexpr int Q = K + STAGES * KBUF;
    static constexpr int OUT = Q + SC_ROWS * IH * QROW;     // f32 [SC_ROWS][SC_KEYS] scores, written out coalesced
    static constexpr int BYTES = OUT + SC_ROWS * SC_KEYS * 4;
};

template <typename IX>
__device__ void select_score(const IX* iq, const int4* seqs, int n_seq, const int* table, int table_width,
                             const IX* ck, float* scores, int score_stride) {
    using L = ScoreSmem<IX>;
    using M = Mma<IX>;
    constexpr int VPK = ID * (int)sizeof(IX) / 16;  // 16-byte vectors per key
    extern __shared__ __align__(16) unsigned char smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c2 = (lane & 3) * 2;
    pdl_wait();
    pdl_launch_dependents();
    // Work items: per sequence, ceil(n_rows / SC_ROWS) row groups x ceil(visible / SC_KEYS) key chunks,
    // chunk-major within a sequence so the row groups of one key chunk run together.
    int total = 0;
    for (int s = 0; s < n_seq; ++s) {
        const int4 sd = seqs[s];
        total += (sd.y + SC_ROWS - 1) / SC_ROWS * (((sd.z + sd.y) / CR + SC_KEYS - 1) / SC_KEYS);
    }
    struct Item { int s, chunk, group; int4 sd; };
    auto decode = [&](int item) {
        Item it{0, 0, 0, make_int4(0, 0, 0, 0)};
        int rem = item;
        for (;; ++it.s) {
            it.sd = seqs[it.s];
            const int groups = (it.sd.y + SC_ROWS - 1) / SC_ROWS;
            const int chunks = ((it.sd.z + it.sd.y) / CR + SC_KEYS - 1) / SC_KEYS;
            if (rem < groups * chunks) {
                it.chunk = rem / groups;
                it.group = rem % groups;
                return it;
            }
            rem -= groups * chunks;
        }
    };
    auto vis_max = [&](const Item& it) {
        const int r0 = it.group * SC_ROWS, nr = min(SC_ROWS, it.sd.y - r0);
        return (it.sd.z + r0 + nr) / CR;  // last row of the group sees the most blocks
    };
    auto issue = [&](const Item& it, int buf) {
        const int vm = vis_max(it), b0 = it.chunk * SC_KEYS;
        unsigned char* kb = smem + L::K + buf * L::KBUF;
        // Page lookups first, all in flight together, then the copies.
        constexpr int PER = SC_KEYS * VPK / 256;  // copies per thread (blockDim = 256)
        int page[PER];
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int b = b0 + (tid + j * 256) / VPK;
            page[j] = b < vm ? table[(size_t)it.s * table_width + b / CK_PER_PAGE] : 0;
        }
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int i = tid + j * 256, k = i / VPK, c = i % VPK, b = b0 + k;
            cp_async16(kb + k * L::KROW + c * 16,
                       reinterpret_cast<const uint4*>(ck + ((size_t)page[j] * CK_PER_PAGE + b % CK_PER_PAGE) * ID) + c,
                       b < vm);
        }
        cp_async_commit();
    };
    constexpr int ST = L::STAGES;
    int q_s = -1, q_group = -1;  // row group whose queries are in s_q
    // Prefetch the first ST - 1 items; item k of this CTA uses buffer k % ST.
#pragma unroll
    for (int k = 0; k < ST - 1; ++k) {
        const int it = blockIdx.x + k * gridDim.x;
        if (it < total) issue(decode(it), k);
        else cp_async_commit();
    }
    int buf = 0;
    for (int item = blockIdx.x, kk = 0; item < total; item += gridDim.x, ++kk, buf = kk % ST) {
        const int ahead = item + (ST - 1) * gridDim.x;
        if (ahead < total) issue(decode(ahead), (kk + ST - 1) % ST);  // freed by the barrier ending item kk - 1
        else cp_async_commit();
        const Item cur = decode(item);
        const int4 sd = cur.sd;
        const int r0 = cur.group * SC_ROWS, nr = min(SC_ROWS, sd.y - r0);
        if (cur.s != q_s || cur.group != q_group) {
            for (int i = tid; i < SC_ROWS * IH * (ID / 2); i += blockDim.x) {
                const int n = i / (ID / 2), d = (i % (ID / 2)) * 2;
                float x0 = 0.f, x1 = 0.f;
                if (n < nr * IH) {
                    const IX* src = iq + ((size_t)(sd.x + r0) * IH + n) * ID + d;
                    x0 = load_cvt(src[0]);
                    x1 = load_cvt(src[1]);
                }
                *reinterpret_cast<uint32_t*>(smem + L::Q + n * L::QROW + d * 2) = M::pair(x0, x1);
            }
            q_s = cur.s;
            q_group = cur.group;
        }
        cp_async_wait<ST - 1>();
        __syncthreads();
        const int b0 = cur.chunk * SC_KEYS;
        // Warp w: keys 16w .. 16w + 15 against every row-head.
        const int n_tiles = (nr * IH + 7) / 8;
        float acc[SC_ROWS * IH / 8][4];
#pragma unroll
        for (int nt = 0; nt < SC_ROWS * IH / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[nt][e] = 0.f;
        const unsigned char* k0 = smem + L::K + buf * L::KBUF + (warp * 16 + g) * L::KROW;
        const unsigned char* k8 = k0 + 8 * L::KROW;
#pragma unroll
        for (int ks = 0; ks < ID / 16; ++ks) {
            const int dim = ks * 16 + c2;
            const uint32_t a[4] = {M::load2(k0 + dim * sizeof(IX)), M::load2(k8 + dim * sizeof(IX)),
                                   M::load2(k0 + (dim + 8) * sizeof(IX)), M::load2(k8 + (dim + 8) * sizeof(IX))};
#pragma unroll
            for (int nt = 0; nt < SC_ROWS * IH / 8; ++nt) {
                if (nt < n_tiles) {
                    const unsigned char* qr = smem + L::Q + (nt * 8 + g) * L::QROW;
                    M::mma(acc[nt], a, *reinterpret_cast<const uint32_t*>(qr + dim * 2),
                           *reinterpret_cast<const uint32_t*>(qr + (dim + 8) * 2));
                }
            }
        }
        // C fragment: keys g and g + 8, row-heads nt*8 + c2, +1. Row r = col / 4 spans lanes (lane & 3) in {0, 1}
        // or {2, 3}: sum relu over the 4 heads with one shuffle.
#pragma unroll
        for (int nt = 0; nt < SC_ROWS * IH / 8; ++nt) {
            if (nt < n_tiles) {
                float lo = fmaxf(acc[nt][0], 0.f) + fmaxf(acc[nt][1], 0.f);
                float hi = fmaxf(acc[nt][2], 0.f) + fmaxf(acc[nt][3], 0.f);
                lo += __shfl_xor_sync(0xffffffffu, lo, 1);
                hi += __shfl_xor_sync(0xffffffffu, hi, 1);
                const int r = nt * 2 + ((lane & 3) >> 1);
                if ((lane & 1) == 0 && r < nr) {
                    float* so = reinterpret_cast<float*>(smem + L::OUT) + r * SC_KEYS + warp * 16 + g;
                    so[0] = lo;
                    so[8] = hi;
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < nr * SC_KEYS; i += blockDim.x) {
            const int r = i / SC_KEYS, k = b0 + i % SC_KEYS;
            if (k < (sd.z + r0 + r + 1) / CR)
                scores[(size_t)(sd.x + r0 + r) * score_stride + k] = reinterpret_cast<const float*>(smem + L::OUT)[i];
        }
        __syncthreads();  // this item's key buffer, scores and the queries are free
    }
    cp_async_wait<0>();
}

#ifdef QSA_TIMING
// Phase timestamps of qsa_attend, CTA (split, kvh) of sequence 0: debugging only.
__device__ unsigned long long qsa_timing[NSPLIT * NKV][12];
#define QSA_STAMP(k)                                                                                    \
    if (threadIdx.x == 0 && blockIdx.z == 0) {                                                          \
        unsigned long long t_;                                                                          \
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                                          \
        qsa_timing[blockIdx.y * NSPLIT + blockIdx.x][k] = t_;                                           \
    }
#define QSA_CLK(v) unsigned long long v = clock64();
#define QSA_ACC(k, t0)                                                                                  \
    if (threadIdx.x == 0 && blockIdx.z == 0) qsa_timing[blockIdx.y * NSPLIT + blockIdx.x][k] += clock64() - (t0);
#else
#define QSA_STAMP(k)
#define QSA_CLK(v)
#define QSA_ACC(k, t0)
#endif

// Exclusive prefix sum of one int per thread over the CTA (any blockDim <= 1024).
__device__ __forceinline__ int cta_scan(int v, int* s_warp, int* total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = lane < nw ? s_warp[lane] : 0;
        int y = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int z = __shfl_up_sync(0xffffffffu, y, o);
            if (lane >= o) y += z;
        }
        s_warp[lane] = y - w;
        if (lane == 31) s_warp[32] = y;
    }
    __syncthreads();
    *total = s_warp[32];
    return s_warp[warp] + x - v;
}

// Attention over the union of the blocks that a sequence's rows selected.
// Every selected block is read once per (sequence, kv head); each token carries
// a mask of the rows that may attend to it (rows that selected its block, and
// the row whose open group it is in). All rows x 12 heads form the mma M
// dimension (at most ATT_ROWS rows, 7 tiles of 16). A sequence with more verify
// rows (draft depth 9-15, copy windows up to 31) runs as two or four
// pieces of at most ATT_ROWS rows (fwd_qsa_pieces): the qsa_attend_*_p2 / _p4
// entry points take descriptors in groups of 2 / 4, piece p of sequence
// p / PIECES, which reads that sequence's page-table row. Every
// row's keys are in the cache before attention (qsa_prep), so a piece needs
// nothing from the other.
constexpr int ATT_ROWS = 9;                       // verify rows per sequence and piece (draft depth <= 8)
constexpr int QROWS = ATT_ROWS * GROUP;           // query rows per kv head: Qwen3.8 9 * 12 = 108, Qwen4 9 * 8 = 72
constexpr int MT = (QROWS + 15) / 16;             // m-tiles: Qwen3.8 (108 + 15) / 16 = 7, Qwen4 (72 + 15) / 16 = 5 (80 >= 72)
constexpr int MG = 1;                             // CTA groups per (sequence, kv head); group g takes m-tiles g, g+MG, ...
constexpr int LMT = (MT + MG - 1) / MG;           // m-tiles per CTA: 7 / 5
// One warp per m-tile in the QK stage (warp < lmt), so a CTA's tiles fit its 8 warps (256 threads).
static_assert(LMT <= 8, "qsa_attend: one warp per m-tile of 16 query rows");
static_assert(dgx_shape::MAX_CTX / CR <= 0x7fffffff, "selected blocks are 32-bit ids, read back as int");

// The union of a CTA's row selections and open-group tail blocks, by a block bitmap built in the attend's ring while
// the ring is idle (after every warp has read its Q fragments, before the first batch's loads). The bitmap covers one
// million tokens whatever MAX_CTX is (the union test kernel runs positions past MAX_CTX), and only the words up to the
// highest block the rows touch are cleared and scanned. Each CTA keeps only its split's entries
// (block << MASK_BITS) | row mask, ranks u0 .. u1 - 1 in ascending block order, which it writes over the front of the
// selections. crates/kernels/src/qsa_union_ref.rs models every step (union_split_kernel).
constexpr int MASK_BITS = 10;
constexpr int UNION_MAP_WORDS = (1 << 20) / CR / 32;                  // 8192 words: the blocks of 1M tokens
constexpr int UNION_MAX = ATT_ROWS * TOPK + ATT_ROWS;                 // 4617: every selection and every open tail
constexpr int SPLIT_CAP = (UNION_MAX + NSPLIT - 1) / NSPLIT;          // 193: entries of one split at most
constexpr int UNION_RING_BYTES = (UNION_MAP_WORDS + 2 * SPLIT_CAP) * 4;  // bitmap, then the split's blocks and masks
static_assert(ATT_ROWS <= MASK_BITS, "a union entry's row mask holds every row");
static_assert(dgx_shape::MAX_CTX <= (1 << 20), "the union's bitmap covers MAX_CTX tokens");
static_assert((1 << 20) / CR < (1 << (32 - MASK_BITS)), "a union entry holds the block id in 22 bits");
// A split takes floor((s + 1) U / NSPLIT) - floor(s U / NSPLIT) <= ceil(U / NSPLIT) entries, and U <= UNION_MAX
// (at most TOPK live selections per row, at most one open tail per row).
static_assert(SPLIT_CAP * NSPLIT >= UNION_MAX, "a split's entries fit SPLIT_CAP");

// Stages the rows' selections: s_ids[r * TOPK + j] = sel[row0 + r][j], 16 bytes per load, all of a thread's loads
// in flight together. The caller syncs before the ids are read.
__device__ __forceinline__ void union_stage(unsigned* s_ids, const int* __restrict__ sel, int row0, int R) {
    const int tid = threadIdx.x;
    constexpr int PER = (ATT_ROWS * TOPK / 4 + 255) / 256;  // <= 5 loads per thread
    int4 v[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = tid + k * 256;
        if (i < R * (TOPK / 4)) v[k] = *reinterpret_cast<const int4*>(sel + (size_t)(row0 + i / (TOPK / 4)) * TOPK + (i % (TOPK / 4)) * 4);
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = tid + k * 256;
        if (i < R * (TOPK / 4)) *reinterpret_cast<int4*>(s_ids + i * 4) = v[k];
    }
}

// %globaltimer into clk[k] from thread 0 when clk is not null (the union test kernel's phase readings; the attend
// passes null and the stores compile out of nothing it uses).
__device__ __forceinline__ void union_stamp(unsigned long long* clk, int k) {
    if (clk && threadIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        clk[k] = t;
    }
}

// The union of rows pos0 .. pos0 + R - 1 (their live selections in s_ids, nsel_r[r] each, ascending, and every row's
// open tail block) and this split's share of it. Every thread of the CTA calls it (blockDim 256); the staged ids and
// nsel_r, tail_b, tail_n must be written before the call (the first barrier publishes them). `ring` is UNION_RING_BYTES
// of scratch that nobody else touches until the caller's next barrier: the bitmap, then the split's blocks and row masks.
// Writes entry u0 + i, (block << MASK_BITS) | mask, to s_out[i] for i < u1 - u0, where u0 = split U / NSPLIT and
// u1 = (split + 1) U / NSPLIT, and returns U. A row's bit is set when the row selected the block below its own tail
// block (a block at or past it is in the union for the rows whose tail is later). s_out may alias s_ids: the entries
// are written after the last read of the ids. The last read of `ring` is the entry write at the end; the caller syncs
// before it reads s_out or reuses the ring.
__device__ __forceinline__ int union_split(const unsigned* s_ids, unsigned* s_out, unsigned* ring, int* s_warp, int R,
                                           int pos0, int split, const int* nsel_r, const int* tail_b, const int* tail_n,
                                           int& u0, int& u1, unsigned long long* clk = nullptr) {
    unsigned* s_map = ring;
    int* s_blk = reinterpret_cast<int*>(ring + UNION_MAP_WORDS);
    unsigned* s_msk = ring + UNION_MAP_WORDS + SPLIT_CAP;
    const int tid = threadIdx.x;
    const int last_block = (pos0 + R - 1) / CR;  // highest block any row selects or holds open
    const int words = last_block / 32 + 1;
    __syncthreads();  // the ids and row constants are written, and every warp is done with what the ring held before
    union_stamp(clk, 1);
    for (int i = tid; i < words; i += blockDim.x) s_map[i] = 0u;
    for (int i = tid; i < SPLIT_CAP; i += blockDim.x) s_msk[i] = 0u;
    __syncthreads();
    for (int i = tid; i < R * TOPK; i += blockDim.x) {
        const int r = i / TOPK, j = i % TOPK;
        if (j < nsel_r[r]) {
            const unsigned b = s_ids[i];
            if (b <= (unsigned)last_block) atomicOr(&s_map[b >> 5], 1u << (b & 31));  // a selection names a block the rows have
        }
    }
    if (tid < R && tail_n[tid] > 0) atomicOr(&s_map[tail_b[tid] >> 5], 1u << (tail_b[tid] & 31));
    __syncthreads();
    // Thread tid owns words [w0, w1); ranks follow block order.
    const int wpt = (words + blockDim.x - 1) / blockDim.x;
    const int w0 = min(tid * wpt, words), w1 = min(w0 + wpt, words);
    int cnt = 0;
    for (int w = w0; w < w1; ++w) cnt += __popc(s_map[w]);
    int U;
    int r = cta_scan(cnt, s_warp, &U);
    u0 = split * U / NSPLIT;
    u1 = (split + 1) * U / NSPLIT;
    union_stamp(clk, 2);
    for (int w = w0; w < w1 && r < u1; ++w) {
        unsigned bits = s_map[w];
        while (bits) {
            const int bit = __ffs(bits) - 1;
            bits &= bits - 1;
            if (r >= u0 && r < u1) s_blk[r - u0] = w * 32 + bit;
            ++r;
        }
    }
    __syncthreads();
    const int n = u1 - u0;
    for (int p = tid; p < n * R; p += blockDim.x) {
        const int i = p / R, rr = p % R, b = s_blk[i];
        if (b < tail_b[rr]) {  // binary search the row's ascending selection
            const unsigned* sr = s_ids + rr * TOPK;
            int lo = 0, hi = nsel_r[rr];
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (sr[mid] < (unsigned)b) lo = mid + 1; else hi = mid;
            }
            if (lo < nsel_r[rr] && sr[lo] == (unsigned)b) atomicOr(&s_msk[i], 1u << rr);
        }
    }
    __syncthreads();  // the last read of the ids
    for (int i = tid; i < n; i += blockDim.x) s_out[i] = ((unsigned)s_blk[i] << MASK_BITS) | s_msk[i];
    return U;
}
constexpr int P_STRIDE = CHUNK + 8;               // 16-bit P row, padded against bank conflicts
constexpr int PART_ROW = HD / 2 + 2;              // floats per query row: O / l as 256 f16, then m, l

// Two versions of AttendSmem and attend() exist. Kernels whose MAX_CTX is at most 262144 (Qwen3.8's, and Qwen4's build
// for the default context) compile the one with 16-bit block ids, qsa_attend_u16.cuh, which is v1.6's code unchanged:
// their machine code stays the measured v1.6 code. Qwen4's build for longer contexts needs the 32-bit ids below. The
// 16-bit version goes once the 32-bit ids have been measured against it, for outputs and speed.
#if DGX_MODEL == DGX_MODEL_QWEN38 || defined(DGX_KERNELS_MAX_CTX)
#define DGX_QSA_U16_IDS 1
#else
#define DGX_QSA_U16_IDS 0
#endif
static_assert((DGX_QSA_U16_IDS == 1) == (dgx_shape::MAX_CTX <= 262144), "the 16-bit attend serves exactly the builds up to 262144 tokens");
#if DGX_QSA_U16_IDS
#include "qsa_attend_u16.cuh"
#else
template <typename KV> struct AttendSmem {
    static constexpr int BATCH = sizeof(KV) == 1 ? 192 : 96;  // union blocks staged per batch
    static constexpr int ROWB = 2 * HD * (int)sizeof(KV) + 16;  // K | V of one token, padded
    static constexpr int STAGES = sizeof(KV) == 1 ? 3 : 2;
    static constexpr int STAGE = CHUNK * ROWB;
    static constexpr int RING = 0;
    static constexpr int P = RING + STAGES * STAGE;            // 16-bit [LMT * 16][P_STRIDE]
    static constexpr int ALPHA = P + LMT * 16 * P_STRIDE * 2;   // f32 [LMT * 16]
    // u32 [ATT_ROWS][TOPK]: the selected block ids (union_stage), then from its front this split's union entries
    // (union_split). 16-byte aligned.
    static constexpr int SEL = ALPHA + LMT * 16 * 4;
    static constexpr int UBLK = SEL + ATT_ROWS * TOPK * 4;      // i32 [BATCH] union blocks of this batch
    static constexpr int OFF = UBLK + BATCH * 4;                // i64 [BATCH * CR] token offsets
    static constexpr int TMASK = OFF + BATCH * CR * 8;          // u16 [BATCH * CR] row masks, chunk order
    static constexpr int TM = TMASK + BATCH * CR * 2;           // u16 [BATCH * CR] row masks, block order
    static constexpr int KEY = TM + BATCH * CR * 2;             // u32 [BATCH] sort keys (row mask, block)
    static constexpr int ORDER = KEY + BATCH * 4;               // i32 [BATCH] block of each sorted position
    static constexpr int CMASK = ORDER + BATCH * 4;             // u32 [BATCH * CR / CHUNK] rows present per chunk
    static constexpr int PAGE_ = CMASK + BATCH * CR / CHUNK * 4; // i32 [BATCH] physical page of each block
    static constexpr int ROWS = PAGE_ + BATCH * 4;             // i32 [3][ATT_ROWS] per-row constants
    static constexpr int WARP = ROWS + 3 * ATT_ROWS * 4;        // i32 [33] scan scratch
    static constexpr int BYTES = WARP + 33 * 4 + 12;
    static_assert(QROWS * HD * 2 <= ALPHA, "Q staging aliases the ring and P");
    static_assert(STAGES * STAGE >= UNION_RING_BYTES, "union_split's bitmap and split tables live in the ring, idle between the Q fragment loads and the first batch");
    static_assert(SEL % 16 == 0, "the selections are staged with 16-byte stores");
};

// PIECES: descriptors per sequence (1, or 2 or 4 after fwd_qsa_pieces).
// GS (rc48-l64w, the *_gs entry points): grid (NSPLIT, 2, G) with any 1 <= G <= nz, and nz (= MG x descriptors)
// passed: CTA z runs z, z + G, ... < nz in turn (grid-stride), so the speculative round's few-row forwards stop
// launching 48 CTAs per configured lane. Without GS: z = blockIdx.z once, as before.
template <typename KV, int PIECES, bool GS = false>
__device__ void attend(const __nv_bfloat16* q, const __nv_bfloat16* proj, int stride, const int4* seqs,
                       const int* table, int table_width, const KV* kv, const int* sel, const int* n_sel,
                       float k_scale, float v_scale, float* part, __nv_bfloat16* out, int nz = 0) {
    using L = AttendSmem<KV>;
    using M = Mma<KV>;
    constexpr int STAGES = L::STAGES;
    constexpr int VEC_PER_TOK = 2 * HD * (int)sizeof(KV) / 16;
    constexpr int VPT = CHUNK * VEC_PER_TOK / HD;  // 16-byte copies per thread per stage (blockDim = 256)
    extern __shared__ __align__(16) unsigned char smem[];
    uint16_t* s_p = reinterpret_cast<uint16_t*>(smem + L::P);
    float* s_alpha = reinterpret_cast<float*>(smem + L::ALPHA);
    unsigned* s_sel = reinterpret_cast<unsigned*>(smem + L::SEL);  // selected ids, then this split's union entries
    int* s_ublk = reinterpret_cast<int*>(smem + L::UBLK);
    long long* s_off = reinterpret_cast<long long*>(smem + L::OFF);
    uint16_t* s_tmask = reinterpret_cast<uint16_t*>(smem + L::TMASK);
    uint16_t* s_tm = reinterpret_cast<uint16_t*>(smem + L::TM);
    unsigned* s_key = reinterpret_cast<unsigned*>(smem + L::KEY);
    int* s_order = reinterpret_cast<int*>(smem + L::ORDER);
    unsigned* s_cmask = reinterpret_cast<unsigned*>(smem + L::CMASK);
    int* s_warp = reinterpret_cast<int*>(smem + L::WARP);
    int* s_rows = reinterpret_cast<int*>(smem + L::ROWS);
    int* s_page = reinterpret_cast<int*>(smem + L::PAGE_);

    const int split = blockIdx.x, kvh = blockIdx.y, z0 = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c2 = (lane & 3) * 2;  // mma fragment row and column pair
    QSA_STAMP(0);
    // Everything a kernel of the same graph may write is read after the PDL wait:
    // the descriptors (the speculative round writes them on the device), q
    // (qsa_prep) and sel / n_sel (qsa_select_topk).
    pdl_wait();
    pdl_launch_dependents();
    auto one = [&](const int zz) {
    const int piece = zz / MG, seq = piece / PIECES, mg = zz % MG;
    const int4 sd = ld_desc(seqs + piece);
    const int R = min(sd.y, ATT_ROWS), pos0 = sd.z, row0 = sd.x;
    const int QR = R * GROUP, mtiles = (QR + 15) / 16;
    const int lmt = mtiles > mg ? (mtiles - mg + MG - 1) / MG : 0;  // this CTA's m-tiles: mg + MG * j, j < lmt
    if (lmt == 0) return;
    const float scale = 0.0625f * k_scale * 1.4426950408889634f;  // 256^-0.5, K dequant, log2(e)
    // Stage this kv head's Q rows (12 consecutive heads per row) in the idle ring, coalesced.
    __nv_bfloat16* s_qst = reinterpret_cast<__nv_bfloat16*>(smem + L::RING);  // [QR][HD]
    for (int i = tid; i < QR * (HD / 8); i += blockDim.x) {
        const int qr = i / (HD / 8), c = i % (HD / 8);
        const size_t src = ((size_t)(row0 + qr / GROUP) * NQ + kvh * GROUP + qr % GROUP) * HD;
        cp_async16(s_qst + qr * HD + c * 8, reinterpret_cast<const uint4*>(q + src) + c, true);
    }
    cp_async_commit();

    // Per-row constants: selection count, open-group block and its token count.
    int* nsel_r = s_rows;
    int* tail_b = s_rows + ATT_ROWS;
    int* tail_n = s_rows + 2 * ATT_ROWS;
    if (tid < ATT_ROWS) {
        const int pos = pos0 + tid;
        nsel_r[tid] = tid < R ? n_sel[row0 + tid] : 0;
        tail_b[tid] = tid < R ? (pos + 1) / CR : -1;
        tail_n[tid] = tid < R ? (pos + 1) % CR : 0;
    }
    union_stage(s_sel, sel, row0, R);
    cp_async_wait<0>();
    __syncthreads();

    // Q fragments: warp w < lmt owns query rows 16 mt .. 16 mt + 15 of m-tile mt = mg + MG w
    // (row = qr / 12, head = qr % 12).
    const int my_mt = mg + MG * warp;
    uint32_t qa[16][4];
#pragma unroll
    for (int ks = 0; ks < 16; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int qr = my_mt * 16 + g + (r & 1) * 8;
            float2 f = make_float2(0.f, 0.f);
            if (warp < lmt && qr < QR)
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_qst + qr * HD + ks * 16 + c2 + (r >> 1) * 8));
            qa[ks][r] = M::pair(f.x, f.y);
        }

    QSA_STAMP(1);
    // Union of the rows' selections and open-group tail blocks; this split's entries u0 .. u1 - 1, (block << MASK_BITS)
    // | row mask, land at the front of s_sel. Ring hand-off: the ring holds the Q staging until the qa loads above,
    // union_split's first barrier ends those reads, and union_split's entry writes are the ring's last union use. The
    // batch loop's first __syncthreads orders them before the first issue() writes the ring.
    int u0, u1;
    union_split(s_sel, s_sel, reinterpret_cast<unsigned*>(smem + L::RING), s_warp, R, pos0, split, nsel_r, tail_b, tail_n, u0, u1);
    QSA_STAMP(2);

    // Online softmax state of rows g and g + 8 of this warp's m-tile, and the P V accumulators.
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};
    float acc[LMT][4][4];
#pragma unroll
    for (int mt = 0; mt < LMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.f;

    for (int ub = u0; ub < u1; ub += L::BATCH) {
        const int nu = min(L::BATCH, u1 - ub), n_tok = nu * CR;
        __syncthreads();  // the previous batch is done with the staging arrays and the ring (first batch: the union is written and the ring is free)
        const int* tbl = table + (size_t)seq * table_width;
        // Row masks per token, then blocks sorted by (row mask, block), so a chunk
        // mostly holds blocks of the same rows and the other rows' tiles skip it.
        // (A) block, page and selecting rows of each union entry; (C) token masks
        // add the rows' open-group tails; (D) rank sort, two threads per key;
        // (E) token offsets in sorted order.
        for (int i = tid; i < nu; i += blockDim.x) {
            const unsigned e = s_sel[ub - u0 + i];
            const int b = (int)(e >> MASK_BITS);
            s_ublk[i] = b;
            s_page[i] = tbl[b / CK_PER_PAGE];
            s_key[i] = e & ((1u << MASK_BITS) - 1u);
        }
        __syncthreads();
        for (int i = tid; i < nu; i += blockDim.x) {
            const int b = s_ublk[i];
            const unsigned sm = s_key[i];
            unsigned bm = 0;
#pragma unroll
            for (int o = 0; o < CR; ++o) {
                unsigned tm = sm;
                for (int r = 0; r < R; ++r) tm |= (unsigned)(b == tail_b[r] && o < tail_n[r]) << r;
                s_tm[i * CR + o] = (uint16_t)tm;
                bm |= tm;
            }
            s_key[i] = (bm << 16) | (unsigned)i;  // s_ublk is ascending, so i orders like the block
        }
        __syncthreads();
        for (int i0 = 0; i0 < nu; i0 += blockDim.x / 2) {  // uniform trip count: the shuffle needs every lane
            const int i = i0 + (tid >> 1), h = tid & 1;
            const unsigned key = i < nu ? s_key[i] : 0u;
            int rank = 0;
            if (i < nu)
                for (int j = h; j < nu; j += 2) rank += s_key[j] < key;
            rank += __shfl_xor_sync(0xffffffffu, rank, 1);
            if (i < nu && h == 0) s_order[rank] = i;
        }
        __syncthreads();
        for (int i = tid; i < n_tok; i += blockDim.x) {
            const int bi = s_order[i / CR], o = i % CR, tok = s_ublk[bi] * CR + o;
            s_tmask[i] = s_tm[bi * CR + o];
            s_off[i] = (((long long)s_page[bi] * NKV + kvh) * PAGE + tok % PAGE) * (2 * HD);
        }
        __syncthreads();
        for (int c = tid; c * CHUNK < n_tok; c += blockDim.x) {
            unsigned cm = 0;
            for (int t = c * CHUNK; t < min(n_tok, (c + 1) * CHUNK); ++t) cm |= s_tmask[t];
            s_cmask[c] = cm;
        }
        __syncthreads();

        auto issue = [&](int chunk) {
            if (chunk * CHUNK < n_tok) {
                unsigned char* st = smem + L::RING + (chunk % STAGES) * L::STAGE;
#pragma unroll
                for (int j = 0; j < VPT; ++j) {
                    const int v = tid + j * HD, t = v / VEC_PER_TOK, cv = v % VEC_PER_TOK;
                    const int slot = chunk * CHUNK + t;
                    // A token no row uses (s_tmask 0: the open block's slots past every row's tail) is zero-filled,
                    // not loaded. Its P is 0, but P x V is an mma, and 0 x a stale NaN/Inf in a reused page is NaN
                    // (the stale-tail case).
                    const bool ok = slot < n_tok && s_tmask[slot] != 0;
                    cp_async16(st + t * L::ROWB + cv * 16, reinterpret_cast<const uint4*>(kv + (ok ? s_off[slot] : 0)) + cv, ok);
                }
            }
            cp_async_commit();
        };
        const int n_chunks = (n_tok + CHUNK - 1) / CHUNK;
        QSA_STAMP(3);
#pragma unroll
        for (int c = 0; c < STAGES - 1; ++c) issue(c);

        for (int c = 0; c < n_chunks; ++c) {
            QSA_CLK(tw0);
            cp_async_wait<STAGES - 2>();
            QSA_ACC(6, tw0);
            __syncthreads();  // chunk c landed; every warp is done with chunk c - 1
            QSA_ACC(7, tw0);
            issue(c + STAGES - 1);
            QSA_CLK(tq0);
            const unsigned char* st = smem + L::RING + (c % STAGES) * L::STAGE;
            const unsigned cmask = s_cmask[c];
            // Rows of local m-tile j: query rows 16 (mg + MG j) .. + 15 cover rows qr / 12.
            auto active = [&](int j) {
                const int q0 = (mg + MG * j) * 16, r_lo = q0 / GROUP, r_hi = (q0 + 15) / GROUP;
                return (cmask >> r_lo) & ((2u << (r_hi - r_lo)) - 1u);
            };
            if (warp < lmt && active(warp)) {
                // S = Q K^T for this warp's 16 query rows and the chunk's 32 tokens.
                float sc[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
                // k-step outer, token tile inner: four independent accumulator chains in flight.
                const unsigned char* kr = st + g * L::ROWB;
#pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    const int dim = ks * 16 + c2;
                    uint32_t b0[4], b1[4];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        b0[nt] = M::load2(kr + nt * 8 * L::ROWB + dim * sizeof(KV));
                        b1[nt] = M::load2(kr + nt * 8 * L::ROWB + (dim + 8) * sizeof(KV));
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) M::mma(sc[nt], qa[ks], b0[nt], b1[nt]);
                }
                // Masked online softmax over rows g (h2 = 0) and g + 8 (h2 = 1).
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const int lr = warp * 16 + g + h2 * 8;  // local row in s_p / s_alpha
                    const int qr = my_mt * 16 + g + h2 * 8;
                    const int r = qr / GROUP;
                    float v[8];
                    float mx = -INFINITY;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int slot = c * CHUNK + nt * 8 + c2 + e;
                            const bool ok = qr < QR && slot < n_tok && ((s_tmask[slot] >> r) & 1);
                            v[nt * 2 + e] = ok ? sc[nt][h2 * 2 + e] * scale : -INFINITY;
                            mx = fmaxf(mx, v[nt * 2 + e]);
                        }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const float m_new = fmaxf(m_run[h2], mx);
                    const float alpha = m_new == -INFINITY ? 1.f : exp2f(m_run[h2] - m_new);
                    float sum = 0.f;
                    uint16_t* pr = s_p + lr * P_STRIDE;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float p0 = v[nt * 2] == -INFINITY ? 0.f : exp2f(v[nt * 2] - m_new);
                        const float p1 = v[nt * 2 + 1] == -INFINITY ? 0.f : exp2f(v[nt * 2 + 1] - m_new);
                        sum += p0 + p1;
                        *reinterpret_cast<uint32_t*>(pr + nt * 8 + c2) = M::pair(p0, p1);
                    }
                    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                    m_run[h2] = m_new;
                    l_run[h2] = l_run[h2] * alpha + sum;
                    if ((lane & 3) == 0) s_alpha[lr] = alpha;
                }
            }
            QSA_ACC(8, tq0);
            __syncthreads();
            QSA_ACC(9, tq0);
            QSA_CLK(tp0);
            // O = alpha O + P V: warp w owns head dims 32w .. 32w + 31 for every query row.
#pragma unroll
            for (int mt = 0; mt < LMT; ++mt) {
                if (mt < lmt && active(mt)) {
                    const float a_lo = s_alpha[mt * 16 + g], a_hi = s_alpha[mt * 16 + g + 8];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        acc[mt][nt][0] *= a_lo;
                        acc[mt][nt][1] *= a_lo;
                        acc[mt][nt][2] *= a_hi;
                        acc[mt][nt][3] *= a_hi;
                    }
                }
            }
#pragma unroll
            for (int kt = 0; kt < CHUNK / 16; ++kt) {
                const int t = kt * 16 + c2;
                uint32_t vb[4][2];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dim = HD + warp * 32 + nt * 8 + g;
                    const unsigned char* v0 = st + t * L::ROWB + dim * sizeof(KV);
                    vb[nt][0] = M::gather2(v0, v0 + L::ROWB);
                    vb[nt][1] = M::gather2(v0 + 8 * L::ROWB, v0 + 9 * L::ROWB);
                }
#pragma unroll
                for (int mt = 0; mt < LMT; ++mt) {
                    if (mt < lmt && active(mt)) {
                        const uint16_t* p0 = s_p + (mt * 16 + g) * P_STRIDE + t;
                        const uint16_t* p8 = p0 + 8 * P_STRIDE;
                        const uint32_t pa[4] = {*reinterpret_cast<const uint32_t*>(p0), *reinterpret_cast<const uint32_t*>(p8),
                                                *reinterpret_cast<const uint32_t*>(p0 + 8), *reinterpret_cast<const uint32_t*>(p8 + 8)};
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) M::mma(acc[mt][nt], pa, vb[nt][0], vb[nt][1]);
                    }
                }
            }
            QSA_ACC(10, tp0);
        }
        cp_async_wait<0>();
    }
    QSA_STAMP(4);

    // Partial results: part[piece][kvh][split][qr] = {O / l as 256 f16, m, l}.
    float* s_lrow = s_alpha;  // l of each local query row, from the QK warps
    __syncthreads();
    if (warp < lmt && (lane & 3) == 0) {
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) s_lrow[warp * 16 + g + h2 * 8] = l_run[h2];
    }
    __syncthreads();
    float* pp = part + (((size_t)piece * NKV + kvh) * NSPLIT + split) * QROWS * PART_ROW;
#pragma unroll
    for (int mt = 0; mt < LMT; ++mt) {
        if (mt < lmt) {
            const float l_lo = s_lrow[mt * 16 + g], l_hi = s_lrow[mt * 16 + g + 8];
            const float i_lo = l_lo > 0.f ? 1.f / l_lo : 0.f, i_hi = l_hi > 0.f ? 1.f / l_hi : 0.f;
            const int r_lo = (mg + MG * mt) * 16 + g, r_hi = r_lo + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dim = warp * 32 + nt * 8 + c2;
                if (r_lo < QR)
                    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(pp + r_lo * PART_ROW) + dim) =
                        __floats2half2_rn(acc[mt][nt][0] * i_lo, acc[mt][nt][1] * i_lo);
                if (r_hi < QR)
                    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(pp + r_hi * PART_ROW) + dim) =
                        __floats2half2_rn(acc[mt][nt][2] * i_hi, acc[mt][nt][3] * i_hi);
            }
        }
    }
    if (warp < lmt && (lane & 3) == 0) {
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
            const int qr = my_mt * 16 + g + h2 * 8;
            if (qr < QR) {
                pp[qr * PART_ROW + HD / 2] = m_run[h2];
                pp[qr * PART_ROW + HD / 2 + 1] = l_run[h2];
            }
        }
    }
    QSA_STAMP(5);
    };
    if constexpr (GS && sizeof(KV) == 2) {
        // The BF16 KV path strides over all nz descriptors without gs_live's list (one() returns at once for an
        // idle one). gs_live's static shared arrays on top of AttendSmem<bf16>::BYTES exceed the per-block opt-in
        // limit on Qwen3.8. BF16 KV is not a serving path; the FP8 instantiation below is unchanged.
        for (int k = z0; k < nz; k += gridDim.z) {
            one(k);
            __syncthreads();
        }
    } else if constexpr (GS) {
        // rc48-l64iq: only the live descriptors (lmt > 0 in one()), listed in parallel; above GS_CAP live, all nz.
        int n_live;
        const int* list = gs_live(nz, [&](const int zz) {
            const int4 sd = ld_desc(seqs + zz / MG);
            const int QR = min(sd.y, ATT_ROWS) * GROUP;
            return (QR + 15) / 16 > zz % MG;
        }, n_live);
        const bool listed = n_live <= GS_CAP;
        const int n_iter = listed ? n_live : nz;
        for (int k = z0; k < n_iter; k += gridDim.z) {
            one(listed ? list[k] : k);
            // The next descriptor's staging overwrites shared memory this one may still be reading.
            __syncthreads();
        }
    } else {
        one(z0);
    }
}
#endif  // DGX_QSA_U16_IDS

// Merge the NSPLIT partial results of every query row of every sequence, in
// split order: with c_j = 2^(m_j - max m) l_j, o = bf16(sum_j c_j o_j * v_scale / sum_j c_j),
// times sigmoid(gate). Grid (QROWS, 2, n_seq) x 256: thread = head dim.
// GS (rc48-l64w, qsa_attend_merge_gs): grid (QROWS, 2, G), 1 <= G <= nz, CTA z merges z, z + G, ... < nz.
template <bool GS = false>
__device__ void attend_merge(const float* part, const __nv_bfloat16* proj, int stride, const int4* seqs,
                             float v_scale, __nv_bfloat16* out, int nz = 0) {
    __shared__ float s_c[NSPLIT];
    __shared__ float s_inv;
    const int qr = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    // After the PDL wait: the descriptors (the speculative round writes them on the
    // device), the gate (qsa_in) and qsa_attend's partial results.
    pdl_wait();
    pdl_launch_dependents();
    // rc48-l64iq: with GS, iterate over the sequences with a live row qr only, listed in parallel (above GS_CAP: all).
    const int* list = nullptr;
    int n_iter = nz;
    bool listed = false;
    if constexpr (GS) {
        int n_live;
        list = gs_live(nz, [&](const int s) { return qr < min(ld_desc(seqs + s).y, ATT_ROWS) * GROUP; }, n_live);
        listed = n_live <= GS_CAP;
        n_iter = listed ? n_live : nz;
    }
    for (int it = blockIdx.z; !GS || it < n_iter; it += gridDim.z) {
    const int seq = GS && listed ? list[it] : it;
    const int4 sd = ld_desc(seqs + seq);
    const bool live = qr < min(sd.y, ATT_ROWS) * GROUP;
    const int row = sd.x + qr / GROUP, head = kvh * GROUP + qr % GROUP;
    if (!live) {
        if (GS) continue;
        return;
    }
    uint16_t gb;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(gb) : "l"(proj + (size_t)row * stride + 2 * head * HD + HD + d) : "memory");
    const float gt = __uint_as_float((uint32_t)gb << 16);
    const float* pb = part + (((size_t)seq * NKV + kvh) * NSPLIT * QROWS + qr) * PART_ROW;
    if (d < 32) {
        const float m = d < NSPLIT ? __ldcg(pb + (size_t)d * QROWS * PART_ROW + HD / 2) : -INFINITY;
        const float l = d < NSPLIT ? __ldcg(pb + (size_t)d * QROWS * PART_ROW + HD / 2 + 1) : 0.f;
        float Mx = m;
#pragma unroll
        for (int o = 16; o; o >>= 1) Mx = fmaxf(Mx, __shfl_xor_sync(0xffffffffu, Mx, o));
        const float c = m == -INFINITY ? 0.f : exp2f(m - Mx) * l;
        if (d < NSPLIT) s_c[d] = c;
        // Sum of c_j in split order.
        float cj[NSPLIT];
#pragma unroll
        for (int j = 0; j < NSPLIT; ++j) cj[j] = __shfl_sync(0xffffffffu, c, j);
        float Ls = 0.f;
#pragma unroll
        for (int j = 0; j < NSPLIT; ++j) Ls += cj[j];
        if (d == 0) s_inv = Ls > 0.f ? v_scale / Ls : 0.f;
    }
    __syncthreads();
    float x[NSPLIT];
#pragma unroll
    for (int j = 0; j < NSPLIT; ++j)
        x[j] = __half2float(__ldcg(reinterpret_cast<const __half*>(pb + (size_t)j * QROWS * PART_ROW) + d));
    float O = 0.f;
#pragma unroll
    for (int j = 0; j < NSPLIT; ++j) O += x[j] * s_c[j];
    const float o = bf16r(O * s_inv);
    out[((size_t)row * NQ + head) * HD + d] = __float2bfloat16(o / (1.f + expf(-gt)));
    if (!GS) break;
    // s_c and s_inv are rewritten for the next descriptor.
    __syncthreads();
    }
}

}  // namespace qsa

// ---------------------------------------------------------------- top-k

// Exclusive prefix sum of one int per thread over a 1024-thread block; the
// block total goes to *total.
__device__ __forceinline__ int block_scan(int v, int* s_warp, int* total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = s_warp[lane];
        int y = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int z = __shfl_up_sync(0xffffffffu, y, o);
            if (lane >= o) y += z;
        }
        s_warp[lane] = y - w;
        if (lane == 31) s_warp[32] = y;
    }
    __syncthreads();
    *total = s_warp[32];
    return s_warp[warp] + x - v;
}

// Top-512 blocks per row by one cluster of TK_PARTS CTAs. Scores are
// non-negative floats, so their bit patterns order like the values. CTA p owns
// the contiguous slice [p * vis / TK_PARTS, (p + 1) * vis / TK_PARTS), each
// thread a contiguous run of it, held in registers.
//   1. A cluster-wide histogram of bits 20..30 (2048 bins, summed in global
//      memory) finds the bin holding the 512th largest score.
//   2. Every CTA appends its scores in that bin to the row's candidate list;
//      after one cluster barrier each CTA reads the list from L2 and finds the
//      exact threshold (bits 10..19, then 0..9) in its own shared-memory
//      histograms, without further cluster synchronisation. (More than TK_CAND candidates: the
//      cluster histograms those passes instead.)
//   3. Every block above the threshold and the lowest-index blocks equal to it
//      are written in ascending block order, using the lower CTAs' counts.
// Rows with fewer than TK_SMALL visible blocks run on CTA 0 alone.
constexpr int TK_PARTS = 8;
constexpr int TK_THREADS = 256;
constexpr int TK_RUN = dgx_shape::MAX_CTX / qsa::CR / TK_PARTS / TK_THREADS;  // most scores per thread: 32 at MAX_CTX 262144, 128 at 1048576
constexpr int TK_CAND = 8192;                           // boundary-bin candidates kept per row
constexpr int TK_SMALL = TK_THREADS * TK_RUN;           // fewer visible blocks (8192, or 32768 at 1M): one CTA
// Per-row scratch: histograms (2048 + 1024 + 1024), per-CTA counts, candidate count, candidates.
constexpr int TK_SCRATCH = 4096 + 2 * TK_PARTS + 1 + TK_CAND;

__device__ __forceinline__ void cluster_barrier() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Finds the bin of the k-th largest count from the top, over nbins bins in hist (any
// address space through the loader). Returns {bin, rank of the k-th within the bin}.
template <typename Load>
__device__ __forceinline__ int2 find_bin(int nbins, int k, Load load, int* s_warp, int2* s_out) {
    const int tid = threadIdx.x, bpt = nbins / TK_THREADS;
    int v[8], mine = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = e < bpt ? load(nbins - 1 - (tid * bpt + e)) : 0;
        mine += v[e];
    }
    int tot;
    int before = qsa::cta_scan(mine, s_warp, &tot);  // counts in bins above this thread's
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < bpt) {
            if (before < k && before + v[e] >= k) *s_out = make_int2(nbins - 1 - (tid * bpt + e), k - before);
            before += v[e];
        }
    }
    __syncthreads();
    const int2 r = *s_out;
    __syncthreads();
    return r;
}

// scratch: [rows][TK_SCRATCH] ints, zero before the first launch; every launch leaves it zeroed.
extern "C" __global__ void __cluster_dims__(TK_PARTS, 1, 1) __launch_bounds__(TK_THREADS)
qsa_select_topk(const float* scores, int score_stride, const int4* seqs, int n_seq, int* sel, int* n_sel,
                int* scratch) {
    using namespace qsa;
    __shared__ int s_hist[2048];
    __shared__ int s_warp[33];
    __shared__ int2 s_bin;
    const int part = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    pdl_wait();
    pdl_launch_dependents();
    int4 sd;
    if (find_seq(seqs, n_seq, row, sd) < 0) return;  // uniform over the cluster
    const int pos = sd.z + row - sd.x;
    const int vis = (pos + 1) / CR;
    int* out = sel + (size_t)row * TOPK;
    if (vis <= TOPK) {
        if (part == 0) {
            for (int i = tid; i < vis; i += blockDim.x) out[i] = i;
            if (tid == 0) n_sel[row] = vis;
        }
        return;
    }
    const bool multi = vis >= TK_SMALL;
    if (!multi && part != 0) return;
    const int parts = multi ? TK_PARTS : 1;
    int* g_hist = scratch + (size_t)row * TK_SCRATCH;  // [2048] bits 20..30, [1024] 10..19, [1024] 0..9
    int* g_tot = g_hist + 4096;                        // [TK_PARTS][2]
    int* g_ncand = g_tot + 2 * TK_PARTS;
    unsigned* g_cand = reinterpret_cast<unsigned*>(g_ncand + 1);
    const unsigned* sc = reinterpret_cast<const unsigned*>(scores + (size_t)row * score_stride);
    const int s_lo = part * vis / parts, s_hi = (part + 1) * vis / parts;
    const int run = (s_hi - s_lo + TK_THREADS - 1) / TK_THREADS;
    const int lo = min(s_lo + tid * run, s_hi), hi = min(lo + run, s_hi);
    unsigned u[TK_RUN];
#pragma unroll
    for (int j = 0; j < TK_RUN; ++j) u[j] = lo + j < hi ? sc[lo + j] : 0u;

    // Histogram of the scores matching (mask, prefix) on bits [shift, shift + log2 nbins), summed over the
    // cluster in gh when multi; returns {bin, rank within it} of the k-th largest.
    auto radix = [&](unsigned mask, unsigned prefix, int shift, int nbins, int k, int* gh) {
        for (int i = tid; i < nbins; i += blockDim.x) s_hist[i] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < TK_RUN; ++j)
            if (lo + j < hi && (u[j] & mask) == prefix) atomicAdd(&s_hist[(u[j] >> shift) & (nbins - 1)], 1);
        __syncthreads();
        if (multi) {
            for (int i = tid; i < nbins; i += blockDim.x)
                if (s_hist[i]) atomicAdd(&gh[i], s_hist[i]);
            __threadfence();
            cluster_barrier();
            return find_bin(nbins, k, [&](int b) { return __ldcg(&gh[b]); }, s_warp, &s_bin);
        }
        return find_bin(nbins, k, [&](int b) { return s_hist[b]; }, s_warp, &s_bin);
    };

    int k = TOPK;  // rank of the threshold among the scores still matching prefix, from the top
    const int2 b0 = radix(0u, 0u, 20, 2048, k, g_hist);
    unsigned prefix = (unsigned)b0.x << 20, mask = 0x7ffu << 20;
    k = b0.y;
    const int n_cand = multi ? __ldcg(&g_hist[b0.x]) : s_hist[b0.x];
    if (n_cand <= TK_CAND) {
        // Gather the boundary bin's scores in the row's candidate list (L2) and
        // finish there; shared memory stays small so the next kernel's CTAs fit
        // beside this one under PDL.
#pragma unroll
        for (int j = 0; j < TK_RUN; ++j) {
            if (lo + j < hi && (u[j] & mask) == prefix) {
                const int at = atomicAdd(g_ncand, 1);
                __stcg(&g_cand[at], u[j]);
            }
        }
        __threadfence();
        if (multi) cluster_barrier();
        else __syncthreads();
#pragma unroll 1
        for (int pass = 1; pass < 3; ++pass) {
            const int shift = pass == 1 ? 10 : 0;
            for (int i = tid; i < 1024; i += blockDim.x) s_hist[i] = 0;
            __syncthreads();
            for (int i0 = tid; i0 < n_cand; i0 += 4 * TK_THREADS) {
                unsigned c[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) c[e] = i0 + e * TK_THREADS < n_cand ? __ldcg(&g_cand[i0 + e * TK_THREADS]) : ~0u;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    if (c[e] != ~0u && (c[e] & mask) == prefix) atomicAdd(&s_hist[(c[e] >> shift) & 1023], 1);
            }
            __syncthreads();
            const int2 bb = find_bin(1024, k, [&](int b) { return s_hist[b]; }, s_warp, &s_bin);
            prefix |= (unsigned)bb.x << shift;
            mask |= 1023u << shift;
            k = bb.y;
        }
    } else {
        const int2 b1 = radix(mask, prefix, 10, 1024, k, g_hist + 2048);
        prefix |= (unsigned)b1.x << 10;
        mask |= 1023u << 10;
        const int2 b2 = radix(mask, prefix, 0, 1024, b1.y, g_hist + 3072);
        prefix |= (unsigned)b2.x;
        k = b2.y;
    }
    // Ordered output. Counts of larger and equal scores before this thread's run:
    // within the CTA by a scan, across CTAs from the lower ranks' totals.
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < TK_RUN; ++j) {
        gt += lo + j < hi && u[j] > prefix;
        eq += lo + j < hi && u[j] == prefix;
    }
    int gt_tot, eq_tot;
    int gt_before = cta_scan(gt, s_warp, &gt_tot);
    int eq_before = cta_scan(eq, s_warp, &eq_tot);
    if (multi) {
        if (tid == 0) {
            __stcg(&g_tot[part * 2], gt_tot);
            __stcg(&g_tot[part * 2 + 1], eq_tot);
        }
        __threadfence();
        cluster_barrier();
    }
    for (int r = 0; r < part; ++r) {
        gt_before += __ldcg(&g_tot[r * 2]);
        eq_before += __ldcg(&g_tot[r * 2 + 1]);
    }
    int at = gt_before + min(eq_before, k);
#pragma unroll
    for (int j = 0; j < TK_RUN; ++j) {
        if (lo + j < hi) {
            bool take = u[j] > prefix;
            if (u[j] == prefix) take = eq_before++ < k;
            if (take) out[at++] = lo + j;
        }
    }
    if (part == 0 && tid == 0) n_sel[row] = TOPK;
    if (!multi) {
        __syncthreads();  // every thread has read the candidates
        if (tid == 0) *g_ncand = 0;
        return;
    }
    cluster_barrier();  // every CTA has read the histograms, candidates and counts
    // Leave the row's histograms and candidate count zeroed for the next launch, 1/8 per CTA.
    for (int i = part * TK_THREADS + tid; i < 4096; i += TK_PARTS * TK_THREADS) g_hist[i] = 0;
    if (part == 0 && tid == 0) *g_ncand = 0;
}

// ---------------------------------------------------------------- exports

#define QSA_PREP(NAME, KV, IX)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
    NAME(const __nv_bfloat16* proj, int stride, const int4* seqs, int n_seq, const int* table, int table_width,     \
         const __nv_bfloat16* cos_sin, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,                   \
         const __nv_bfloat16* iq_norm, const __nv_bfloat16* ik_norm, float k_scale, float v_scale,                  \
         __nv_bfloat16* q_out, IX* iq_out, KV* kv, IX* ck, __nv_bfloat16* ring) {                                    \
        qsa::prep<KV, IX>(proj, stride, seqs, n_seq, table, table_width, cos_sin, q_norm, k_norm, iq_norm, ik_norm, \
                          k_scale, v_scale, q_out, iq_out, kv, ck, ring);                                           \
    }
QSA_PREP(qsa_prep_kv8_ix8, __nv_fp8_e4m3, __nv_fp8_e4m3)
QSA_PREP(qsa_prep_kv8_ix16, __nv_fp8_e4m3, __nv_bfloat16)
QSA_PREP(qsa_prep_kv16_ix8, __nv_bfloat16, __nv_fp8_e4m3)
QSA_PREP(qsa_prep_kv16_ix16, __nv_bfloat16, __nv_bfloat16)

#define QSA_SCORE(NAME, IX)                                                                                     \
    extern "C" __global__ void __launch_bounds__(256)                                                           \
    NAME(const IX* iq, const int4* seqs, int n_seq, const int* table, int table_width, const IX* ck,            \
         float* scores, int score_stride) {                                                                      \
        qsa::select_score<IX>(iq, seqs, n_seq, table, table_width, ck, scores, score_stride);                    \
    }
QSA_SCORE(qsa_select_score_ix8, __nv_fp8_e4m3)
QSA_SCORE(qsa_select_score_ix16, __nv_bfloat16)

#define QSA_ATTEND(NAME, KV, PIECES)                                                                                \
    extern "C" __global__ void __launch_bounds__(qsa::HD, 1)                                                         \
    NAME(const __nv_bfloat16* q, const __nv_bfloat16* proj, int stride, const int4* seqs, const int* table,         \
         int table_width, const KV* kv, const int* sel, const int* n_sel, float k_scale, float v_scale, float* part,  \
         __nv_bfloat16* out) {                                                                                       \
        qsa::attend<KV, PIECES>(q, proj, stride, seqs, table, table_width, kv, sel, n_sel, k_scale, v_scale, part, out); \
    }
QSA_ATTEND(qsa_attend_kv8, __nv_fp8_e4m3, 1)
QSA_ATTEND(qsa_attend_kv16, __nv_bfloat16, 1)
QSA_ATTEND(qsa_attend_kv8_p2, __nv_fp8_e4m3, 2)
QSA_ATTEND(qsa_attend_kv16_p2, __nv_bfloat16, 2)
QSA_ATTEND(qsa_attend_kv8_p4, __nv_fp8_e4m3, 4)
QSA_ATTEND(qsa_attend_kv16_p4, __nv_bfloat16, 4)
extern "C" __global__ void __launch_bounds__(qsa::HD)
qsa_attend_merge(const float* part, const __nv_bfloat16* proj, int stride, const int4* seqs, float v_scale,
                 __nv_bfloat16* out) {
    qsa::attend_merge(part, proj, stride, seqs, v_scale, out);
}
// rc48-l64w grid-stride entry points (one descriptor per sequence): grid z = G <= nz descriptors, nz passed.
#define QSA_ATTEND_GS(NAME, KV)                                                                                     \
    extern "C" __global__ void __launch_bounds__(qsa::HD, 1)                                                         \
    NAME(const __nv_bfloat16* q, const __nv_bfloat16* proj, int stride, const int4* seqs, const int* table,         \
         int table_width, const KV* kv, const int* sel, const int* n_sel, float k_scale, float v_scale, float* part,  \
         __nv_bfloat16* out, int nz) {                                                                               \
        qsa::attend<KV, 1, true>(q, proj, stride, seqs, table, table_width, kv, sel, n_sel, k_scale, v_scale, part, out, nz); \
    }
QSA_ATTEND_GS(qsa_attend_kv8_gs, __nv_fp8_e4m3)
QSA_ATTEND_GS(qsa_attend_kv16_gs, __nv_bfloat16)
extern "C" __global__ void __launch_bounds__(qsa::HD)
qsa_attend_merge_gs(const float* part, const __nv_bfloat16* proj, int stride, const int4* seqs, float v_scale,
                    __nv_bfloat16* out, int nz) {
    qsa::attend_merge<true>(part, proj, stride, seqs, v_scale, out, nz);
}
// Test entry points of qsa_attend's union (tests/qsa_union.rs, examples/bench_qsa_union.rs). One sequence: R rows at
// positions pos0 .. pos0 + R - 1, selections sel [R][TOPK] with counts n_sel [R]. Grid (x, y, z), 256 threads. CTA x
// takes split x % NSPLIT of the union, as qsa_attend does, and the CTAs with y == z == 0 write the entries of their
// split: out[0] = U, out[1 + i] = (block << MASK_BITS) | row mask of union entry i. When clk is not null, CTA (0, 0, 0)
// thread 0 writes %globaltimer into clk[0] before staging and clk[3] after its split's entries are stored; the union
// test also writes clk[1] (staging done, union_split's first barrier) and clk[2] (bitmap built and scanned).
// qsa_union_test runs union_stage and union_split, the code qsa_attend runs (dynamic shared memory ATT_ROWS * TOPK * 4
// + UNION_RING_BYTES + 240 bytes), for positions up to 1M tokens whatever MAX_CTX is. The bitmap tests run the union
// qsa_attend ran before, a bitmap kept beside the selections with a per-batch rank fill and per-row binary search over
// its split: qsa_union_bitmap_test with the MAX_CTX map and the selection slots of the earlier harness, byte for byte
// ((ATT_ROWS * TOPK + 16) * 4 + MAX_CTX / CR / 32 * 4 + 2288 bytes; positions below MAX_CTX), and
// qsa_union_bitmap_1m_test with a 1M-token map (ATT_ROWS * TOPK * 4 + UNION_MAP_WORDS * 4 + 2288 bytes).
// Built only with the 32-bit attend, whose union they test: with 16-bit ids the module holds v1.6's kernels and no more.
#if !DGX_QSA_U16_IDS
namespace qsa_union_harness {
using namespace qsa;
__device__ __forceinline__ void rows(int* s_rows, const int* n_sel, int R, int pos0) {
    if (threadIdx.x < ATT_ROWS) {
        const int t = threadIdx.x, pos = pos0 + t;
        s_rows[t] = t < R ? n_sel[t] : 0;
        s_rows[ATT_ROWS + t] = t < R ? (pos + 1) / CR : -1;
        s_rows[2 * ATT_ROWS + t] = t < R ? (pos + 1) % CR : 0;
    }
}
__device__ __forceinline__ void stamp(unsigned long long* clk, int k) {
    if (clk && threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        clk[k] = t;
    }
}
}  // namespace qsa_union_harness

extern "C" __global__ void __launch_bounds__(256)
qsa_union_test(const int* sel, const int* n_sel, int R, int pos0, int* out, unsigned long long* clk) {
    using namespace qsa_union_harness;
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned* s_ids = reinterpret_cast<unsigned*>(smem);                  // [ATT_ROWS * TOPK], then the entries
    unsigned* s_ring = s_ids + ATT_ROWS * TOPK;                          // [UNION_RING_BYTES / 4]
    int* s_rows = reinterpret_cast<int*>(s_ring + UNION_RING_BYTES / 4);
    int* s_warp = s_rows + 3 * ATT_ROWS;
    unsigned long long* c0 = blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 ? clk : nullptr;
    R = min(R, ATT_ROWS);
    stamp(clk, 0);
    rows(s_rows, n_sel, R, pos0);
    union_stage(s_ids, sel, 0, R);
    int u0, u1;
    const int U = union_split(s_ids, s_ids, s_ring, s_warp, R, pos0, blockIdx.x % NSPLIT, s_rows, s_rows + ATT_ROWS,
                              s_rows + 2 * ATT_ROWS, u0, u1, c0);
    __syncthreads();
    if (blockIdx.y != 0 || blockIdx.z != 0) return;
    if (blockIdx.x % NSPLIT == 0 && threadIdx.x == 0) out[0] = U;
    for (int i = threadIdx.x; i < u1 - u0; i += blockDim.x) out[1 + u0 + i] = (int)s_ids[i];
    __syncthreads();
    stamp(clk, 3);  // after the entries' stores, as in qsa_union_bitmap_test
}

namespace qsa_union_harness {
template <int SEL_WORDS, int MAP_WORDS>
__device__ __forceinline__ void bitmap_union(const int* sel, const int* n_sel, int R, int pos0, int* out, unsigned long long* clk) {
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned* s_sel = reinterpret_cast<unsigned*>(smem);          // [SEL_WORDS]
    unsigned* s_map = s_sel + SEL_WORDS;                           // [MAP_WORDS]
    int* s_ublk = reinterpret_cast<int*>(s_map + MAP_WORDS);       // [256]
    unsigned* s_key = reinterpret_cast<unsigned*>(s_ublk + 256);   // [256]
    int* s_rows = reinterpret_cast<int*>(s_key + 256);
    int* s_warp = s_rows + 3 * ATT_ROWS;
    const int* nsel_r = s_rows;
    const int* tail_b = s_rows + ATT_ROWS;
    const int* tail_n = s_rows + 2 * ATT_ROWS;
    const int tid = threadIdx.x;
    R = min(R, ATT_ROWS);
    stamp(clk, 0);
    rows(s_rows, n_sel, R, pos0);
    {
        constexpr int PER = (ATT_ROWS * TOPK / 4 + 255) / 256;
        int4 v[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = tid + k * 256;
            if (i < R * (TOPK / 4)) v[k] = *reinterpret_cast<const int4*>(sel + (size_t)(i / (TOPK / 4)) * TOPK + (i % (TOPK / 4)) * 4);
        }
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = tid + k * 256;
            if (i < R * (TOPK / 4)) *reinterpret_cast<int4*>(s_sel + i * 4) = v[k];
        }
    }
    const int last_block = (pos0 + R - 1) / CR;
    const int words = last_block / 32 + 1;
    for (int i = tid; i < words; i += blockDim.x) s_map[i] = 0u;
    __syncthreads();
    for (int i = tid; i < R * TOPK; i += blockDim.x) {
        const int r = i / TOPK, j = i % TOPK;
        if (j < nsel_r[r]) {
            const int b = s_sel[i];
            atomicOr(&s_map[b >> 5], 1u << (b & 31));
        }
    }
    if (tid < R && tail_n[tid] > 0) atomicOr(&s_map[tail_b[tid] >> 5], 1u << (tail_b[tid] & 31));
    __syncthreads();
    const int wpt = (words + blockDim.x - 1) / blockDim.x;
    const int w0 = min(tid * wpt, words), w1 = min(w0 + wpt, words);
    int cnt = 0;
    for (int w = w0; w < w1; ++w) cnt += __popc(s_map[w]);
    int U;
    const int rank0 = cta_scan(cnt, s_warp, &U);
    const int split = blockIdx.x % NSPLIT, u0 = split * U / NSPLIT, u1 = (split + 1) * U / NSPLIT;
    const bool writer = blockIdx.y == 0 && blockIdx.z == 0;
    for (int ub = u0; ub < u1; ub += 256) {
        const int nu = min(256, u1 - ub);
        __syncthreads();
        int r = rank0;
        for (int w = w0; w < w1; ++w) {
            unsigned bitsw = s_map[w];
            while (bitsw) {
                const int bit = __ffs(bitsw) - 1;
                bitsw &= bitsw - 1;
                if (r >= ub && r < ub + nu) s_ublk[r - ub] = w * 32 + bit;
                ++r;
            }
        }
        for (int i = tid; i < nu; i += blockDim.x) s_key[i] = 0u;
        __syncthreads();
        for (int p = tid; p < nu * R; p += blockDim.x) {
            const int i = p / R, rr = p % R, b = s_ublk[i];
            if (b < tail_b[rr]) {
                const unsigned* sr = s_sel + rr * TOPK;
                int lo = 0, hi = nsel_r[rr];
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (sr[mid] < (unsigned)b) lo = mid + 1; else hi = mid;
                }
                if (lo < nsel_r[rr] && sr[lo] == (unsigned)b) atomicOr(&s_key[i], 1u << rr);
            }
        }
        __syncthreads();
        if (writer)
            for (int i = tid; i < nu; i += blockDim.x) out[1 + ub + i] = (int)(((unsigned)s_ublk[i] << MASK_BITS) | s_key[i]);
    }
    __syncthreads();
    stamp(clk, 3);
    if (writer && split == 0 && tid == 0) out[0] = U;
}
}  // namespace qsa_union_harness

extern "C" __global__ void __launch_bounds__(256)
qsa_union_bitmap_test(const int* sel, const int* n_sel, int R, int pos0, int* out, unsigned long long* clk) {
    qsa_union_harness::bitmap_union<qsa::ATT_ROWS * qsa::TOPK + 16, dgx_shape::MAX_CTX / qsa::CR / 32>(sel, n_sel, R, pos0, out, clk);
}

extern "C" __global__ void __launch_bounds__(256)
qsa_union_bitmap_1m_test(const int* sel, const int* n_sel, int R, int pos0, int* out, unsigned long long* clk) {
    qsa_union_harness::bitmap_union<qsa::ATT_ROWS * qsa::TOPK, qsa::UNION_MAP_WORDS>(sel, n_sel, R, pos0, out, clk);
}
#endif  // !DGX_QSA_U16_IDS

static_assert(qsa::ScoreSmem<__nv_fp8_e4m3>::BYTES == 62464, "keep QSA_SELECT_SCORE_IX8_SMEM in crates/kernels/src/lib.rs in sync");
static_assert(qsa::ScoreSmem<__nv_bfloat16>::BYTES == 95232, "keep QSA_SELECT_SCORE_IX16_SMEM in crates/kernels/src/lib.rs in sync");
// AttendSmem's layout, by the version of the attend (LMT m-tiles: Qwen3.8 7, Qwen4 5).
// 32-bit block ids (Qwen4): the selections are ATT_ROWS * TOPK u32 = 18432 bytes for both KV formats; the union's bitmap
// lives in the ring (UNION_RING_BYTES 34312).
//   KV8 (BATCH 192, ROWB 528, STAGES 3, STAGE 32 * 528 = 16896): P = 50688, ALPHA = P + LMT * 1280,
//     SEL = ALPHA + LMT * 64, UBLK = SEL + 18432, OFF = UBLK + 768, TMASK = OFF + 6144,
//     TM = TMASK + 1536, KEY = TM + 1536, ORDER = KEY + 768, CMASK = ORDER + 768, PAGE_ = CMASK + 96,
//     ROWS = PAGE_ + 768, WARP = ROWS + 108, BYTES = WARP + 144.
//     Qwen4 (LMT 5): ALPHA 57088, SEL 57408, UBLK 75840, OFF 76608, TMASK 82752, TM 84288, KEY 85824,
//       ORDER 86592, CMASK 87360, PAGE_ 87456, ROWS 88224, WARP 88332, BYTES 88476.
//   KV16 (BATCH 96, ROWB 1040, STAGES 2, STAGE 32 * 1040 = 33280): P = 66560, ALPHA = P + LMT * 1280,
//     SEL = ALPHA + LMT * 64, UBLK = SEL + 18432, OFF = UBLK + 384, TMASK = OFF + 3072,
//     TM = TMASK + 768, KEY = TM + 768, ORDER = KEY + 384, CMASK = ORDER + 384, PAGE_ = CMASK + 48,
//     ROWS = PAGE_ + 384, WARP = ROWS + 108, BYTES = WARP + 144.
//     Qwen4 (LMT 5): ALPHA 72960, SEL 73280, UBLK 91712, OFF 92096, TMASK 95168, TM 95936, KEY 96704,
//       ORDER 97088, CMASK 97472, PAGE_ 97520, ROWS 97904, WARP 98012, BYTES 98156.
// 16-bit block ids (qsa_attend_u16.cuh; the numbers are Qwen3.8's): u16 selections of 9216 bytes, then MAP, the bitmap of MAP_WORDS 2048
// words, so UBLK = SEL + 9216 + 8192; the rest as above.
//   KV8: ALPHA 59648, SEL 60096, MAP 69312, UBLK 77504, OFF 78272, TMASK 84416, TM 85952, KEY 87488,
//     ORDER 88256, CMASK 89024, PAGE_ 89120, ROWS 89888, WARP 89996, BYTES 90140.
//   KV16: ALPHA 75520, SEL 75968, MAP 85184, UBLK 93376, OFF 93760, TMASK 96832, TM 97600, KEY 98368,
//     ORDER 98752, CMASK 99136, PAGE_ 99184, ROWS 99568, WARP 99676, BYTES 99820.
//   Qwen4's kernels up to 262144 tokens have the same layout with LMT 5, two m-tiles (2688 bytes) fewer: KV8 OFF 75584,
//     BYTES 87452; KV16 OFF 91072, BYTES 97132.
// The i64 OFF table needs 8-byte alignment: 76608, 92096, 78272, 93760, 75584, 91072 are all multiples of 8.
static_assert(qsa::AttendSmem<__nv_fp8_e4m3>::BYTES == (!DGX_QSA_U16_IDS ? 88476 : DGX_MODEL == DGX_MODEL_QWEN4 ? 87452 : 90140), "keep qsa_attend_smem in crates/kernels/src/lib.rs in sync");
static_assert(qsa::AttendSmem<__nv_bfloat16>::BYTES == (!DGX_QSA_U16_IDS ? 98156 : DGX_MODEL == DGX_MODEL_QWEN4 ? 97132 : 99820), "keep qsa_attend_smem in crates/kernels/src/lib.rs in sync");
static_assert(qsa::UNION_RING_BYTES == 34312 && qsa::SPLIT_CAP == 193, "keep UNION_RING_BYTES and SPLIT_CAP in crates/kernels/src/qsa_union_ref.rs in sync");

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
