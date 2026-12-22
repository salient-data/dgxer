// Sparse full attention (QSA) for prefill: one sequence's T prompt rows at once
// (kernel family qsa_pf_). The per-row maths is the decode path's (qsa.cu):
// a row at position p sees blocks b < vis = (p + 1) / 4; it attends to the
// top-512 of them by sum_h relu(iq_h . ck_b) (ties to the lower block), or to
// all of them when vis <= 512, plus the open group's causal tail
// [4 vis, p]. qsa_prep (qsa.cu) runs first and fills q, iq, the KV cache and
// the compressed keys for every row of the launch.
//
// Three launches per QSA layer:
//   qsa_pf_score_ix{8,16}  grid (ceil(T / 16), ceil(vis_max / 128)) x 256:
//                          scores of the rows with vis > 512, 16 rows x 128
//                          blocks per CTA on BF16 mma
//   qsa_pf_topk            grid T x 256: per row with vis > 512, a radix
//                          select of the 512th largest score, then the
//                          selection bitmask (ties to the lower block)
//   qsa_pf_attend_kv{8,16} grid (ceil(T / R), 2) x 256: R = 8 (FP8 KV) or 4
//                          (BF16 KV) rows and one KV head per CTA; the rows'
//                          12 query heads each, 96 (48) vectors, fill 6 (3)
//                          warps' mma rows with no padding;
//                          the union of the rows' blocks in groups of 16
//                          (64 tokens gathered from the KV pages), each warp
//                          masking the blocks its row does not use; FP16
//                          mma, online softmax in FP32, then the sigmoid
//                          output gate. Consecutive rows share most of their
//                          selections (8 rows: union 1.33-1.41 x 512 blocks
//                          on a real 8K prompt), but the selections
//                          touch nearly every
//                          page, so groups are formed from blocks, not pages
//
// Layouts as qsa.cu (one sequence: table is that sequence's page row):
//   q      [T][24][256] bf16 (qsa_prep q_out);  iq [T][4][128] IX
//   kv     [pages][2][64][K 256 | V 256] KV;    ck [pages][16][128] IX
//   scores [T][score_stride] f32;               mask [T][mask_words] u32, bit b = block b selected
//   out    [T][24 * 256] bf16
//
// Reads of earlier kernels' outputs come after pdl_wait() through ld_act_*.
// Test fixture: see crates/TEST-FIXTURES.md.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "common.cuh"
#include "stream.cuh"
#include "shapes.cuh"

namespace qsa_pf {
using stream::ld_act_u32;
using stream::ld_act_u4;

constexpr int NQ = dgx_shape::NQ, NKV = dgx_shape::NKV, HD = dgx_shape::HEAD_DIM, GROUP = dgx_shape::GROUP;
constexpr int IH = 4, ID = 128, CR = 4, PAGE = 64, CK_PER_PAGE = PAGE / CR;
constexpr int TOPK = 512;

__device__ __forceinline__ uint32_t lds32(const void* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t lds16(const void* p) { return *reinterpret_cast<const uint16_t*>(p); }

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Two FP8 E4M3 values (low byte first) to an f16x2 (low half first); exact.
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t v) {
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)v));
    return r;
}

// Two BF16 values (low first) to an f16x2.
__device__ __forceinline__ uint32_t bf16x2_to_h2(uint32_t v) {
    return pack_h2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}

__device__ __forceinline__ int vis_of(int pos) { return (pos + 1) / CR; }

// Indexer element type to BF16 bits.
template <typename IX> __device__ __forceinline__ void ix_to_bf16x8(const IX* src, __nv_bfloat16* dst);
template <> __device__ __forceinline__ void ix_to_bf16x8<__nv_bfloat16>(const __nv_bfloat16* src, __nv_bfloat16* dst) {
    *reinterpret_cast<uint4*>(dst) = ld_act_u4(src);
}
template <> __device__ __forceinline__ void ix_to_bf16x8<__nv_fp8_e4m3>(const __nv_fp8_e4m3* src, __nv_bfloat16* dst) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(src);
    const uint2 v = make_uint2(ld_act_u32(p), ld_act_u32(p + 4));
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = __float2bfloat16(float(*reinterpret_cast<const __nv_fp8_e4m3*>(b + i)));
}

// ---------------------------------------------------------------- scores

constexpr int SC_ROWS = 16, SC_BLOCKS = 128, SC_LD = ID + 8;  // bf16 row stride of the tiles
constexpr int SC_SMEM = (SC_BLOCKS + SC_ROWS * IH) * SC_LD * 2;  // 52,224 bytes

template <typename IX>
__device__ void score(const IX* iq, int T, int pos0, const int* table, const IX* ck, float* scores, int score_stride) {
    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* cks = reinterpret_cast<__nv_bfloat16*>(smem);          // [128 blocks][SC_LD]
    __nv_bfloat16* iqs = cks + SC_BLOCKS * SC_LD;                         // [64 row-heads][SC_LD]
    const int r0 = blockIdx.x * SC_ROWS, b0 = blockIdx.y * SC_BLOCKS, tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32, g8 = lane >> 2, c2 = (lane & 3) * 2;
    const int r_last = min(r0 + SC_ROWS, T) - 1;
    const int vis_last = vis_of(pos0 + r_last);
    pdl_wait();
    pdl_launch_dependents();
    if (vis_last <= TOPK || b0 >= vis_last) return;  // nothing to score in this tile
    // Tiles: 128 compressed keys (8-element pieces) and 16 rows x 4 heads of queries.
    for (int e = tid; e < SC_BLOCKS * (ID / 8); e += blockDim.x) {
        const int i = e / (ID / 8), c = (e % (ID / 8)) * 8, b = b0 + i;
        if (b < vis_last) {
            const int page = table[b / CK_PER_PAGE];
            ix_to_bf16x8<IX>(ck + ((size_t)page * CK_PER_PAGE + b % CK_PER_PAGE) * ID + c, cks + i * SC_LD + c);
        } else {
            *reinterpret_cast<uint4*>(cks + i * SC_LD + c) = make_uint4(0, 0, 0, 0);
        }
    }
    for (int e = tid; e < SC_ROWS * IH * (ID / 8); e += blockDim.x) {
        const int n = e / (ID / 8), c = (e % (ID / 8)) * 8, r = r0 + n / IH;
        if (r < T) ix_to_bf16x8<IX>(iq + ((size_t)r0 * IH + n) * ID + c, iqs + n * SC_LD + c);
        else *reinterpret_cast<uint4*>(iqs + n * SC_LD + c) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    // Warp w: blocks b0 + 16 w .. +15 (M) x 64 row-heads (N, 8 tiles), K = 128.
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < ID / 16; ++kk) {
        uint32_t a[4];
        const __nv_bfloat16* ar = cks + (warp * 16 + g8) * SC_LD + kk * 16 + c2;
        a[0] = lds32(ar);
        a[1] = lds32(ar + 8 * SC_LD);
        a[2] = lds32(ar + 8);
        a[3] = lds32(ar + 8 * SC_LD + 8);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const __nv_bfloat16* br = iqs + (nt * 8 + g8) * SC_LD + kk * 16 + c2;
            mma_bf16(acc[nt], a, lds32(br), lds32(br + 8));
        }
    }
    // Columns c2, c2 + 1 of tile nt are heads (c2 % 4, +1) of row 2 nt + c2 / 4; the lane
    // pair (lane, lane ^ 1) holds all four heads of that row.
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float part = fmaxf(acc[nt][2 * hh], 0.f) + fmaxf(acc[nt][2 * hh + 1], 0.f);
            part += __shfl_xor_sync(0xffffffffu, part, 1);
            const int r = r0 + 2 * nt + ((lane >> 1) & 1), b = b0 + warp * 16 + g8 + hh * 8;
            if ((lane & 1) == 0 && r < T) {
                const int vis = vis_of(pos0 + r);
                if (vis > TOPK && b < vis) scores[(size_t)r * score_stride + b] = part;
            }
        }
}

// ---------------------------------------------------------------- top-k

constexpr int PF_TK_THREADS = 256, PF_TK_BINS = 2048;

__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : u | 0x80000000u;
}

// Exclusive prefix sum over the CTA (256 threads); returns this thread's prefix.
__device__ __forceinline__ int cta_exclusive_scan(int v, int* s_warp) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int x = v;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, x, m);
        if (lane >= m) x += t;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    int base = 0;
    for (int w = 0; w < warp; ++w) base += s_warp[w];
    __syncthreads();
    return base + x - v;
}

// ---------------------------------------------------------------- attention

// Tuning (shapes.def T_QSA_PF_ROWS_KV8, T_QSA_PF_ROWS_KV16; the same for both models): ROWS is the query rows one
// CTA handles. Constraints, asserted after the kernel: ROWS <= 8 (one selection warp per row, and the s_bm[8]
// per-row bitmaps), ROWS * GROUP a multiple of 16, and ROWS * GROUP / 16 (CWARPS, the computing warps) at most 8.
// CWARPS = ROWS * GROUP / 16: KV8 (ROWS 8) Qwen3.8 8 * 12 / 16 = 6, Qwen4 8 * 8 / 16 = 4;
// KV16 (ROWS 4) Qwen3.8 4 * 12 / 16 = 3, Qwen4 4 * 8 / 16 = 2. Qwen4 leaves 4 and 6 of the 8 warps idle in the
// attention (a larger ROWS would use them, but ROWS is capped at 8 by s_bm; unmeasured). The shared-memory size
// (Q_BYTES) follows ROWS * GROUP.
template <typename KV> struct AttCfg;
template <> struct AttCfg<__nv_fp8_e4m3> {
    static constexpr int ROWS = dgx_shape::T_QSA_PF_ROWS_KV8, ESZ = 1;
};
template <> struct AttCfg<__nv_bfloat16> {
    static constexpr int ROWS = dgx_shape::T_QSA_PF_ROWS_KV16, ESZ = 2;
};

constexpr int LDQ = HD + 8;  // f16 row stride of the query tile

template <typename KV> struct AttLayout {
    static constexpr int ROWS = AttCfg<KV>::ROWS, ESZ = AttCfg<KV>::ESZ;
    static constexpr int LDK = HD * ESZ + 16;           // bytes per token row of K
    static constexpr int LDV = PAGE * ESZ + 16;         // bytes per dim row of V^T
    static constexpr int Q_BYTES = ROWS * GROUP * LDQ * 2;
    static constexpr int K_BYTES = PAGE * LDK;
    static constexpr int V_BYTES = HD * LDV;
    static constexpr int SMEM = Q_BYTES + K_BYTES + V_BYTES + 1024 * 4;  // + the union list (SEG ints)
};

// B fragments for S = Q K^T (k = dims kk*16.., n = 8 tokens): this lane's token row `tok`.
template <typename KV>
__device__ __forceinline__ void k_frag(const unsigned char* Ks, int kk, int tok, int c2, uint32_t& b0, uint32_t& b1) {
    using L = AttLayout<KV>;
    const unsigned char* p = Ks + tok * L::LDK + (kk * 16 + c2) * L::ESZ;
    if constexpr (L::ESZ == 1) {
        b0 = e4m3x2_to_h2(lds16(p));
        b1 = e4m3x2_to_h2(lds16(p + 8));
    } else {
        b0 = bf16x2_to_h2(lds32(p));
        b1 = bf16x2_to_h2(lds32(p + 16));
    }
}

// B fragments for O = P V (n = dims nt*8..): this lane's token pairs t0, t0 + 1 (b0) and
// t1, t1 + 1 (b1), read from V^T rows (dim-major).
template <typename KV>
__device__ __forceinline__ void v_frag(const unsigned char* Vt, int t0, int t1, int nt, int g8, uint32_t& b0, uint32_t& b1) {
    using L = AttLayout<KV>;
    const unsigned char* p = Vt + (nt * 8 + g8) * L::LDV;
    if constexpr (L::ESZ == 1) {
        b0 = e4m3x2_to_h2(lds16(p + t0));
        b1 = e4m3x2_to_h2(lds16(p + t1));
    } else {
        b0 = bf16x2_to_h2(lds32(p + 2 * t0));
        b1 = bf16x2_to_h2(lds32(p + 2 * t1));
    }
}

// One group of 64 tokens (16 blocks) for one warp's 16 query vectors (flat rows of
// the CTA's (row, head) list): for mma row g8 (and g8 + 8), tokens of block j are
// allowed when bit j of bm[0] (bm[1]) is set and the token is at or before pos[0]
// (pos[1]); gpos holds the token positions. Updates the running max m, sum l and
// output o (online softmax, log2 units).
template <typename KV>
__device__ __forceinline__ void group_attend(float (&o)[32][4], float (&m)[2], float (&l)[2], const __half* qw,
                                             const unsigned char* Ks, const unsigned char* Vt, const int* gpos,
                                             const uint32_t (&bm)[2], const int (&pos)[2], float sl2, int g8, int c2) {
    // S = Q K^T: rows = the warp's 16 flat query rows, 64 tokens.
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) {
        uint32_t a[4];
        const __half* ar = qw + g8 * LDQ + kk * 16 + c2;
        a[0] = lds32(ar);
        a[2] = lds32(ar + 8);
        a[1] = lds32(ar + 8 * LDQ);
        a[3] = lds32(ar + 8 * LDQ + 8);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t b0, b1;
            k_frag<KV>(Ks, kk, nt * 8 + g8, c2, b0, b1);
            mma_f16(s[nt], a, b0, b1);
        }
    }
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int j = nt * 8 + c2 + (e & 1), h = e >> 1;
            const bool ok = ((bm[h] >> (j / CR)) & 1u) && gpos[j] <= pos[h];
            s[nt][e] = ok ? s[nt][e] * sl2 : -INFINITY;
            mx[e >> 1] = fmaxf(mx[e >> 1], s[nt][e]);
        }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 1));
        mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 2));
    }
    float alpha[2];
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const float mn = fmaxf(m[hr], mx[hr]);
        alpha[hr] = mn == -INFINITY ? 1.f : exp2f(m[hr] - mn);
        m[hr] = mn;
        l[hr] *= alpha[hr];
    }
    // The running max rarely moves after the first groups: skip the rescale when it did not.
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            o[nt][0] *= alpha[0];
            o[nt][1] *= alpha[0];
            o[nt][2] *= alpha[1];
            o[nt][3] *= alpha[1];
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float mr = m[e >> 1];
            const float p = mr == -INFINITY ? 0.f : exp2f(s[nt][e] - mr);
            s[nt][e] = p;
            l[e >> 1] += p;
        }
    // O += P V: k index 16 kk + c2 is tile 2 kk, column c2 (+8: tile 2 kk + 1).
#pragma unroll
    for (int kk = 0; kk < PAGE / 16; ++kk) {
        uint32_t a[4];
        a[0] = pack_h2(s[2 * kk][0], s[2 * kk][1]);
        a[1] = pack_h2(s[2 * kk][2], s[2 * kk][3]);
        a[2] = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
        a[3] = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            uint32_t b0, b1;
            v_frag<KV>(Vt, kk * 16 + c2, kk * 16 + 8 + c2, nt, g8, b0, b1);
            mma_f16(o[nt], a, b0, b1);
        }
    }
}

constexpr int SEG = 1024;  // blocks per union segment (the ordered union list lives in smem)

template <typename KV>
__device__ void attend(const __nv_bfloat16* q, const __nv_bfloat16* proj, int stride, int T, int pos0, const int* table,
                       const KV* kv, const uint32_t* mask, int mask_words, float k_scale, float v_scale,
                       __nv_bfloat16* out) {
    using L = AttLayout<KV>;
    constexpr int ROWS = L::ROWS;
    extern __shared__ __align__(16) unsigned char smem[];
    __half* Qs = reinterpret_cast<__half*>(smem);           // [ROWS][12][LDQ]
    unsigned char* Ks = smem + L::Q_BYTES;                 // [64 tokens][LDK bytes]
    unsigned char* Vt = Ks + L::K_BYTES;                   // [256 dims][LDV bytes]
    int* s_list = reinterpret_cast<int*>(Vt + L::V_BYTES);  // [SEG] the segment's union blocks, ascending
    __shared__ uint32_t s_union[SEG / 32];
    __shared__ int s_gpos[PAGE];                           // positions of the group's 64 tokens
    __shared__ uint32_t s_bm[8];                           // per query row: its blocks among the group's
    __shared__ int s_nu;
    const int R0 = blockIdx.x * ROWS, h = blockIdx.y, tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32, g8 = lane >> 2, c2 = (lane & 3) * 2;
    // Block selection: warp w < ROWS evaluates query row R0 + w.
    const int row = R0 + warp;
    const bool active = warp < ROWS && row < T;
    const int pos = pos0 + row;
    const uint32_t* mrow = mask + (size_t)row * mask_words;
    // Attention: the CTA's ROWS x 12 (row, head) query vectors as flat rows f = 12 rr + hh,
    // 16 per warp; this thread's mma rows are f = 16 warp + g8 and + 8.
    constexpr int CWARPS = ROWS * GROUP / 16;  // computing warps (6 / 3)
    const bool cw = warp < CWARPS;
    int frr[2], fpos[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        frr[h] = (warp * 16 + g8 + 8 * h) / GROUP;
        fpos[h] = pos0 + R0 + frr[h];
    }
    pdl_wait();
    pdl_launch_dependents();
    // Query tile: rows R0.., the 12 heads of KV head h, as FP16.
    for (int e = tid; e < ROWS * GROUP * (HD / 8); e += blockDim.x) {
        const int rr = e / (GROUP * (HD / 8)), hh = (e / (HD / 8)) % GROUP, c = (e % (HD / 8)) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (R0 + rr < T) v = ld_act_u4(q + ((size_t)(R0 + rr) * NQ + h * GROUP + hh) * HD + c);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i) ow[i] = bf16x2_to_h2(w[i]);
        *reinterpret_cast<uint4*>(Qs + (rr * GROUP + hh) * LDQ + c) = o;
    }
    const int n_rows = min(ROWS, T - R0);
    const int pmax = pos0 + R0 + n_rows - 1;               // the CTA's last query position
    const int n_blk = pmax / CR + 1;                       // blocks up to the last row's (open) block
    const float sl2 = k_scale * rsqrtf((float)HD) * 1.4426950408889634f;  // logits in log2 units
    float o[32][4];
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const __half* qw = Qs + warp * 16 * LDQ;
    // Block b is used by row r when b < vis(r) and (dense or selected), or b is r's open
    // group (b == vis(r) with tokens <= pos(r)).
    auto row_word = [&](int rpos, const uint32_t* mr, int w) -> uint32_t {
        const int v = vis_of(rpos);
        const int b0 = w * 32;
        uint32_t bits;
        if (v <= TOPK) bits = b0 + 32 <= v ? 0xffffffffu : b0 >= v ? 0u : (1u << (v - b0)) - 1u;
        else bits = w < mask_words ? ld_act_u32(mr + w) : 0u;
        if (CR * v <= rpos && v >= b0 && v < b0 + 32) bits |= 1u << (v - b0);
        return bits;
    };
    for (int seg0 = 0; seg0 < n_blk; seg0 += SEG) {
        __syncthreads();  // the previous segment's list is consumed
        // Union of the CTA's rows over this segment, then its blocks in order.
        for (int w = tid; w < SEG / 32; w += blockDim.x) {
            const int gw = seg0 / 32 + w;
            uint32_t u = 0;
            if (gw * 32 < n_blk)
                for (int rr = 0; rr < n_rows; ++rr) u |= row_word(pos0 + R0 + rr, mask + (size_t)(R0 + rr) * mask_words, gw);
            s_union[w] = u;
        }
        __syncthreads();
        if (warp == 0) {
            int cnt = 0;
            for (int w = lane; w < SEG / 32; w += 32) cnt += __popc(s_union[w]);
            int incl = cnt;
#pragma unroll
            for (int k = 1; k < 32; k <<= 1) {
                const int t = __shfl_up_sync(0xffffffffu, incl, k);
                if (lane >= k) incl += t;
            }
            int at = incl - cnt;
            for (int w = lane; w < SEG / 32; w += 32)
                for (uint32_t u = s_union[w]; u; u &= u - 1) s_list[at++] = seg0 + w * 32 + __ffs(u) - 1;
            if (lane == 31) s_nu = incl;
        }
        __syncthreads();
        const int nu = s_nu;
        for (int g0 = 0; g0 < nu; g0 += CK_PER_PAGE) {
            // Each query row's blocks among the group's (bit j: block s_list[g0 + j]).
            if (warp < ROWS) {
                const int j = lane % CK_PER_PAGE;
                const int b = g0 + j < nu ? s_list[g0 + j] : -1;
                bool use = false;
                if (active && b >= 0) use = (row_word(pos, mrow, b / 32) >> (b % 32)) & 1u;
                const uint32_t bm = __ballot_sync(0xffffffffu, use && lane < CK_PER_PAGE);
                if (lane == 0) s_bm[warp] = bm;
            }
            if (tid < PAGE) {
                const int j = g0 + tid / CR;
                s_gpos[tid] = j < nu ? s_list[j] * CR + tid % CR : INT_MAX;
            }
            // Load the group's 64 token rows: K as stored, V transposed.
            {
                constexpr int ROWB = 2 * HD * L::ESZ;      // bytes per token row (K | V)
                constexpr int PIECES = HD * L::ESZ / 16;   // 16-byte pieces of K (or V) per token
                constexpr int PER = PAGE * PIECES / 256;   // per thread, for K and again for V
                static_assert(PAGE * PIECES % 256 == 0, "group pieces spread evenly over 256 threads");
                auto token_src = [&](int g) {
                    const int j = g0 + g / CR;
                    const int b = s_list[j < nu ? j : g0];
                    const int page = table[b / CK_PER_PAGE];
                    return reinterpret_cast<const unsigned char*>(kv) +
                           (((size_t)page * NKV + h) * PAGE + (b % CK_PER_PAGE) * CR + g % CR) * ROWB;
                };
                // K: consecutive threads read consecutive pieces of a token row (coalesced).
                // V: consecutive threads take consecutive tokens of one piece, so the transposed
                // byte stores of a warp fill consecutive words of a V^T row (no bank conflicts).
                uint4 kv4[PER], vv4[PER];
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    const int e = tid + k * 256;
                    kv4[k] = ld_act_u4(token_src(e / PIECES) + (e % PIECES) * 16);
                    // V of a token past the CTA's last query position (the open block's unwritten slots, and the
                    // padding past the union) is zero, not loaded: its P is 0, but P x V is an mma, and 0 x a stale
                    // NaN/Inf in a reused page is NaN (#736). K needs no guard: its score is
                    // selected to -INF.
                    const int vt = e % PAGE, vj = g0 + vt / CR;
                    const bool vok = vj < nu && s_list[vj] * CR + vt % CR <= pmax;
                    vv4[k] = vok ? ld_act_u4(token_src(vt) + HD * L::ESZ + (e / PAGE) * 16) : make_uint4(0, 0, 0, 0);
                }
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    const int e = tid + k * 256;
                    *reinterpret_cast<uint4*>(Ks + (e / PIECES) * L::LDK + (e % PIECES) * 16) = kv4[k];
                    const int t = e % PAGE, d0 = (e / PAGE) * 16 / L::ESZ;
                    const unsigned char* b = reinterpret_cast<const unsigned char*>(&vv4[k]);
#pragma unroll
                    for (int i = 0; i < 16 / L::ESZ; ++i)
#pragma unroll
                        for (int j = 0; j < L::ESZ; ++j) Vt[(d0 + i) * L::LDV + t * L::ESZ + j] = b[i * L::ESZ + j];
                }
            }
            __syncthreads();
            if (cw) {
                const uint32_t bm[2] = {s_bm[frr[0]], s_bm[frr[1]]};
                if (__any_sync(0xffffffffu, (bm[0] | bm[1]) != 0)) group_attend<KV>(o, m, l, qw, Ks, Vt, s_gpos, bm, fpos, sl2, g8, c2);
            }
            __syncthreads();  // the next group overwrites K, V and the positions
        }
    }
    if (!cw) return;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        l[hr] += __shfl_xor_sync(0xffffffffu, l[hr], 1);
        l[hr] += __shfl_xor_sync(0xffffffffu, l[hr], 2);
    }
    // out = bf16(bf16(o / l) * sigmoid(gate)) for flat rows 16 warp + g8 (+8).
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int f = warp * 16 + g8 + 8 * hr, row = R0 + f / GROUP, hh = f % GROUP;
        if (row >= T) continue;
        const int qh = h * GROUP + hh;
        const float inv = v_scale / l[hr];
        const __nv_bfloat16* gate = proj + (size_t)row * stride + 2 * qh * HD + HD;
        __nv_bfloat16* dst = out + ((size_t)row * NQ + qh) * HD;
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            const int d = nt * 8 + c2;
            const uint32_t gp = ld_act_u32(gate + d);
            const float g0 = __uint_as_float(gp << 16), g1 = __uint_as_float(gp & 0xffff0000u);
            const float o0 = __bfloat162float(__float2bfloat16(o[nt][2 * hr] * inv));
            const float o1 = __bfloat162float(__float2bfloat16(o[nt][2 * hr + 1] * inv));
            *reinterpret_cast<__nv_bfloat162*>(dst + d) =
                __floats2bfloat162_rn(o0 / (1.f + __expf(-g0)), o1 / (1.f + __expf(-g1)));
        }
    }
}

static_assert(SC_SMEM == 52224, "QSA_PF_SCORE_SMEM in crates/kernels/src/lib.rs");
// The attend sizes depend on the model only through Q_BYTES = ROWS * GROUP * LDQ * 2 (LDQ = HD + 8 = 264):
//   SMEM = Q_BYTES + K_BYTES + V_BYTES + 4096, K_BYTES = PAGE * LDK, V_BYTES = HD * LDV.
//   KV8  (ROWS 8, ESZ 1): LDK = 256 + 16 = 272, K = 64 * 272 = 17408; LDV = 64 + 16 = 80, V = 256 * 80 = 20480.
//     Qwen3.8: Q = 8 * 12 * 264 * 2 = 50688; 50688 + 17408 + 20480 + 4096 = 92672.
//     Qwen4:   Q = 8 * 8 * 264 * 2 = 33792;  33792 + 17408 + 20480 + 4096 = 75776.
//   KV16 (ROWS 4, ESZ 2): LDK = 512 + 16 = 528, K = 64 * 528 = 33792; LDV = 128 + 16 = 144, V = 256 * 144 = 36864.
//     Qwen3.8: Q = 4 * 12 * 264 * 2 = 25344; 25344 + 33792 + 36864 + 4096 = 100096.
//     Qwen4:   Q = 4 * 8 * 264 * 2 = 16896;  16896 + 33792 + 36864 + 4096 = 91648.
static_assert(AttLayout<__nv_fp8_e4m3>::SMEM == (DGX_MODEL == DGX_MODEL_QWEN38 ? 92672 : 75776), "QSA_PF_ATTEND_KV8_SMEM in crates/kernels/src/lib.rs");
static_assert(AttLayout<__nv_bfloat16>::SMEM == (DGX_MODEL == DGX_MODEL_QWEN38 ? 100096 : 91648), "QSA_PF_ATTEND_KV16_SMEM in crates/kernels/src/lib.rs");
// CWARPS (computing warps) = ROWS * GROUP / 16: 6 and 3 for Qwen3.8, 4 and 2 for Qwen4; ROWS <= 8 (selection warps, s_bm[8]).
static_assert(AttCfg<__nv_fp8_e4m3>::ROWS <= 8 && AttCfg<__nv_fp8_e4m3>::ROWS * GROUP % 16 == 0 && AttCfg<__nv_fp8_e4m3>::ROWS * GROUP / 16 <= 8,
              "qsa_pf_attend (fp8 KV): ROWS * GROUP must be a multiple of 16 with at most 8 computing warps");
static_assert(AttCfg<__nv_bfloat16>::ROWS <= 8 && AttCfg<__nv_bfloat16>::ROWS * GROUP % 16 == 0 && AttCfg<__nv_bfloat16>::ROWS * GROUP / 16 <= 8,
              "qsa_pf_attend (bf16 KV): ROWS * GROUP must be a multiple of 16 with at most 8 computing warps");

}  // namespace qsa_pf

#define QSA_PF_SCORE(NAME, IX)                                                                                     \
    extern "C" __global__ void __launch_bounds__(256)                                                              \
    NAME(const IX* iq, int T, int pos0, const int* table, const IX* ck, float* scores, int score_stride) {         \
        qsa_pf::score<IX>(iq, T, pos0, table, ck, scores, score_stride);                                           \
    }
QSA_PF_SCORE(qsa_pf_score_ix16, __nv_bfloat16)
QSA_PF_SCORE(qsa_pf_score_ix8, __nv_fp8_e4m3)

namespace qsa_pf {
// The radix selector's body (qsa_pf_topk, the default, and qsa_pf_topk_sb's fallback): three
// radix passes over the row's visible scores for the 512th largest key, a tie-rank scan, then the
// mask. hist holds PF_TK_BINS ints, s_warp PF_TK_THREADS / 32, s_pick 2.
__device__ void topk_radix_row(const float* sr, int vis, uint32_t* mr, int mask_words, int* hist, int* s_warp,
                               uint32_t* s_pick) {
    const int tid = threadIdx.x;
    uint32_t prefix = 0, pmask = 0;
    int want = TOPK;  // keys still to take at or below the current prefix
    const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass], nb = 1 << widths[pass];
        for (int i = tid; i < nb; i += PF_TK_THREADS) hist[i] = 0;
        __syncthreads();
        for (int b = tid; b < vis; b += PF_TK_THREADS) {
            const uint32_t k = order_key(*(volatile const float*)(sr + b));
            if ((k & pmask) == prefix) atomicAdd(&hist[(k >> sh) & (nb - 1)], 1);
        }
        __syncthreads();
        // Warp 0: the digit d with count(> d) < want <= count(>= d), scanning from the top.
        if (tid < 32) {
            const int per = nb / 32;
            const int hi = nb - 1 - tid * per;  // this lane's bins: hi, hi - 1, .., hi - per + 1
            int sum = 0;
            for (int i = 0; i < per; ++i) sum += hist[hi - i];
            int incl = sum;
#pragma unroll
            for (int m = 1; m < 32; m <<= 1) {
                const int t = __shfl_up_sync(0xffffffffu, incl, m);
                if (tid >= m) incl += t;
            }
            const int excl = incl - sum;
            if (excl < want && want <= incl) {
                int above = excl;
                for (int i = 0; i < per; ++i) {
                    const int c = hist[hi - i];
                    if (above + c >= want) {
                        s_pick[0] = hi - i;
                        s_pick[1] = above;
                        break;
                    }
                    above += c;
                }
            }
        }
        __syncthreads();
        prefix |= s_pick[0] << sh;
        pmask |= (uint32_t)(nb - 1) << sh;
        want -= (int)s_pick[1];
        __syncthreads();
    }
    // Keys above the threshold are in; of the keys equal to it, the first `want` by block.
    const uint32_t thr = prefix;
    const int words = (vis + 31) / 32, wpt = (words + PF_TK_THREADS - 1) / PF_TK_THREADS;
    const int w0 = tid * wpt, w1 = min(w0 + wpt, words);
    int eq = 0;
    for (int b = w0 * 32; b < min(w1 * 32, vis); ++b) eq += order_key(*(volatile const float*)(sr + b)) == thr;
    int rank = cta_exclusive_scan(eq, s_warp);
    for (int w = w0; w < w1; ++w) {
        uint32_t bits = 0;
        for (int i = 0; i < 32; ++i) {
            const int b = w * 32 + i;
            if (b >= vis) break;
            const uint32_t k = order_key(*(volatile const float*)(sr + b));
            if (k > thr || (k == thr && rank++ < want)) bits |= 1u << i;
        }
        mr[w] = bits;
    }
    for (int w = words + tid; w < mask_words; w += PF_TK_THREADS) mr[w] = 0;
}

// ---------------------------------------------------------------- top-k, streaming buffer
//
// One pass over the row instead of five. Every visible block b is ranked by the composite
// c = order_key(score) << 32 | ~b, which is unique per block and orders exactly as the radix
// selector does (higher score first, then lower block). The CTA keeps a shared buffer of
// candidates; a block enters it only if c can still be among the top 512 of everything seen so
// far, i.e. (c & cut_mask) >= cut. When the buffer could overflow on the next tile, a radix
// select over the buffer finds the top 512, keeps exactly those, and raises the cut to them.
// At the end the same select over the buffer gives the answer, set as bits in a shared mask
// that is stored with whole-word writes. Rows wider than SB_WORDS mask words use the radix body.

constexpr int SB_TILE = 2 * 4 * PF_TK_THREADS;   // blocks per iteration: two 16-byte loads a thread
constexpr int SB_CAP = 2816;                     // candidate slots (u64)
static_assert(dgx_shape::MAX_CTX / CR <= 0x7fffffff, "block ids are 32-bit (~b fills the low half of the composite key)");
constexpr int SB_WORDS = dgx_shape::MAX_CTX / CR / 32;  // shared mask words: one bit for each block of MAX_CTX tokens
constexpr int SB_PER = (SB_CAP + PF_TK_THREADS - 1) / PF_TK_THREADS;
static_assert(SB_CAP >= TOPK + SB_TILE, "a compacted buffer must take one more tile");
// Shared layout: buf u64[SB_CAP] | smask u32[SB_WORDS] | hist i32[260] (257 used) | s_warp i32[8] |
// s_cut u64[6]: [0] cut value, [1] and, [2] or, [3] cut mask, [4..5] pick (3 ints); s_n in the last int.
constexpr int SB_SMEM = SB_CAP * 8 + SB_WORDS * 4 + 260 * 4 + 8 * 4 + 64;
// SB_SMEM scales with SB_WORDS (MAX_CTX): 22528 + SB_WORDS * 4 + 1040 + 32 + 64 = 23664 + 4 * SB_WORDS. SB_WORDS is
// 262144 / 4 / 32 = 2048 for Qwen3.8, so 31,856 bytes, and 1048576 / 4 / 32 = 8192 for Qwen4, so 56,432.
static_assert(dgx_shape::MAX_CTX != 262144 || SB_SMEM == 31856, "KernelModule::pf_topk_sb_smem in crates/kernels/src/lib.rs");
static_assert(dgx_shape::MAX_CTX != 1048576 || SB_SMEM == 56432, "KernelModule::pf_topk_sb_smem in crates/kernels/src/lib.rs");
// The radix fallback borrows the buffer for its 2,048-bin histogram.
static_assert(SB_CAP * 8 >= PF_TK_BINS * 4, "fallback histogram fits in the buffer");

__device__ __forceinline__ uint64_t sb_comp(float f, int b) {
    return (uint64_t)order_key(f) << 32 | (uint32_t)~(uint32_t)b;
}

// Over buf[0, n) (distinct values, n >= TOPK): the cut (value, mask) such that exactly the TOPK
// largest satisfy (c & mask) >= value, mask a contiguous run of high bits (so the test orders any
// composite, buffered or not, as the composites themselves order). Eight-bit digits from the highest
// bit where the values differ; stops as soon as a whole digit bucket completes the TOPK.
__device__ void sb_select(const uint64_t* buf, int n, int* hist, int* s_warp, uint64_t* s_cut) {
    const int tid = threadIdx.x, lane = tid % 32;
    // Bits on which all n values agree need no pass.
    uint64_t a = ~0ull, o = 0;
    for (int i = tid; i < n; i += PF_TK_THREADS) a &= buf[i], o |= buf[i];
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        a &= __shfl_xor_sync(0xffffffffu, a, m);
        o |= __shfl_xor_sync(0xffffffffu, o, m);
    }
    uint64_t* s_ao = s_cut + 1;  // [2] per-CTA and/or, after the cut's two words
    if (tid == 0) s_ao[0] = ~0ull, s_ao[1] = 0;
    __syncthreads();
    if (lane == 0) atomicAnd((unsigned long long*)&s_ao[0], a), atomicOr((unsigned long long*)&s_ao[1], o);
    __syncthreads();
    const uint64_t diff = s_ao[0] ^ s_ao[1];
    int want = TOPK;
    if (n == TOPK || diff == 0) {  // everything is in (diff == 0 only when n == 1)
        if (tid == 0) s_cut[0] = 0, s_cut[3] = 0;
        __syncthreads();
        return;
    }
    int top = 63 - __clzll(diff);  // highest undecided bit
    // Only the agreed bits ABOVE `top` are decided. The cut mask must stay a contiguous run of high bits, so that
    // (c & mask) >= cut orders every composite as c does: admission compares blocks that never were in this buffer.
    // (Agreed LOW bits, such as the ~block bits that every early block shares, broke that order and rejected later
    // blocks that belonged in the top 512, on 2 of 3,000 real score rows tested.)
    uint64_t pmask = top == 63 ? 0 : ~0ull << (top + 1);
    uint64_t prefix = s_ao[0] & pmask;
    while (true) {
        const int sh = max(top - 7, 0), nb = top - sh + 1;  // this digit: bits [sh, top]
        const uint64_t dmask = ((1ull << nb) - 1) << sh;
        hist[tid] = 0;
        if (tid == 0) hist[256] = 0;
        __syncthreads();
        for (int i0 = 0; i0 < n; i0 += PF_TK_THREADS) {
            const int i = i0 + tid;
            int d = 256;  // not in the bucket being refined
            if (i < n) {
                const uint64_t c = buf[i];
                if ((c & pmask) == prefix) d = (int)((c & dmask) >> sh);
            }
            const unsigned peers = __match_any_sync(__activemask(), d);
            if (d != 256 && lane == __ffs(peers) - 1) atomicAdd(&hist[d], __popc(peers));
        }
        __syncthreads();
        // Thread t owns digit 255 - t: keys in higher digits come first.
        const int dig = 255 - tid;
        const int v = hist[dig];
        const int above = cta_exclusive_scan(v, s_warp);
        if (above < want && want <= above + v) {
            reinterpret_cast<int*>(s_cut + 4)[0] = dig;
            reinterpret_cast<int*>(s_cut + 4)[1] = above;
            reinterpret_cast<int*>(s_cut + 4)[2] = v;  // whole bucket count
        }
        __syncthreads();
        const int* pick = reinterpret_cast<const int*>(s_cut + 4);
        const int d = pick[0], ab = pick[1], cnt = pick[2];
        prefix |= (uint64_t)d << sh;
        pmask |= dmask;
        want -= ab;
        __syncthreads();
        if (want == cnt || sh == 0) break;  // the whole bucket completes the TOPK (always at bit 0)
        top = sh - 1;
    }
    if (tid == 0) s_cut[0] = prefix, s_cut[3] = pmask;
    __syncthreads();
}

}  // namespace qsa_pf

// Per row with vis > 512: the selection bitmask of its top-512 blocks (rows with vis <= 512
// use every visible block and are left alone). Grid T x 256.
extern "C" __global__ void __launch_bounds__(qsa_pf::PF_TK_THREADS)
qsa_pf_topk(const float* scores, int score_stride, int T, int pos0, uint32_t* mask, int mask_words) {
    using namespace qsa_pf;
    __shared__ int hist[PF_TK_BINS];
    __shared__ int s_warp[PF_TK_THREADS / 32];
    __shared__ uint32_t s_pick[2];  // digit, count of keys above it within the prefix
    const int row = blockIdx.x;
    const int vis = vis_of(pos0 + row);
    pdl_wait();
    pdl_launch_dependents();
    if (vis <= TOPK) return;
    topk_radix_row(scores + (size_t)row * score_stride, vis, mask + (size_t)row * mask_words, mask_words, hist, s_warp,
                   s_pick);
}

// Streaming-buffer selector (opt-in, DGX_PF_TOPK=sb): the same masks as qsa_pf_topk from one pass over
// the scores. Grid T x 256, SB_SMEM dynamic shared bytes.
extern "C" __global__ void __launch_bounds__(qsa_pf::PF_TK_THREADS)
qsa_pf_topk_sb(const float* scores, int score_stride, int T, int pos0, uint32_t* mask, int mask_words) {
    using namespace qsa_pf;
    extern __shared__ __align__(16) unsigned char smem[];
    uint64_t* buf = reinterpret_cast<uint64_t*>(smem);
    uint32_t* smask = reinterpret_cast<uint32_t*>(buf + SB_CAP);
    int* hist = reinterpret_cast<int*>(smask + SB_WORDS);  // 257 used
    int* s_warp = hist + 260;
    uint64_t* s_cut = reinterpret_cast<uint64_t*>(s_warp + 8);  // see SB_SMEM
    int* s_n = reinterpret_cast<int*>(smem + SB_SMEM - 4);
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid % 32;
    const int vis = vis_of(pos0 + row);
    pdl_wait();
    pdl_launch_dependents();
    if (vis <= TOPK) return;
    const float* sr = scores + (size_t)row * score_stride;
    uint32_t* mr = mask + (size_t)row * mask_words;
    const int words = (vis + 31) / 32;
    if (words > SB_WORDS) {
        topk_radix_row(sr, vis, mr, mask_words, reinterpret_cast<int*>(buf), s_warp, reinterpret_cast<uint32_t*>(s_cut));
        return;
    }
    if (tid == 0) *s_n = 0, s_cut[0] = 0, s_cut[3] = 0;  // cut 0 / mask 0: everything enters
    __syncthreads();
    // Loads of the next tile are issued before the current one is filed.
    uint4 cur[2], nxt[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    auto load = [&](int base, uint4 (&v)[2]) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int b = base + h * 4 * PF_TK_THREADS + 4 * tid;
            v[h] = b < vis ? ld_act_u4(sr + b) : make_uint4(0, 0, 0, 0);
        }
    };
    load(0, cur);
    for (int base = 0; base < vis; base += SB_TILE) {
        if (base + SB_TILE < vis) load(base + SB_TILE, nxt);
        const uint64_t cut = s_cut[0], cmask = s_cut[3];
        uint64_t c[8];
        uint32_t in = 0;  // bit e: c[e] enters
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w[4] = {cur[h].x, cur[h].y, cur[h].z, cur[h].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = base + h * 4 * PF_TK_THREADS + 4 * tid + j;
                c[4 * h + j] = sb_comp(__uint_as_float(w[j]), b);
                if (b < vis && (c[4 * h + j] & cmask) >= cut) in |= 1u << (4 * h + j);
            }
        }
        const int k = __popc(in);
        // Warp-aggregated slots.
        int incl = k;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, incl, m);
            if (lane >= m) incl += t;
        }
        int wbase = 0;
        if (lane == 31 && incl > 0) wbase = atomicAdd(s_n, incl);
        wbase = __shfl_sync(0xffffffffu, wbase, 31);
        int at = wbase + incl - k;
#pragma unroll
        for (int e = 0; e < 8; ++e)
            if (in >> e & 1) buf[at++] = c[e];
        __syncthreads();
        const int n = *s_n;
        __syncthreads();  // every thread has n before the next tile's slots move it
        if (n > SB_CAP - SB_TILE && base + SB_TILE < vis) {
            // Compact to the TOPK best and raise the cut.
            sb_select(buf, n, hist, s_warp, s_cut);
            const uint64_t ct = s_cut[0], cm = s_cut[3];
            uint64_t keep[SB_PER];
            uint32_t kin = 0;  // bit i: keep[i] stays
#pragma unroll
            for (int i = 0; i < SB_PER; ++i) {
                const int j = i * PF_TK_THREADS + tid;
                keep[i] = j < n ? buf[j] : 0;
                if (j < n && (keep[i] & cm) >= ct) kin |= 1u << i;
            }
            const int kk = __popc(kin);
            __syncthreads();
            if (tid == 0) *s_n = 0;
            __syncthreads();
            int inc2 = kk;
#pragma unroll
            for (int m = 1; m < 32; m <<= 1) {
                const int t = __shfl_up_sync(0xffffffffu, inc2, m);
                if (lane >= m) inc2 += t;
            }
            int wb2 = 0;
            if (lane == 31 && inc2 > 0) wb2 = atomicAdd(s_n, inc2);
            wb2 = __shfl_sync(0xffffffffu, wb2, 31);
            int at2 = wb2 + inc2 - kk;
#pragma unroll
            for (int i = 0; i < SB_PER; ++i)
                if (kin >> i & 1) buf[at2++] = keep[i];
            __syncthreads();
        }
        cur[0] = nxt[0];
        cur[1] = nxt[1];
    }
    const int n = *s_n;
    sb_select(buf, n, hist, s_warp, s_cut);
    const uint64_t ct = s_cut[0], cm = s_cut[3];
    for (int w = tid; w < words; w += PF_TK_THREADS) smask[w] = 0;
    __syncthreads();
    for (int j = tid; j < n; j += PF_TK_THREADS) {
        const uint64_t c = buf[j];
        if ((c & cm) >= ct) {
            const uint32_t b = ~(uint32_t)c;
            atomicOr(&smask[b / 32], 1u << (b % 32));
        }
    }
    __syncthreads();
    for (int w = tid; w < mask_words; w += PF_TK_THREADS) mr[w] = w < words ? smask[w] : 0u;
}

#define QSA_PF_ATTEND(NAME, KV)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256, 1)                                                             \
    NAME(const __nv_bfloat16* q, const __nv_bfloat16* proj, int stride, int T, int pos0, const int* table,          \
         const KV* kv, const uint32_t* mask, int mask_words, float k_scale, float v_scale, __nv_bfloat16* out) {     \
        qsa_pf::attend<KV>(q, proj, stride, T, pos0, table, kv, mask, mask_words, k_scale, v_scale, out);            \
    }
QSA_PF_ATTEND(qsa_pf_attend_kv8, __nv_fp8_e4m3)
QSA_PF_ATTEND(qsa_pf_attend_kv16, __nv_bfloat16)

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
