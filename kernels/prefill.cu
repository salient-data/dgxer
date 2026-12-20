// FP8 tensor-core GEMMs for prefill (M >= 64 rows) over the packed FP8 strip
// layout of stream.cuh, and the kernels around them.
//
// Activations are quantised to FP8 E4M3 with one FP32 scale per row per 128
// inputs (dynamic per-token-group quantisation, computed from each group's
// amax at run time), stored with a byte permutation inside every 16-byte group so that
// the strip layout's lane words are valid mma.m16n8k32 kind::f8f6f4 B
// fragments as they stand:
//   stored byte 4q + i of a 16-byte group = input byte 2q + (i & 1) + 8 (i >> 1).
// A lane (g, q) of a strip chunk holds, in word t, the inputs 16t + {2q, 2q+1,
// 2q+8, 2q+9}; the mma takes them as the logical k = 4q .. 4q+3 of its k32 step
// (t even: k 0..15, t odd: 16..31), and the A fragment in permuted storage
// holds the same physical inputs at the same logical k.
//
// Symbols (prefix pf_):
//   pf_quant          BF16 [M][K] -> FP8 permuted [M][K] + scales
//   pf_scales_t       packed weight scales [S][KSB] -> transposed [2][KSB][ldsw]
//   pf_gemm_bf16      y = x W^T, BF16 out (gdn_in, qsa_in)
//   pf_proj_out       X_s += bf16(x W^T) * 2 sigmoid(inj_s / 4) (6144 -> 2560)
//   pf_hc_norm_quant  grouped Gemma RMS of the residual, FP8 xn + row RMS
//   pf_hc_combine_norm_quant  the same after X += b * 2 sigmoid(inj / 4)
//   pf_moe_finalize_hc  moe_pf_finalize's b computed in place, then pf_hc_combine_norm_quant
//   pf_hc_down        xn W_down^T: act = bf16(silu(bf16(.) / 4)), inj = bf16(.)
//   pf_hc_up          a W_up^T and the gated stream mix -> block_in
//   pf_gemm_swiglu    shared expert gate_up with SwiGLU -> h
//   pf_hc_up_q        the same with xn taken from its FP8 copy (experimental, off by default)
//
// GEMM core: one 128 x 256 output tile per CTA (8 warps of 64 x 64), K in
// k-tiles of 64 through a 4-stage ring filled by TMA (A: 2-D map, 64-byte
// swizzle; B: 3-D map over strips x chunks x 512 bytes) with one mbarrier per
// stage. The accumulator holds the sum in units of the current 128-input
// block's scale (activation scale x weight scale) and is rescaled by old / new
// when the block changes, so no second accumulator is needed. Every output is
// summed in a fixed order: independent of M and of the other rows.
#include "stream.cuh"
#include <cuda.h>
#include <cuda_fp8.h>

#include "shapes.cuh"

namespace pf {

using bf16 = __nv_bfloat16;

constexpr int BN = 256, BK = 64, WM = 2, WN = 4, NT = WM * WN * 32;
constexpr int NI = BN / WN / 8, NSTRIP = BN / 8;
// Tile height and pipeline depth: 128 rows x 4 stages (one CTA per SM) for
// the large GEMMs; 64 rows x 2 stages (two CTAs per SM) for pf_hc_up, whose
// K = 320 is too short to hide a tile's latency on its own.
constexpr int BM = 128, ST = 4, BM_UP = 64, ST_UP = 2;
constexpr int QK = 128;  // activation quantisation group

__constant__ unsigned char PERM[16] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};

// ---------------------------------------------------------------------------
// Activation quantisation
// ---------------------------------------------------------------------------

// One warp per (row, 128-input group); the last group of K % 128 == 64 has 64
// inputs. scale = max(amax, 1e-10) / 448,
// q = e4m3_rn_sat(x / scale). sx: [2][KSB][ldsx] floats, sx[0] = scale,
// sx[1] = 1 / scale; ldsx >= M rounded up to 128.
__device__ __forceinline__ void quant_group(const float (&v)[4], int n, uint8_t* q, float* s0, float* s1, float extra) {
    const int lane = threadIdx.x & 31;
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float s = fmaxf(amax, 1e-10f) / 448.f;
    uint32_t codes = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes |= (uint32_t)__nv_cvt_float_to_fp8(v[i] / s, __NV_SATFINITE, __NV_E4M3) << (8 * i);
    // Lane l holds inputs 4l .. 4l+3; stored byte b of group G takes input
    // 16G + PERM[b & 15]. Gather the 4 stored bytes of word l via shuffles.
    uint32_t out = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int b = 4 * lane + i, src = (b & ~15) + PERM[b & 15];
        const uint32_t w = __shfl_sync(0xffffffffu, codes, src >> 2);
        out |= ((w >> (8 * (src & 3))) & 0xffu) << (8 * i);
    }
    if (4 * lane < n) reinterpret_cast<uint32_t*>(q)[lane] = out;
    if (lane == 0) {
        *s0 = s * extra;
        *s1 = 1.f / (s * extra);
    }
}

extern "C" __global__ void __launch_bounds__(256)
pf_quant(const bf16* x, int ldx, int M, int K, uint8_t* __restrict__ q, float* __restrict__ sx, int ldsx) {
    pdl_wait();
    pdl_launch_dependents();
    const int KSB = (K + QK - 1) / QK;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= M * KSB) return;
    const int m = w / KSB, kb = w % KSB, n = min(QK, K - kb * QK);
    const bf16* row = x + (size_t)m * ldx + kb * QK;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (4 * lane < n) {
        const uint2 u = make_uint2(stream::ld_act_u32(row + 4 * lane), stream::ld_act_u32(row + 4 * lane + 2));
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
    }
    quant_group(v, n, q + (size_t)m * K + kb * QK, sx + (size_t)kb * ldsx + m, sx + (size_t)(KSB + kb) * ldsx + m, 1.f);
}

// Weight scales [S][KSB] -> swT [2][KSB][ldsw]: [0] scale, [1] 1 / scale.
extern "C" __global__ void pf_scales_t(const float* __restrict__ s, int S, int KSB, float* __restrict__ swT, int ldsw) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < KSB * ldsw; i += gridDim.x * blockDim.x) {
        const int kb = i / ldsw, j = i % ldsw;
        const float v = j < S ? s[(size_t)j * KSB + kb] : 1.f;
        swT[i] = v;
        swT[(size_t)KSB * ldsw + i] = 1.f / v;
    }
}

// ---------------------------------------------------------------------------
// GEMM core
// ---------------------------------------------------------------------------

template <int TM>
struct __align__(1024) Stage {
    uint8_t a[TM * BK];       // TM rows x 64 B, TMA 64-byte swizzle
    uint8_t b[NSTRIP * 512];  // 32 strips x one 64-input chunk
};
template <int TM, int NS>
struct Smem {
    Stage<TM> st[NS];
    float sx[2][2][TM];       // [k-block parity][scale, 1 / scale][row]
    float sw[2][2][NSTRIP];   // [k-block parity][scale, 1 / scale][strip slot]
    unsigned long long full[NS], empty[NS];
};
static_assert(sizeof(Smem<BM, ST>) == 101376, "update GEMM_SMEM_BYTES in crates/kernels/src/prefill.rs");
static_assert(sizeof(Smem<BM_UP, ST_UP>) == 43008, "update UP_SMEM_BYTES in crates/kernels/src/prefill.rs");

__device__ __forceinline__ unsigned sa(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(void* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(b)), "r"(n));
}
__device__ __forceinline__ void mbar_expect(void* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(void* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(b)) : "memory");
}
// A warp's release of a pipeline stage, before its empty-barrier arrive. The stage's reads (ldmatrix, ld.shared) are
// generic-proxy accesses; the TMA refill that reuses the stage writes through the async proxy, and the mbarrier
// release/acquire orders only the generic proxy. Without this fence the refill may land while a warp's reads of the
// old data are still outstanding: the bf16 prefill's run-to-run differences (seen in a standalone kernel repeat test,
// at 302 rows, 16 distinct results in 40 repeats unfenced, 1 fenced).
__device__ __forceinline__ void stage_release() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void mbar_wait(void* b, unsigned parity) {
    asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }" ::"r"(sa(b)),
                 "r"(parity)
                 : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int x, int y, void* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
            sa(dst)),
        "l"(map), "r"(x), "r"(y), "r"(sa(bar))
        : "memory");
}
__device__ __forceinline__ void tma3d(void* dst, const CUtensorMap* map, int x, int y, int z, void* bar) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
        "[%5];" ::"r"(sa(dst)),
        "l"(map), "r"(x), "r"(y), "r"(z), "r"(sa(bar))
        : "memory");
}
__device__ __forceinline__ void bulk(void* dst, const void* src, unsigned bytes, void* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(sa(dst)),
                 "l"(src), "r"(bytes), "r"(sa(bar))
                 : "memory");
}
__device__ __forceinline__ uint2 lds64(unsigned a) {
    uint2 v;
    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ float ldsf(unsigned a) {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a));
    return v;
}

// Where the B strips of an output tile come from (S = strips of the weight).
//  PLAIN: tile tn covers strips 32 tn .. 32 tn + 31; warp wn uses slots 8 wn .. 8 wn + 7.
//  STREAMS: (hc_pre up) tile tn covers column strips j = 8 tn .. 8 tn + 7 of each of the
//    4 streams (strip s * 320 + j at slot 8 s + j - 8 tn); warp wn uses the strips of
//    columns 2 wn, 2 wn + 1 in all 4 streams: slot 8 (ni / 2) + 2 wn + ni % 2.
//  PAIRS: (shared expert gate_up) the weight is S/2 gate strips then S/2 up strips;
//    tile tn covers pairs 16 tn .. 16 tn + 15 (gate at slots 0..15, up at 16..31);
//    warp wn uses pairs 4 wn .. 4 wn + 3: slot 16 (ni / 4) + 4 wn + ni % 4.
constexpr int PLAIN = 0, STREAMS = 1, PAIRS = 2;
template <int MODE>
struct BPolicy {
    static constexpr int BOXES = MODE == STREAMS ? 4 : MODE == PAIRS ? 2 : 1;
    static constexpr int BOX = NSTRIP / BOXES;
    static constexpr int JS = dgx_shape::HIDDEN / stream::STRIP_ROWS;  // column strips per stream (hc_pre up)
    __device__ static int tiles(int S) {
        return MODE == STREAMS ? JS / 8 : MODE == PAIRS ? (S / 2 + BOX - 1) / BOX : (S + NSTRIP - 1) / NSTRIP;
    }
    __device__ static int strip(int tn, int box, int S) {
        return MODE == STREAMS ? box * JS + tn * 8 : MODE == PAIRS ? box * (S / 2) + tn * BOX : tn * NSTRIP;
    }
    __device__ static int slot(int wn, int ni) {
        return MODE == STREAMS ? 8 * (ni >> 1) + 2 * wn + (ni & 1)
             : MODE == PAIRS   ? 16 * (ni >> 2) + 4 * wn + (ni & 3)
                               : wn * NI + ni;
    }
};

// Output tile staged in shared memory as BF16 (the pipeline buffers are free
// by then): row r of the tile, B slot sl, column c of that strip at
// T[r * TLD + 8 sl + c]. Rows 16-byte aligned; TLD pads against bank conflicts.
constexpr int TLD = BN + 8;
static_assert(BM * TLD * 2 + BM * 4 * 4 <= (int)sizeof(Stage<BM>) * ST, "epilogue staging fits");
static_assert(BM_UP * TLD * 2 <= (int)sizeof(Stage<BM_UP>) * ST_UP, "epilogue staging fits");

// Runs the main loop of one output tile, rounds it to BF16 into shared
// memory, and calls epi(T, m0, tn) with all threads after a barrier, so the
// epilogue can move 16-byte vectors of whole rows.
//
// BF (BF16 weights and activations, no scales): the stages keep their byte
// sizes, so a k-tile is 32 inputs. A is x [M][K] BF16 in natural order (a
// 64-byte row of the A box = 32 inputs); B is one 512-byte half of a BF16
// strip chunk (stream.cuh: half h of chunk c holds k16 steps 2h, 2h + 1), so
// k-tile kt is half index kt of the B map (pf::weight_map_bf16). The same
// ldmatrix and lds64 addresses then give mma.m16n8k16 BF16 fragments: A unit
// u = 2 kk + (lane >> 4) is inputs 16 kk + 8 (lane >> 4) .. + 7 of the k-tile,
// and the B words at lane * 16 + kk * 8 are step 2h + kk's b0, b1. The sum is
// plain FP32 accumulation over K in input order; sx, swT are unused (nullptr).
template <int TM, int NS, int MODE, bool BF = false, class Epi>
__device__ __forceinline__ void gemm_tile(const CUtensorMap* amap, const CUtensorMap* bmap, const float* sx, int ldsx,
                                          int M, int K, const float* swT, int ldsw, int S, int band DGX_RS_PARAM,
                                          Epi&& epi) {
    using BP = BPolicy<MODE>;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    Smem<TM, NS>& sm = *reinterpret_cast<Smem<TM, NS>*>(smem_raw);
    constexpr int MI = TM / WM / 16;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int mt = (M + TM - 1) / TM, ntl = BP::tiles(S);
    // Tile order: bands of `band` M tiles; inside a band M innermost, then N, so
    // a band's activations stay in L2 while the weights stream past.
    const int t = blockIdx.x;
    const int bandi = t / (band * ntl), r = t % (band * ntl);
    const int bm = min(band, mt - bandi * band);
    const int m0 = (bandi * band + r % bm) * TM, tn = r / bm;
    const int KT = K / (BF ? BK / 2 : BK), KSB = (K + QK - 1) / QK;

    if (tid == 0) {
        for (int i = 0; i < NS; i++) {
            mbar_init(&sm.full[i], 1);
            mbar_init(&sm.empty[i], WM * WN);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    // Weights and scales are constant; activations come from the previous
    // kernel, so the producer waits before the first load.
    pdl_wait();
    pdl_launch_dependents();

    auto issue = [&](int kt) {
        const int slot = kt % NS;
        // BF: no scales, so every k-tile is A + B bytes only.
        const bool first = !BF && (kt & 1) == 0;
        mbar_expect(&sm.full[slot], TM * BK + NSTRIP * 512 + (first ? 2 * TM * 4 + 2 * NSTRIP * 4 : 0));
        tma2d(sm.st[slot].a, amap, kt * BK, m0, &sm.full[slot]);
#pragma unroll
        for (int bx = 0; bx < BP::BOXES; ++bx)
            tma3d(sm.st[slot].b + bx * BP::BOX * 512, bmap, 0, kt, BP::strip(tn, bx, S), &sm.full[slot]);
        if (first) {
            const int kb = kt >> 1, p = kb & 1;
            bulk(sm.sx[p][0], sx + (size_t)kb * ldsx + m0, TM * 4, &sm.full[slot]);
            bulk(sm.sx[p][1], sx + (size_t)(KSB + kb) * ldsx + m0, TM * 4, &sm.full[slot]);
#pragma unroll
            for (int bx = 0; bx < BP::BOXES; ++bx) {
                const int s = BP::strip(tn, bx, S);
                bulk(sm.sw[p][0] + bx * BP::BOX, swT + (size_t)kb * ldsw + s, BP::BOX * 4, &sm.full[slot]);
                bulk(sm.sw[p][1] + bx * BP::BOX, swT + (size_t)(KSB + kb) * ldsw + s, BP::BOX * 4, &sm.full[slot]);
            }
        }
    };
    auto refill = [&](int kt) {  // at the start of k-tile kt: the slot of kt - 1 gets kt + NS - 1
        if (tid == 0 && kt + NS - 1 < KT) {
            if (kt >= 1) mbar_wait(&sm.empty[(kt - 1) % NS], ((kt - 1) / NS) & 1);
            issue(kt + NS - 1);
        }
    };
    if (tid == 0)
        for (int kt = 0; kt < NS - 1 && kt < KT; kt++) issue(kt);

    const int wm = warp / WN, wn = warp % WN;
    float acc[MI][NI][4];
#pragma unroll
    for (int a = 0; a < MI; a++)
#pragma unroll
        for (int b = 0; b < NI; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
    float fx[MI][2], fw[NI], rx[MI][2], rw[NI];
#pragma unroll
    for (int mi = 0; mi < MI; mi++) fx[mi][0] = fx[mi][1] = 0.f;
#pragma unroll
    for (int ni = 0; ni < NI; ni++) fw[ni] = 0.f;
    constexpr int DB = TM == BM;  // fragment double buffering for the 1-CTA-per-SM tiles
    uint32_t af[DB ? 2 : 1][MI][4], bf[DB ? 2 : 1][NI][2];

    // New k-block (its first k-tile kt): fx, fw become its scales and rx, rw
    // the old / new ratios for the rescale.
    auto load_scales = [&](int kt) {
        const int p = (kt >> 1) & 1;
#pragma unroll
        for (int mi = 0; mi < MI; mi++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int rr = wm * (TM / WM) + mi * 16 + (lane >> 2) + h * 8;
                rx[mi][h] = fx[mi][h] * ldsf(sa(&sm.sx[p][1][rr]));
                fx[mi][h] = ldsf(sa(&sm.sx[p][0][rr]));
            }
#pragma unroll
        for (int ni = 0; ni < NI; ni++) {
            const int sl = BP::slot(wn, ni);
            rw[ni] = fw[ni] * ldsf(sa(&sm.sw[p][1][sl]));
            fw[ni] = ldsf(sa(&sm.sw[p][0][sl]));
        }
    };
    auto load_frags = [&](int buf, int kt, int kk) {
        const unsigned base = sa(&sm.st[kt % NS]);
#pragma unroll
        for (int mi = 0; mi < MI; mi++) {
            const int rr = wm * (TM / WM) + mi * 16 + (lane & 15), u = kk * 2 + (lane >> 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(af[buf][mi][0]), "=r"(af[buf][mi][1]), "=r"(af[buf][mi][2]), "=r"(af[buf][mi][3])
                         : "r"(base + rr * 64 + ((u ^ ((rr >> 1) & 3)) << 4)));
        }
#pragma unroll
        for (int ni = 0; ni < NI; ni++) {
            const uint2 v = lds64(base + TM * BK + BP::slot(wn, ni) * 512 + lane * 16 + kk * 8);
            bf[buf][ni][0] = v.x;
            bf[buf][ni][1] = v.y;
        }
    };
    auto mma_step = [&](int buf, bool resc) {
        if constexpr (BF) {
#pragma unroll
            for (int ni = 0; ni < NI; ni++)
#pragma unroll
                for (int mi = 0; mi < MI; mi++)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},"
                        "{%0,%1,%2,%3};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(af[buf][mi][0]), "r"(af[buf][mi][1]), "r"(af[buf][mi][2]), "r"(af[buf][mi][3]),
                          "r"(bf[buf][ni][0]), "r"(bf[buf][ni][1]));
        } else {
#pragma unroll
        for (int ni = 0; ni < NI; ni++)
#pragma unroll
            for (int mi = 0; mi < MI; mi++) {
                if (resc) {  // just before this accumulator's first MMA of the new block
                    const float r0 = rx[mi][0] * rw[ni], r1 = rx[mi][1] * rw[ni];
                    acc[mi][ni][0] *= r0;
                    acc[mi][ni][1] *= r0;
                    acc[mi][ni][2] *= r1;
                    acc[mi][ni][3] *= r1;
                }
                asm volatile(
                    "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},"
                    "{%0,%1,%2,%3};"
                    : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                    : "r"(af[buf][mi][0]), "r"(af[buf][mi][1]), "r"(af[buf][mi][2]), "r"(af[buf][mi][3]),
                      "r"(bf[buf][ni][0]), "r"(bf[buf][ni][1]));
            }
        }
    };

    refill(0);
    mbar_wait(&sm.full[0], 0);
    if constexpr (!BF) load_scales(0);
    if (!DB) {
        // Two CTAs per SM hide the latency; one fragment buffer saves registers.
        for (int kt = 0; kt < KT; kt++) {
            if (kt > 0) {
                refill(kt);
                mbar_wait(&sm.full[kt % NS], (kt / NS) & 1);
                if constexpr (!BF)
                    if ((kt & 1) == 0) load_scales(kt);
            }
            load_frags(0, kt, 0);
            mma_step(0, (kt & 1) == 0 && kt > 0);
            load_frags(0, kt, 1);
            mma_step(0, false);
            stage_release();
            __syncwarp();
            if (lane == 0) mbar_arrive(&sm.empty[kt % NS]);
        }
    } else {
    load_frags(0, 0, 0);
    for (int kt = 0; kt < KT; kt++) {
        load_frags(1, kt, 1);
        mma_step(0, (kt & 1) == 0 && kt > 0);
        stage_release();
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[kt % NS]);
        if (kt + 1 < KT) {
            refill(kt + 1);
            mbar_wait(&sm.full[(kt + 1) % NS], ((kt + 1) / NS) & 1);
            if constexpr (!BF)
                if (((kt + 1) & 1) == 0) load_scales(kt + 1);
            load_frags(0, kt + 1, 0);
        }
        mma_step(1, false);
    }
    }
    __syncthreads();  // every warp is done reading the stages
    bf16* T = reinterpret_cast<bf16*>(smem_raw);
#pragma unroll
    for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int ni = 0; ni < NI; ni++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int r = wm * (TM / WM) + mi * 16 + (lane >> 2) + h * 8;
                const float f = BF ? 1.f : fx[mi][h] * fw[ni];
#if DGX_MODEL == DGX_MODEL_QWEN4
                // Per-channel row scales: weight row n = 8 * strip + 2 (lane & 3) + {0, 1}, the strip of B slot
                // `sl` (BPolicy). Applied to the K-complete FP32 sum, before the BF16 store every epilogue reads.
                // Slots past the weight's last strip (a partial last tile) keep their value; the epilogues drop them.
                const int sl = BP::slot(wn, ni), strip = BP::strip(tn, sl / BP::BOX, S) + sl % BP::BOX;
                const bool rs_on = rowscale != nullptr && strip < S;
                const int n = strip * 8 + 2 * (lane & 3);
                const float v0 = acc[mi][ni][2 * h] * f, v1 = acc[mi][ni][2 * h + 1] * f;
                *reinterpret_cast<__nv_bfloat162*>(T + r * TLD + sl * 8 + 2 * (lane & 3)) = __floats2bfloat162_rn(
                    rs_on ? v0 * __ldg(rowscale + n) : v0, rs_on ? v1 * __ldg(rowscale + n + 1) : v1);
#else
                *reinterpret_cast<__nv_bfloat162*>(T + r * TLD + BP::slot(wn, ni) * 8 + 2 * (lane & 3)) =
                    __floats2bfloat162_rn(acc[mi][ni][2 * h] * f, acc[mi][ni][2 * h + 1] * f);
#endif
            }
    __syncthreads();
    epi(T, m0, tn);
}

// 8 BF16 values <-> floats.
__device__ __forceinline__ void unpack8(uint4 u, float (&v)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        v[2 * i] = f.x, v[2 * i + 1] = f.y;
    }
}
__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const __nv_bfloat162 b = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
        w[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// ---------------------------------------------------------------------------
// gdn_in, qsa_in: BF16 out
// ---------------------------------------------------------------------------
// The *_w16 kernels are the BF16-weight variants (gemm_tile's BF): x [M][K]
// BF16 through pf::act_map_bf16, the weight through pf::weight_map_bf16, no
// sx / swT arguments.
template <bool BF>
__device__ __forceinline__ void pf_gemm_bf16_body(const CUtensorMap* amap, const CUtensorMap* bmap, const float* sx, int ldsx,
                                                  int M, int K, const float* __restrict__ swT, int ldsw, int S, bf16* out,
                                                  int ldo, int band DGX_RS_PARAM) {
    gemm_tile<BM, ST, PLAIN, BF>(amap, bmap, sx, ldsx, M, K, swT, ldsw, S, band DGX_RS_ARG, [&](const bf16* T, int m0, int tn) {
        const int N = S * 8, n0 = tn * BN;
        for (int v = threadIdx.x; v < BM * (BN / 8); v += NT) {
            const int r = v / (BN / 8), c = (v % (BN / 8)) * 8;
            if (m0 + r < M && n0 + c < N)
                *reinterpret_cast<uint4*>(out + (size_t)(m0 + r) * ldo + n0 + c) =
                    *reinterpret_cast<const uint4*>(T + r * TLD + c);
        }
    });
}
extern "C" __global__ void __launch_bounds__(NT, 1)
pf_gemm_bf16(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, const float* sx, int ldsx,
             int M, int K, const float* __restrict__ swT, int ldsw, int S, bf16* out, int ldo, int band DGX_RS_PARAM) {
    pf_gemm_bf16_body<false>(&amap, &bmap, sx, ldsx, M, K, swT, ldsw, S, out, ldo, band DGX_RS_ARG);
}
extern "C" __global__ void __launch_bounds__(NT, 1)
pf_gemm_bf16_w16(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, int M, int K, int S,
                 bf16* out, int ldo, int band DGX_RS_PARAM) {
    pf_gemm_bf16_body<true>(&amap, &bmap, nullptr, 0, M, K, nullptr, 0, S, out, ldo, band DGX_RS_ARG);
}

// ---------------------------------------------------------------------------
// proj_out: X_s[m][n] = bf16(X_s + bf16(y) * 2 sigmoid(inj[m][s] / 4))
// ---------------------------------------------------------------------------
template <bool BF>
__device__ __forceinline__ void pf_proj_out_body(const CUtensorMap* amap, const CUtensorMap* bmap, const float* sx, int ldsx,
                                                 int M, int K, const float* __restrict__ swT, int ldsw, int S, bf16* X,
                                                 int ldX, const bf16* inj, int ldinj, int band DGX_RS_PARAM) {
    gemm_tile<BM, ST, PLAIN, BF>(amap, bmap, sx, ldsx, M, K, swT, ldsw, S, band DGX_RS_ARG, [&](const bf16* T, int m0, int tn) {
        const int N = S * 8, n0 = tn * BN;
        // Per-row stream gates, in the shared memory after the staged tile.
        float(*gate)[4] = reinterpret_cast<float(*)[4]>(const_cast<bf16*>(T) + BM * TLD);
        for (int i = threadIdx.x; i < BM * 4; i += NT) {
            const int r = i >> 2, st = i & 3;
            gate[r][st] = m0 + r < M
                              ? 2.f / (1.f + __expf(-stream::ld_act_bf16(inj + (size_t)(m0 + r) * ldinj + st) * 0.25f))
                              : 0.f;
        }
        __syncthreads();
        for (int v = threadIdx.x; v < BM * (BN / 8); v += NT) {
            const int r = v / (BN / 8), c = (v % (BN / 8)) * 8;
            if (m0 + r >= M || n0 + c >= N) continue;
            float y[8];
            unpack8(*reinterpret_cast<const uint4*>(T + r * TLD + c), y);
#pragma unroll
            for (int st = 0; st < 4; st++) {
                uint4* p = reinterpret_cast<uint4*>(X + (size_t)(m0 + r) * ldX + st * N + n0 + c);
                float x[8];
                unpack8(stream::ld_act_u4(p), x);
                const float g = gate[r][st];
#pragma unroll
                for (int i = 0; i < 8; i++) x[i] += y[i] * g;
                *p = pack8(x);
            }
        }
    });
}
extern "C" __global__ void __launch_bounds__(NT, 1)
pf_proj_out(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, const float* sx, int ldsx,
            int M, int K, const float* __restrict__ swT, int ldsw, int S, bf16* X, int ldX, const bf16* inj, int ldinj,
            int band DGX_RS_PARAM) {
    pf_proj_out_body<false>(&amap, &bmap, sx, ldsx, M, K, swT, ldsw, S, X, ldX, inj, ldinj, band DGX_RS_ARG);
}
extern "C" __global__ void __launch_bounds__(NT, 1)
pf_proj_out_w16(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, int M, int K, int S,
                bf16* X, int ldX, const bf16* inj, int ldinj, int band DGX_RS_PARAM) {
    pf_proj_out_body<true>(&amap, &bmap, nullptr, 0, M, K, nullptr, 0, S, X, ldX, inj, ldinj, band DGX_RS_ARG);
}

// ---------------------------------------------------------------------------
// hc_pre
// ---------------------------------------------------------------------------
constexpr int HC = dgx_shape::HC, HS = dgx_shape::HIDDEN, HD = HC * HS, RANK = dgx_shape::RANK;

// Grouped Gemma RMS of the residual X [M][10240] and FP8 quantisation of
//   xn = bf16(y + y * hc_norm),  y = x * rrms_s
// (per row per 128 inputs, permuted as for pf_quant); rrms [M][4]. One block
// of 256 threads per row. With COMBINE, X first absorbs a pending block
// output b [M][2560] (combine, then norm):
//   X_s = bf16(X_s + b * 2 sigmoid(inj_s / 4))   (unit weight when inj is null)
// and is written back.
// With SMEM_B, b is one row [2560] in shared memory (pf_moe_finalize_hc) and ldb is unused.
// With W16 (i.e. the BF16-weight path), xn is stored as BF16 [M][10240] instead of FP8: q
// points to it (as bytes) and sx, ldsx are unused; the same xn values, unquantised.
template <bool COMBINE, bool SMEM_B = false, bool W16 = false>
__device__ __forceinline__ void hc_norm_body(bf16* X, int ldX, int M, const bf16* b, int ldb, const bf16* inj,
                                             const bf16* __restrict__ norm_w, float eps, uint8_t* __restrict__ q,
                                             float* __restrict__ sx, int ldsx, float* __restrict__ rrms) {
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (m >= M) return;
    __shared__ float part[8];
    __shared__ float rr[HC];
    // Each warp: half a stream (1280 inputs = 10 groups of 128).
    constexpr int HALF = HS / 2, NG = HALF / QK;  // inputs and quantisation groups per warp
    static_assert(HALF % QK == 0, "a warp's half stream must be whole quantisation groups");
    const int s = warp >> 1;
    bf16* row = X + (size_t)m * ldX;
    float gate = 1.f;
    if (COMBINE && inj != nullptr) gate = 2.f / (1.f + __expf(-stream::ld_act_bf16(inj + (size_t)m * HC + s) * 0.25f));
    float v[NG][4];
    float ss = 0.f;
#pragma unroll
    for (int g = 0; g < NG; g++) {
        const int k = warp * HALF + g * QK + 4 * lane;
        const uint2 u = make_uint2(stream::ld_act_u32(row + k), stream::ld_act_u32(row + k + 2));
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[g][0] = a.x, v[g][1] = a.y, v[g][2] = c.x, v[g][3] = c.y;
        if (COMBINE) {
            const bf16* bp = SMEM_B ? b + (k - s * HS) : b + (size_t)m * ldb + (k - s * HS);
            const uint2 ub = SMEM_B ? *reinterpret_cast<const uint2*>(bp) : make_uint2(stream::ld_act_u32(bp), stream::ld_act_u32(bp + 2));
            const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.x));
            const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.y));
            const float bv[4] = {b0.x, b0.y, b1.x, b1.y};
#pragma unroll
            for (int i = 0; i < 4; i++) v[g][i] = stream::bf16_round(v[g][i] + bv[i] * gate);
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[g][0], v[g][1]), o1 = __floats2bfloat162_rn(v[g][2], v[g][3]);
            *reinterpret_cast<uint2*>(row + k) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
        }
#pragma unroll
        for (int i = 0; i < 4; i++) ss = fmaf(v[g][i], v[g][i], ss);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    if (threadIdx.x < HC) {
        const float r = rsqrtf((part[2 * threadIdx.x] + part[2 * threadIdx.x + 1]) / HS + eps);
        rr[threadIdx.x] = r;
        rrms[(size_t)m * HC + threadIdx.x] = r;
    }
    __syncthreads();
    const float r = rr[s];
    const int KSB = HD / QK;
#pragma unroll
    for (int g = 0; g < NG; g++) {
        const int k = warp * HALF + g * QK + 4 * lane;
        float xn[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float y = v[g][i] * r;
            xn[i] = stream::bf16_round(fmaf(y, __bfloat162float(norm_w[k + i]), y));
        }
        if constexpr (W16) {
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(xn[0], xn[1]), o1 = __floats2bfloat162_rn(xn[2], xn[3]);
            *reinterpret_cast<uint2*>(reinterpret_cast<bf16*>(q) + (size_t)m * HD + k) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
        } else {
        const int kb = warp * NG + g;
        quant_group(xn, QK, q + (size_t)m * HD + kb * QK, sx + (size_t)kb * ldsx + m, sx + (size_t)(KSB + kb) * ldsx + m,
                    1.f);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
pf_hc_norm_quant(const bf16* X, int ldX, int M, const bf16* __restrict__ norm_w, float eps, uint8_t* __restrict__ q,
                 float* __restrict__ sx, int ldsx, float* __restrict__ rrms) {
    hc_norm_body<false>(const_cast<bf16*>(X), ldX, M, nullptr, 0, nullptr, norm_w, eps, q, sx, ldsx, rrms);
}

// X += b * 2 sigmoid(inj / 4) (inj may be null: unit weight), written back, then as pf_hc_norm_quant.
extern "C" __global__ void __launch_bounds__(256)
pf_hc_combine_norm_quant(bf16* X, int ldX, int M, const bf16* b, int ldb, const bf16* inj,
                         const bf16* __restrict__ norm_w, float eps, uint8_t* __restrict__ q, float* __restrict__ sx,
                         int ldsx, float* __restrict__ rrms) {
    hc_norm_body<true>(X, ldX, M, b, ldb, inj, norm_w, eps, q, sx, ldsx, rrms);
}

// The BF16-weight path's twins: xn [M][10240] BF16 (pf::act_map_bf16 reads it for pf_hc_down_w16).
extern "C" __global__ void __launch_bounds__(256)
pf_hc_norm_w16(const bf16* X, int ldX, int M, const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ xn,
               float* __restrict__ rrms) {
    hc_norm_body<false, false, true>(const_cast<bf16*>(X), ldX, M, nullptr, 0, nullptr, norm_w, eps,
                                     reinterpret_cast<uint8_t*>(xn), nullptr, 0, rrms);
}
extern "C" __global__ void __launch_bounds__(256)
pf_hc_combine_norm_w16(bf16* X, int ldX, int M, const bf16* b, int ldb, const bf16* inj, const bf16* __restrict__ norm_w,
                       float eps, bf16* __restrict__ xn, float* __restrict__ rrms) {
    hc_norm_body<true, false, true>(X, ldX, M, b, ldb, inj, norm_w, eps, reinterpret_cast<uint8_t*>(xn), nullptr, 0, rrms);
}

// moe_pf_finalize fused with the next hc_pre's combine: one block of 256
// threads per row computes the row's MoE output
//   b = bf16(sum over k = 0..9 of w[k] * y[pos_of[k]] (each product rounded, added in
//       rank order) + sw * shared_y)                       (as moe_pf_finalize)
// into shared memory, then runs pf_hc_combine_norm_quant on it: X_s += b 2 sigmoid(inj_s / 4),
// written back, and the next mixer's norm, FP8 xn and row RMS. b never reaches DRAM,
// which saves its write and read (2 x 41.9 MB at 8,192 rows). Bit-identical to the pair:
// the same sums in the same order, and b is read back as the same BF16 values.
// Row r of the piece: y rows by pos_of [r][10], w [r][10], shared_w [r], shared_y row r
// (null: routed experts only), X, inj, q, rrms at row r and sx at column r (the caller
// offsets them for a piece starting at row r0; ldsx is the pass's).
extern "C" __global__ void __launch_bounds__(256)
pf_moe_finalize_hc(const bf16* y, const int* pos_of, const float* w, const bf16* shared_y, int ld_shared,
                   const float* shared_w, bf16* X, int ldX, int M, const bf16* inj, const bf16* __restrict__ norm_w,
                   float eps, uint8_t* __restrict__ q, float* __restrict__ sx, int ldsx, float* __restrict__ rrms) {
    constexpr int TOPK = dgx_shape::TOPK;
    __shared__ __align__(16) uint16_t brow[HS];  // b as BF16 bits
    pdl_wait();
    const int m = blockIdx.x;
    if (m >= M) return;
    for (int c8 = threadIdx.x; c8 < HS / 8; c8 += blockDim.x) {
        const int c = c8 * 8;
        float acc[8] = {};
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const size_t p = (size_t)(int)stream::ld_act_u32(pos_of + (size_t)m * TOPK + k);
            const float wk = __uint_as_float(stream::ld_act_u32(w + (size_t)m * TOPK + k));
            const uint4 v = stream::ld_act_u4(y + p * HS + c);
            const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[2 * i] = __fadd_rn(acc[2 * i], __fmul_rn(wk, __uint_as_float(vv[i] << 16)));
                acc[2 * i + 1] = __fadd_rn(acc[2 * i + 1], __fmul_rn(wk, __uint_as_float(vv[i] & 0xFFFF0000u)));
            }
        }
        if (shared_y) {
            const float sw = __uint_as_float(stream::ld_act_u32(shared_w + m));
            const uint4 v = stream::ld_act_u4(shared_y + (size_t)m * ld_shared + c);
            const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[2 * i] = __fadd_rn(acc[2 * i], __fmul_rn(sw, __uint_as_float(vv[i] << 16)));
                acc[2 * i + 1] = __fadd_rn(acc[2 * i + 1], __fmul_rn(sw, __uint_as_float(vv[i] & 0xFFFF0000u)));
            }
        }
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
            o[i] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint4*>(brow + c) = make_uint4(o[0], o[1], o[2], o[3]);
    }
    __syncthreads();
    hc_norm_body<true, true>(X, ldX, M, reinterpret_cast<const bf16*>(brow), 0, inj, norm_w, eps, q, sx, ldsx, rrms);
}
// The BF16-weight path's twin: xn [M][10240] BF16 instead of FP8 q and sx. A copy of pf_moe_finalize_hc's body, not a
// shared template: moving that kernel's body into a device function changed its SASS (instruction scheduling), and the
// FP8 kernels must stay SASS-identical to v1.2/main.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_finalize_hc_w16(const bf16* y, const int* pos_of, const float* w, const bf16* shared_y, int ld_shared,
                       const float* shared_w, bf16* X, int ldX, int M, const bf16* inj, const bf16* __restrict__ norm_w,
                       float eps, bf16* __restrict__ xn, float* __restrict__ rrms) {
    constexpr int TOPK = dgx_shape::TOPK;
    __shared__ __align__(16) uint16_t brow[HS];  // b as BF16 bits
    pdl_wait();
    const int m = blockIdx.x;
    if (m >= M) return;
    for (int c8 = threadIdx.x; c8 < HS / 8; c8 += blockDim.x) {
        const int c = c8 * 8;
        float acc[8] = {};
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const size_t p = (size_t)(int)stream::ld_act_u32(pos_of + (size_t)m * TOPK + k);
            const float wk = __uint_as_float(stream::ld_act_u32(w + (size_t)m * TOPK + k));
            const uint4 v = stream::ld_act_u4(y + p * HS + c);
            const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[2 * i] = __fadd_rn(acc[2 * i], __fmul_rn(wk, __uint_as_float(vv[i] << 16)));
                acc[2 * i + 1] = __fadd_rn(acc[2 * i + 1], __fmul_rn(wk, __uint_as_float(vv[i] & 0xFFFF0000u)));
            }
        }
        if (shared_y) {
            const float sw = __uint_as_float(stream::ld_act_u32(shared_w + m));
            const uint4 v = stream::ld_act_u4(shared_y + (size_t)m * ld_shared + c);
            const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[2 * i] = __fadd_rn(acc[2 * i], __fmul_rn(sw, __uint_as_float(vv[i] << 16)));
                acc[2 * i + 1] = __fadd_rn(acc[2 * i + 1], __fmul_rn(sw, __uint_as_float(vv[i] & 0xFFFF0000u)));
            }
        }
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
            o[i] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint4*>(brow + c) = make_uint4(o[0], o[1], o[2], o[3]);
    }
    __syncthreads();
    hc_norm_body<true, true, true>(X, ldX, M, reinterpret_cast<const bf16*>(brow), 0, inj, norm_w, eps,
                                   reinterpret_cast<uint8_t*>(xn), nullptr, 0, rrms);
}

// down (+ inject): N = 328 (41 strips; inject rows 320..323, 324..327 padding)
//   act[m][r] = bf16(silu(bf16(lora) / 4)) for r < 320,  inj[m][i] = bf16(.) for r = 320 + i.
template <bool BF>
__device__ __forceinline__ void pf_hc_down_body(const CUtensorMap* amap, const CUtensorMap* bmap, const float* sx, int ldsx,
                                                int M, const float* __restrict__ swT, int ldsw, int S, bf16* act, int ldact,
                                                bf16* inj, int band) {
    gemm_tile<BM, ST, PLAIN, BF>(amap, bmap, sx, ldsx, M, HD, swT, ldsw, S, band DGX_RS_NULL, [&](const bf16* T, int m0, int tn) {
        const int nout = S >= RANK / stream::STRIP_ROWS + 1 ? RANK + HC : RANK, n0 = tn * BN;  // 41 strips = down + inject
        for (int v = threadIdx.x; v < BM * (BN / 8); v += NT) {
            const int r = v / (BN / 8), c = (v % (BN / 8)) * 8, n = n0 + c;
            if (m0 + r >= M || n >= nout) continue;
            float y[8];
            unpack8(*reinterpret_cast<const uint4*>(T + r * TLD + c), y);
            if (n < RANK) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float t = y[i] * (1.f / HC);
                    y[i] = t / (1.f + __expf(-t));
                }
                *reinterpret_cast<uint4*>(act + (size_t)(m0 + r) * ldact + n) = pack8(y);
            } else {
#pragma unroll
                for (int i = 0; i < HC; i++) inj[(size_t)(m0 + r) * HC + i] = __float2bfloat16_rn(y[i]);
            }
        }
    });
}
extern "C" __global__ void __launch_bounds__(NT, 1)
pf_hc_down(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, const float* sx, int ldsx,
           int M, const float* __restrict__ swT, int ldsw, int S, bf16* act, int ldact, bf16* inj, int band) {
    pf_hc_down_body<false>(&amap, &bmap, sx, ldsx, M, swT, ldsw, S, act, ldact, inj, band);
}
// BF16 weights: amap over xn [M][10240] BF16 (pf_hc_norm_w16 and twins), the weight through pf::weight_map_bf16.
extern "C" __global__ void __launch_bounds__(NT, 1)
pf_hc_down_w16(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, int M, int S, bf16* act,
               int ldact, bf16* inj, int band) {
    pf_hc_down_body<true>(&amap, &bmap, nullptr, 0, M, nullptr, 0, S, act, ldact, inj, band);
}

// up + gated mix: gate = bf16(act W_up^T) [M][10240];
//   block_in[m][j] = bf16(1/4 sum_s sigmoid(gate_s[j]) * xn_s[j]),  xn as in pf_hc_norm_quant.
template <bool BF>
__device__ __forceinline__ void pf_hc_up_body(const CUtensorMap* amap, const CUtensorMap* bmap, const float* sx, int ldsx,
                                              int M, const float* __restrict__ swT, int ldsw, const bf16* X, int ldX,
                                              const float* rrms, const bf16* __restrict__ norm_w, bf16* block_in, int ldb,
                                              int band) {
    gemm_tile<BM_UP, ST_UP, STREAMS, BF>(amap, bmap, sx, ldsx, M, RANK, swT, ldsw, HC * BPolicy<STREAMS>::JS, band DGX_RS_NULL,
                    [&](const bf16* T, int m0, int tn) {
                        const int j0 = tn * 64;
                        // 1024 vectors (128 rows x 8) over 256 threads: each thread's 4
                        // vectors x 4 streams of X are requested before any is used.
                        constexpr int PER = BM_UP * 8 / NT;
                        uint4 xv[PER][HC];
#pragma unroll
                        for (int i = 0; i < PER; i++) {
                            const int v = threadIdx.x + i * NT, r = v >> 3, c = (v & 7) * 8, m = m0 + r;
#pragma unroll
                            for (int st = 0; st < HC; st++)
                                xv[i][st] = m < M ? stream::ld_act_u4(X + (size_t)m * ldX + st * HS + j0 + c) : make_uint4(0, 0, 0, 0);
                        }
#pragma unroll
                        for (int i = 0; i < PER; i++) {
                            const int v = threadIdx.x + i * NT, r = v >> 3, c = (v & 7) * 8, m = m0 + r;
                            if (m >= M) continue;
                            float mix[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                            for (int st = 0; st < HC; st++) {
                                const int col = st * HS + j0 + c;
                                float g[8], x[8], w[8];
                                unpack8(*reinterpret_cast<const uint4*>(T + r * TLD + st * 64 + c), g);
                                unpack8(xv[i][st], x);
                                unpack8(__ldg(reinterpret_cast<const uint4*>(norm_w + col)), w);
                                const float rs = __ldg(rrms + (size_t)m * HC + st);
#pragma unroll
                                for (int k = 0; k < 8; k++) {
                                    const float y = x[k] * rs;
                                    const float xn = stream::bf16_round(fmaf(y, w[k], y));
                                    mix[k] = fmaf(1.f / (1.f + __expf(-g[k])), xn, mix[k]);
                                }
                            }
#pragma unroll
                            for (int k = 0; k < 8; k++) mix[k] *= 1.f / HC;
                            *reinterpret_cast<uint4*>(block_in + (size_t)m * ldb + j0 + c) = pack8(mix);
                        }
                    });
}
extern "C" __global__ void __launch_bounds__(NT, 2)
pf_hc_up(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, const float* sx, int ldsx,
         int M, const float* __restrict__ swT, int ldsw, const bf16* X, int ldX, const float* rrms,
         const bf16* __restrict__ norm_w, bf16* block_in, int ldb, int band) {
    pf_hc_up_body<false>(&amap, &bmap, sx, ldsx, M, swT, ldsw, X, ldX, rrms, norm_w, block_in, ldb, band);
}
// BF16 weights: amap over act [M][320] BF16 (pf_hc_down_w16's output; pf::act_map_bf16 with 64-row boxes), the up
// weight through pf::weight_map_bf16 with 8-strip boxes. No activation quantisation between down and up.
extern "C" __global__ void __launch_bounds__(NT, 2)
pf_hc_up_w16(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, int M, const bf16* X,
             int ldX, const float* rrms, const bf16* __restrict__ norm_w, bf16* block_in, int ldb, int band) {
    pf_hc_up_body<true>(&amap, &bmap, nullptr, 0, M, nullptr, 0, X, ldX, rrms, norm_w, block_in, ldb, band);
}

// Experimental (off by default; turned on only if the prefill-path KL gate
// passes with it): as pf_hc_up, but the gated mix takes xn from the FP8 copy
// pf_hc_(combine_)norm_quant wrote (qx, scales sxx with stride ldsx) instead
// of recomputing it from BF16 X: half the bytes, FP8 error on block_in.
extern "C" __global__ void __launch_bounds__(NT, 2)
pf_hc_up_q(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, const float* sx, int ldsx,
           int M, const float* __restrict__ swT, int ldsw, const uint8_t* qx, const float* sxx, bf16* block_in, int ldb,
           int band) {
    gemm_tile<BM_UP, ST_UP, STREAMS>(&amap, &bmap, sx, ldsx, M, RANK, swT, ldsw, HC * BPolicy<STREAMS>::JS, band DGX_RS_NULL,
                    [&](const bf16* T, int m0, int tn) {
                        const int j0 = tn * 64;
                        constexpr int PER = BM_UP * 8 / NT;
                        uint4 qv[PER][HC];
#pragma unroll
                        for (int i = 0; i < PER; i++) {
                            const int v = threadIdx.x + i * NT, r = v >> 3, c = (v & 7) * 8, m = m0 + r;
#pragma unroll
                            for (int st = 0; st < HC; st++)
                                qv[i][st] = m < M ? stream::ld_act_u4(qx + (size_t)m * HD + ((st * HS + j0 + c) & ~15))
                                                  : make_uint4(0, 0, 0, 0);
                        }
#pragma unroll
                        for (int i = 0; i < PER; i++) {
                            const int v = threadIdx.x + i * NT, r = v >> 3, c = (v & 7) * 8, m = m0 + r;
                            if (m >= M) continue;
                            float mix[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                            for (int st = 0; st < HC; st++) {
                                const int col = st * HS + j0 + c, half = (col >> 3) & 1;
                                const float scale = __uint_as_float(stream::ld_act_u32(sxx + (size_t)(col / QK) * ldsx + m));
                                const uint32_t w4[4] = {qv[i][st].x, qv[i][st].y, qv[i][st].z, qv[i][st].w};
                                float g[8];
                                unpack8(*reinterpret_cast<const uint4*>(T + r * TLD + st * 64 + c), g);
#pragma unroll
                                for (int k = 0; k < 8; k++) {
                                    // Physical input p = 8 half + k sits at stored byte 4 (p % 8 / 2) + (p & 1) + 2 (p >= 8).
                                    const int sb = 4 * (k >> 1) + (k & 1) + 2 * half;
                                    const uint32_t code = (w4[sb >> 2] >> (8 * (sb & 3))) & 0xffu;
                                    __nv_fp8_e4m3 f8;
                                    f8.__x = (__nv_fp8_storage_t)code;
                                    const float xn = float(f8) * scale;
                                    mix[k] = fmaf(1.f / (1.f + __expf(-g[k])), xn, mix[k]);
                                }
                            }
#pragma unroll
                            for (int k = 0; k < 8; k++) mix[k] *= 1.f / HC;
                            *reinterpret_cast<uint4*>(block_in + (size_t)m * ldb + j0 + c) = pack8(mix);
                        }
                    });
}

// Shared expert gate_up + SwiGLU (silu(gate) * up): the weight is gate_proj
// (S/2 strips) then up_proj (S/2 strips), K = 2560;
//   h[m][j] = bf16(silu(g) * u),  g = bf16(x Wg^T)[j], u = bf16(x Wu^T)[j],  j < S/2 * 8.
template <bool BF>
__device__ __forceinline__ void pf_gemm_swiglu_body(const CUtensorMap* amap, const CUtensorMap* bmap, const float* sx,
                                                    int ldsx, int M, int K, const float* __restrict__ swT, int ldsw, int S,
                                                    bf16* h, int ldh, int band DGX_RS_PARAM) {
    gemm_tile<BM, ST, PAIRS, BF>(amap, bmap, sx, ldsx, M, K, swT, ldsw, S, band DGX_RS_ARG, [&](const bf16* T, int m0, int tn) {
        const int NH = S / 2 * 8, j0 = tn * 128;  // 16 pairs x 8 columns per tile
        for (int v = threadIdx.x; v < BM * 16; v += NT) {
            const int r = v >> 4, c = (v & 15) * 8;
            if (m0 + r >= M || j0 + c >= NH) continue;
            float g[8], u[8], o[8];
            unpack8(*reinterpret_cast<const uint4*>(T + r * TLD + c), g);
            unpack8(*reinterpret_cast<const uint4*>(T + r * TLD + 128 + c), u);
#pragma unroll
            for (int k = 0; k < 8; k++) o[k] = g[k] / (1.f + __expf(-g[k])) * u[k];
            *reinterpret_cast<uint4*>(h + (size_t)(m0 + r) * ldh + j0 + c) = pack8(o);
        }
    });
}
extern "C" __global__ void __launch_bounds__(NT, 1)
pf_gemm_swiglu(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, const float* sx,
               int ldsx, int M, int K, const float* __restrict__ swT, int ldsw, int S, bf16* h, int ldh, int band DGX_RS_PARAM) {
    pf_gemm_swiglu_body<false>(&amap, &bmap, sx, ldsx, M, K, swT, ldsw, S, h, ldh, band DGX_RS_ARG);
}
extern "C" __global__ void __launch_bounds__(NT, 1)
pf_gemm_swiglu_w16(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, int M, int K, int S,
                   bf16* h, int ldh, int band DGX_RS_PARAM) {
    pf_gemm_swiglu_body<true>(&amap, &bmap, nullptr, 0, M, K, nullptr, 0, S, h, ldh, band DGX_RS_ARG);
}

}  // namespace pf

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda.h>, <cuda_fp8.h>.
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
