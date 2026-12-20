// hc_pre: the fused hyper-connection mixer, one launch per sublayer.
//
// Maths (the gated residual mix of the hyper-connection streams), for each
// row m of the 4 x 2560 residual X and stream s:
//   rrms_s = rsqrt(mean(X_s^2) + eps)
//   xn_s   = bf16(y + y * hc_norm_s),  y = X_s * rrms_s         grouped Gemma RMS
//   lora   = bf16(xn @ Wdown^T)        10240 -> 320
//   inj    = bf16(xn @ Winject^T)      10240 -> 4 (absent for the final mixer)
//   a      = bf16(silu(lora / 4))
//   gate   = bf16(a @ Wup^T)           320 -> 10240
//   block_in[j] = bf16(1/4 * sum_s sigmoid(gate_s[j]) * xn_s[j])
// Down and inject are one packed FP8 weight: 40 down strips, then (if present)
// one inject strip whose rows 4..7 are zero. Up is a packed FP8 weight with
// K = 320 (5 chunks per strip). Layout: stream.cuh.
//
// Work split: 48 blocks of 512 threads, one per SM, all resident (the kernel
// uses grid-wide barriers). Warps 0..13 are compute warps, 14..15 loaders.
//   Phase A: block b = 16 * rg + ks owns the down strips of row group rg (of
//     3) over inputs ks*640 .. +640 (a quarter of stream ks / 4); compute warp
//     w owns one strip, whose 10 chunks it loads into registers before
//     griddepcontrol.wait. The block computes the RMS of its stream, xn of its
//     slice, and partial sums into P[ks].
//   Phase B (after barrier 1, compute warps): every (m, output) sums its 16
//     partials in K order, then SiLU or injection; each block also computes
//     xn of its phase C columns for all four streams.
//   Phase C (after barrier 2, all warps): block b owns 6 or 7 eight-wide
//     column strips j of all 4 streams of Wup and writes block_in.
// The loader warps copy the block's 70 KB of Wup into shared memory with
// cp.async, one group per chunk and at most two groups in flight, starting
// once the compute warps have issued the down weights and X. More in flight
// would make the compute warps' latency-bound loads (X, P) queue behind it.
// Phase C consumes chunk c as soon as its group lands.
//
// hc_pre_x2 (the BF16-dense option) takes FP8x2 down and up weights
// (stream.cuh): the same arguments, the lo terms following the hi terms. The
// hi terms move as above. Each compute warp loads its down strip's lo chunks
// after the RMS pass (registers would not hold both terms and the X rows at
// once), and the phase C warps load their up strips' lo chunks from global
// memory into registers right after barrier 1, so the loads land during
// phase B; the lo scales sit in SmemLo, after Smem. Every chunk's lo product
// follows its hi product, so the summation order is fixed as in hc_pre.
//
// hc_pre_bf16 (the bf16 dense mode only) takes BF16 strip-layout down and up
// weights (stream.cuh) and moves each chunk's two halves as hc_pre_x2 moves
// a chunk's hi and lo terms; no scales are read (hc_pre_body's BF notes).
#include "stream.cuh"
#include "shapes.cuh"

namespace hc {

using bf16 = __nv_bfloat16;
using namespace stream;

constexpr int HC = dgx_shape::HC, HS = dgx_shape::HIDDEN, D = HC * HS, RANK = dgx_shape::RANK;
constexpr int NTHREADS = 512;
// Warps 0..COMPUTE_WARPS-1 own a down strip each (at most ceil(down strips / ROW_GROUPS) per row
// group) and run phases A and B; the remaining warps only load the up weights. All 16 run phase C.
// Qwen3.8: 14 compute warps (0..13), loaders 14 and 15. Qwen4: 12 compute warps (0..11), loaders 12..15.
// Tuning (shapes.def T_HC_*), with the constraints asserted below:
//   COMPUTE_WARPS >= ceil((RANK / STRIP_ROWS + 1) / ROW_GROUPS): every row group's strips get a warp;
//   2 * MAX_JS <= COMPUTE_WARPS: the compute warps own phase C strips in the x2 lo-chunk prefetch;
//   MAX_JS >= ceil(JSTRIPS / 48): a block's column strips js0..js1 = JSTRIPS * b / 48 differ by at most MAX_JS.
// Qwen3.8: ceil(41 / 3) = 14 <= 14; 2 * 7 = 14 <= 14; ceil(320 / 48) = 7 <= 7.
// Qwen4:   ceil(33 / 3) = 11 and 2 * 6 = 12, so COMPUTE_WARPS >= 12 (12 chosen, the smallest that holds
//          both; 14 would also hold, with 2 loader warps as for Qwen3.8; unmeasured);
//          ceil(256 / 48) = ceil(5.33) = 6 = MAX_JS.
constexpr int COMPUTE_WARPS = dgx_shape::T_HC_COMPUTE_WARPS, COMPUTE_THREADS = COMPUTE_WARPS * 32;
constexpr int DOWN_KCH = D / CHUNK_K, DOWN_KSB = D / SCALE_K;  // Qwen3.8: 160, 80. Qwen4: 128, 64
// KSLICES * ROW_GROUPS must equal the grid of 48 blocks; KSLICES % HC == 0 (a K slice stays inside one
// stream) and SLICE % CHUNK_K == 0. Qwen3.8: SLICE 640, SLICE_CH 10. Qwen4: SLICE 8192 / 16 = 512, SLICE_CH 8.
constexpr int KSLICES = dgx_shape::T_HC_KSLICES, SLICE = D / KSLICES, SLICE_CH = SLICE / CHUNK_K;
constexpr int ROW_GROUPS = dgx_shape::T_HC_ROW_GROUPS;
constexpr int UP_KCH = RANK / CHUNK_K, UP_KSB = ksb(RANK);  // Qwen3.8: 5, 3. Qwen4: 4, 2
constexpr int JSTRIPS = HS / STRIP_ROWS;                     // Qwen3.8: 320. Qwen4: 256
constexpr int MAX_JS = dgx_shape::T_HC_MAX_JS;               // Qwen3.8: ceil(320 / 48) = 7. Qwen4: ceil(256 / 48) = 6
constexpr int P_LD = (RANK / STRIP_ROWS + 1) * STRIP_ROWS;   // down outputs incl. padding (one inject strip): Qwen3.8 328, Qwen4 264
constexpr int XS_LD = SLICE + 8;                             // bf16; Qwen3.8 324 words, Qwen4 260 words: both 4 mod 32 banks
static_assert(KSLICES * ROW_GROUPS == 48, "hc_pre: the blocks are KSLICES K slices x ROW_GROUPS row groups, one per SM");
static_assert(KSLICES % HC == 0 && D == KSLICES / HC * SLICE * HC, "hc_pre: a K slice must lie inside one stream");
static_assert(SLICE % CHUNK_K == 0 && SLICE_CH % 2 == 0, "hc_pre: a K slice is whole 64-input chunks and whole 128-input scale blocks");
static_assert(SLICE % 8 == 0, "hc_pre: the norm slice is copied as 16-byte pieces");
static_assert(HS / 8 % 32 == 0, "hc_pre: a stream row is a whole number of 16-byte vectors per lane");
static_assert(COMPUTE_WARPS * ROW_GROUPS >= RANK / STRIP_ROWS + 1, "hc_pre: every down strip needs a compute warp");
static_assert(2 * MAX_JS <= COMPUTE_WARPS, "hc_pre: compute warps own the phase C strips in the x2 lo prefetch");
static_assert(COMPUTE_WARPS <= NTHREADS / 32 - 1, "hc_pre: at least one loader warp");
static_assert(MAX_JS * 48 >= JSTRIPS, "hc_pre: MAX_JS covers the column strips of one block");
static_assert(2 * MAX_JS <= NTHREADS / 32, "hc_pre: phase C gives each strip two warps");
static_assert(SLICE_CH <= 32, "hc_pre: one lane per chunk scale of a slice");
static_assert(UP_KCH >= 1 && UP_KCH <= 5, "hc_pre: the loader's cp.async wait_group switch covers 1 to 5 up chunks");
static_assert(RANK % CHUNK_K == 0, "hc_pre: the up weight's K is whole chunks");

struct Smem {
    uint4 up[MAX_JS * HC * UP_KCH * 32];
    float up_scale[MAX_JS * HC][UP_KSB];
    union {
        bf16 xs[16][XS_LD];                // phase A: xn of this block's K slice, 16 rows
        bf16 xmix[32][HC][MAX_JS * 8];     // phase C: xn of this block's columns, all streams
    } u;
    float down_scale[COMPUTE_WARPS][SLICE_CH];
    float mix_half[MAX_JS][16][8];
    bf16 norm[SLICE];  // hc_norm over this block's K slice
    float rrms[32];
};

// hc_pre_x2 only, after Smem in dynamic shared memory: the lo terms' scales.
struct SmemLo {
    float down_scale[COMPUTE_WARPS][SLICE_CH];
    float up_scale[MAX_JS * HC][UP_KSB];
};

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(s), "l"(gmem) : "memory");
}

// A fragments for local chunk c of the 16 rows held in xs (rows >= mrows zero).
template <int MT>
__device__ __forceinline__ void xs_afrag(AFrag<MT>& a, const bf16 (*xs)[XS_LD], int mrows, int c) {
    const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int k = c * CHUNK_K + t * 16 + 2 * q;
#pragma unroll
        for (int h = 0; h < (MT == 8 ? 1 : 2); ++h) {
            const int m = g + h * 8;
            uint32_t lo = 0, hi = 0;
            if (m < mrows) {
                lo = *reinterpret_cast<const uint32_t*>(&xs[m][k]);
                hi = *reinterpret_cast<const uint32_t*>(&xs[m][k + 8]);
            }
            if (MT == 8) {
                a.r[t][0][0] = lo;
                a.r[t][0][1] = hi;
            } else {
                a.r[t][0][h] = lo;
                a.r[t][0][2 + h] = hi;
            }
        }
    }
}

// xn for one element: Gemma RMS with the (1 + w) affine, rounded to BF16.
__device__ __forceinline__ float xn_of(float x, float rrms, float w) {
    const float y = x * rrms;
    return bf16_round(fmaf(y, w, y));
}

// MT: largest M accepted (8, 16 or 32); rows are processed in groups of up
// to 16 (GT rows per group). TERMS = 2: wd / sd and wu / su are FP8x2 weights
// (down_strips and HC * JSTRIPS strips).
// BF (TERMS = 2): wd and wu are BF16 strip-layout weights (stream.cuh); sd and su are not read. A BF16 chunk's two
// 512-byte halves move as an FP8x2 chunk's hi and lo terms do: half 0 where the hi term goes (down: registers
// before griddepcontrol.wait; up: shared memory by the loader warps), half 1 where the lo term goes (down: registers
// after the RMS pass; up: registers after barrier 1). Each chunk's product starts from zero and is added unscaled
// (chunk_mma_bf16), so the summation order is hc_pre's.
template <int MT, int TERMS = 1, bool BF = false>
__device__ __forceinline__ void hc_pre_body(const bf16* X, int ldX, int M,
                                            const bf16* __restrict__ norm_w, const uint4* __restrict__ wd,
                                            const float* __restrict__ sd, int down_strips,
                                            const uint4* __restrict__ wu, const float* __restrict__ su,
                                            bf16* block_in, int ldb, bf16* inj,
                                            float eps, float* __restrict__ P, float* __restrict__ rrms_g,
                                            bf16* __restrict__ act, unsigned* __restrict__ barrier) {
    static_assert(TERMS == 1 || TERMS == 2, "one FP8 term, or an FP8x2 pair");
    static_assert(!BF || TERMS == 2, "a BF16 chunk moves as an FP8x2 pair: TERMS = 2");
    constexpr int GT = MT < 16 ? MT : 16;  // rows per group
    constexpr int XV = HS / 8 / 32;          // 16-byte vectors per lane per stream row
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
    SmemLo& slo = *reinterpret_cast<SmemLo*>(smem_raw + sizeof(Smem));  // TERMS == 2 only
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.x, ks = b % KSLICES, rg = b / KSLICES;
    const int stream_d = ks / (KSLICES / HC), quarter = ks % (KSLICES / HC);
    const int js0 = (int)((long long)JSTRIPS * b / gridDim.x), js1 = (int)((long long)JSTRIPS * (b + 1) / gridDim.x);
    const int njs = js1 - js0;
    // The lo terms (TERMS == 2).
    const uint4* wd_lo = TERMS == 2 && !BF ? x2_lo_codes(wd, down_strips, DOWN_KCH) : nullptr;
    const float* sd_lo = TERMS == 2 && !BF ? x2_lo_scales(sd, down_strips, DOWN_KCH) : nullptr;
    const uint4* wu_lo = TERMS == 2 && !BF ? x2_lo_codes(wu, HC * JSTRIPS, UP_KCH) : nullptr;
    const float* su_lo = TERMS == 2 && !BF ? x2_lo_scales(su, HC * JSTRIPS, UP_KCH) : nullptr;
    // The lane's vector of half h of chunk c of up strip `strip` (BF16 layout), or of the FP8 term at `w`.
    auto up_vec = [&](const uint4* w, int strip, int c, int h, int l) -> const uint4* {
        return BF ? wu + (((size_t)strip * UP_KCH + c) * 2 + h) * 32 + l : w + ((size_t)strip * UP_KCH + c) * 32 + l;
    };
    // Phase C's lo up chunks of this warp's two streams, loaded after barrier 1.
    uint4 ulo[TERMS == 2 ? 2 : 1][TERMS == 2 ? UP_KCH : 1];

    if (warp >= COMPUTE_WARPS) {
        // ---- loader warps: the up weights and scales into shared memory -----
        // Issuing 70 KB stalls once the SM's request queue is full; only these
        // warps wait on it.
        // They start after the compute warps have issued the down weights, so
        // those arrive first; one cp.async group per chunk lets phase C start
        // on chunk 0 while later chunks are in flight.
        const int t = threadIdx.x - COMPUTE_WARPS * 32, nt = NTHREADS - COMPUTE_WARPS * 32;
        asm volatile("bar.sync 2, %0;" ::"r"(NTHREADS) : "memory");
        if constexpr (!BF) {
            for (int v = t; v < njs * HC * UP_KSB; v += nt) {
                const int us = v / UP_KSB;
                const int strip = (us % HC) * JSTRIPS + js0 + us / HC;
                cp_async4(&sm.up_scale[us][v % UP_KSB], su + strip * UP_KSB + v % UP_KSB);
                if constexpr (TERMS == 2) cp_async4(&slo.up_scale[us][v % UP_KSB], su_lo + strip * UP_KSB + v % UP_KSB);
            }
        }
        // At most two groups (2 x 14 KB) are in flight, so the compute warps'
        // latency-bound loads (X, partial sums) never queue behind 70 KB.
#pragma unroll
        for (int c = 0; c < UP_KCH; ++c) {
            if (c >= 2) asm volatile("cp.async.wait_group 1;" ::: "memory");
            for (int v = t; v < njs * HC * 32; v += nt) {
                const int l = v & 31, us = v >> 5;  // us = jl * HC + s
                const int strip = (us % HC) * JSTRIPS + js0 + us / HC;
                cp_async16(&sm.up[(us * UP_KCH + c) * 32 + l], up_vec(wu, strip, c, 0, l));
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        pdl_wait_after_issue();
        pdl_launch_dependents();
    } else {
        // ---- compute warps: down weights before griddepcontrol.wait ---------
        const int ds0 = (int)((long long)down_strips * rg / ROW_GROUPS);
        const int ds1 = (int)((long long)down_strips * (rg + 1) / ROW_GROUPS);
        const bool has_strip = warp < ds1 - ds0;
        const int dstrip = ds0 + warp;
        uint4 wreg[SLICE_CH];
        if (has_strip) {
#pragma unroll
            for (int c = 0; c < SLICE_CH; ++c)
                wreg[c] = ld_stream_u4(BF ? bf16_chunk_ptr(wd, dstrip, DOWN_KCH, ks * SLICE_CH + c, 0)
                                          : chunk_ptr(wd, dstrip, DOWN_KCH, ks * SLICE_CH + c));
            if (!BF && lane < SLICE_CH) {
                cp_async4(&sm.down_scale[warp][lane], sd + dstrip * DOWN_KSB + (ks * SLICE_CH + lane) / 2);
                if constexpr (TERMS == 2)
                    cp_async4(&slo.down_scale[warp][lane], sd_lo + dstrip * DOWN_KSB + (ks * SLICE_CH + lane) / 2);
            }
        }
        for (int v = threadIdx.x; v < SLICE / 8; v += COMPUTE_THREADS)
            cp_async16(&sm.norm[v * 8], norm_w + ks * SLICE + v * 8);
        asm volatile("cp.async.commit_group;" ::: "memory");
        pdl_wait_after_issue();
        pdl_launch_dependents();
        // X for the RMS (first row of each warp) is requested before the
        // loader warps start, so it does not wait behind the up weights.
        uint4 xr[XV];
        if (warp < M) {
            const uint4* row = reinterpret_cast<const uint4*>(X + (size_t)warp * ldX + stream_d * HS);
#pragma unroll
            for (int j = 0; j < XV; ++j) xr[j] = ld_act_u4(row + j * 32 + lane);
        }
        asm volatile("bar.arrive 2, %0;" ::"r"(NTHREADS) : "memory");

        // ---- phase A: RMS of stream_d, xn of the K slice, down partials -----
        for (int m = warp; m < M; m += COMPUTE_WARPS) {
            if (m >= COMPUTE_WARPS) {
                const uint4* row = reinterpret_cast<const uint4*>(X + (size_t)m * ldX + stream_d * HS);
#pragma unroll
                for (int j = 0; j < XV; ++j) xr[j] = ld_act_u4(row + j * 32 + lane);
            }
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < XV; ++j) {
                const uint32_t u[4] = {xr[j].x, xr[j].y, xr[j].z, xr[j].w};
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[h]));
                    ss = fmaf(f.x, f.x, ss);
                    ss = fmaf(f.y, f.y, ss);
                }
                // Keep the raw K slice of the first 16 rows for the xn below.
                const int v = j * 32 + lane - quarter * (SLICE / 8);
                if (m < 16 && v >= 0 && v < SLICE / 8) *reinterpret_cast<uint4*>(&sm.u.xs[m][v * 8]) = xr[j];
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float r = rsqrtf(ss / HS + eps);
            if (lane == 0) {
                sm.rrms[m] = r;
                if (rg == 0 && quarter == 0) rrms_g[m * HC + stream_d] = r;
            }
        }
        // FP8x2: the down strip's lo chunks, now that the X rows are no longer held.
        uint4 wlo[TERMS == 2 ? SLICE_CH : 1];
        if constexpr (TERMS == 2) {
            if (has_strip) {
#pragma unroll
                for (int c = 0; c < SLICE_CH; ++c)
                    wlo[c] = ld_stream_u4(BF ? bf16_chunk_ptr(wd, dstrip, DOWN_KCH, ks * SLICE_CH + c, 1)
                                             : chunk_ptr(wd_lo, dstrip, DOWN_KCH, ks * SLICE_CH + c));
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");  // down scales, norm slice
        block_sync(COMPUTE_THREADS);

        for (int m0 = 0; m0 < M; m0 += 16) {
            const int mrows = min(16, M - m0);
            if (m0) block_sync(COMPUTE_THREADS);  // previous group's xs reads are done
            for (int e = threadIdx.x; e < mrows * (SLICE / 2); e += COMPUTE_THREADS) {
                const int m = e / (SLICE / 2), k = 2 * (e % (SLICE / 2));
                const int kg = ks * SLICE + k;
                __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&sm.u.xs[m][k]);
                uint32_t raw = *reinterpret_cast<const uint32_t*>(p);
                if (m0) raw = ld_act_u32(X + (size_t)(m0 + m) * ldX + kg);
                const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
                const float2 wv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.norm[k]));
                const float r = sm.rrms[m0 + m];
                *p = __floats2bfloat162_rn(xn_of(xv.x, r, wv.x), xn_of(xv.y, r, wv.y));
            }
            block_sync(COMPUTE_THREADS);
            if (has_strip) {
                float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
#pragma unroll
                for (int c = 0; c < SLICE_CH; ++c) {
                    AFrag<GT> a;
                    xs_afrag<GT>(a, sm.u.xs, mrows, c);
                    if constexpr (BF) {
                        chunk_mma_bf16<GT>(acc, a, wreg[c], wlo[c]);
                    } else {
                        chunk_mma<GT>(acc, a, wreg[c], sm.down_scale[warp][c]);
                        if constexpr (TERMS == 2) chunk_mma<GT>(acc, a, wlo[c], slo.down_scale[warp][c]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int m = acc_m(0, i);
                    if (m < mrows) P[((size_t)ks * 32 + m0 + m) * P_LD + dstrip * 8 + acc_n(i)] = acc[0][i];
                }
            }
        }
        grid_barrier(barrier, 1, COMPUTE_THREADS);
        // FP8x2: this warp's phase C lo up chunks (strips as in phase C below),
        // in flight while phase B runs. Only compute warps own phase C strips
        // (2 * njs <= 2 * MAX_JS = COMPUTE_WARPS).
        if constexpr (TERMS == 2) {
            const int jw = warp >> 1, half = warp & 1;
            if (jw < njs) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int us = jw * HC + 2 * half + s;
                    const int strip = (us % HC) * JSTRIPS + js0 + us / HC;
#pragma unroll
                    for (int c = 0; c < UP_KCH; ++c)
                        ulo[s][c] = ld_stream_u4(up_vec(wu_lo, strip, c, 1, lane));
                }
            }
        }

        // ---- phase B: reduce over K slices, SiLU / injection -----------------
        const int nout = down_strips >= RANK / STRIP_ROWS + 1 ? RANK + HC : RANK;  // 41 strips = down + inject
        for (int e = b * COMPUTE_THREADS + threadIdx.x; e < M * nout; e += gridDim.x * COMPUTE_THREADS) {
            const int m = e / nout, r = e % nout;
            float v = 0.f;
#pragma unroll
            for (int k = 0; k < KSLICES; ++k) v += __ldcg(P + ((size_t)k * 32 + m) * P_LD + r);
            const float lora = bf16_round(v);
            if (r < RANK) {
                const float t = lora * (1.f / HC);
                act[m * RANK + r] = __float2bfloat16_rn(t / (1.f + __expf(-t)));
            } else {
                inj[m * HC + (r - RANK)] = __float2bfloat16_rn(lora);
            }
        }
        // xn of this block's columns for the gated mix (every stream's RMS is
        // known after barrier 1). xs is dead: every compute warp passed it.
        for (int e = threadIdx.x; e < M * HC * njs * 8; e += COMPUTE_THREADS) {
            const int jl = e % (njs * 8), s = (e / (njs * 8)) % HC, m = e / (njs * 8 * HC);
            const int col = s * HS + js0 * 8 + jl;
            sm.u.xmix[m][s][jl] = __float2bfloat16_rn(
                xn_of(ld_act_bf16(X + (size_t)m * ldX + col), __ldcg(rrms_g + m * HC + s),
                      __bfloat162float(norm_w[col])));
        }
        grid_barrier(barrier, 2, COMPUTE_THREADS);
    }

    // ---- phase C: up projection and gated stream mix -----------------------
    // Warp w < 2 * njs owns column strip js0 + w / 2 and streams 2 (w % 2),
    // 2 (w % 2) + 1; the odd warp's half of the mix meets the even one's in
    // shared memory, so the stream sum runs in the order (s0 + s1) + (s2 + s3).
    // Chunk c is used as soon as its cp.async group has landed.
    constexpr int MG = (MT + 15) / 16;
    const int jw = warp >> 1, half = warp & 1;
    const bool active = jw < njs;
    float acc[MG][2][1][4];
#pragma unroll
    for (int g = 0; g < MG; ++g)
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[g][s][0][i] = 0.f;
#pragma unroll
    for (int c = 0; c < UP_KCH; ++c) {
        if (warp >= COMPUTE_WARPS) {
            // The loader issued UP_KCH groups, so after groups 0..c have landed UP_KCH - 1 - c may be
            // pending, and wait_group needs an immediate. The cases are written for UP_KCH == 5 (4, 3, 2,
            // 1, then 0), and the selector shifts them for a smaller UP_KCH (static_assert above: 1 to 5):
            // c + (5 - UP_KCH) is c itself for Qwen3.8 (UP_KCH 5: waits 4, 3, 2, 1, 0) and c + 1 for Qwen4
            // (UP_KCH 4: waits 3, 2, 1, 0). c is a compile-time constant here (unrolled), so one wait remains.
            switch (c + (5 - UP_KCH)) {  // wait until groups 0..c of this thread have landed
                case 0: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;
                case 1: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
                case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
                case 3: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
                default: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
            }
        }
        __syncthreads();
        if (active) {
#pragma unroll
            for (int g = 0; g < MG; ++g) {
                if (g * 16 >= M) break;
                AFrag<GT> a;
                load_afrag<GT>(a, act + (size_t)g * 16 * RANK, RANK, min(16, M - g * 16), c);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int us = jw * HC + 2 * half + s;
                    if constexpr (BF) {
                        chunk_mma_bf16<GT>(acc[g][s], a, sm.up[(us * UP_KCH + c) * 32 + lane], ulo[s][c]);
                    } else {
                        chunk_mma<GT>(acc[g][s], a, sm.up[(us * UP_KCH + c) * 32 + lane], sm.up_scale[us][c / 2]);
                        if constexpr (TERMS == 2) chunk_mma<GT>(acc[g][s], a, ulo[s][c], slo.up_scale[us][c / 2]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int g = 0; g < MG; ++g) {
        const int m0 = g * 16;
        if (m0 >= M) break;
        float mix[4] = {0.f, 0.f, 0.f, 0.f};
        if (active) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int m = m0 + acc_m(0, i), jl = jw * 8 + acc_n(i);
                if ((MT == 8 && i >= 2) || m >= M) continue;
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const float gt = bf16_round(acc[g][s][0][i]);
                    mix[i] = fmaf(1.f / (1.f + __expf(-gt)), __bfloat162float(sm.u.xmix[m][2 * half + s][jl]), mix[i]);
                }
                if (half) sm.mix_half[jw][acc_m(0, i)][acc_n(i)] = mix[i];
            }
        }
        __syncthreads();
        if (active && !half) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int m = m0 + acc_m(0, i), jl = jw * 8 + acc_n(i);
                if ((MT == 8 && i >= 2) || m >= M) continue;
                const float v = mix[i] + sm.mix_half[jw][acc_m(0, i)][acc_n(i)];
                block_in[(size_t)m * ldb + js0 * 8 + jl] = __float2bfloat16_rn(v * (1.f / HC));
            }
        }
        if (m0 + 16 < M) __syncthreads();
    }
    grid_barrier_release(barrier, 2);
}

}  // namespace hc

// X: residual [M][ldX] BF16 (4 streams x 2560); norm_w: hc_norm [10240] BF16;
// wd/sd: packed down (+ inject) weight with down_strips = 41 (inject) or 40
// (final mixer, inj unused); wu/su: packed up weight (1280 strips, K = 320).
// Outputs: block_in [M][ldb] BF16, inj [M][4] BF16. Scratch: P FP32
// [16][32][328], rrms FP32 [32][4], act BF16 [32][320], barrier: one u32,
// zero before the first launch and left zero. Grid 48, 512 threads, dynamic
// shared memory HC_PRE_SMEM_BYTES = sizeof(hc::Smem). ldX % 8 == 0.
#define HC_PRE(MT)                                                                                            \
    extern "C" __global__ void __launch_bounds__(hc::NTHREADS, 1) hc_pre_m##MT(                               \
        const __nv_bfloat16* X, int ldX, int M, const __nv_bfloat16* __restrict__ norm_w,       \
        const uint4* __restrict__ wd, const float* __restrict__ sd, int down_strips,                         \
        const uint4* __restrict__ wu, const float* __restrict__ su, __nv_bfloat16* block_in,               \
        int ldb, __nv_bfloat16* inj, float eps, float* __restrict__ P,                          \
        float* __restrict__ rrms, __nv_bfloat16* __restrict__ act, unsigned* __restrict__ barrier) {         \
        hc::hc_pre_body<MT>(X, ldX, M, norm_w, wd, sd, down_strips, wu, su, block_in, ldb, inj, eps, P, rrms, \
                            act, barrier);                                                                    \
    }
HC_PRE(8)
HC_PRE(16)
HC_PRE(32)

// hc_pre_x2_m{8,16,32}: hc_pre on FP8x2 down and up weights (same arguments);
// dynamic shared memory HC_PRE_X2_SMEM_BYTES = sizeof(hc::Smem) + sizeof(hc::SmemLo).
#define HC_PRE_X2(MT)                                                                                         \
    extern "C" __global__ void __launch_bounds__(hc::NTHREADS, 1) hc_pre_x2_m##MT(                            \
        const __nv_bfloat16* X, int ldX, int M, const __nv_bfloat16* __restrict__ norm_w,                     \
        const uint4* __restrict__ wd, const float* __restrict__ sd, int down_strips,                         \
        const uint4* __restrict__ wu, const float* __restrict__ su, __nv_bfloat16* block_in,                 \
        int ldb, __nv_bfloat16* inj, float eps, float* __restrict__ P,                                        \
        float* __restrict__ rrms, __nv_bfloat16* __restrict__ act, unsigned* __restrict__ barrier) {         \
        hc::hc_pre_body<MT, 2>(X, ldX, M, norm_w, wd, sd, down_strips, wu, su, block_in, ldb, inj, eps, P,    \
                               rrms, act, barrier);                                                           \
    }
HC_PRE_X2(8)
HC_PRE_X2(16)
HC_PRE_X2(32)

// hc_pre_bf16_m{8,16,32}: hc_pre on BF16 strip-layout down and up weights (same arguments; sd and su are not read);
// dynamic shared memory HC_PRE_SMEM_BYTES (no SmemLo: no scales).
#define HC_PRE_BF16(MT)                                                                                       \
    extern "C" __global__ void __launch_bounds__(hc::NTHREADS, 1) hc_pre_bf16_m##MT(                          \
        const __nv_bfloat16* X, int ldX, int M, const __nv_bfloat16* __restrict__ norm_w,                     \
        const uint4* __restrict__ wd, const float* __restrict__ sd, int down_strips,                         \
        const uint4* __restrict__ wu, const float* __restrict__ su, __nv_bfloat16* block_in,                 \
        int ldb, __nv_bfloat16* inj, float eps, float* __restrict__ P,                                        \
        float* __restrict__ rrms, __nv_bfloat16* __restrict__ act, unsigned* __restrict__ barrier) {         \
        hc::hc_pre_body<MT, 2, true>(X, ldX, M, norm_w, wd, sd, down_strips, wu, su, block_in, ldb, inj, eps, \
                                     P, rrms, act, barrier);                                                  \
    }
HC_PRE_BF16(8)
HC_PRE_BF16(16)
HC_PRE_BF16(32)

// The host passes this as the dynamic shared memory size (HC_PRE_SMEM_BYTES).
// Qwen3.8 (MAX_JS 7, COMPUTE_WARPS 14, SLICE 640, SLICE_CH 10, UP_KCH 5, UP_KSB 3), in bytes:
//   up 7*4*5*32*16 = 71680, up_scale 28*3*4 = 336, u = max(xs 16*648*2 = 20736, xmix 32*4*56*2 = 14336) = 20736,
//   down_scale 14*10*4 = 560, mix_half 7*16*8*4 = 3584, norm 640*2 = 1280, rrms 32*4 = 128: sum 98304.
//   SmemLo: down_scale 560 + up_scale 336 = 896, so Smem + SmemLo = 99200.
// Qwen4 (MAX_JS 6, COMPUTE_WARPS 12, SLICE 512, SLICE_CH 8, UP_KCH 4, UP_KSB 2), in bytes:
//   up 6*4*4*32*16 = 49152, up_scale 24*2*4 = 192, u = max(xs 16*520*2 = 16640, xmix 32*4*48*2 = 12288) = 16640,
//   down_scale 12*8*4 = 384, mix_half 6*16*8*4 = 3072, norm 512*2 = 1024, rrms 32*4 = 128:
//   49152 + 192 = 49344; + 16640 = 65984; + 384 = 66368; + 3072 = 69440; + 1024 = 70464; + 128 = 70592.
//   No alignment padding: every field's offset is a multiple of its alignment (up 16, the rest 2 or 4;
//   49344 and 65984 are multiples of 4), and 70592 = 16 * 4412 is a multiple of the struct's alignment 16.
//   SmemLo: down_scale 384 + up_scale 192 = 576, so Smem + SmemLo = 71168.
static_assert(sizeof(hc::Smem) == (DGX_MODEL == DGX_MODEL_QWEN38 ? 98304 : 70592), "update HC_PRE_SMEM_BYTES in crates/kernels/src/dense.rs");
static_assert(sizeof(hc::Smem) + sizeof(hc::SmemLo) == (DGX_MODEL == DGX_MODEL_QWEN38 ? 99200 : 71168), "update HC_PRE_X2_SMEM_BYTES in crates/kernels/src/dense.rs");
