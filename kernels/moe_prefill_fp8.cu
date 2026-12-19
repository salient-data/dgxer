// FP8 variant of the prefill expert path (family prefix `moe_`), for the MTP
// layer's routed experts: FP8 E4M3 weights with 128 x 128 block scales, read
// from the decode T8 tiles (kernels/moe.cu, mtp_pack_expert), W8A8.
//
// Per pass, in stream order (routing and plan as moe_prefill.cu):
//   moe_pf_router (xq null), moe_pf_topk, moe_pf_count / scan / place
//   moe_pf8_quant_x  rows -> FP8, one scale per row per 128 inputs
//   moe_pf8_gu       per expert: gate-up GEMM, SwiGLU, h -> FP8 (5 groups)
//   moe_pf8_dn       per expert: down GEMM -> BF16 partial per member
//   moe_pf_finalize  as for NVFP4
//
// Activation quantisation is dynamic, per row per 128-input group:
// scale = max(amax, 1e-10) * (1/448), q = e4m3_rn_sat(x / scale). Quantised
// rows are stored in T8 byte order (bytes {0, 2, 1, 3} of every 4-input
// word, as the T8 weight words), and the mma (m16n8k32 kind::f8f6f4) takes a
// lane's physical inputs 8t .. 8t+7 of a 32-wide chunk as its logical
// k = 4t .. 4t+3 and 16+4t .. 16+4t+3, the same permutation on both operands.
// Scales: xs8 / hs8 hold {scale, 1 / scale} per row per group (float2).
//
// Each 128-input group has one activation scale per row and one weight scale
// per n-tile, so the accumulator holds the sum in units of the current
// group's sa x sw and is rescaled by old / new when the group changes (the
// scheme of kernels/prefill.cu): no second accumulator. The order of every
// operation is fixed, so results do not depend on the batch.
//
// GEMM units, pipeline and warp layout are those of moe_pf_gu / moe_pf_dn
// (8 T8 slices x up to 128 members per unit, the same plan), with a K tile of
// 64. A unit of the gate-up GEMM covers 128 intermediate values, one
// quantisation group of h: the 8 warps of a member row exchange their maxima
// through shared memory.

#include "common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "shapes.cuh"

#define MOE_PF8_STAGES 3
#define MOE_PF8_STAGE_B (MOE_PF_NS * MOE_T8_U4 * 16)
#define MOE_PF8_STAGE_A (MOE_PF_MT * 64)  // 64 bytes per row, 32-byte halves swizzled
#define MOE_PF8_STAGE_S (MOE_PF_MT * 8)
#define MOE_PF8_STAGE (MOE_PF8_STAGE_B + MOE_PF8_STAGE_A + MOE_PF8_STAGE_S)
#define MOE_PF8_SMEM (MOE_PF8_STAGES * MOE_PF8_STAGE)
#define MOE_EXP8_U4 (MOE_SH_GU_U4 + MOE_SH_DN_U4)
#define MOE_PF8_GROUPS_X (MOE_HID / 128)
#define MOE_PF8_GROUPS_H (MOE_INTER / 128)

namespace moepf8 {

using moepf::ld_act_n;

// Byte offset of 16-byte chunk c (0..3) of A row r in a stage: the two
// 32-byte halves swap on odd row pairs, so the 64-bit fragment loads of rows
// g = 0..3 (and 4..7) hit distinct banks.
__device__ __forceinline__ int achunk(int r, int c) { return (((c >> 1) ^ ((r >> 1) & 1)) << 5) | ((c & 1) << 4); }

__device__ __forceinline__ uint2 lds64(const uint8_t* p) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"((unsigned)__cvta_generic_to_shared(p)));
    return v;
}
__device__ __forceinline__ uint4 lds128(const void* p) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
    return v;
}

__device__ __forceinline__ void mma_fp8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
    asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// The per-group FP8 scale for maximum |x| = amax.
__device__ __forceinline__ float group_scale(float amax) { return __fmul_rn(fmaxf(amax, 1e-10f), 1.0f / 448.0f); }
__device__ __forceinline__ uint32_t e4m3(float v, float scale) {
    return __nv_cvt_float_to_fp8(__fdiv_rn(v, scale), __NV_SATFINITE, __NV_E4M3);
}

struct LoadDesc {
    const uint4* w;     // first T8 tile of the unit's first slice
    const uint8_t* a;   // this thread's activation row
    const uint8_t* s;   // scale row for threads < 128
    bool last;          // last member tile of the weight group: weights evict first
};

// As moepf::gemm, for T8 weights and FP8 activations. GU: A = xq8 rows
// gathered by member_row, K = 2560, epilogue SwiGLU -> FP8 h; down: A = hq8
// of the members in order, K = 640, epilogue BF16 partials.
template <bool GU>
__device__ __forceinline__ void gemm(uint8_t* sm, moepf::PlanCache& pc, float (*red)[MOE_PF_NS], const MoePfPlan* P,
                                     const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as,
                                     const int* __restrict__ member_row, const uint4* __restrict__ wexp,
                                     uint8_t* __restrict__ hq, float2* __restrict__ hs, uint16_t* __restrict__ y DGX_RS_PARAM) {
    constexpr int K = GU ? MOE_HID : MOE_INTER;
    constexpr int KT = K / 64;
    constexpr int KSB = K / 128;
    constexpr int GROUPS = (GU ? MOE_A_UNITS : MOE_B_UNITS) / MOE_PF_NS;
    constexpr int WOFF = GU ? 0 : MOE_SH_GU_U4;
    static_assert(KT >= MOE_PF8_STAGES - 1, "the load side runs at most one unit ahead");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wn = warp & 7, wm = warp >> 3;  // T8 slice of the unit; members 64wm .. 64wm+63
    const int ar = tid >> 2, ac = tid & 3;    // member row and 16-byte chunk this thread loads
    const uint64_t pw = moepf::policy_first();

    if (tid == 0) {
        pc.n_items = ld_act_n(&P->n_items);
        pc.units = ld_act_n(GU ? &P->gu_units : &P->dn_units);
    }
    __syncthreads();
    for (int i = tid; i <= pc.n_items; i += MOE_PF_THREADS) {
        pc.unit0[i] = ld_act_n(&P->item_unit[i]);
        if (i < pc.n_items) {
            pc.expert[i] = ld_act_n(&P->item_expert[i]);
            pc.start[i] = ld_act_n(&P->item_start[i]);
            pc.count[i] = ld_act_n(&P->item_count[i]);
        }
    }
    __syncthreads();
    const int G = gridDim.x;
    const int nloc = pc.units > (int)blockIdx.x ? (pc.units - blockIdx.x + G - 1) / G : 0;
    const int steps = nloc * KT;

    auto weights = [&](int item, int wg) {
        return wexp + (size_t)pc.expert[item] * MOE_EXP8_U4 + WOFF + (size_t)wg * MOE_PF_NS * KT * MOE_T8_U4;
    };
    auto desc = [&](int lu) {
        LoadDesc d{nullptr, nullptr, nullptr, true};
        if (lu >= nloc) return d;
        int item, wg, mt;
        moepf::unit_of(pc, blockIdx.x + lu * G, GROUPS, item, wg, mt);
        const int ms = pc.start[item] + mt * MOE_PF_MT, mc = min(MOE_PF_MT, pc.count[item] - mt * MOE_PF_MT);
        d.w = weights(item, wg);
        d.last = mt == pc.unit0[item + 1] - pc.unit0[item] - 1;
        if (ar < mc) d.a = aq + (size_t)(GU ? ld_act_n(member_row + ms + ar) : ms + ar) * K;
        if (tid < mc) d.s = as + (size_t)(GU ? ld_act_n(member_row + ms + tid) : ms + tid) * KSB * 8;
        return d;
    };
    auto load = [&](int stage, const LoadDesc& d, int kt) {
        uint8_t* st = sm + stage * MOE_PF8_STAGE;
        for (int i = tid; i < MOE_PF_NS * MOE_T8_U4; i += MOE_PF_THREADS) {
            const int sl = i / MOE_T8_U4, off = i - sl * MOE_T8_U4;
            const uint4* src = d.w + ((size_t)sl * KT + kt) * MOE_T8_U4 + off;
            if (d.last) moepf::cp_async16h(st + i * 16, src, pw);
            else moe::cp_async16(st + i * 16, src);  // re-read by the next member tile
        }
        // Padded member rows read row 0 of the operand (any valid row): mma rows are
        // independent and the epilogue ignores them.
        moe::cp_async16(st + MOE_PF8_STAGE_B + ar * 64 + achunk(ar, ac), (d.a ? d.a : aq) + kt * 64 + ac * 16);
        if (tid < MOE_PF_MT)
            moepf::cp_async8(st + MOE_PF8_STAGE_B + MOE_PF8_STAGE_A + tid * 8, (d.s ? d.s : as) + (kt >> 1) * 8);
    };

    int pf_lu = -1;
    const uint4* pf_w = nullptr;
    auto prefetch = [&](int s) {
        if (s >= steps) return;
        const int lu = s / KT, kt = s - lu * KT;
        if (lu != pf_lu) {
            pf_lu = lu;
            int item, wg, mt;
            moepf::unit_of(pc, blockIdx.x + lu * G, GROUPS, item, wg, mt);
            pf_w = mt != 0 ? nullptr : weights(item, wg);
        }
        if (!pf_w) return;
        constexpr int LINES = (MOE_T8_U4 * 16 + 127) / 128 + 1;  // a 2,064-byte tile spans up to 18 lines
        for (int i = tid; i < MOE_PF_NS * LINES; i += MOE_PF_THREADS) {
            const int sl = i / LINES, ln = i - sl * LINES;
            const char* tile = reinterpret_cast<const char*>(pf_w + ((size_t)sl * KT + kt) * MOE_T8_U4);
            moe::prefetch_l2(tile + min(ln * 128, MOE_T8_U4 * 16 - 1));
        }
    };
#pragma unroll 1
    for (int s = 0; s < MOE_PF_PREFETCH; ++s) prefetch(s);

    int lu_load = 0;
    LoadDesc dl = desc(0), dn_ = desc(1);
    auto issue = [&](int s) {
        const int lu = s / KT;
        if (lu != lu_load) {
            lu_load = lu;
            dl = dn_;
            dn_ = desc(lu + 1);
        }
        load(s % MOE_PF8_STAGES, dl, s - lu * KT);
    };
#pragma unroll
    for (int s = 0; s < MOE_PF8_STAGES - 1; ++s) {
        if (s < steps) issue(s);
        moe::cp_async_commit();
    }

    float acc[4][4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
    // Scales of the current group: rows wm*64 + mi*16 + g + 8h (index 2mi + h), and
    // the slice's gate (n-tiles 0, 1) and up (2, 3) block scales (down: all four equal).
    float sa[8], sw[2];

    for (int s = 0; s < steps; ++s) {
        moepf::cp_async_wait<MOE_PF8_STAGES - 2>();
        __syncthreads();
        const int kt = s % KT;
        const uint8_t* st = sm + (s % MOE_PF8_STAGES) * MOE_PF8_STAGE;
        const uint4* bt = reinterpret_cast<const uint4*>(st) + wn * MOE_T8_U4;
        const uint8_t* As = st + MOE_PF8_STAGE_B;
        const float2* Ss = reinterpret_cast<const float2*>(As + MOE_PF8_STAGE_A);
        if ((kt & 1) == 0) {
            // A new 128-input group: rescale the sum to its units.
            const uint4 ws = bt[128];
            const float wg_ = __uint_as_float(ws.x), wu_ = __uint_as_float(ws.z);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 v = Ss[wm * 64 + mi * 16 + g + 8 * h];
                    if (kt != 0) {
                        const float fr = __fmul_rn(sa[2 * mi + h], v.y);
                        const float fg = __fmul_rn(fr, __fdiv_rn(sw[0], wg_)), fu = __fmul_rn(fr, __fdiv_rn(sw[1], wu_));
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float f = j < 2 ? fg : fu;
                            acc[mi][j][2 * h] = __fmul_rn(acc[mi][j][2 * h], f);
                            acc[mi][j][2 * h + 1] = __fmul_rn(acc[mi][j][2 * h + 1], f);
                        }
                    }
                    sa[2 * mi + h] = v.x;
                }
            sw[0] = wg_;
            sw[1] = wu_;
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint32_t af[4][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r = wm * 64 + mi * 16 + g;  // r and r + 8 share the swizzle
                const int off = (((q ^ ((r >> 1) & 1))) << 5) + 8 * t;
                const uint2 lo = lds64(As + r * 64 + off), hi = lds64(As + (r + 8) * 64 + off);
                af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint4 bw = lds128(bt + (2 * q + p) * 32 + lane);  // n-tiles 2p (x, y) and 2p+1 (z, w)
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_fp8(acc[mi][2 * p], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bw.x, bw.y);
                    mma_fp8(acc[mi][2 * p + 1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bw.z, bw.w);
                }
            }
        }
        if (s + MOE_PF8_STAGES - 1 < steps) issue(s + MOE_PF8_STAGES - 1);
        moe::cp_async_commit();
        prefetch(s + MOE_PF_PREFETCH);

        if (kt != KT - 1) continue;
        // End of a unit: epilogue from registers (values = acc x sa x sw), then the next.
        int item, wg, mt;
        moepf::unit_of(pc, blockIdx.x + (s / KT) * G, GROUPS, item, wg, mt);
        const int ms = pc.start[item] + mt * MOE_PF_MT, mc = min(MOE_PF_MT, pc.count[item] - mt * MOE_PF_MT);
        const int sl = wg * MOE_PF_NS + wn;
        // Per-channel FP8 row scales (Qwen4; null = none): expert e's gate rows, up rows, down rows at
        // rowscale + e (2 MOE_INTER + MOE_HID), the moe.cu MOE_RS_STRIDE layout. One FP32 multiply on the
        // K-complete, block-scaled sum, before SwiGLU (gate-up) or the BF16 store (down).
        DGX_RS_ONLY(const float* rs_e = rowscale ? rowscale + (size_t)pc.expert[item] * (2 * MOE_INTER + MOE_HID) : nullptr;)
        if constexpr (GU) {
            // Slice sl holds gate (n-tiles 0, 1) and up (2, 3) of intermediate
            // values 16sl + 8j + 2t + i, j = 0..1: h of the unit's 128-value group wg.
            float hv[4][2][2][2];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int m = wm * 64 + mi * 16 + g + 8 * h;
                    const float fg = __fmul_rn(sa[2 * mi + h], sw[0]), fu = __fmul_rn(sa[2 * mi + h], sw[1]);
                    float amax = 0.f;
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
#if DGX_MODEL == DGX_MODEL_QWEN4
                            const int c = 16 * sl + 8 * j + 2 * t + i;  // gate row c, up row MOE_INTER + c
                            float gv = __fmul_rn(acc[mi][j][2 * h + i], fg), uv = __fmul_rn(acc[mi][j + 2][2 * h + i], fu);
                            if (rs_e) {
                                gv = __fmul_rn(gv, __ldg(rs_e + c));
                                uv = __fmul_rn(uv, __ldg(rs_e + MOE_INTER + c));
                            }
#else
                            const float gv = __fmul_rn(acc[mi][j][2 * h + i], fg), uv = __fmul_rn(acc[mi][j + 2][2 * h + i], fu);
#endif
                            hv[mi][h][j][i] = __bfloat162float(__float2bfloat16_rn(moepf::silu_mul(gv, uv)));
                            amax = fmaxf(amax, fabsf(hv[mi][h][j][i]));
                        }
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    if (t == 0) red[m][wn] = amax;
                }
            __syncthreads();
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int m = wm * 64 + mi * 16 + g + 8 * h;
                    float amax = red[m][0];
#pragma unroll
                    for (int i = 1; i < MOE_PF_NS; ++i) amax = fmaxf(amax, red[m][i]);
                    const float scale = group_scale(amax);
                    // T8 order: word w of an 8-value group holds values 4w + {0, 2, 1, 3}.
                    // Lane t holds values 2t, 2t+1: even lanes merge with their odd
                    // neighbour into word t / 2; lanes 0 and 2 swap to store 8 bytes each.
                    uint32_t wd[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t c0 = e4m3(hv[mi][h][j][0], scale), c1 = e4m3(hv[mi][h][j][1], scale);
                        const uint32_t p0 = __shfl_xor_sync(0xffffffffu, c0, 1), p1 = __shfl_xor_sync(0xffffffffu, c1, 1);
                        wd[j] = c0 | (p0 << 8) | (c1 << 16) | (p1 << 24);
                    }
                    const uint32_t x0 = __shfl_xor_sync(0xffffffffu, wd[0], 2), x1 = __shfl_xor_sync(0xffffffffu, wd[1], 2);
                    if (m < mc) {
                        uint8_t* row = hq + (size_t)(ms + m) * MOE_INTER + 16 * sl;
                        if (t == 0) *reinterpret_cast<uint2*>(row) = make_uint2(wd[0], x0);
                        if (t == 2) *reinterpret_cast<uint2*>(row + 8) = make_uint2(x1, wd[1]);
                        if (wn == 0 && t == 1) hs[(size_t)(ms + m) * MOE_PF8_GROUPS_H + wg] = make_float2(scale, __fdiv_rn(1.f, scale));
                    }
                }
        } else {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int m = wm * 64 + mi * 16 + g + 8 * h;
                    const float f = __fmul_rn(sa[2 * mi + h], sw[0]);  // one 128-row block per slice
                    uint32_t v[4], o[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
#if DGX_MODEL == DGX_MODEL_QWEN4
                        // Output row (down_proj row) 32 sl + 8j + 2t + {0, 1}, before the transpose below.
                        float y0 = __fmul_rn(acc[mi][j][2 * h], f), y1 = __fmul_rn(acc[mi][j][2 * h + 1], f);
                        if (rs_e) {
                            const float* rd = rs_e + 2 * MOE_INTER + 32 * sl + 8 * j + 2 * t;
                            y0 = __fmul_rn(y0, __ldg(rd));
                            y1 = __fmul_rn(y1, __ldg(rd + 1));
                        }
                        const __nv_bfloat162 b = __floats2bfloat162_rn(y0, y1);
#else
                        const __nv_bfloat162 b = __floats2bfloat162_rn(__fmul_rn(acc[mi][j][2 * h], f), __fmul_rn(acc[mi][j][2 * h + 1], f));
#endif
                        v[j] = *reinterpret_cast<const uint32_t*>(&b);
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int js = (t + r) & 3, src = (t - r) & 3;
                        const uint32_t send = js == 0 ? v[0] : js == 1 ? v[1] : js == 2 ? v[2] : v[3];
                        const uint32_t got = __shfl_sync(0xffffffffu, send, (lane & ~3) | src);
                        if (src == 0) o[0] = got;
                        if (src == 1) o[1] = got;
                        if (src == 2) o[2] = got;
                        if (src == 3) o[3] = got;
                    }
                    if (m < mc)
                        __stcs(reinterpret_cast<uint4*>(y + (size_t)(ms + m) * MOE_HID + sl * 32 + 8 * t), make_uint4(o[0], o[1], o[2], o[3]));
                }
        }
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int b = 0; b < 4; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
    }
    moepf::cp_async_wait<0>();
}

}  // namespace moepf8

// moe_pf8_quant_x(x [rows][2560] bf16, rows, xq8 [rows][2560] FP8 (T8 order),
//                 xs8 [rows][20] float2 {scale, 1/scale})
// One warp per (row, 128-input group); 256 threads per block.
extern "C" __global__ void __launch_bounds__(256)
moe_pf8_quant_x(const uint16_t* __restrict__ x, int rows, uint8_t* __restrict__ xq, float2* __restrict__ xs) {
    pdl_wait();
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w < rows * MOE_PF8_GROUPS_X) {
        const int r = w / MOE_PF8_GROUPS_X, gq = w - r * MOE_PF8_GROUPS_X;
        const uint16_t* src = x + (size_t)r * MOE_HID + gq * 128 + 4 * lane;
        const uint32_t u0 = moe::ld_act_u32(src), u1 = moe::ld_act_u32(src + 2);
        const float v[4] = {__uint_as_float(u0 << 16), __uint_as_float(u0 & 0xFFFF0000u), __uint_as_float(u1 << 16),
                            __uint_as_float(u1 & 0xFFFF0000u)};
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = moepf8::group_scale(amax);
        const uint32_t c0 = moepf8::e4m3(v[0], scale), c1 = moepf8::e4m3(v[1], scale), c2 = moepf8::e4m3(v[2], scale),
                       c3 = moepf8::e4m3(v[3], scale);
        reinterpret_cast<uint32_t*>(xq + (size_t)r * MOE_HID + gq * 128)[lane] = c0 | (c2 << 8) | (c1 << 16) | (c3 << 24);
        if (lane == 0) xs[(size_t)r * MOE_PF8_GROUPS_X + gq] = make_float2(scale, __fdiv_rn(1.f, scale));
    }
    pdl_launch_dependents();
}

// moe_pf8_gu(xq8, xs8, plan, member_row, w_experts (T8, 512 x MOE_EXP8_U4),
//            hq8 [members][640] FP8 (T8 order), hs8 [members][5] float2)
// Grid: a multiple of 48 blocks of 512 threads, MOE_PF8_SMEM dynamic shared memory.
extern "C" __global__ void __launch_bounds__(MOE_PF_THREADS, 1)
moe_pf8_gu(const uint8_t* __restrict__ xq, const float2* __restrict__ xs, const MoePfPlan* __restrict__ P,
           const int* __restrict__ member_row, const uint4* __restrict__ wexp, uint8_t* __restrict__ hq,
           float2* __restrict__ hs DGX_RS_PARAM) {
    extern __shared__ __align__(16) uint8_t moe_pf8_smem[];
    __shared__ moepf::PlanCache pc;
    __shared__ float red[MOE_PF_MT][MOE_PF_NS];
    pdl_wait();
    moepf8::gemm<true>(moe_pf8_smem, pc, red, P, xq, reinterpret_cast<const uint8_t*>(xs), member_row, wexp, hq, hs, nullptr DGX_RS_ARG);
    pdl_launch_dependents();
}

// moe_pf8_dn(hq8, hs8, plan, w_experts, y [members][2560] bf16). Grid as moe_pf8_gu.
extern "C" __global__ void __launch_bounds__(MOE_PF_THREADS, 1)
moe_pf8_dn(const uint8_t* __restrict__ hq, const float2* __restrict__ hs, const MoePfPlan* __restrict__ P,
           const uint4* __restrict__ wexp, uint16_t* __restrict__ y DGX_RS_PARAM) {
    extern __shared__ __align__(16) uint8_t moe_pf8_smem[];
    __shared__ moepf::PlanCache pc;
    pdl_wait();
    moepf8::gemm<false>(moe_pf8_smem, pc, nullptr, P, hq, reinterpret_cast<const uint8_t*>(hs), nullptr, wexp, nullptr, nullptr, y DGX_RS_ARG);
    pdl_launch_dependents();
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
