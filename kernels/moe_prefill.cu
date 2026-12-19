// MoE expert path for prefill (family prefix `moe_`): many rows per layer
// pass (64 .. 16K), W4A4 NVFP4 as the checkpoint was calibrated.
//
// Per layer pass, in stream order:
//   moe_pf_count / moe_pf_scan / moe_pf_place
//                    deterministic plan from top-k lists: every expert's
//                    members in ascending row order, units for the GEMMs
//   moe_pf_row_scale per row: in_r = max(input_scale, amax_r / 2688)
//   moe_pf_quant_x   rows -> NVFP4 with global scale g1 = 1 / in_r
//   moe_pf_gu        per expert: gate-up GEMM, SwiGLU, h -> NVFP4 (g2)
//   moe_pf_dn        per expert: down GEMM -> BF16 partial per member
//   moe_pf_finalize  out[r] = bf16(sum over ranks k = 0..9 of w[r][k] * partial
//                    [+ shared_w[r] * shared_y[r]])
//
// Row scales: with the checkpoint's static input_scale alone, a 16-value
// block whose |x| max exceeds 448 x 6 x input_scale saturates its E4M3 scale and
// clips (outlier rows such as the first token's reach 1.4x the calibrated amax).
// Each row therefore gets in_r = max(input_scale, amax_r / 2688): rows inside the
// calibrated range keep input_scale exactly (bit-identical to the static path),
// larger rows use the smallest scale that does not clip. The gate-up output of a
// member is multiplied by its row's in_r. A null row_in keeps the static scale.
//
// Activation quantisation (nvfp4_actquant.cuh): nvfp4act::global_scales turns a
// row's input scale into its global scale pair, and nvfp4act::block_scale turns
// each 16-value block's largest magnitude into the block's E4M3 scale byte and the
// multiplier the caller applies to each value before the E2M1 conversion.
//
// The GEMMs use mma.sync m16n8k64 kind::mxf4nvf4 with UE4M3 block scales
// (one per 16 K): A = activations (16 rows), B = weights (8 outputs). Weights
// are read from the decode T4 tiles (kernels/moe.cu): no second copy of the
// experts. A T4 word holds a row's 8 codes of a 32-wide K chunk with even
// codes in the low half-word and odd codes in the high one; the quantised
// activations here use the same order (pack_t4), so both operands feed the
// mma as stored. The FP32 accumulator times input_scale x weight_scale_2
// gives the output.
//
// GEMM units: (expert, 256 weight rows = 8 T4 slices, up to 128 members),
// numbered expert-major, then weight rows, then members, so the units that
// share an expert's weights run at the same time and reuse them through L2.
// Each block runs its units as one continuous 3-stage cp.async pipeline;
// 16 warps, each one 32-row T4 slice x 64 members.

#include "common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "nvfp4_actquant.cuh"
#include "shapes.cuh"

#define MOE_PF_MAX_ROWS 16384
#define MOE_PF_ROWS_PER_BLOCK 256  // moe_pf_count / moe_pf_place
#define MOE_PF_MT 128              // members per GEMM unit
#define MOE_PF_NS 8                // T4 slices per GEMM unit (one per warp)
#define MOE_PF_STAGES 3
#ifndef MOE_PF_PREFETCH
#define MOE_PF_PREFETCH 6          // steps of weights started towards L2 ahead of use
#endif
#define MOE_PF_THREADS 512
#define MOE_PF_AROW 80  // shared-memory bytes per member row per K tile (64 + pad: conflict-free)
#define MOE_PF_STAGE_B (MOE_PF_NS * MOE_T4_U4 * 16)
#define MOE_PF_STAGE_A (MOE_PF_MT * MOE_PF_AROW)
#define MOE_PF_STAGE_S (MOE_PF_MT * 8)
#define MOE_PF_STAGE (MOE_PF_STAGE_B + MOE_PF_STAGE_A + MOE_PF_STAGE_S)
#define MOE_PF_SMEM (MOE_PF_STAGES * MOE_PF_STAGE)

// Plan for one prefill pass, built by moe_pf_count/scan/place.
struct MoePfPlan {
    int n_items;                    // experts with at least one member
    int gu_units, dn_units;         // GEMM units of moe_pf_gu / moe_pf_dn
    int pad;
    int item_expert[MOE_NEXP];      // ascending expert id
    int item_start[MOE_NEXP];       // first member
    int item_count[MOE_NEXP];
    int item_unit[MOE_NEXP + 1];    // first gate-up unit of the item (x2 for down)
    int expert_count[MOE_NEXP];
};

// The GEMM units split the slices into groups of MOE_PF_NS (one per warp): gate-up MOE_A_UNITS / NS
// groups, down MOE_B_UNITS / NS. Qwen3.8: 40 / 8 = 5, 80 / 8 = 10. Qwen4: 32 / 8 = 4, 64 / 8 = 8.
static_assert(MOE_A_UNITS % MOE_PF_NS == 0 && MOE_B_UNITS % MOE_PF_NS == 0, "moe_pf: slices must split into whole weight groups");

namespace moepf {

__device__ __forceinline__ uint32_t lds32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
// Four 8-row x 16-byte matrices; lane (g, t) receives word t of row g of each.
__device__ __forceinline__ uint4 ldsm4(const void* p) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
    return v;
}
// Unmergeable 32-bit shared load: keeps the two words of an mma B pair in
// separate loads, so they land in the pair's registers without moves.
__device__ __forceinline__ uint32_t lds32v(const void* p) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"((unsigned)__cvta_generic_to_shared(p)));
    return v;
}

// L2 policies: weights stream through once (evict first); quantised
// activations are re-read by every weight group of an expert (evict last).
__device__ __forceinline__ uint64_t policy_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint64_t policy_last() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
// (The zero-fill form of cp.async, with a source size, does not take an L2
// cache hint on sm_121a: padded member rows read a valid dummy row instead;
// mma rows are independent and the epilogue ignores them.)
__device__ __forceinline__ void cp_async8(void* smem, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(g));
}
__device__ __forceinline__ void cp_async16h(void* smem, const void* g, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"((unsigned)__cvta_generic_to_shared(smem)),
                 "l"(g), "l"(pol));
}
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// mbarriers in shared memory (the tiled W4A16 pipeline).
__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
// Arrives on b once every cp.async this thread issued before it has landed.
__device__ __forceinline__ void mbar_arrive_cp_async(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int parity) {
    asm volatile(
        "{\n .reg .pred p;\n"
        "MBAR_WAIT_%=:\n"
        " mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        " @!p bra MBAR_WAIT_%=;\n}"
        ::"r"(smem_addr(b)), "r"(parity) : "memory");
}

__device__ __forceinline__ void mma_fp4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1, uint32_t sfa, uint32_t sfb) {
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}

// Two values -> one byte of E2M1 codes, `lo` in the low nibble.
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
    uint16_t r;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u16.u8 %0, t; }" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

// Eight scaled values -> one word of E2M1 codes in the T4 order of
// kernels/moe.cu: value i at nibble P[i], P = {0,4,1,5,2,6,3,7} (even values
// in the low half-word). The mma sums over the eight K positions of a word,
// all in one 16-wide scale block, so A and B need only the same order: the
// T4 weight words then feed the mma as stored.
__device__ __forceinline__ uint32_t pack_t4(const float* v) {
    return e2m1x2(v[0], v[2]) | (e2m1x2(v[4], v[6]) << 8) | (e2m1x2(v[1], v[3]) << 16) | (e2m1x2(v[5], v[7]) << 24);
}

__device__ __forceinline__ float silu_mul(float g, float u) { return g / (1.f + expf(-g)) * u; }

}  // namespace moepf

// ---------------------------------------------------------------------------
// Plan.

// moe_pf_count(topk_id [rows][10], rows, block_cnt [nblk][512])
// Grid: ceil(rows / 256) blocks of 256 threads.
extern "C" __global__ void __launch_bounds__(256)
moe_pf_count(const int* __restrict__ ids, int rows, int* __restrict__ block_cnt) {
    __shared__ int cnt[MOE_NEXP];
    for (int e = threadIdx.x; e < MOE_NEXP; e += 256) cnt[e] = 0;
    pdl_wait();
    __syncthreads();
    const int r0 = blockIdx.x * MOE_PF_ROWS_PER_BLOCK, n = min(MOE_PF_ROWS_PER_BLOCK, rows - r0) * MOE_TOPK;
    for (int i = threadIdx.x; i < n; i += 256) atomicAdd(&cnt[moe::ld_act_u32(ids + r0 * MOE_TOPK + i)], 1);
    __syncthreads();
    for (int e = threadIdx.x; e < MOE_NEXP; e += 256) block_cnt[blockIdx.x * MOE_NEXP + e] = cnt[e];
    pdl_launch_dependents();
}

// moe_pf_scan(block_cnt, nblk, plan, block_base [nblk][NEXP])
// One block of NEXP threads (one per expert; 512 for Qwen3.8, 256 for Qwen4): per-block member offsets,
// items, GEMM unit numbering. The launch is LaunchConfig::linear(1, NUM_EXPERTS) (crates/moe/src/prefill.rs),
// so thread e is expert e and no thread indexes past the expert arrays; the lane loops below read
// EXP_PER_LANE (NEXP / 32) experts per lane of warp 0, which covers all NEXP.
extern "C" __global__ void __launch_bounds__(MOE_NEXP)
moe_pf_scan(const int* __restrict__ block_cnt, int nblk, MoePfPlan* __restrict__ P, int* __restrict__ block_base) {
    static_assert(MOE_NEXP >= 32 && MOE_NEXP % 32 == 0 && MOE_NEXP <= 1024, "moe_pf_scan: one thread per expert, a block of at most 1024 threads, warp 0 scans");
    __shared__ int tot[MOE_NEXP], start[MOE_NEXP], item_of[MOE_NEXP], tiles[MOE_NEXP];
    const int e = threadIdx.x;
    pdl_wait();
    int run = 0;
    for (int b = 0; b < nblk; ++b) {
        block_base[b * MOE_NEXP + e] = run;
        run += moe::ld_act_u32(block_cnt + b * MOE_NEXP + e);
    }
    tot[e] = run;
    P->expert_count[e] = run;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        int c = 0, z = 0, m = 0;
        for (int i = dgx_shape::EXP_PER_LANE * lane; i < dgx_shape::EXP_PER_LANE * lane + dgx_shape::EXP_PER_LANE; ++i) {
            c += tot[i];
            z += tot[i] > 0;
            m += (tot[i] + MOE_PF_MT - 1) / MOE_PF_MT;
        }
        int ci = c, zi = z, mi = m;
        for (int o = 1; o < 32; o <<= 1) {
            const int cu = __shfl_up_sync(0xffffffffu, ci, o), zu = __shfl_up_sync(0xffffffffu, zi, o),
                      mu = __shfl_up_sync(0xffffffffu, mi, o);
            if (lane >= o) ci += cu, zi += zu, mi += mu;
        }
        int cb = ci - c, zb = zi - z, mb = mi - m;
        for (int i = dgx_shape::EXP_PER_LANE * lane; i < dgx_shape::EXP_PER_LANE * lane + dgx_shape::EXP_PER_LANE; ++i) {
            start[i] = cb;
            item_of[i] = zb;
            tiles[i] = mb;
            cb += tot[i];
            zb += tot[i] > 0;
            mb += (tot[i] + MOE_PF_MT - 1) / MOE_PF_MT;
        }
        if (lane == 31) {
            P->n_items = zb;
            // Gate-up: 40 slices / NS weight groups per member tile; down: 80 / NS.
            P->gu_units = mb * (MOE_A_UNITS / MOE_PF_NS);
            P->dn_units = mb * (MOE_B_UNITS / MOE_PF_NS);
            P->item_unit[zb] = mb;
        }
    }
    __syncthreads();
    if (tot[e] > 0) {
        const int i = item_of[e];
        P->item_expert[i] = e;
        P->item_start[i] = start[e];
        P->item_count[i] = tot[e];
        P->item_unit[i] = tiles[e];  // first member tile; units = tiles x weight groups
    }
    for (int b = 0; b < nblk; ++b) block_base[b * MOE_NEXP + e] += start[e];
    pdl_launch_dependents();
}

// moe_pf_place(topk_id, rows, block_base, member_row [rows*10], member_rank,
//              pos_of [rows][10])
// Grid: ceil(rows / 256) blocks of 256 threads. Members of each expert in
// ascending row order.
extern "C" __global__ void __launch_bounds__(256)
moe_pf_place(const int* __restrict__ ids, int rows, const int* __restrict__ block_base, int* __restrict__ member_row,
             int* __restrict__ member_rank, int* __restrict__ pos_of) {
    __shared__ int base[MOE_NEXP];
    __shared__ unsigned mask[MOE_NEXP];
    pdl_wait();
    for (int e = threadIdx.x; e < MOE_NEXP; e += 256) base[e] = moe::ld_act_u32(block_base + blockIdx.x * MOE_NEXP + e);
    const int rb = blockIdx.x * MOE_PF_ROWS_PER_BLOCK, rend = min(rows, rb + MOE_PF_ROWS_PER_BLOCK);
    for (int r0 = rb; r0 < rend; r0 += 32) {
        const int n = min(32, rend - r0) * MOE_TOPK;
        for (int e = threadIdx.x; e < MOE_NEXP; e += 256) mask[e] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += 256)
            atomicOr(&mask[moe::ld_act_u32(ids + r0 * MOE_TOPK + i)], 1u << (i / MOE_TOPK));
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += 256) {
            const int e = moe::ld_act_u32(ids + r0 * MOE_TOPK + i), rr = i / MOE_TOPK;
            const int pos = base[e] + __popc(mask[e] & ((1u << rr) - 1u));
            member_row[pos] = r0 + rr;
            member_rank[pos] = i - rr * MOE_TOPK;
            pos_of[r0 * MOE_TOPK + i] = pos;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < MOE_NEXP; e += 256) base[e] += __popc(mask[e]);
        __syncthreads();
    }
    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// moe_pf_row_scale(x [rows][2560] bf16, rows, input_scale, row_in [rows] f32)
// One block of 256 threads per row.
extern "C" __global__ void __launch_bounds__(256)
moe_pf_row_scale(const uint16_t* __restrict__ x, int rows, float input_scale, float* __restrict__ row_in) {
    __shared__ float red[8];
    pdl_wait();
    const int r = blockIdx.x;
    float amax = 0.f;
    if (r < rows)
        for (int c = threadIdx.x * 8; c < MOE_HID; c += 256 * 8) {
            const uint4 u = moe::ldx<false>(x + (size_t)r * MOE_HID + c);
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                amax = fmaxf(amax, fmaxf(fabsf(__uint_as_float(w[i] << 16)), fabsf(__uint_as_float(w[i] & 0xFFFF0000u))));
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x == 0 && r < rows) {
        float m = red[0];
        for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
        row_in[r] = fmaxf(input_scale, __fmul_rn(m, 1.f / 2688.f));
    }
    pdl_launch_dependents();
}

// moe_pf_quant_x(x [rows][2560] bf16, rows, input_scale, row_in [rows] or null,
//                xq [rows][1280] u8, xs [rows][160] e4m3); codes in T4 order (pack_t4)
// One thread per 16-value block.
extern "C" __global__ void __launch_bounds__(256)
moe_pf_quant_x(const uint16_t* __restrict__ x, int rows, float input_scale, const float* __restrict__ row_in,
               uint8_t* __restrict__ xq, uint8_t* __restrict__ xs) {
    pdl_wait();
    const size_t nblk = (size_t)rows * (MOE_HID / 16);
    for (size_t b = blockIdx.x * (size_t)blockDim.x + threadIdx.x; b < nblk; b += (size_t)gridDim.x * blockDim.x) {
        const float in_r = row_in ? __uint_as_float(moe::ld_act_u32(reinterpret_cast<const uint32_t*>(row_in) + b / (MOE_HID / 16))) : input_scale;
        float g, rg;
        nvfp4act::global_scales(in_r, &g, &rg);
        const uint4 u0 = moe::ldx<false>(x + b * 16), u1 = moe::ldx<false>(x + b * 16 + 8);
        const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        float v[16], amax = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[2 * i] = __uint_as_float(w[i] << 16);
            v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
            amax = fmaxf(amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
        }
        float mul;
        xs[b] = (uint8_t)nvfp4act::block_scale(amax, g, rg, &mul);
        uint32_t q[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __fmul_rn(v[i], mul);
        q[0] = moepf::pack_t4(v);
        q[1] = moepf::pack_t4(v + 8);
        *reinterpret_cast<uint2*>(xq + b * 8) = make_uint2(q[0], q[1]);
    }
    pdl_launch_dependents();
}

// moe_pf_quant_x2(x, rows, input_scale, row_in, xq, xs, xq2, xs2): as
// moe_pf_quant_x into xq/xs (q1), plus the residual level q2 = NVFP4(x - deq(q1))
// with the same row scale into xq2/xs2. q1 + q2 represents x to about 1/12 of
// q1's error; the gate-up GEMM runs both levels into one accumulator.
// One thread per 16-value block.
extern "C" __global__ void __launch_bounds__(256)
moe_pf_quant_x2(const uint16_t* __restrict__ x, int rows, float input_scale, const float* __restrict__ row_in,
                uint8_t* __restrict__ xq, uint8_t* __restrict__ xs, uint8_t* __restrict__ xq2, uint8_t* __restrict__ xs2) {
    pdl_wait();
    // E2M1 code (low 3 bits) -> magnitude.
    const float E2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const size_t nblk = (size_t)rows * (MOE_HID / 16);
    for (size_t b = blockIdx.x * (size_t)blockDim.x + threadIdx.x; b < nblk; b += (size_t)gridDim.x * blockDim.x) {
        const float in_r = row_in ? __uint_as_float(moe::ld_act_u32(reinterpret_cast<const uint32_t*>(row_in) + b / (MOE_HID / 16))) : input_scale;
        float g, rg;
        nvfp4act::global_scales(in_r, &g, &rg);
        const uint4 u0 = moe::ldx<false>(x + b * 16), u1 = moe::ldx<false>(x + b * 16 + 8);
        const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        float v[16], amax = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[2 * i] = __uint_as_float(w[i] << 16);
            v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
            amax = fmaxf(amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
        }
        float mul;
        xs[b] = (uint8_t)nvfp4act::block_scale(amax, g, rg, &mul);
        float sv[16], r[16], ramax = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            sv[i] = __fmul_rn(v[i], mul);
            const uint32_t c = moepf::e2m1x2(sv[i], 0.f) & 0xFu;  // the code cvt produces for sv[i]
            const float q = (c & 8u) ? -E2M1[c & 7u] : E2M1[c & 7u];
            r[i] = v[i] - __fdiv_rn(q, mul);
            ramax = fmaxf(ramax, fabsf(r[i]));
        }
        *reinterpret_cast<uint2*>(xq + b * 8) = make_uint2(moepf::pack_t4(sv), moepf::pack_t4(sv + 8));
        float mul2;
        xs2[b] = (uint8_t)nvfp4act::block_scale(ramax, g, rg, &mul2);
#pragma unroll
        for (int i = 0; i < 16; ++i) r[i] = __fmul_rn(r[i], mul2);
        *reinterpret_cast<uint2*>(xq2 + b * 8) = make_uint2(moepf::pack_t4(r), moepf::pack_t4(r + 8));
    }
    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Grouped GEMM core.

namespace moepf {

__device__ __forceinline__ int ld_act_n(const int* p) { return (int)moe::ld_act_u32(p); }

// The plan, cached in shared memory by each GEMM block.
struct PlanCache {
    int n_items, units;
    int unit0[MOE_NEXP + 1];  // first member tile of item i (item_unit)
    int expert[MOE_NEXP], start[MOE_NEXP], count[MOE_NEXP];
};

// Unit u -> item, weight group, member tile. Item i owns member tiles
// unit0[i] .. unit0[i+1], each with `groups` weight groups, numbered
// group-major within the item.
__device__ __forceinline__ void unit_of(const PlanCache& c, int u, int groups, int& item, int& wg, int& mt) {
    int lo = 0, hi = c.n_items - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (c.unit0[mid] * groups <= u) lo = mid;
        else hi = mid - 1;
    }
    item = lo;
    const int nt = c.unit0[lo + 1] - c.unit0[lo], v = u - c.unit0[lo] * groups;
    wg = v / nt;
    mt = v - wg * nt;
}

// As unit_of, with the weight group innermost: the units of one member tile
// (which read the same activation rows) run side by side. The tiled W4A16
// kernels use it; their BF16 activation tiles are 4x the NVFP4 ones, and
// member-tile-innermost order made L2 re-fetch them from DRAM.
__device__ __forceinline__ void unit_of_wg(const PlanCache& c, int u, int groups, int& item, int& wg, int& mt) {
    int lo = 0, hi = c.n_items - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (c.unit0[mid] * groups <= u) lo = mid;
        else hi = mid - 1;
    }
    item = lo;
    const int v = u - c.unit0[lo] * groups;
    mt = v / groups;
    wg = v - mt * groups;
}

// What one thread loads for one unit.
struct LoadDesc {
    const uint4* w;     // first T4 tile of the unit's first slice
    const uint8_t* a;   // this thread's activation row (null: zero fill)
    const uint8_t* s;   // scale row for threads < 128 (null: zero fill)
    const uint8_t* a2;  // residual pass (aq2): this thread's activation row (null: zero fill)
    const uint8_t* s2;  // residual pass scale row
    bool last;          // last member tile of the weight group: weights evict first
};

// Persistent grouped GEMM: block b runs units b, b + G, ... as one
// continuous cp.async pipeline over (unit, K tile) steps, so loading the next
// unit overlaps the end of the current one. GU = gate-up (A = quantised rows
// gathered by member_row, K = 2560, epilogue SwiGLU -> NVFP4 h) or down
// (A = h of the members in order, K = 640, epilogue BF16 partials).
// PDN (per-expert down scale, option B): the down projection's activation
// scale is in_dn_e[e] for expert e instead of one scalar per layer. GU then
// quantises expert e's h with g2 = 1 / in_dn_e[e] (in place of in_next) and down
// rescales with in_dn_e[e] (in place of in_a); with PDN false in_dn_e is unused.
template <bool GU, bool PDN = false>
__device__ __forceinline__ void gemm(uint8_t* sm, PlanCache& pc, const MoePfPlan* P, const uint8_t* __restrict__ aq,
                                     const uint8_t* __restrict__ as, const int* __restrict__ member_row,
                                     const uint4* __restrict__ wexp, const float* __restrict__ s2, float in_a,
                                     float in_next, uint8_t* __restrict__ hq, uint8_t* __restrict__ hs,
                                     uint16_t* __restrict__ y, const float* __restrict__ row_in,
                                     const uint8_t* __restrict__ aq2, const uint8_t* __restrict__ as2,
                                     const float* __restrict__ in_dn_e = nullptr) {
    constexpr int KT = GU ? MOE_HID / 128 : MOE_INTER / 128;
    // Residual pass (gate-up only, aq2 non-null): each unit runs its K tiles twice,
    // over q1 then over q2 = NVFP4(x - q1) against the same weight tiles, into one
    // accumulator (both levels carry the row's global scale).
    const int KS = (GU && aq2) ? 2 * KT : KT;
    constexpr int AROWB = GU ? MOE_HID / 2 : MOE_INTER / 2;
    constexpr int SROWB = GU ? MOE_HID / 16 : MOE_INTER / 16;
    constexpr int GROUPS = (GU ? MOE_A_UNITS : MOE_B_UNITS) / MOE_PF_NS;
    static_assert(KT >= MOE_PF_STAGES - 1, "the load side runs at most one unit ahead");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wn = warp & 7, wm = warp >> 3;  // T4 slice of the unit; members 64wm .. 64wm+63
    const int ar = tid >> 2, ac = tid & 3;    // member row and 16-byte chunk this thread loads
    const uint64_t pw = policy_first();

    // Plan into shared memory.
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
    const int steps = nloc * KS;

    auto desc = [&](int lu) {
        LoadDesc d{nullptr, nullptr, nullptr, nullptr, nullptr, true};
        if (lu >= nloc) return d;
        int item, wg, mt;
        unit_of(pc, blockIdx.x + lu * G, GROUPS, item, wg, mt);
        const int ms = pc.start[item] + mt * MOE_PF_MT, mc = min(MOE_PF_MT, pc.count[item] - mt * MOE_PF_MT);
        d.w = wexp + (size_t)pc.expert[item] * MOE_EXP_U4 + (GU ? 0 : MOE_EXP_GU_U4) + (size_t)wg * MOE_PF_NS * KT * MOE_T4_U4;
        d.last = mt == pc.unit0[item + 1] - pc.unit0[item] - 1;
        if (ar < mc) d.a = aq + (size_t)(GU ? ld_act_n(member_row + ms + ar) : ms + ar) * AROWB;
        if (tid < mc) d.s = as + (size_t)(GU ? ld_act_n(member_row + ms + tid) : ms + tid) * SROWB;
        if (aq2) {
            if (d.a) d.a2 = aq2 + (d.a - aq);
            if (d.s) d.s2 = as2 + (d.s - as);
        }
        return d;
    };
    auto load = [&](int stage, const LoadDesc& d, int ks) {
        uint8_t* st = sm + stage * MOE_PF_STAGE;
        const bool res = ks >= KT;
        const int kt = res ? ks - KT : ks;
        const uint8_t *a = res ? d.a2 : d.a, *sc = res ? d.s2 : d.s, *a0 = res ? aq2 : aq, *s0 = res ? as2 : as;
        for (int i = tid; i < MOE_PF_NS * MOE_T4_U4; i += MOE_PF_THREADS) {
            const int sl = i / MOE_T4_U4, off = i - sl * MOE_T4_U4;
            const uint4* src = d.w + ((size_t)sl * KT + kt) * MOE_T4_U4 + off;
            if (d.last) cp_async16h(st + i * 16, src, pw);
            else moe::cp_async16(st + i * 16, src);  // re-read by the next member tile
        }
        moe::cp_async16(st + MOE_PF_STAGE_B + ar * MOE_PF_AROW + ac * 16, (a ? a : a0) + kt * 64 + ac * 16);
        if (tid < MOE_PF_MT) cp_async8(st + MOE_PF_STAGE_B + MOE_PF_STAGE_A + tid * 8, (sc ? sc : s0) + kt * 8);
    };

    // Weights PF steps ahead are started towards L2, so the cp.async that
    // fetches them later hits L2: DRAM latency under load is several µs,
    // more than the shared-memory stages cover.
    int pf_lu = -1;               // prefetch side: current unit
    const uint4* pf_w = nullptr;  // its weights, or null if a later member tile (L2 already has them)
    auto prefetch = [&](int s) {
        if (s >= steps) return;
        const int lu = s / KS, kt = s - lu * KS;
        if (kt >= KT) return;  // residual pass: the first pass brought the tiles in
        if (lu != pf_lu) {
            pf_lu = lu;
            int item, wg, mt;
            unit_of(pc, blockIdx.x + lu * G, GROUPS, item, wg, mt);
            pf_w = mt != 0 ? nullptr
                           : wexp + (size_t)pc.expert[item] * MOE_EXP_U4 + (GU ? 0 : MOE_EXP_GU_U4) +
                                 (size_t)wg * MOE_PF_NS * KT * MOE_T4_U4;
        }
        if (!pf_w) return;
        constexpr int LINES = MOE_T4_U4 * 16 / 128;  // per tile
        for (int i = tid; i < MOE_PF_NS * LINES; i += MOE_PF_THREADS) {
            const int sl = i / LINES, ln = i - sl * LINES;
            moe::prefetch_l2(reinterpret_cast<const char*>(pf_w + ((size_t)sl * KT + kt) * MOE_T4_U4) + ln * 128);
        }
    };
#pragma unroll 1
    for (int s = 0; s < MOE_PF_PREFETCH; ++s) prefetch(s);

    // Load side: unit `lu_load`, descriptor `dl`; `dn_` is the next unit's,
    // fetched a unit early so its member_row reads have landed by then.
    int lu_load = 0;
    LoadDesc dl = desc(0), dn_ = desc(1);
    auto issue = [&](int s) {
        const int lu = s / KS;
        if (lu != lu_load) {
            lu_load = lu;
            dl = dn_;
            dn_ = desc(lu + 1);
        }
        load(s % MOE_PF_STAGES, dl, s - lu * KS);
    };
#pragma unroll
    for (int s = 0; s < MOE_PF_STAGES - 1; ++s) {
        if (s < steps) issue(s);
        moe::cp_async_commit();
    }

    float acc[4][4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

    for (int s = 0; s < steps; ++s) {
        cp_async_wait<MOE_PF_STAGES - 2>();
        __syncthreads();
        const uint8_t* st = sm + (s % MOE_PF_STAGES) * MOE_PF_STAGE;
        const uint4* bt = reinterpret_cast<const uint4*>(st) + wn * MOE_T4_U4;
        const uint8_t* As = st + MOE_PF_STAGE_B;
        const uint8_t* Ss = As + MOE_PF_STAGE_A;
        const uint4 sc0 = bt[128 + 2 * g], sc1 = bt[128 + 2 * g + 1];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            // A fragments of all 8 member tiles for this K half, then per n-tile j
            // its B pair (K halves q = 2kk, 2kk+1, loaded word by word into one
            // register pair as the mma takes it) and 8 mma.
            uint4 af[4];
            uint32_t sfa[4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r = wm * 64 + mi * 16 + g;
                // Matrices (rows r.., K chunk 2kk), (r+8.., 2kk), (r.., 2kk+1), (r+8.., 2kk+1);
                // lanes 8i .. 8i+7 address the rows of matrix i.
                af[mi] = ldsm4(As + (r - g + (lane & 15)) * MOE_PF_AROW + kk * 32 + (lane >> 4) * 16);
                sfa[mi] = lds32(Ss + (r + 8 * (lane & 1)) * 8 + kk * 4);
            }
            const uint32_t* w0 = reinterpret_cast<const uint32_t*>(bt + (2 * kk) * 32 + lane);
            const uint32_t* w1 = reinterpret_cast<const uint32_t*>(bt + (2 * kk + 1) * 32 + lane);
            const uint32_t s00 = moe::comp(sc0, 2 * kk), s10 = moe::comp(sc1, 2 * kk);
            const uint32_t s01 = moe::comp(sc0, 2 * kk + 1), s11 = moe::comp(sc1, 2 * kk + 1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t b0 = lds32v(w0 + j), b1 = lds32v(w1 + j);  // T4 order on both operands
                // K groups 4kk .. 4kk+3 of tile row 8j+g: (q, h) = (2kk,0) (2kk,1) (2kk+1,0) (2kk+1,1)
                const uint32_t sfb = __byte_perm(__byte_perm(s00, s10, 0x0040 + j * 0x0011),
                                                 __byte_perm(s01, s11, 0x0040 + j * 0x0011), 0x5410);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    mma_fp4(acc[mi][j], af[mi].x, af[mi].y, af[mi].z, af[mi].w, b0, b1, sfa[mi], sfb);
            }
        }
        if (s + MOE_PF_STAGES - 1 < steps) issue(s + MOE_PF_STAGES - 1);
        moe::cp_async_commit();
        prefetch(s + MOE_PF_PREFETCH);

        if (s % KS != KS - 1) continue;
        // End of a unit: epilogue from registers, then start the next.
        int item, wg, mt;
        unit_of(pc, blockIdx.x + (s / KS) * G, GROUPS, item, wg, mt);
        const int e = pc.expert[item];
        const int ms = pc.start[item] + mt * MOE_PF_MT, mc = min(MOE_PF_MT, pc.count[item] - mt * MOE_PF_MT);
        const int sl = wg * MOE_PF_NS + wn;
        if constexpr (GU) {
            const float s2gu = s2[e * 3];  // gate and up share weight_scale_2
            float in_nx = in_next;
            if constexpr (PDN) in_nx = __ldg(in_dn_e + e);
            const float g2 = __fdiv_rn(1.f, in_nx), rg2 = __fdiv_rn(1.f, g2);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int m = wm * 64 + mi * 16 + g + 8 * h;
                    // The member's row scale (its activations were quantised with it).
                    const float in_m = row_in && m < mc ? __uint_as_float(moe::ld_act_u32(reinterpret_cast<const uint32_t*>(row_in) + ld_act_n(member_row + ms + m))) : in_a;
                    const float alpha = __fmul_rn(in_m, s2gu);
                    float hv[2][2], amax = 0.f;
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const float gv = acc[mi][j][2 * h + i] * alpha, uv = acc[mi][j + 2][2 * h + i] * alpha;
                            hv[j][i] = __bfloat162float(__float2bfloat16_rn(silu_mul(gv, uv)));
                            amax = fmaxf(amax, fabsf(hv[j][i]));
                        }
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    float mul;
                    const uint32_t sb = nvfp4act::block_scale(amax, g2, rg2, &mul);
                    // Lane t holds values 2t, 2t+1 of each 8-value group j (indices
                    // 8j + 2t + i). In T4 order a word's bytes are (v0,v2) (v4,v6)
                    // (v1,v3) (v5,v7): even lanes pair with their odd neighbour,
                    // lanes 0 and 2 merge, lane 0 stores the row's 8 bytes.
                    uint32_t wd[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float a = __fmul_rn(hv[j][0], mul), b = __fmul_rn(hv[j][1], mul);
                        const float pa = __shfl_xor_sync(0xffffffffu, a, 1), pb = __shfl_xor_sync(0xffffffffu, b, 1);
                        uint32_t part = (e2m1x2(a, pa) | (e2m1x2(b, pb) << 16)) << (8 * (t >> 1));
                        part |= __shfl_xor_sync(0xffffffffu, part, 2);
                        wd[j] = part;
                    }
                    if (m < mc && t == 0) {
                        *reinterpret_cast<uint2*>(hq + (size_t)(ms + m) * (MOE_INTER / 2) + 8 * sl) = make_uint2(wd[0], wd[1]);
                        hs[(size_t)(ms + m) * (MOE_INTER / 16) + sl] = (uint8_t)sb;
                    }
                }
        } else {
            float in_e = in_a;
            if constexpr (PDN) in_e = __ldg(in_dn_e + e);
            const float alpha = __fmul_rn(in_e, s2[e * 3 + 2]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int m = wm * 64 + mi * 16 + g + 8 * h;
                    // Lane (g, t) holds columns 8j+2t, 8j+2t+1 (j = 0..3) of row m;
                    // exchange so that it holds columns 8t .. 8t+7 and stores 16 bytes.
                    uint32_t v[4], o[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const __nv_bfloat162 b = __floats2bfloat162_rn(acc[mi][j][2 * h] * alpha, acc[mi][j][2 * h + 1] * alpha);
                        v[j] = *reinterpret_cast<const uint32_t*>(&b);
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int js = (t + r) & 3, src = (t - r) & 3;  // send v[js]; receive lane src's pair for j = t
                        const uint32_t send = js == 0 ? v[0] : js == 1 ? v[1] : js == 2 ? v[2] : v[3];
                        const uint32_t got = __shfl_sync(0xffffffffu, send, (lane & ~3) | src);
                        if (src == 0) o[0] = got;
                        if (src == 1) o[1] = got;
                        if (src == 2) o[2] = got;
                        if (src == 3) o[3] = got;
                    }
                    if (m < mc)
                        // Streaming store: partials are read once, by finalize, much later.
                        __stcs(reinterpret_cast<uint4*>(y + (size_t)(ms + m) * MOE_HID + sl * 32 + 8 * t), make_uint4(o[0], o[1], o[2], o[3]));
                }
        }
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int b = 0; b < 4; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
    }
    cp_async_wait<0>();
}

}  // namespace moepf

// moe_pf_gu(xq, xs, plan, member_row, w_experts (T4, one layer), s2 [512*3],
//           input_scale_gu, input_scale_down, hq [members][320], hs [members][40],
//           row_in [rows] or null, xq2/xs2: residual level from moe_pf_quant_x2 or null)
// Grid: a multiple of 48 blocks of 256 threads, MOE_PF_SMEM dynamic shared memory.
extern "C" __global__ void __launch_bounds__(MOE_PF_THREADS, 1)
moe_pf_gu(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const MoePfPlan* __restrict__ P,
          const int* __restrict__ member_row, const uint4* __restrict__ wexp, const float* __restrict__ s2, float in_gu,
          float in_dn, uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, const float* __restrict__ row_in,
          const uint8_t* __restrict__ xq2, const uint8_t* __restrict__ xs2) {
    extern __shared__ __align__(16) uint8_t moe_pf_smem[];
    __shared__ moepf::PlanCache pc;
    pdl_wait();
    moepf::gemm<true>(moe_pf_smem, pc, P, xq, xs, member_row, wexp, s2, in_gu, in_dn, hq, hs, nullptr, row_in, xq2, xs2);
    pdl_launch_dependents();
}

// moe_pf_dn(hq, hs, plan, w_experts, s2, input_scale_down, y [members][2560] bf16)
// Grid as moe_pf_gu.
extern "C" __global__ void __launch_bounds__(MOE_PF_THREADS, 1)
moe_pf_dn(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs, const MoePfPlan* __restrict__ P,
          const uint4* __restrict__ wexp, const float* __restrict__ s2, float in_dn, uint16_t* __restrict__ y) {
    extern __shared__ __align__(16) uint8_t moe_pf_smem[];
    __shared__ moepf::PlanCache pc;
    pdl_wait();
    moepf::gemm<false>(moe_pf_smem, pc, P, hq, hs, nullptr, wexp, s2, in_dn, 0.f, nullptr, nullptr, y, nullptr, nullptr, nullptr);
    pdl_launch_dependents();
}

// moe_pf_gu_e / moe_pf_dn_e: moe_pf_gu / moe_pf_dn with one down-projection
// activation scale per expert, in_dn_e [MOE_NEXP] (device, ModelOpt convention
// amax / 2688), for checkpoints whose down input scales differ per expert
// (compressed-tensors). Same grid and shared memory as moe_pf_gu.
extern "C" __global__ void __launch_bounds__(MOE_PF_THREADS, 1)
moe_pf_gu_e(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const MoePfPlan* __restrict__ P,
            const int* __restrict__ member_row, const uint4* __restrict__ wexp, const float* __restrict__ s2, float in_gu,
            const float* __restrict__ in_dn_e, uint8_t* __restrict__ hq, uint8_t* __restrict__ hs,
            const float* __restrict__ row_in, const uint8_t* __restrict__ xq2, const uint8_t* __restrict__ xs2) {
    extern __shared__ __align__(16) uint8_t moe_pf_smem[];
    __shared__ moepf::PlanCache pc;
    pdl_wait();
    moepf::gemm<true, true>(moe_pf_smem, pc, P, xq, xs, member_row, wexp, s2, in_gu, 0.f, hq, hs, nullptr, row_in, xq2, xs2,
                            in_dn_e);
    pdl_launch_dependents();
}

extern "C" __global__ void __launch_bounds__(MOE_PF_THREADS, 1)
moe_pf_dn_e(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs, const MoePfPlan* __restrict__ P,
            const uint4* __restrict__ wexp, const float* __restrict__ s2, const float* __restrict__ in_dn_e,
            uint16_t* __restrict__ y) {
    extern __shared__ __align__(16) uint8_t moe_pf_smem[];
    __shared__ moepf::PlanCache pc;
    pdl_wait();
    moepf::gemm<false, true>(moe_pf_smem, pc, P, hq, hs, nullptr, wexp, s2, 0.f, 0.f, nullptr, nullptr, y, nullptr, nullptr,
                             nullptr, in_dn_e);
    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// W4A16 routed experts for prefill: the decode path's arithmetic
// (moe::Fp4 over BF16 activation rows, BF16 SwiGLU output, BF16 h into the
// down projection) on the prefill plan's members. W4A4 quantises activations
// to NVFP4, which moves the model's near-tie decisions (tool names) away from
// the decode path (BF16 activations); this path keeps them. One warp per unit: an item,
// a 32-row weight slice and a tile of MOE_PF16_MT members.
#define MOE_PF16_RT 2
#define MOE_PF16_MT (16 * MOE_PF16_RT)

namespace moepf16 {

// Units of the item list in order: item i owns `slices` slices x ceil(count_i /
// MT) member tiles, slice-major. A block scans the item counts into shared
// memory once.
struct Units {
    int n_items, total;
    int first[MOE_NEXP + 1];  // first unit of item i
    int expert[MOE_NEXP], start[MOE_NEXP], count[MOE_NEXP];
};

__device__ void load_units(Units& u, const MoePfPlan* P, int slices) {
    if (threadIdx.x == 0) {
        const int n = (int)moe::ld_act_u32(&P->n_items);
        u.n_items = n;
        int acc = 0;
        for (int i = 0; i < n; ++i) {
            u.expert[i] = (int)moe::ld_act_u32(&P->item_expert[i]);
            u.start[i] = (int)moe::ld_act_u32(&P->item_start[i]);
            u.count[i] = (int)moe::ld_act_u32(&P->item_count[i]);
            u.first[i] = acc;
            acc += (u.count[i] + MOE_PF16_MT - 1) / MOE_PF16_MT * slices;
        }
        u.first[n] = acc;
        u.total = acc;
    }
    __syncthreads();
}

__device__ __forceinline__ void unit_of(const Units& u, int w, int slices, int& item, int& tile, int& slice) {
    int lo = 0, hi = u.n_items - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (u.first[mid] <= w) lo = mid;
        else hi = mid - 1;
    }
    item = lo;
    // Slice-major within the item: neighbouring warps take the member tiles of
    // one weight slice, so its tiles are read from DRAM once and then from L2.
    const int v = w - u.first[lo], tiles = (u.count[lo] + MOE_PF16_MT - 1) / MOE_PF16_MT;
    slice = v / tiles;
    tile = v - slice * tiles;
}

}  // namespace moepf16

// moe_pf16_gu(plan, member_row, x [rows][2560] bf16, w_experts (T4, one layer),
//             s2 [512*3], hbuf [members][640] bf16). Grid any x 256 threads.
extern "C" __global__ void __launch_bounds__(256)
moe_pf16_gu(const MoePfPlan* __restrict__ P, const int* __restrict__ member_row, const uint16_t* __restrict__ x,
            const uint4* __restrict__ wexp, const float* __restrict__ s2, uint16_t* __restrict__ hbuf) {
    __shared__ moepf16::Units u;
    pdl_wait();
    moepf16::load_units(u, P, MOE_A_UNITS);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int warps = gridDim.x * (blockDim.x >> 5);
    for (int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); w < u.total; w += warps) {
        int item, tile, s;
        moepf16::unit_of(u, w, MOE_A_UNITS, item, tile, s);
        const int e = u.expert[item], ms = u.start[item] + tile * MOE_PF16_MT;
        const int mc = min(MOE_PF16_MT, u.count[item] - tile * MOE_PF16_MT);
        const uint16_t* xp[MOE_PF16_RT][2];
#pragma unroll
        for (int r = 0; r < MOE_PF16_RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = 16 * r + 8 * h + g;
                xp[r][h] = m < mc ? x + (size_t)moe::ld_act_u32(member_row + ms + m) * MOE_HID : nullptr;
            }
        float acc[MOE_PF16_RT][4][4];
        moe::run<moe::Fp4, MOE_PF16_RT, false, MOE_EXPERT_STAGES>(acc, wexp + (size_t)e * MOE_EXP_U4 + (size_t)s * MOE_KT4_GU * MOE_T4_U4,
                                                                 MOE_KT4_GU, xp, nullptr, lane);
        const float sg = s2[e * 3], su = s2[e * 3 + 1];
#pragma unroll
        for (int r = 0; r < MOE_PF16_RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = 16 * r + 8 * h + g;
                if (m >= mc) continue;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float hv[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float gv = acc[r][j][2 * h + i] * sg, uv = acc[r][j + 2][2 * h + i] * su;
                        hv[i] = gv / (1.f + expf(-gv)) * uv;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(hbuf + (size_t)(ms + m) * MOE_INTER + 16 * s + 8 * j + 2 * t) =
                        __floats2bfloat162_rn(hv[0], hv[1]);
                }
            }
    }
    pdl_launch_dependents();
}

// moe_pf16_dn(plan, hbuf [members][640] bf16, w_experts, s2, y [members][2560] bf16):
// y = bf16(h W_down^T * weight_scale_2), the partials moe_pf_finalize sums.
// Grid any x 256 threads.
extern "C" __global__ void __launch_bounds__(256)
moe_pf16_dn(const MoePfPlan* __restrict__ P, const uint16_t* __restrict__ hbuf, const uint4* __restrict__ wexp,
            const float* __restrict__ s2, uint16_t* __restrict__ y) {
    __shared__ moepf16::Units u;
    pdl_wait();
    moepf16::load_units(u, P, MOE_B_UNITS);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int warps = gridDim.x * (blockDim.x >> 5);
    for (int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); w < u.total; w += warps) {
        int item, tile, s;
        moepf16::unit_of(u, w, MOE_B_UNITS, item, tile, s);
        const int e = u.expert[item], ms = u.start[item] + tile * MOE_PF16_MT;
        const int mc = min(MOE_PF16_MT, u.count[item] - tile * MOE_PF16_MT);
        const uint16_t* xp[MOE_PF16_RT][2];
#pragma unroll
        for (int r = 0; r < MOE_PF16_RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = 16 * r + 8 * h + g;
                xp[r][h] = m < mc ? hbuf + (size_t)(ms + m) * MOE_INTER : nullptr;
            }
        float acc[MOE_PF16_RT][4][4];
        moe::run<moe::Fp4, MOE_PF16_RT, false, MOE_EXPERT_STAGES>(
            acc, wexp + (size_t)e * MOE_EXP_U4 + MOE_EXP_GU_U4 + (size_t)s * MOE_KT4_DN * MOE_T4_U4, MOE_KT4_DN, xp, nullptr, lane);
        const float sd = s2[e * 3 + 2];
#pragma unroll
        for (int r = 0; r < MOE_PF16_RT; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = 16 * r + 8 * h + g;
                if (m >= mc) continue;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)(ms + m) * MOE_HID + 32 * s + 8 * j + 2 * t) =
                        __floats2bfloat162_rn(acc[r][j][2 * h] * sd, acc[r][j][2 * h + 1] * sd);
            }
    }
    pdl_launch_dependents();
}

// Tiled W4A16 routed experts for prefill: moe_pf16_gu / moe_pf16_dn's
// arithmetic (each mma, its operands and its order are the same, so the outputs
// are bit-identical) on moe_pf_gu's GEMM units and pipeline. A block stages one
// 8-slice weight group per half K tile once for 128 members, where the warp
// kernels re-read a slice's tiles for every 32 members. Per (unit, K tile) two
// half steps of 64 K: B = per slice the tile's weight words of K chunks 2h, 2h+1
// (64 uint4) and its scales (16 uint4); A = 128 member rows x 64 BF16, the 16-byte
// chunks of odd rows XOR 4 so that the two rows a quarter-warp reads use
// different banks. 16 warps, each one 32-row slice x 64 members.
#define MOE_PF16T_ROWB 128
#define MOE_PF16T_SLICE_U4 80
#define MOE_PF16T_STAGE_B (MOE_PF_NS * MOE_PF16T_SLICE_U4 * 16)
#define MOE_PF16T_STAGE (MOE_PF16T_STAGE_B + MOE_PF_MT * MOE_PF16T_ROWB)
#define MOE_PF16T_SMEM (MOE_PF_STAGES * MOE_PF16T_STAGE)

namespace moepf {

// GU: A = x rows gathered by member_row (K = 2560), output h = SwiGLU, BF16
// [members][640]; down: A = h of the members in order (K = 640), output BF16
// partials [members][2560].
template <bool GU>
__device__ __forceinline__ void gemm16(uint8_t* sm, PlanCache& pc, const MoePfPlan* P, const uint16_t* __restrict__ a,
                                       const int* __restrict__ member_row, const uint4* __restrict__ wexp,
                                       const float* __restrict__ s2, uint16_t* __restrict__ out) {
    constexpr int KT = GU ? MOE_HID / 128 : MOE_INTER / 128;
    constexpr int KS = 2 * KT;
    constexpr int LD = GU ? MOE_HID : MOE_INTER;
    constexpr int GROUPS = (GU ? MOE_A_UNITS : MOE_B_UNITS) / MOE_PF_NS;
    static_assert(KS >= MOE_PF_STAGES - 1, "the load side runs at most one unit ahead");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wn = warp & 7, wm = warp >> 3;
    const int ar = tid >> 2, ac = tid & 3;
    const uint64_t pw = policy_first();
    // Buffer b's pipeline: full[b] completes when every thread's copies into it
    // have landed, empty[b] when all 16 warps have read it. No block barrier per
    // step, so warps can drift up to a step apart and overlap their weight
    // decoding with other warps' MMAs.
    __shared__ __align__(8) uint64_t full[MOE_PF_STAGES], empty[MOE_PF_STAGES];

    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < MOE_PF_STAGES; ++i) {
            mbar_init(&full[i], MOE_PF_THREADS);
            mbar_init(&empty[i], MOE_PF_THREADS / 32);
        }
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
    const int steps = nloc * KS;

    struct Desc {
        const uint4* w;
        const uint16_t* a;  // this thread's member row, or null for a padding row
        bool last;
    };
    auto desc = [&](int lu) {
        Desc d{nullptr, nullptr, true};
        if (lu >= nloc) return d;
        int item, wg, mt;
        unit_of_wg(pc, blockIdx.x + lu * G, GROUPS, item, wg, mt);
        const int ms = pc.start[item] + mt * MOE_PF_MT, mc = min(MOE_PF_MT, pc.count[item] - mt * MOE_PF_MT);
        d.w = wexp + (size_t)pc.expert[item] * MOE_EXP_U4 + (GU ? 0 : MOE_EXP_GU_U4) + (size_t)wg * MOE_PF_NS * KT * MOE_T4_U4;
        d.last = mt == pc.unit0[item + 1] - pc.unit0[item] - 1;
        if (ar < mc) d.a = a + (size_t)(GU ? ld_act_n(member_row + ms + ar) : ms + ar) * LD;
        return d;
    };
    auto load = [&](int stage, const Desc& d, int ks) {
        uint8_t* st = sm + stage * MOE_PF16T_STAGE;
        const int kt = ks >> 1, h = ks & 1;
        for (int i = tid; i < MOE_PF_NS * MOE_PF16T_SLICE_U4; i += MOE_PF_THREADS) {
            const int sl = i / MOE_PF16T_SLICE_U4, off = i - sl * MOE_PF16T_SLICE_U4;
            const uint4* src = d.w + ((size_t)sl * KT + kt) * MOE_T4_U4 + (off < 64 ? 64 * h + off : 64 + off);
            if (d.last) cp_async16h(st + i * 16, src, pw);
            else moe::cp_async16(st + i * 16, src);  // re-read by the next member tile
        }
        // Padding rows are not loaded: their MMAs are skipped per 16 rows, and
        // the rows computed past mc (stale shared memory) are never stored.
        if (!d.a) return;
        uint8_t* row = st + MOE_PF16T_STAGE_B + ar * MOE_PF16T_ROWB;
        const uint16_t* src = d.a + kt * 128 + h * 64;
        const int sw = (ar & 1) << 2;
        moe::cp_async16(row + (ac ^ sw) * 16, src + ac * 8);
        moe::cp_async16(row + ((ac + 4) ^ sw) * 16, src + (ac + 4) * 8);
    };

    int pf_lu = -1;
    const uint4* pf_w = nullptr;
    auto prefetch = [&](int s) {
        if (s >= steps) return;
        const int lu = s / KS, ks = s - lu * KS;
        if (ks & 1) return;  // one prefetch per K tile
        if (lu != pf_lu) {
            pf_lu = lu;
            int item, wg, mt;
            unit_of_wg(pc, blockIdx.x + lu * G, GROUPS, item, wg, mt);
            pf_w = mt != 0 ? nullptr
                           : wexp + (size_t)pc.expert[item] * MOE_EXP_U4 + (GU ? 0 : MOE_EXP_GU_U4) +
                                 (size_t)wg * MOE_PF_NS * KT * MOE_T4_U4;
        }
        if (!pf_w) return;
        constexpr int LINES = MOE_T4_U4 * 16 / 128;
        for (int i = tid; i < MOE_PF_NS * LINES; i += MOE_PF_THREADS) {
            const int sl = i / LINES, ln = i - sl * LINES;
            moe::prefetch_l2(reinterpret_cast<const char*>(pf_w + ((size_t)sl * KT + (ks >> 1)) * MOE_T4_U4) + ln * 128);
        }
    };
#pragma unroll 1
    for (int s = 0; s < 2 * MOE_PF_PREFETCH; ++s) prefetch(s);

    int lu_load = 0;
    Desc dl = desc(0), dn_ = desc(1);
    auto issue = [&](int s) {
        const int lu = s / KS;
        if (lu != lu_load) {
            lu_load = lu;
            dl = dn_;
            dn_ = desc(lu + 1);
        }
        load(s % MOE_PF_STAGES, dl, s - lu * KS);
    };
#pragma unroll
    for (int s = 0; s < MOE_PF_STAGES - 1; ++s) {
        if (s >= steps) break;
        issue(s);
        mbar_arrive_cp_async(&full[s]);
    }

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

    int mc = MOE_PF_MT;  // members in the unit being computed
    for (int s = 0; s < steps; ++s) {
        if (s % KS == 0) {
            int item, wg, mt;
            unit_of_wg(pc, blockIdx.x + (s / KS) * G, GROUPS, item, wg, mt);
            mc = min(MOE_PF_MT, pc.count[item] - mt * MOE_PF_MT);
        }
        mbar_wait(&full[s % MOE_PF_STAGES], (s / MOE_PF_STAGES) & 1);
        const uint8_t* st = sm + (s % MOE_PF_STAGES) * MOE_PF16T_STAGE;
        const uint4* bs = reinterpret_cast<const uint4*>(st) + wn * MOE_PF16T_SLICE_U4;
        const uint8_t* As = st + MOE_PF16T_STAGE_B;
        const int h = (s % KS) & 1;
        // As moe::Fp4::compute: lane (g, t) holds tile row 8j+g's codes of K
        // 8t .. 8t+7 of chunk q and the matching 8 activations of its member rows.
        const uint4 sv = bs[64 + g * 2 + (t >> 1)];
#pragma unroll
        for (int ql = 0; ql < 2; ++ql) {
            const uint32_t sw = moe::comp(sv, 2 * h + ql);
            const uint32_t sa = moe::fp8x2(sw), sb = moe::fp8x2(sw >> 8);
            const uint32_t sc[4] = {__byte_perm(sa, 0, 0x1010), __byte_perm(sb, 0, 0x1010), __byte_perm(sa, 0, 0x3232),
                                    __byte_perm(sb, 0, 0x3232)};
            const uint4 wv = bs[ql * 32 + lane];
            uint32_t b[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t w = moe::comp(wv, j);
                b[j][0] = moe::bmul2(moe::fp4x2(w, 0), sc[j]);
                b[j][1] = moe::bmul2(moe::fp4x2(w, 4), sc[j]);
                b[j][2] = moe::bmul2(moe::fp4x2(w, 8), sc[j]);
                b[j][3] = moe::bmul2(moe::fp4x2(w, 12), sc[j]);
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (wm * 64 + mi * 16 >= mc) continue;  // padding rows only: never stored
                const int r = wm * 64 + mi * 16 + g;  // and r + 8; both of g's parity
                const int ch = ((ql * 4 + t) ^ ((g & 1) << 2)) * 16;
                const uint4 x0 = *reinterpret_cast<const uint4*>(As + r * MOE_PF16T_ROWB + ch);
                const uint4 x1 = *reinterpret_cast<const uint4*>(As + (r + 8) * MOE_PF16T_ROWB + ch);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    moe::mma(acc[mi][j], x0.x, x1.x, x0.y, x1.y, b[j][0], b[j][1]);
                    moe::mma(acc[mi][j], x0.z, x1.z, x0.w, x1.w, b[j][2], b[j][3]);
                }
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[s % MOE_PF_STAGES]);
        const int n = s + MOE_PF_STAGES - 1;  // its buffer last held step s - 1
        if (n < steps) {
            if (s >= 1) mbar_wait(&empty[n % MOE_PF_STAGES], ((s - 1) / MOE_PF_STAGES) & 1);
            issue(n);
            mbar_arrive_cp_async(&full[n % MOE_PF_STAGES]);
        }
        prefetch(s + 2 * MOE_PF_PREFETCH);

        if (s % KS != KS - 1) continue;
        int item, wg, mt;
        unit_of_wg(pc, blockIdx.x + (s / KS) * G, GROUPS, item, wg, mt);
        const int e = pc.expert[item];
        const int ms = pc.start[item] + mt * MOE_PF_MT;
        const int sl = wg * MOE_PF_NS + wn;
        if constexpr (GU) {
            const float sg = s2[e * 3], su = s2[e * 3 + 1];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int m = wm * 64 + mi * 16 + 8 * hh + g;
                    if (m >= mc) continue;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float hv[2];
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const float gv = acc[mi][j][2 * hh + i] * sg, uv = acc[mi][j + 2][2 * hh + i] * su;
                            hv[i] = gv / (1.f + expf(-gv)) * uv;
                        }
                        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(ms + m) * MOE_INTER + 16 * sl + 8 * j + 2 * t) =
                            __floats2bfloat162_rn(hv[0], hv[1]);
                    }
                }
        } else {
            const float sd = s2[e * 3 + 2];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int m = wm * 64 + mi * 16 + 8 * hh + g;
                    if (m >= mc) continue;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(ms + m) * MOE_HID + 32 * sl + 8 * j + 2 * t) =
                            __floats2bfloat162_rn(acc[mi][j][2 * hh] * sd, acc[mi][j][2 * hh + 1] * sd);
                }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    }
    moe::cp_async_wait_all();
}

}  // namespace moepf

// moe_pf16t_gu(plan, member_row, x [rows][2560] bf16, w_experts, s2, hbuf [members][640] bf16)
// Grid: a multiple of 48 blocks of 512 threads, MOE_PF16T_SMEM dynamic shared memory.
extern "C" __global__ void __launch_bounds__(MOE_PF_THREADS, 1)
moe_pf16t_gu(const MoePfPlan* __restrict__ P, const int* __restrict__ member_row, const uint16_t* __restrict__ x,
             const uint4* __restrict__ wexp, const float* __restrict__ s2, uint16_t* __restrict__ hbuf) {
    extern __shared__ __align__(16) uint8_t moe_pf_smem[];
    __shared__ moepf::PlanCache pc;
    pdl_wait();
    moepf::gemm16<true>(moe_pf_smem, pc, P, x, member_row, wexp, s2, hbuf);
    pdl_launch_dependents();
}

// moe_pf16t_dn(plan, hbuf, w_experts, s2, y [members][2560] bf16). Grid as moe_pf16t_gu.
extern "C" __global__ void __launch_bounds__(MOE_PF_THREADS, 1)
moe_pf16t_dn(const MoePfPlan* __restrict__ P, const uint16_t* __restrict__ hbuf, const uint4* __restrict__ wexp,
             const float* __restrict__ s2, uint16_t* __restrict__ y) {
    extern __shared__ __align__(16) uint8_t moe_pf_smem[];
    __shared__ moepf::PlanCache pc;
    pdl_wait();
    moepf::gemm16<false>(moe_pf_smem, pc, P, hbuf, nullptr, wexp, s2, y);
    pdl_launch_dependents();
}

// moe_pf_finalize(y, pos_of [rows][10], topk_w [rows][10], rows, shared_y, ld_shared,
//                 shared_w [rows], out [rows][ld_out] bf16, ld_out)
// One thread per row and 8 columns: out = bf16(sum over k = 0..9 of w[k] * y[k]
// (each product rounded, added in rank order, as the reference) + sw * shared_y).
// shared_y (BF16, [rows][ld_shared]) may be null: routed experts only.
extern "C" __global__ void __launch_bounds__(256)
moe_pf_finalize(const uint16_t* __restrict__ y, const int* __restrict__ pos_of, const float* __restrict__ w, int rows,
                const uint16_t* __restrict__ shared_y, int ld_shared, const float* __restrict__ shared_w,
                uint16_t* __restrict__ out, int ld_out) {
    pdl_wait();
    const size_t n = (size_t)rows * (MOE_HID / 8);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / (MOE_HID / 8), c = (i - r * (MOE_HID / 8)) * 8;
        float acc[8] = {};
#pragma unroll
        for (int k = 0; k < MOE_TOPK; ++k) {
            const size_t p = (size_t)moepf::ld_act_n(pos_of + r * MOE_TOPK + k);
            const float wk = __uint_as_float(moe::ld_act_u32(w + r * MOE_TOPK + k));
            const uint4 v = moe::ldx<false>(y + p * MOE_HID + c);
            const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc[2 * q] = __fadd_rn(acc[2 * q], __fmul_rn(wk, __uint_as_float(vv[q] << 16)));
                acc[2 * q + 1] = __fadd_rn(acc[2 * q + 1], __fmul_rn(wk, __uint_as_float(vv[q] & 0xFFFF0000u)));
            }
        }
        if (shared_y) {
            const float sw = __uint_as_float(moe::ld_act_u32(shared_w + r));
            const uint4 v = moe::ldx<false>(shared_y + r * ld_shared + c);
            const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc[2 * q] = __fadd_rn(acc[2 * q], __fmul_rn(sw, __uint_as_float(vv[q] << 16)));
                acc[2 * q + 1] = __fadd_rn(acc[2 * q + 1], __fmul_rn(sw, __uint_as_float(vv[q] & 0xFFFF0000u)));
            }
        }
        uint32_t o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[2 * q], acc[2 * q + 1]);
            o[q] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint4*>(out + r * ld_out + c) = make_uint4(o[0], o[1], o[2], o[3]);
    }
    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Routing for prefill rows.

// moe_pf_router(x [rows][2560] bf16, rows, w_router [513][2560] bf16 (shared
//               gate last), logits [rows][520] f32, input_scale_gu, row_in, xq, xs)
// With xq non-null it also writes what moe_pf_quant_x would (one pass over x),
// with row_in (or input_scale when null) as moe_pf_quant_x.
// Grid (3, ceil(rows / 128)) blocks of 512 threads: block (j, i) computes rows
// 128i .. 128i+127 x router outputs 192j .. 192j+191 over the full K, BF16 mma
// with FP32 accumulation, K streamed in 32-wide steps through 4 stages
// (dynamic shared memory, MOE_PF_RT_SMEM). The 3 blocks of a row tile are
// adjacent in launch order, so its activation rows come from DRAM once and
// from L2 for the other 2. Wide tiles keep the kernel off the L2 limit.
#define MOE_PF_RT_STAGES 4
// MOE_PF_RT_N is fixed by the warp layout (4 warps x 48 outputs) and the loads (128 + 64 router rows), so it has
// no per-model value. The grid x tiles (crates/moe/src/prefill.rs ROUTER_TILES = ceil(MOE_NLOGIT / 192)) must
// cover MOE_NLOGIT: Qwen3.8 513 outputs, 3 tiles; Qwen4 257 outputs, 2 tiles (384 >= 257). The kernel predicates
// every router row load and logit store on n < MOE_NLOGIT, so the last tile may be partial.
#define MOE_PF_RT_N 192
#define MOE_PF_RT_STAGE ((128 + MOE_PF_RT_N) * 64)  // bytes: 128 activation + 192 router rows x 32 BF16
extern "C" __global__ void __launch_bounds__(512)
moe_pf_router(const uint16_t* __restrict__ x, int rows, const uint16_t* __restrict__ wr, float* __restrict__ logits,
              float input_scale, const float* __restrict__ row_in, uint8_t* __restrict__ xq, uint8_t* __restrict__ xs) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp & 3, wn = warp >> 2;  // 4 x 32 rows, 4 x 48 outputs
    const int r0 = blockIdx.y * 128, n0 = blockIdx.x * MOE_PF_RT_N;
    // Loads: activation row tid >> 2 and router rows tid >> 2 (and 128 + tid >> 2
    // for tid < 256), 16-byte chunk tid & 3 of each.
    const int ar = tid >> 2, ac = tid & 3;
    const bool av = r0 + ar < rows, bv0 = n0 + ar < MOE_NLOGIT, bv1 = tid < 256 && n0 + 128 + ar < MOE_NLOGIT;
    const uint16_t* asrc = x + (size_t)(av ? r0 + ar : 0) * MOE_HID + ac * 8;
    const uint16_t* bsrc0 = wr + (size_t)(bv0 ? n0 + ar : 0) * MOE_HID + ac * 8;
    const uint16_t* bsrc1 = wr + (size_t)(bv1 ? n0 + 128 + ar : 0) * MOE_HID + ac * 8;
    // Column tile 0 also quantises the rows to NVFP4 (as moe_pf_quant_x)
    // from the staged chunks: thread i takes row i / 2, 16-value block i % 2.
    const bool quant = blockIdx.x == 0 && xq != nullptr;
    auto load = [&](int stage, int kc) {
        uint8_t* st = sm + stage * MOE_PF_RT_STAGE;
        const uint16_t* a = asrc + kc * 32;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"((unsigned)__cvta_generic_to_shared(st + ar * 64 + ac * 16)),
                     "l"(a), "r"(av ? 16 : 0));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"((unsigned)__cvta_generic_to_shared(st + 128 * 64 + ar * 64 + ac * 16)),
                     "l"(bsrc0 + kc * 32), "r"(bv0 ? 16 : 0));
        if (tid < 256)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"((unsigned)__cvta_generic_to_shared(st + 256 * 64 + ar * 64 + ac * 16)),
                         "l"(bsrc1 + kc * 32), "r"(bv1 ? 16 : 0));
    };
    pdl_wait();
    constexpr int KC = MOE_HID / 32;
#pragma unroll
    for (int s = 0; s < MOE_PF_RT_STAGES - 1; ++s) {
        load(s, s);
        moe::cp_async_commit();
    }
    float acc[2][6][4] = {};
    for (int kc = 0; kc < KC; ++kc) {
        moepf::cp_async_wait<MOE_PF_RT_STAGES - 2>();
        __syncthreads();
        const uint8_t* st = sm + (kc % MOE_PF_RT_STAGES) * MOE_PF_RT_STAGE;
        if (quant && tid < 256 && r0 + (tid >> 1) < rows) {
            const uint4* src = reinterpret_cast<const uint4*>(st + (tid >> 1) * 64 + (tid & 1) * 32);
            const uint4 u0 = src[0], u1 = src[1];
            const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
            float v[16], amax = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[2 * i] = __uint_as_float(w[i] << 16);
                v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
                amax = fmaxf(amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
            }
            float mul;
            const size_t b = (size_t)(r0 + (tid >> 1)) * (MOE_HID / 16) + kc * 2 + (tid & 1);
            const float in_r = row_in ? __uint_as_float(moe::ld_act_u32(reinterpret_cast<const uint32_t*>(row_in) + r0 + (tid >> 1))) : input_scale;
            float qg, qrg;
            nvfp4act::global_scales(in_r, &qg, &qrg);
            xs[b] = (uint8_t)nvfp4act::block_scale(amax, qg, qrg, &mul);
            uint32_t q[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = __fmul_rn(v[i], mul);
            q[0] = moepf::pack_t4(v);
            q[1] = moepf::pack_t4(v + 8);
            *reinterpret_cast<uint2*>(xq + b * 8) = make_uint2(q[0], q[1]);
        }
        uint4 a[2][2], b[6];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                a[mi][h] = *reinterpret_cast<const uint4*>(st + (wm * 32 + mi * 16 + 8 * h + g) * 64 + 16 * t);
#pragma unroll
        for (int j = 0; j < 6; ++j) b[j] = *reinterpret_cast<const uint4*>(st + 128 * 64 + (wn * 48 + 8 * j + g) * 64 + 16 * t);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int j = 0; j < 6; ++j) {
                moe::mma(acc[mi][j], a[mi][0].x, a[mi][1].x, a[mi][0].y, a[mi][1].y, b[j].x, b[j].y);
                moe::mma(acc[mi][j], a[mi][0].z, a[mi][1].z, a[mi][0].w, a[mi][1].w, b[j].z, b[j].w);
            }
        if (kc + MOE_PF_RT_STAGES - 1 < KC) load((kc + MOE_PF_RT_STAGES - 1) % MOE_PF_RT_STAGES, kc + MOE_PF_RT_STAGES - 1);
        moe::cp_async_commit();
    }
    moepf::cp_async_wait<0>();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = r0 + wm * 32 + mi * 16 + 8 * h + g;
            if (r >= rows) continue;
#pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int n = n0 + wn * 48 + 8 * j + 2 * t;
                if (n < MOE_NLOGIT) logits[(size_t)r * MOE_LOGIT_STRIDE + n] = acc[mi][j][2 * h];
                if (n + 1 < MOE_NLOGIT) logits[(size_t)r * MOE_LOGIT_STRIDE + n + 1] = acc[mi][j][2 * h + 1];
            }
        }
    pdl_launch_dependents();
}

// moe_pf_topk(logits [rows][520], rows, topk_id [rows][10], topk_w [rows][10], shared_w [rows])
// One warp per row (moe::topk_warp, as moe_route).
extern "C" __global__ void __launch_bounds__(256)
moe_pf_topk(const float* __restrict__ logits, int rows, int* __restrict__ ids, float* __restrict__ w, float* __restrict__ sw) {
    const int lane = threadIdx.x & 31;
    pdl_wait();
    for (int r = blockIdx.x * 8 + (threadIdx.x >> 5); r < rows; r += gridDim.x * 8) {
        const float* lr = logits + (size_t)r * MOE_LOGIT_STRIDE;
        float l[dgx_shape::EXP_PER_LANE];
#pragma unroll
        for (int i = 0; i < dgx_shape::EXP_PER_LANE; ++i) l[i] = __uint_as_float(moe::ld_act_u32(lr + lane + 32 * i));
        const float z = __uint_as_float(moe::ld_act_u32(lr + MOE_NEXP));
        float wk, s;
        int ik;
        moe::topk_warp(l, z, lane, ik, wk, s);
        if (lane < MOE_TOPK) {
            ids[r * MOE_TOPK + lane] = ik;
            w[r * MOE_TOPK + lane] = wk;
        }
        if (lane == 0) sw[r] = s;
    }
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
