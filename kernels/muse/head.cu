// Muse Glimmer's output head behind the matrix product: cap, top 64 and log-sum-exp of each row.
//
//   muse_head  logit = 20 tanh(0.19611613513818404 z / 20) in place of each sum z
//
// A sum that is infinite or NaN becomes NaN. Otherwise tanh would turn infinity into 20, and the check for values that are
// not finite (kernels/sample.cu, sample_prep) would never see it.
//
// fkey, kfloat, block_max, block_sum, block_scan2, block_select_topk and the merge of lm_head_body come from ../gemv.cu,
// which a Muse build does not compile. Changed here: expf instead of __expf, whose error NVIDIA documents, and the cap. A
// fix there must reach this file.
#include "common.cuh"

namespace musehead {

constexpr int WARPS = 8, THREADS = 32 * WARPS, TOPK = 64;
constexpr int SLICE_MAX = 5184;  // >= the logits of one block, and >= 64 candidates of each block
constexpr float FACTOR = 0.009805806756909202f, CAP = 20.f;  // 0.19611613513818404 / 20, one constant

__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float kfloat(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

struct Smem {
    uint32_t key[SLICE_MAX];
    unsigned hist[256];
    unsigned scan[2][WARPS];
    float red[WARPS];
    uint32_t prefix;
    int want;
    uint32_t top_pos[TOPK];
    uint32_t top_id[TOPK];
};

// Block-wide max and sum in a fixed order (warp tree, then warps in order).
__device__ __forceinline__ float block_max(float v, Smem& sm) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) sm.red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = sm.red[0];
    for (int w = 1; w < WARPS; ++w) v = fmaxf(v, sm.red[w]);
    __syncthreads();
    return v;
}
__device__ __forceinline__ float block_sum(float v, Smem& sm) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) sm.red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = sm.red[0];
    for (int w = 1; w < WARPS; ++w) v += sm.red[w];
    __syncthreads();
    return v;
}

// Exclusive block scan of two per-thread counts.
__device__ __forceinline__ void block_scan2(unsigned a, unsigned b, unsigned& ea, unsigned& eb, Smem& sm) {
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
__device__ void block_select_topk(int n, Smem& sm) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint32_t prefix = 0, mask = 0;
    int want = TOPK;  // rank of the threshold among keys matching prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        sm.hist[tid] = 0;
        __syncthreads();
        // Logits share their top bits, so most keys hit a few bins: one atomic
        // per distinct digit per warp keeps that from serialising.
        for (int base = 0; base < n; base += THREADS) {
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
    const int C = (n + THREADS - 1) / THREADS, i0 = min(n, tid * C), i1 = min(n, i0 + C);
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

}  // namespace musehead

// z        [rows][ldz] FP32: the sums of the head's product; the capped logits take their place
// vocab    columns of z; real <= vocab: the columns that may be sampled. The others become minus infinity
// cand_key, cand_id  u32 scratch [rows][gridDim.x][64]; stats: float2 scratch [rows][gridDim.x]
// counter  one u32, zero before the first launch and left zero
// Out: top_logit, top_id [rows][64] (falling; equal logits by the lower id; NaN of either sign above all), lse [rows].
// Grid: 48 blocks. lse depends on the grid, so an engine uses one grid.
extern "C" __global__ void __launch_bounds__(musehead::THREADS, 1)
muse_head(float* z, int ldz, int rows, int vocab, int real, uint32_t* cand_key, uint32_t* cand_id, float2* stats, uint32_t* counter,
          float* top_logit, uint32_t* top_id, float* lse) {
    using namespace musehead;
    __shared__ Smem sm;
    __shared__ bool last;
    pdl_wait();
    pdl_launch_dependents();
    const int G = gridDim.x, b = blockIdx.x, tid = threadIdx.x;
    // A block's slice, in whole groups of 8 columns.
    const int n0 = (int)((long long)(vocab / 8) * b / G) * 8, nn = (int)((long long)(vocab / 8) * (b + 1) / G) * 8 - n0;
    for (int m = 0; m < rows; ++m) {
        float* row = z + (size_t)m * ldz + n0;
        float mx = -INFINITY;
        for (int i = tid; i < nn; i += THREADS) {
            const float raw = __ldcg(row + i);
            float v = __fmul_rn(CAP, tanhf(__fmul_rn(raw, FACTOR)));
            if (!(fabsf(raw) <= 3.4028234663852886e38f)) v = __uint_as_float(0x7fc00000u);
            if (n0 + i >= real) v = -INFINITY;
            row[i] = v;
            sm.key[i] = isnan(v) ? 0xffffffffu : fkey(v);
            mx = fmaxf(mx, v);
        }
        mx = block_max(mx, sm);
        float sum = 0.f;
        // A column of minus infinity adds 0, never exp(-inf - -inf).
        for (int i = tid; i < nn; i += THREADS) {
            const float v = kfloat(sm.key[i]);
            sum += v == -INFINITY ? 0.f : expf(v - mx);
        }
        sum = block_sum(sum, sm);
        if (tid == 0) stats[(size_t)m * G + b] = make_float2(mx, sum);
        block_select_topk(nn, sm);
        if (tid < TOPK) {
            const uint32_t p = sm.top_pos[tid];
            cand_key[((size_t)m * G + b) * TOPK + tid] = sm.key[p];
            cand_id[((size_t)m * G + b) * TOPK + tid] = n0 + p;
        }
        __syncthreads();
    }

    // The last block to finish merges.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = atomicAdd(counter, 1u) == (unsigned)G - 1;
        if (last) *counter = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int m = 0; m < rows; ++m) {
        const uint32_t *ck = cand_key + (size_t)m * G * TOPK, *ci = cand_id + (size_t)m * G * TOPK;
        for (int i = tid; i < G * TOPK; i += THREADS) sm.key[i] = __ldcg(ck + i);
        if (tid == 0) {
            float most = -INFINITY, sum = 0.f;
            for (int i = 0; i < G; ++i) most = fmaxf(most, __ldcg(&stats[(size_t)m * G + i].x));
            for (int i = 0; i < G; ++i) {
                const float2 st = __ldcg(&stats[(size_t)m * G + i]);
                // A slice whose largest value is minus infinity has only padding, or NaN: the sum tells which.
                if (st.x > -INFINITY) sum += st.y * expf(st.x - most);
                else sum += st.y;
            }
            lse[m] = most + logf(sum);
        }
        __syncthreads();
        block_select_topk(G * TOPK, sm);
        if (tid < TOPK) sm.top_id[tid] = __ldcg(ci + sm.top_pos[tid]);
        __syncthreads();
        // Rank: falling key, equal keys by the lower id.
        if (tid < TOPK) {
            const uint32_t kj = sm.key[sm.top_pos[tid]], ij = sm.top_id[tid];
            int rank = 0;
            for (int i = 0; i < TOPK; ++i) {
                const uint32_t ki = sm.key[sm.top_pos[i]], ii = sm.top_id[i];
                rank += ki > kj || (ki == kj && ii < ij);
            }
            top_logit[(size_t)m * TOPK + rank] = kfloat(kj);
            top_id[(size_t)m * TOPK + rank] = ij;
        }
        __syncthreads();
    }
}
