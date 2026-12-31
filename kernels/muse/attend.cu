// Muse Glimmer's attention in decode, for window layers and global layers, and the gate behind it.
//
//   muse_attend        partial results for each segment of the keys
//   muse_attend_merge  their sum, times sigmoid(gate), rounded to BF16; muse_attend_merge_exit gives it before the rounding
//
// Row m of a sequence sees the keys first .. pos: first = 0 in a global layer, max(0, pos - 2047) in a window layer.
//
// Order. All of it depends on the row's own position alone, so its bits depend on no other row and on no grid.
//   Segments: the keys are cut at multiples of 2^shift, counted from position 0. Window layers: 128 keys. Global layers:
//   the smallest power of two from 128 on that gives at most 64 segments for pos + 1 keys.
//   In a segment, 32 keys at a time, rising: scores by 8 steps of mma.m16n8k16, a running largest score m, weights
//   p = bf16(2^(score - m)), l = l * 2^(old m - m) + sum of p, O = O * 2^(old m - m) + p V by 2 steps of mma.
//   l adds the rounded weights: those that were used.
//
// Work. A group is up to 8 rows of one sequence that have the same shift. A task is one segment of a group for one
// key-value head. A block streams a task's keys and values through shared memory; warp w computes row w of the group with
// the 16 query heads of that key-value head, which fill the 16 rows of an mma. The scores leave the mma in the lanes where
// the next one wants the weights, so nothing goes back to shared memory. No warp uses what another one computed.
//
// Keys that a row does not see have weight 0. Their values are replaced by 0 before the product, for each row by itself,
// because 0 * NaN is NaN. Slots that no row of the group sees are not read at all: their page may not exist.
#include "attend.cuh"

namespace museatt {

template <bool EXIT>
__device__ __forceinline__ void merge(const float* part, const float* gate, int ldg, const int4* seqs, int n_seq, bool window, void* y, int ldy) {
    __shared__ float s_c[HEADS][SEGMENTS + 2];
    pdl_wait();
    pdl_launch_dependents();
    const int row = blockIdx.x, kvh = blockIdx.y, head = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int pos = -1;
    for (int s = 0; s < n_seq; ++s) {
        const uint4 d = stream::ld_act_u4(seqs + s);
        if (row >= (int)d.x && row < (int)(d.x + d.y)) pos = (int)d.z + row - (int)d.x;
    }
    if (pos < 0) return;
    const int shift = shift_of(pos, window), n = (pos >> shift) - (first_of(pos, window) >> shift) + 1;
    const float* in = part + (size_t)(row * NKV + kvh) * SEGMENTS * PART;
    // c = 2^(m - largest m) of each segment, and the sum of c l, rising. Lane i has the segments i and i + 32.
    float m[2], M = -INFINITY;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = lane + 32 * i;
        m[i] = j < n ? __ldcg(in + (size_t)j * PART + HEADS * HD + head) : -INFINITY;
        M = fmaxf(M, m[i]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (lane + 32 * i < n) s_c[head][lane + 32 * i] = exp2f(__fsub_rn(m[i], M));
    __syncthreads();
    float L = 0.f;
    if (lane == 0)
        for (int j = 0; j < n; ++j) L = __fmaf_rn(s_c[head][j], __ldcg(in + (size_t)j * PART + HEADS * HD + HEADS + head), L);
    L = __shfl_sync(0xffffffffu, L, 0);
    const float r = __fdiv_rn(1.f, L);
    float O[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < n; ++j) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(in + (size_t)j * PART + head * HD) + lane);
        const float c = s_c[head][j];
        O[0] = __fmaf_rn(c, v.x, O[0]);
        O[1] = __fmaf_rn(c, v.y, O[1]);
        O[2] = __fmaf_rn(c, v.z, O[2]);
        O[3] = __fmaf_rn(c, v.w, O[3]);
    }
    const int at = (kvh * HEADS + head) * HD + 4 * lane;
    const uint4 g = stream::ld_act_u4(gate + (size_t)row * ldg + at);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float sig = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-__uint_as_float(muse::part(g, i)))));
        O[i] = __fmul_rn(__fmul_rn(O[i], r), sig);
    }
    if constexpr (EXIT)
        *reinterpret_cast<float4*>(static_cast<float*>(y) + (size_t)row * ldy + at) = make_float4(O[0], O[1], O[2], O[3]);
    else
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(y) + (size_t)row * ldy + at) = make_uint2(bf16_pair(O[0], O[1]), bf16_pair(O[2], O[3]));
}

}  // namespace museatt

// q      [rows][32][128] BF16, kv [pages][2][64][K 128 | V 128] BF16 of this layer: muse_prep wrote both
// seqs   [n_seq] {first row, rows, position of the first row, not read}; table [n_seq][width]: a sequence's pages
// window 1 in a window layer, 0 in a global one
// part   [rows][2][64 segments][2080] FP32: scratch between the two kernels
// Any grid (48 blocks), 256 threads, 67,584 bytes of shared memory. Each block takes every gridDim.x-th task.
extern "C" __global__ void __launch_bounds__(256, 1)
muse_attend(const uint16_t* q, const int4* seqs, int n_seq, const int* table, int width, const uint16_t* kv, int window, float* part) {
    using namespace museatt;
    extern __shared__ __align__(16) char smem_raw[];
    pdl_wait();
    pdl_launch_dependents();
    int task = 0;
    for (int s = 0; s < n_seq; ++s) {
        const uint4 d = stream::ld_act_u4(seqs + s);
        const int rows = (int)d.y;
        for (int r = 0; r < rows;) {
            Group g{s, (int)d.x + r, 1, (int)d.z + r, shift_of((int)d.z + r, window != 0)};
            while (g.rows < ROWS && r + g.rows < rows && shift_of(g.pos0 + g.rows, window != 0) == g.shift) ++g.rows;
            r += g.rows;
            const int lo = first_of(g.pos0, window != 0) >> g.shift, n = NKV * ((g.pos0 + g.rows - 1 >> g.shift) - lo + 1);
            // The first task of this group that is this block's.
            int i = (blockIdx.x + gridDim.x - task % gridDim.x) % gridDim.x;
            for (; i < n; i += gridDim.x) segment(g, i % NKV, lo + i / NKV, window != 0, q, table + (size_t)s * width, kv, part, smem_raw);
            task += n;
        }
    }
}

// gate [rows][ldg] FP32: the gate's sums, 4,096 for a row. y [rows][ldy] BF16: 4,096 for a row, the input of attn.out.
// Rows of no sequence are not written. Grid (rows, 2), 512 threads.
extern "C" __global__ void __launch_bounds__(museatt::MERGE_THREADS)
muse_attend_merge(const float* part, const float* gate, int ldg, const int4* seqs, int n_seq, int window, uint16_t* y, int ldy) {
    museatt::merge<false>(part, gate, ldg, seqs, n_seq, window != 0, y, ldy);
}

// The test exit: y in FP32, before its rounding. No engine calls it.
extern "C" __global__ void __launch_bounds__(museatt::MERGE_THREADS)
muse_attend_merge_exit(const float* part, const float* gate, int ldg, const int4* seqs, int n_seq, int window, float* y, int ldy) {
    museatt::merge<true>(part, gate, ldg, seqs, n_seq, window != 0, y, ldy);
}
