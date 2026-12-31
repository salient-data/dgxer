// The picture encoder of Muse Glimmer: 50 layers over patches of 14 x 14, BF16 weights and states, FP32 sums.
// Host side: crates/muse/src/vision.rs, crates/kernels/src/muse.rs (sizes and grids).
//
//   muse_vit_pos     the position table at each patch's place
//   muse_vit_norm    LayerNorm over the width; the rows may go to other places
//   muse_vit_turn    the rotary step of q and k, in place
//   muse_vit_attend  attention inside groups of rows, softmax block by block
//   muse_vit_gemm    y = factor x W^T + bias, with a residual or a GELU on top (the text of kernels/vit_gemm.cuh)
//
// The RMS norm at the end is muse_norm with a gain of 1.
//
// The first three use only steps that IEEE 754 fixes, written with intrinsics that the compiler never fuses. So a CPU computes the same bits, and
// crates/kernels/tests/muse_vision.rs compares all of them. A plain `a * b + c` has no place in them.
//
// Rows are patches in the encoder's own order: window by window, in a window cell by cell, in a cell the four patches. So a window is a range of rows.
#define VIT_GEMM muse_vit_gemm
#define VIT_GEMM_MORE , float factor
#define VIT_GEMM_SUM(s, n) __fadd_rn(__fmul_rn(s, factor), bias ? load_bf16(bias + n) : 0.f)
#include "vit_gemm.cuh"

namespace vit {

constexpr int HIDDEN = 1536, HEADS = 16, HEAD_DIM = 96, QKV = 3 * HIDDEN;
constexpr int PAIRS = HEAD_DIM / 2, FREQS = PAIRS / 2;  // 48 pairs of a head: 24 turn by the column, then 24 by the row
constexpr int SIDE = 32;                                 // the position table has SIDE x SIDE places
constexpr float EPS = 1e-5f;

// out[rows][1536]: the table [1024][1536] between its places. Patch (i, j) of h x w stands at u = (i + 0.5) 32 / h - 0.5 and v likewise from j and w. A
// neighbour outside the table counts as 0, so with more than 32 patches on a side those at the edge get less. ids[m] = i | j << 16. Any grid of 256 threads.
extern "C" __global__ void __launch_bounds__(256)
muse_vit_pos(const bf16* table, const uint32_t* ids, int rows, int h, int w, bf16* out) {
    pdl_wait();
    const long long total = (long long)rows * HIDDEN;
    const auto place = [](uint32_t i, int n) { return __fsub_rn(__fdiv_rn(__fmul_rn((float)i + 0.5f, (float)SIDE), (float)n), 0.5f); };
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int m = (int)(i / HIDDEN), d = (int)(i % HIDDEN);
        const uint32_t id = stream::ld_act_u32(ids + m);
        const float u = place(id & 0xffffu, h), v = place(id >> 16, w);
        const float fu = floorf(u), fv = floorf(v);
        const int r = (int)fu, c = (int)fv;
        const float dr = __fsub_rn(u, fu), dc = __fsub_rn(v, fv);
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int rk = r + (k >> 1), ck = c + (k & 1);
            if (rk < 0 || rk >= SIDE || ck < 0 || ck >= SIDE) continue;
            const float a = k >> 1 ? dr : __fsub_rn(1.f, dr), b = k & 1 ? dc : __fsub_rn(1.f, dc);
            sum = __fmaf_rn(__fmul_rn(a, b), load_bf16(table + (size_t)(rk * SIDE + ck) * HIDDEN + d), sum);
        }
        out[i] = __float2bfloat16_rn(sum);
    }
}

// y[to[m]] = LayerNorm(x[m]) with gain w, bias b and epsilon 1e-5; without `to`, y[m]. Grid ceil(rows / 8), 256 threads: a warp for each row, lane l takes
// inputs 4 l .. 4 l + 3 of every 128. Each lane adds its 48 values in rising order, then the lanes add up over the distances 16, 8, 4, 2, 1.
extern "C" __global__ void __launch_bounds__(256)
muse_vit_norm(const bf16* x, const bf16* w, const bf16* b, const int* to, int rows, bf16* y) {
    pdl_wait();
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= rows) return;
    constexpr int NV = HIDDEN / 128;
    static_assert(HIDDEN % 128 == 0, "a warp takes whole groups of 128 inputs");
    const bf16* row = x + (size_t)m * HIDDEN;
    float v[NV][4], sum = 0.f, var = 0.f;
#pragma unroll
    for (int j = 0; j < NV; j++) {
        const int k = 128 * j + 4 * lane;
        const uint32_t lo = stream::ld_act_u32(row + k), hi = stream::ld_act_u32(row + k + 2);
        v[j][0] = widen(lo & 0xffffu), v[j][1] = widen(lo >> 16);
        v[j][2] = widen(hi & 0xffffu), v[j][3] = widen(hi >> 16);
#pragma unroll
        for (int i = 0; i < 4; i++) sum = __fadd_rn(sum, v[j][i]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    const float mean = __fdiv_rn(sum, (float)HIDDEN);
#pragma unroll
    for (int j = 0; j < NV; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            v[j][i] = __fsub_rn(v[j][i], mean);
            var = __fmaf_rn(v[j][i], v[j][i], var);
        }
#pragma unroll
    for (int o = 16; o; o >>= 1) var = __fadd_rn(var, __shfl_xor_sync(0xffffffffu, var, o));
    const float r = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(var, (float)HIDDEN), EPS)));
    bf16* const out = y + (size_t)(to ? to[m] : m) * HIDDEN;
#pragma unroll
    for (int j = 0; j < NV; j++) {
        const int k = 128 * j + 4 * lane;
        float o[4];
#pragma unroll
        for (int i = 0; i < 4; i++) o[i] = __fmaf_rn(__fmul_rn(v[j][i], r), load_bf16(w + k + i), load_bf16(b + k + i));
        uint32_t* at = reinterpret_cast<uint32_t*>(out + k);
        at[0] = pack2(o[0], o[1]);
        at[1] = pack2(o[2], o[3]);
    }
}

// Turns q and k of qkv [rows][4608] in place. The 96 values of a head are 48 pairs (n, n + 48): the first 24 turn by the patch's column, the others by its
// row, each by 24 frequencies. turn [places][24] holds (cos, sin) in FP32; its row p belongs to column or row p, and the model counts them from 1. So the
// table's row 0 has the angles of place 1. Any grid of 256 threads.
extern "C" __global__ void __launch_bounds__(256)
muse_vit_turn(bf16* qkv, const uint32_t* ids, const float2* turn, int rows) {
    pdl_wait();
    constexpr int PER_ROW = 2 * HEADS * PAIRS;
    const long long total = (long long)rows * PER_ROW;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int m = (int)(i / PER_ROW), rest = (int)(i % PER_ROW);
        const int head = rest / PAIRS, n = rest % PAIRS;  // head 0 .. 15: q, 16 .. 31: k
        const uint32_t id = stream::ld_act_u32(ids + m);
        const float2 t = turn[(size_t)(n < FREQS ? id >> 16 : id & 0xffffu) * FREQS + n % FREQS];
        bf16* at = qkv + (size_t)m * QKV + head * HEAD_DIM + n;
        const float a = load_bf16(at), b = load_bf16(at + PAIRS);
        at[0] = __float2bfloat16_rn(__fmaf_rn(a, t.x, -__fmul_rn(b, t.y)));
        at[PAIRS] = __float2bfloat16_rn(__fmaf_rn(b, t.x, __fmul_rn(a, t.y)));
    }
}

constexpr int QROWS = 64, KEYS = 64;
constexpr int K_PITCH = HEAD_DIM + 8;     // halfwords of a key's row in shared memory; the 8 keep the loads off bank conflicts
constexpr int PARTS = HEAD_DIM / 8;       // 16-byte pieces of a key's or a value's row
constexpr int STEPS = HEAD_DIM / 16;

// out[row][head] = softmax(q k^T / sqrt(96)) v over the keys of the row's group. tiles[t] = (first key, keys, first query, queries): a block takes one tile and
// one head, at most 64 queries, all of one group. The rows are those of qkv [..][4608] and out [..][1536]. The softmax goes over blocks of 64 keys, so the
// memory does not grow with a group. The weights P that multiply v are rounded to BF16; their sum stays in FP32. Grid (tiles, 16), 128 threads.
extern "C" __global__ void __launch_bounds__(128)
muse_vit_attend(const bf16* qkv, const int4* tiles, bf16* out) {
    pdl_wait();
    __shared__ __align__(16) uint16_t sk[2][KEYS][K_PITCH];
    __shared__ __align__(16) uint16_t sv[2][KEYS][K_PITCH];
    const int4 tile = tiles[blockIdx.x];
    const int head = blockIdx.y, n = tile.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int first = warp * 16 + g;  // this lane's queries of the tile: first and first + 8
    const bf16* const queries = qkv + (size_t)tile.z * QKV + head * HEAD_DIM;
    const bf16* const keys = qkv + (size_t)tile.x * QKV + head * HEAD_DIM + HIDDEN;

    uint32_t qf[STEPS][4];
#pragma unroll
    for (int s = 0; s < STEPS; s++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int row = first + 8 * h;
            const bf16* from = queries + (size_t)row * QKV + 16 * s + 2 * q;
            qf[s][h] = row < tile.w ? stream::ld_act_u32(from) : 0u;
            qf[s][2 + h] = row < tile.w ? stream::ld_act_u32(from + 8) : 0u;
        }

    auto issue = [&](int kb) {
        const int s = kb & 1;
        for (int i = threadIdx.x; i < KEYS * 2 * PARTS; i += 128) {
            const int key = i / (2 * PARTS), part = i % (2 * PARTS), at = kb * KEYS + key, p = part % PARTS;
            const bool ok = at < n, is_k = part < PARTS;
            const bf16* row = keys + (size_t)(ok ? at : 0) * QKV + (is_k ? 0 : HIDDEN);
            copy16(is_k ? &sk[s][key][8 * p] : &sv[s][key][8 * p], row + 8 * p, ok ? 16 : 0);
        }
        copy_commit();
    };

    const float ninf = -__int_as_float(0x7f800000);
    const float scale = 0.10206207f;  // 96^-0.5
    float m[2] = {ninf, ninf}, l[2] = {0.f, 0.f};
    float o[PARTS][4];
#pragma unroll
    for (int j = 0; j < PARTS; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[j][e] = 0.f;

    const int blocks = (n + KEYS - 1) / KEYS;
    issue(0);
    for (int kb = 0; kb < blocks; kb++) {
        if (kb + 1 < blocks) {
            issue(kb + 1);
            copy_wait_but_one();
        } else {
            copy_wait_all();
        }
        __syncthreads();
        const int st = kb & 1;

        // S = q k^T over this block: piece t holds keys 8 t .. 8 t + 7.
        float sc[8][4];
#pragma unroll
        for (int t = 0; t < 8; t++)
#pragma unroll
            for (int e = 0; e < 4; e++) sc[t][e] = 0.f;
#pragma unroll
        for (int s = 0; s < STEPS; s++) {
            const int d = 16 * s + 2 * q;
#pragma unroll
            for (int t = 0; t < 8; t++) mma(sc[t], qf[s], shared_pair(&sk[st][8 * t + g][d]), shared_pair(&sk[st][8 * t + g][d + 8]));
        }

        // The softmax of this lane's two rows so far. Keys past n are masked.
        float mx[2] = {ninf, ninf};
#pragma unroll
        for (int t = 0; t < 8; t++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int at = kb * KEYS + 8 * t + 2 * q + (e & 1);
                sc[t][e] = at < n ? sc[t][e] * scale : ninf;
                mx[e >> 1] = fmaxf(mx[e >> 1], sc[t][e]);
            }
        float alpha[2], sum[2] = {0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int x = 1; x <= 2; x <<= 1) mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], x));
            const float top = fmaxf(m[h], mx[h]);  // finite: every block holds at least one key
            alpha[h] = expf(m[h] - top);
            m[h] = top;
        }
#pragma unroll
        for (int t = 0; t < 8; t++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                sc[t][e] = expf(sc[t][e] - m[e >> 1]);
                sum[e >> 1] += sc[t][e];
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int x = 1; x <= 2; x <<= 1) sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], x);
            l[h] = l[h] * alpha[h] + sum[h];
        }
#pragma unroll
        for (int j = 0; j < PARTS; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[j][e] *= alpha[e >> 1];

        // o += P v. P's fragment for keys 16 c .. 16 c + 15 is pieces 2 c and 2 c + 1 of this lane's S.
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const uint32_t p[4] = {pack2(sc[2 * c][0], sc[2 * c][1]), pack2(sc[2 * c][2], sc[2 * c][3]),
                                   pack2(sc[2 * c + 1][0], sc[2 * c + 1][1]), pack2(sc[2 * c + 1][2], sc[2 * c + 1][3])};
            const int k = 16 * c + 2 * q;
#pragma unroll
            for (int j = 0; j < PARTS; j++) {
                const int d = 8 * j + g;
                const uint32_t b0 = (uint32_t)sv[st][k][d] | ((uint32_t)sv[st][k + 1][d] << 16);
                const uint32_t b1 = (uint32_t)sv[st][k + 8][d] | ((uint32_t)sv[st][k + 9][d] << 16);
                mma(o[j], p, b0, b1);
            }
        }
        __syncthreads();  // every warp is done with this stage before the next copy into it
    }

#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int row = first + 8 * h;
        if (row >= tile.w) continue;
        bf16* to = out + (size_t)(tile.z + row) * HIDDEN + head * HEAD_DIM;
        const float inv = 1.f / l[h];
#pragma unroll
        for (int j = 0; j < PARTS; j++) *reinterpret_cast<uint32_t*>(to + 8 * j + 2 * q) = pack2(o[j][2 * h] * inv, o[j][2 * h + 1] * inv);
    }
}

}  // namespace vit
