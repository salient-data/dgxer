// The part that muse_attend (attend.cu) and muse_attend_pf (attend_pf.cu) share: a row's segments, and segment(), which computes one of them for a group
// of up to 8 rows. attend.cu's head says what is computed and in which order.
#pragma once
#include "common.cuh"
#include "stream.cuh"
#include "nvfp4.cuh"

namespace museatt {

constexpr int HD = dgx_shape::HEAD_DIM, NQ = dgx_shape::NQ, NKV = dgx_shape::NKV, HEADS = NQ / NKV, WINDOW = dgx_shape::WINDOW;
constexpr int PAGE = 64, CHUNK = 32, STAGES = 4, ROWS = 8, MIN_SHIFT = 7, SEGMENTS = 64;
constexpr int TOKEN = 2 * HD * 2 + 16;  // bytes of a key and its value in shared memory, padded against bank conflicts
constexpr int SMEM = STAGES * CHUNK * TOKEN;
constexpr int PART = HEADS * HD + 2 * HEADS;  // floats of a partial result: O [16][128], m [16], l [16]
constexpr int MERGE_THREADS = HEADS * 32;
static_assert(HD == 128 && HEADS == 16 && SMEM == 67584 && PART == 2080, "dgx_kernels::muse mirrors them");
static_assert(dgx_shape::MAX_CTX <= SEGMENTS << 14, "a row has at most SEGMENTS segments");

__device__ __forceinline__ int shift_of(int pos, bool window) { return window ? MIN_SHIFT : max(MIN_SHIFT, 26 - __clz(pos)); }
__device__ __forceinline__ int first_of(int pos, bool window) { return window ? max(0, pos - WINDOW + 1) : 0; }

__device__ __forceinline__ uint32_t bf16_pair(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);  // a in the low half
    return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ float low(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float high(uint32_t p) { return __uint_as_float(p & 0xffff0000u); }

struct Group {
    int seq, row0, rows, pos0, shift;
};

// One task: keys t0 .. t1 - 1 of a segment, for the rows of g that see one of them.
// attend_pf.cu holds these steps a second time (copy_keys, load_queries, look, largest, absorb). Whoever changes one of the two changes both; the bits are
// compared by the_long_kernel in crates/kernels/tests/muse_attend.rs.
__device__ __forceinline__ void segment(const Group& g, int kvh, int seg, bool window, const uint16_t* q, const int* pages, const uint16_t* kv,
                                        float* part, char* smem) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c8 = lane >> 2, t = lane & 3;
    const int from = first_of(g.pos0, window), last = g.pos0 + g.rows - 1;
    const int t0 = max(seg << g.shift, from & -CHUNK), t1 = min(seg + 1 << g.shift, last + 1);
    const int chunks = (t1 - t0 + CHUNK - 1) / CHUNK;
    // This warp's row.
    const int row = g.row0 + warp, pos = g.pos0 + warp, first = first_of(pos, window);
    const bool mine = warp < g.rows && first < t1 && pos >= t0;

    // A stage: [32 keys][K 128 | V 128 | 16 bytes]. A thread copies four times 16 bytes.
    auto issue = [&](int c) {
        if (c < chunks) {
            char* st = smem + (c % STAGES) * (CHUNK * TOKEN);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int n = threadIdx.x + 256 * i, key = n >> 5, word = n & 31, tok = t0 + c * CHUNK + key;
                char* to = st + key * TOKEN + word * 16;
                if (tok >= from && tok <= last) {
                    const size_t page = __ldcg(pages + tok / PAGE);
                    muse::cp_async16(to, kv + ((page * NKV + kvh) * PAGE + tok % PAGE) * (2 * HD) + word * 8);
                } else {
                    *reinterpret_cast<uint4*>(to) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        muse::cp_async_commit();
    };

    // The queries of the 16 heads: [8 steps]{row c8, row c8 + 8, both at the inputs + 8}.
    uint32_t qa[8][4];
    if (mine)
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                qa[s][i] = stream::ld_act_u32(q + ((size_t)row * NQ + kvh * HEADS + c8 + 8 * (i & 1)) * HD + 16 * s + 2 * t + 8 * (i >> 1));

    float O[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int d = 0; d < 16; ++d)
#pragma unroll
        for (int e = 0; e < 4; ++e) O[d][e] = 0.f;
    const float factor = 0.12751743082459868f;  // log2(e) / sqrt(128)

#pragma unroll
    for (int c = 0; c < STAGES - 1; ++c) issue(c);
    for (int c = 0; c < chunks; ++c) {
        issue(c + STAGES - 1);
        muse::cp_async_wait<STAGES - 1>();
        __syncthreads();
        const int k0 = t0 + c * CHUNK;
        if (mine && first < k0 + CHUNK && pos >= k0) {
            const char* st = smem + (c % STAGES) * (CHUNK * TOKEN);
            // Scores of 32 keys: tile n holds the keys 8 n .. 8 n + 7, a lane those of 2 t and 2 t + 1.
            float sc[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) sc[n][e] = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s)
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint16_t* k = reinterpret_cast<const uint16_t*>(st + (8 * n + c8) * TOKEN) + 16 * s + 2 * t;
                    stream::mma_bf16(sc[n], qa[s][0], qa[s][1], qa[s][2], qa[s][3], *reinterpret_cast<const uint32_t*>(k),
                                     *reinterpret_cast<const uint32_t*>(k + 8));
                }
            // seen[n]: 0xffff in the half of a pair whose key this row sees.
            uint32_t seen[4], p[2][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int key = k0 + 8 * n + 2 * t;
                seen[n] = (key >= first && key <= pos ? 0xffffu : 0u) | (key + 1 >= first && key + 1 <= pos ? 0xffff0000u : 0u);
            }
            float f[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float v[8], mx = m[h];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] = seen[i >> 1] >> 16 * (i & 1) & 1 ? __fmul_rn(sc[i >> 1][2 * h + (i & 1)], factor) : -INFINITY;
                    mx = fmaxf(mx, v[i]);
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                f[h] = exp2f(__fsub_rn(m[h], mx));
                float sum = 0.f;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    p[h][n] = bf16_pair(exp2f(__fsub_rn(v[2 * n], mx)), exp2f(__fsub_rn(v[2 * n + 1], mx)));
                    // An unseen key's weight is 0 even beside a score that is NaN.
                    p[h][n] &= seen[n];
                    sum = __fadd_rn(sum, __fadd_rn(low(p[h][n]), high(p[h][n])));
                }
                sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
                sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
                l[h] = __fmaf_rn(l[h], f[h], sum);
                m[h] = mx;
            }
            // O = O f + p V. Tile d holds the values 8 d .. 8 d + 7 of a head.
#pragma unroll
            for (int d = 0; d < 16; ++d) {
#pragma unroll
                for (int e = 0; e < 4; ++e) O[d][e] = __fmul_rn(O[d][e], f[e >> 1]);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    uint32_t b[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const char* v = st + (16 * s + 8 * i + 2 * t) * TOKEN + (HD + 8 * d + c8) * 2;
                        b[i] = (*reinterpret_cast<const uint16_t*>(v) | (uint32_t) * reinterpret_cast<const uint16_t*>(v + TOKEN) << 16) & seen[2 * s + i];
                    }
                    stream::mma_bf16(O[d], p[0][2 * s], p[1][2 * s], p[0][2 * s + 1], p[1][2 * s + 1], b[0], b[1]);
                }
            }
        }
        __syncthreads();  // all have read this stage before the next turn copies into it
    }

    if (mine) {
        float* out = part + ((size_t)(row * NKV + kvh) * SEGMENTS + seg - (first >> g.shift)) * PART;
#pragma unroll
        for (int d = 0; d < 16; ++d)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                *reinterpret_cast<float2*>(out + (c8 + 8 * h) * HD + 8 * d + 2 * t) = make_float2(O[d][2 * h], O[d][2 * h + 1]);
        if (t == 0)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                out[HEADS * HD + c8 + 8 * h] = m[h];
                out[HEADS * HD + HEADS + c8 + 8 * h] = l[h];
            }
    }
}

}  // namespace museatt
