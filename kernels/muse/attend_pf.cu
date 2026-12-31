// Muse Glimmer's attention for the rows of a long prompt: the outputs of muse_attend and muse_attend_merge, bit for bit, for up to 4,096 rows.
//
// Work. A task is a group of up to 8 rows (attend.cuh) and one key-value head, with all its segments. A block computes it in one of two ways, by the
// length of the segments. Both give the same bits.
//   direct()   Segments of up to 512 keys. It reads the keys twice: first the scores alone, for the largest one of all segments; then all of it, and
//              each finished segment goes into the outer sum, which stays in registers. Nothing is stored between the segments.
//   segment()  Longer segments, the function of muse_attend. The partial results go into a scratch area of the block and are added at the end. It has
//              8,320 bytes for a row and a segment, as much as 16 keys: with few keys in a segment that costs more than a second reading.
// The scratch belongs to the blocks and not to the rows: 48 blocks x 8 rows x 64 segments x 8,320 bytes = 204 MB for any number of rows.
//
// Order. A row's segments, the steps in them and the sum over them are those of the two kernels of decode. For a row and a head, lane i holds the
// segments i and i + 32 for the largest score, lane 0 adds the weights rising, and each output is one chain of fused steps over rising segments.
#include "attend.cuh"

namespace museatt {

constexpr int SCRATCH = ROWS * SEGMENTS * PART;  // floats of a block
constexpr int DIRECT_SHIFT = 9;                  // segments of up to 2^9 keys are computed without the scratch area

struct Keys {
    static constexpr bool value = false;
};
struct KeysAndValues {
    static constexpr bool value = true;
};

// The steps of segment() one by one, for direct(). They stand here a second time on purpose: with segment() built from them, the compiler gives
// muse_attend another machine code. Whoever changes one of the two changes both; the_long_kernel in crates/kernels/tests/muse_attend.rs compares the bits.

// This thread's pieces of a stage, [32 keys][K 128 | V 128 | 16 bytes], for the keys k0 .. k0 + 31: four times 16 bytes, or twice without the values.
// Keys outside from .. last are not read, their slots become 0.
template <bool VALUES>
__device__ __forceinline__ void copy_keys(char* st, int k0, int from, int last, int kvh, const int* pages, const uint16_t* kv) {
    constexpr int WORDS = VALUES ? 5 : 4;
#pragma unroll
    for (int i = 0; i < (VALUES ? 4 : 2); ++i) {
        const int n = threadIdx.x + 256 * i, key = n >> WORDS, word = n & (1 << WORDS) - 1, tok = k0 + key;
        char* to = st + key * TOKEN + word * 16;
        if (tok >= from && tok <= last) {
            const size_t page = __ldcg(pages + tok / PAGE);
            muse::cp_async16(to, kv + ((page * NKV + kvh) * PAGE + tok % PAGE) * (2 * HD) + word * 8);
        } else {
            *reinterpret_cast<uint4*>(to) = make_uint4(0, 0, 0, 0);
        }
    }
}

// The queries of the 16 heads of a row: [8 steps]{row c8, row c8 + 8, both at the inputs + 8}.
__device__ __forceinline__ void load_queries(uint32_t (&qa)[8][4], const uint16_t* q, int row, int kvh, int c8, int t) {
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            qa[s][i] = stream::ld_act_u32(q + ((size_t)row * NQ + kvh * HEADS + c8 + 8 * (i & 1)) * HD + 16 * s + 2 * t + 8 * (i >> 1));
}

// Scores of the 32 keys of a stage: tile n holds the keys 8 n .. 8 n + 7, a lane those of 2 t and 2 t + 1.
// seen[n]: 0xffff in the half of a pair whose key this row sees.
__device__ __forceinline__ void look(float (&sc)[4][4], uint32_t (&seen)[4], const uint32_t (&qa)[8][4], const char* st, int k0, int first, int pos,
                                     int c8, int t) {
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
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int key = k0 + 8 * n + 2 * t;
        seen[n] = (key >= first && key <= pos ? 0xffffu : 0u) | (key + 1 >= first && key + 1 <= pos ? 0xffff0000u : 0u);
    }
}

// v: this lane's 8 scores for head c8 + 8 h, times FACTOR, -infinity for a key that is not seen. Returns the largest of them and of m.
__device__ __forceinline__ float largest(float (&v)[8], const float (&sc)[4][4], const uint32_t (&seen)[4], int h, float m) {
    const float factor = 0.12751743082459868f;  // log2(e) / sqrt(128)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = seen[i >> 1] >> 16 * (i & 1) & 1 ? __fmul_rn(sc[i >> 1][2 * h + (i & 1)], factor) : -INFINITY;
        m = fmaxf(m, v[i]);
    }
    return m;
}

// 32 more keys in the sums of a segment for the two heads of a lane: m, then l = l f + sum of p, then O = O f + p V. Tile d of O holds the values
// 8 d .. 8 d + 7. A segment begins with m = -infinity, l = 0, O = 0.
__device__ __forceinline__ void absorb(float (&O)[16][4], float (&m)[2], float (&l)[2], const float (&sc)[4][4], const uint32_t (&seen)[4],
                                       const char* st, int c8, int t) {
    uint32_t p[2][4];
    float f[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float v[8], mx = largest(v, sc, seen, h, m[h]);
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

__device__ __forceinline__ float gated(float o, float r, float gate) {
    const float sig = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-gate)));
    return __fmul_rn(__fmul_rn(o, r), sig);
}

// A whole task without partial results in memory. gate and y are those of the group's first row and of head 0 of this key-value head.
template <bool EXIT>
__device__ __forceinline__ void direct(const Group& g, int kvh, bool window, const uint16_t* q, const int* pages, const uint16_t* kv, const float* gate,
                                       int ldg, void* y, int ldy, char* smem) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c8 = lane >> 2, t = lane & 3;
    const int from = first_of(g.pos0, window), last = g.pos0 + g.rows - 1, t0 = from & -CHUNK, chunks = (last - t0) / CHUNK + 1;
    const int pos = g.pos0 + warp, first = first_of(pos, window);
    const bool mine = warp < g.rows;
    uint32_t qa[8][4];
    if (mine) load_queries(qa, q, g.row0 + warp, kvh, c8, t);

    // The largest score of all segments.
    float M[2] = {-INFINITY, -INFINITY};
    auto copy = [&](int c, auto values) {
        if (c < chunks) copy_keys<decltype(values)::value>(smem + (c % STAGES) * (CHUNK * TOKEN), t0 + c * CHUNK, from, last, kvh, pages, kv);
        muse::cp_async_commit();
    };
#pragma unroll
    for (int c = 0; c < STAGES - 1; ++c) copy(c, Keys{});
    for (int c = 0; c < chunks; ++c) {
        copy(c + STAGES - 1, Keys{});
        muse::cp_async_wait<STAGES - 1>();
        __syncthreads();
        const int k0 = t0 + c * CHUNK;
        if (mine && first < k0 + CHUNK && pos >= k0) {
            float sc[4][4], v[8];
            uint32_t seen[4];
            look(sc, seen, qa, smem + (c % STAGES) * (CHUNK * TOKEN), k0, first, pos, c8, t);
#pragma unroll
            for (int h = 0; h < 2; ++h) M[h] = largest(v, sc, seen, h, M[h]);
        }
        __syncthreads();  // all have read this stage before the next turn copies into it
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        M[h] = fmaxf(M[h], __shfl_xor_sync(0xffffffffu, M[h], 1));
        M[h] = fmaxf(M[h], __shfl_xor_sync(0xffffffffu, M[h], 2));
    }

    // Of the segment at hand, and of the row.
    float o[16][4], m[2], l[2], O[16][4], L[2] = {0.f, 0.f};
    auto begin = [&] {
        m[0] = m[1] = -INFINITY;
        l[0] = l[1] = 0.f;
#pragma unroll
        for (int d = 0; d < 16; ++d)
#pragma unroll
            for (int e = 0; e < 4; ++e) o[d][e] = 0.f;
    };
    begin();
#pragma unroll
    for (int d = 0; d < 16; ++d)
#pragma unroll
        for (int e = 0; e < 4; ++e) O[d][e] = 0.f;
#pragma unroll
    for (int c = 0; c < STAGES - 1; ++c) copy(c, KeysAndValues{});
    for (int c = 0; c < chunks; ++c) {
        copy(c + STAGES - 1, KeysAndValues{});
        muse::cp_async_wait<STAGES - 1>();
        __syncthreads();
        const int k0 = t0 + c * CHUNK, seg = k0 >> g.shift;
        if (mine && first < k0 + CHUNK && pos >= k0) {
            const char* st = smem + (c % STAGES) * (CHUNK * TOKEN);
            float sc[4][4];
            uint32_t seen[4];
            look(sc, seen, qa, st, k0, first, pos, c8, t);
            absorb(o, m, l, sc, seen, st, c8, t);
        }
        // Behind the last keys of a segment: it goes into the sum of the rows that see one of its keys, as muse_attend_merge adds it.
        if ((c + 1 == chunks || k0 + CHUNK >> g.shift != seg) && mine && seg >= first >> g.shift && seg <= pos >> g.shift) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float w = exp2f(__fsub_rn(m[h], M[h]));
                L[h] = __fmaf_rn(w, l[h], L[h]);
#pragma unroll
                for (int d = 0; d < 16; ++d)
#pragma unroll
                    for (int e = 2 * h; e < 2 * h + 2; ++e) O[d][e] = __fmaf_rn(w, o[d][e], O[d][e]);
            }
            begin();
        }
        __syncthreads();
    }

    if (mine)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float r = __fdiv_rn(1.f, L[h]);
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                const int at = (c8 + 8 * h) * HD + 8 * d + 2 * t;
                const float2 s = __ldcg(reinterpret_cast<const float2*>(gate + (size_t)warp * ldg + at));
                const float a0 = gated(O[d][2 * h], r, s.x), a1 = gated(O[d][2 * h + 1], r, s.y);
                if constexpr (EXIT)
                    *reinterpret_cast<float2*>(static_cast<float*>(y) + (size_t)warp * ldy + at) = make_float2(a0, a1);
                else
                    *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(y) + (size_t)warp * ldy + at) = bf16_pair(a0, a1);
            }
        }
}

// One head of one row: the sum of its n segments at in [n][PART], times sigmoid(gate). A warp's work; c is shared memory of this warp, [SEGMENTS].
template <bool EXIT>
__device__ __forceinline__ void add_segments(const float* in, int n, int head, const float* gate, void* y, float* c) {
    const int lane = threadIdx.x & 31;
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
        if (lane + 32 * i < n) c[lane + 32 * i] = exp2f(__fsub_rn(m[i], M));
    __syncwarp();
    float L = 0.f;
    if (lane == 0)
        for (int j = 0; j < n; ++j) L = __fmaf_rn(c[j], __ldcg(in + (size_t)j * PART + HEADS * HD + HEADS + head), L);
    L = __shfl_sync(0xffffffffu, L, 0);
    const float r = __fdiv_rn(1.f, L);
    float O[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < n; ++j) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(in + (size_t)j * PART + head * HD) + lane);
        O[0] = __fmaf_rn(c[j], v.x, O[0]);
        O[1] = __fmaf_rn(c[j], v.y, O[1]);
        O[2] = __fmaf_rn(c[j], v.z, O[2]);
        O[3] = __fmaf_rn(c[j], v.w, O[3]);
    }
    const uint4 g = stream::ld_act_u4(gate + 4 * lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float sig = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-__uint_as_float(muse::part(g, i)))));
        O[i] = __fmul_rn(__fmul_rn(O[i], r), sig);
    }
    if constexpr (EXIT)
        *reinterpret_cast<float4*>(static_cast<float*>(y) + 4 * lane) = make_float4(O[0], O[1], O[2], O[3]);
    else
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(y) + 4 * lane) = make_uint2(bf16_pair(O[0], O[1]), bf16_pair(O[2], O[3]));
    // The next head writes c again.
    __syncwarp();
}

template <bool EXIT, class T>
__device__ __forceinline__ void prompt_rows(const uint16_t* q, const float* gate, int ldg, const int4* seqs, int n_seq, const int* table, int width,
                                            const uint16_t* kv, bool window, float* scratch, T* y, int ldy, char* smem) {
    pdl_wait();
    const int warp = threadIdx.x >> 5;
    // segment() writes to part + ((row * NKV + kvh) * SEGMENTS + j) * PART with the row's number in the launch. Two blocks that differ in the last
    // bit share an area of 8 rows x 2 key-value heads, and each uses its own half of every row.
    const int half = blockIdx.x & 1;
    float* area = scratch + (size_t)(blockIdx.x >> 1) * NKV * SCRATCH;
    int task = 0;
    for (int s = 0; s < n_seq; ++s) {
        const uint4 d = stream::ld_act_u4(seqs + s);
        const int rows = (int)d.y;
        for (int r = 0; r < rows;) {
            Group g{s, (int)d.x + r, 1, (int)d.z + r, shift_of((int)d.z + r, window)};
            while (g.rows < ROWS && r + g.rows < rows && shift_of(g.pos0 + g.rows, window) == g.shift) ++g.rows;
            r += g.rows;
            for (int kvh = 0; kvh < NKV; ++kvh, ++task) {
                if (task % gridDim.x != blockIdx.x) continue;
                if (g.shift <= DIRECT_SHIFT) {
                    const int at = kvh * HEADS * HD;
                    direct<EXIT>(g, kvh, window, q, table + (size_t)s * width, kv, gate + (size_t)g.row0 * ldg + at, ldg,
                                 y + (size_t)g.row0 * ldy + at, ldy, smem);
                    continue;
                }
                float* part = area + ((ptrdiff_t)half - kvh - (ptrdiff_t)g.row0 * NKV) * SEGMENTS * PART;
                const int lo = first_of(g.pos0, window) >> g.shift, hi = g.pos0 + g.rows - 1 >> g.shift;
                for (int seg = lo; seg <= hi; ++seg) segment(g, kvh, seg, window, q, table + (size_t)s * width, kv, part, smem);
                __syncthreads();  // every partial result of this task is written, and nobody reads the stages any more
                if (warp < g.rows) {
                    const int row = g.row0 + warp, pos = g.pos0 + warp, n = (pos >> g.shift) - (first_of(pos, window) >> g.shift) + 1;
                    const float* in = part + (size_t)(row * NKV + kvh) * SEGMENTS * PART;
                    float* c = reinterpret_cast<float*>(smem) + warp * SEGMENTS;
#pragma unroll 1
                    for (int head = 0; head < HEADS; ++head) {
                        const int at = (kvh * HEADS + head) * HD;
                        add_segments<EXIT>(in, n, head, gate + (size_t)row * ldg + at, y + (size_t)row * ldy + at, c);
                    }
                }
                __syncthreads();  // the next task copies its keys over c
            }
        }
    }
    pdl_launch_dependents();
}

}  // namespace museatt

// q, seqs, table, width, kv, window: as muse_attend. gate, ldg, y, ldy: as muse_attend_merge.
// scratch: [grid rounded up to 2][8 rows][64 segments][2,080] FP32, its content is lost.
// Any grid (48 blocks), 256 threads, 67,584 bytes of shared memory. Rows of no sequence are not written.
extern "C" __global__ void __launch_bounds__(256, 1)
muse_attend_pf(const uint16_t* q, const float* gate, int ldg, const int4* seqs, int n_seq, const int* table, int width, const uint16_t* kv, int window,
               float* scratch, uint16_t* y, int ldy) {
    extern __shared__ __align__(16) char smem_raw[];
    museatt::prompt_rows<false>(q, gate, ldg, seqs, n_seq, table, width, kv, window != 0, scratch, y, ldy, smem_raw);
}

// The test exit: y in FP32, before its rounding. No engine calls it.
extern "C" __global__ void __launch_bounds__(256, 1)
muse_attend_pf_exit(const uint16_t* q, const float* gate, int ldg, const int4* seqs, int n_seq, const int* table, int width, const uint16_t* kv, int window,
                    float* scratch, float* y, int ldy) {
    extern __shared__ __align__(16) char smem_raw[];
    museatt::prompt_rows<true>(q, gate, ldg, seqs, n_seq, table, width, kv, window != 0, scratch, y, ldy, smem_raw);
}
