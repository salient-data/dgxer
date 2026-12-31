// The attention of Muse Glimmer's drafter: a block of 16 places over the session's ring and over the block itself.
//
//   muse_draft_attend       y = bf16(softmax(q k / sqrt(128)) v); muse_draft_attend_exit gives y in FP32, before that rounding
//
// The block stands at the positions n .. n + 15 behind n accepted tokens. A place at position p sees the ring's keys from p - 2047 on, and all 16 places
// of its block, also those behind it. The slot of position t is t % 2048.
//
// Order. Keys come 32 at a time, rising, cut at multiples of 32 counted from position 0; the block's own 16 come last, as a group of their own. For each
// group: scores by 8 steps of mma.m16n8k16, a running largest score m, weights p = bf16(2^(score - m)), l = l * 2^(old m - m) + sum of p,
// O = O * 2^(old m - m) + p V by 2 steps of mma. At the end O / l. That is the order inside a segment of attend.cuh, over one single segment.
// A block's bits depend on its n alone, on no other block and on no grid.
//
// Work. A block of threads takes one key-value head of one block of places; warp w takes the query head 4 kvh + w, whose 16 places are the 16 rows of an
// mma. The other four warps only help to copy keys and values into shared memory.
//
// A key that a place does not see has weight 0 there. A slot that no place of the block sees is not read. The up to 15 oldest slots are seen by the first
// places only; a value that is not finite there reaches all 16 places, as it would through the block's own keys one layer later.
#include "attend.cuh"

namespace musedatt {

using namespace museatt;

constexpr int LAYERS = 5, KVH = 8, PER = 4, RING = 2048, BLOCK = 16, SPAN = RING - 1;
constexpr int ROW_KV = KVH * 2 * HD;  // a place's own keys and values
static_assert(HD == 128 && RING % CHUNK == 0 && SMEM == 67584, "dgx_kernels::muse::draft mirrors them");

template <bool EXIT>
__device__ __forceinline__ void attend(const uint16_t* q, const uint16_t* own, const uint16_t* ring, int layer, const int4* list, void* y, int ldy, char* smem) {
    pdl_wait();
    pdl_launch_dependents();
    const int b = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c8 = lane >> 2, t = lane & 3;
    const uint4 d = stream::ld_act_u4(list + b);
    if ((int)d.x < 0) return;
    const int n = (int)d.y, lo = max(0, n - SPAN), from = lo & -CHUNK, past = n > lo ? (n - from + CHUNK - 1) / CHUNK : 0, chunks = past + 1;
    const uint16_t* keys = ring + (((size_t)d.x * LAYERS + layer) * KVH + kvh) * RING * (2 * HD);
    const bool mine = warp < PER;
    // The oldest position that the places of this lane's two mma rows see.
    const int sees[2] = {n + c8 - SPAN, n + c8 + 8 - SPAN};

    // A stage: [32 keys][K 128 | V 128 | 16 bytes]. A thread copies four times 16 bytes.
    auto issue = [&](int c) {
        if (c < chunks) {
            char* st = smem + (c % STAGES) * (CHUNK * TOKEN);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = threadIdx.x + 256 * i, key = k >> 5, word = k & 31, pos = from + c * CHUNK + key;
                char* to = st + key * TOKEN + word * 16;
                if (c < past && pos >= lo && pos < n)
                    muse::cp_async16(to, keys + (size_t)(pos % RING) * (2 * HD) + word * 8);
                else if (c == past && key < BLOCK)
                    muse::cp_async16(to, own + (size_t)(b * BLOCK + key) * ROW_KV + kvh * (2 * HD) + word * 8);
                else
                    *reinterpret_cast<uint4*>(to) = make_uint4(0, 0, 0, 0);
            }
        }
        muse::cp_async_commit();
    };

    // The head's 16 queries: [8 steps]{place c8, place c8 + 8, both at the inputs + 8}.
    uint32_t qa[8][4];
    if (mine)
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                qa[s][i] = stream::ld_act_u32(q + ((size_t)(b * BLOCK + c8 + 8 * (i & 1)) * NQ + kvh * PER + warp) * HD + 16 * s + 2 * t + 8 * (i >> 1));

    float O[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int e = 0; e < 64; ++e) O[e >> 2][e & 3] = 0.f;
    const float factor = 0.12751743082459868f;  // log2(e) / sqrt(128)

#pragma unroll
    for (int c = 0; c < STAGES - 1; ++c) issue(c);
    for (int c = 0; c < chunks; ++c) {
        issue(c + STAGES - 1);
        muse::cp_async_wait<STAGES - 1>();
        __syncthreads();
        if (mine) {
            const char* st = smem + (c % STAGES) * (CHUNK * TOKEN);
            float sc[4][4];
#pragma unroll
            for (int e = 0; e < 16; ++e) sc[e >> 2][e & 3] = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint16_t* k = reinterpret_cast<const uint16_t*>(st + (8 * j + c8) * TOKEN) + 16 * s + 2 * t;
                    stream::mma_bf16(sc[j], qa[s][0], qa[s][1], qa[s][2], qa[s][3], *reinterpret_cast<const uint32_t*>(k),
                                     *reinterpret_cast<const uint32_t*>(k + 8));
                }
            uint32_t p[2][4];
            float f[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float v[8], mx = m[h];
                bool seen[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = 8 * (i >> 1) + 2 * t + (i & 1), pos = from + c * CHUNK + key;
                    seen[i] = c == past ? key < BLOCK : pos >= max(0, sees[h]) && pos < n;
                    v[i] = seen[i] ? __fmul_rn(sc[i >> 1][2 * h + (i & 1)], factor) : -INFINITY;
                    mx = fmaxf(mx, v[i]);
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                // Before a place's first key its O and l are 0, and stay it.
                f[h] = m[h] == -INFINITY ? 0.f : exp2f(__fsub_rn(m[h], mx));
                float sum = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // An unseen key's weight is 0 even beside a score that is NaN.
                    p[h][j] = bf16_pair(seen[2 * j] ? exp2f(__fsub_rn(v[2 * j], mx)) : 0.f, seen[2 * j + 1] ? exp2f(__fsub_rn(v[2 * j + 1], mx)) : 0.f);
                    sum = __fadd_rn(sum, __fadd_rn(low(p[h][j]), high(p[h][j])));
                }
                sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
                sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
                l[h] = __fmaf_rn(l[h], f[h], sum);
                m[h] = mx;
            }
            // O = O f + p V. Tile e holds the values 8 e .. 8 e + 7 of a head.
#pragma unroll
            for (int e = 0; e < 16; ++e) {
#pragma unroll
                for (int i = 0; i < 4; ++i) O[e][i] = __fmul_rn(O[e][i], f[i >> 1]);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    uint32_t w[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const char* v = st + (16 * s + 8 * i + 2 * t) * TOKEN + (HD + 8 * e + c8) * 2;
                        w[i] = *reinterpret_cast<const uint16_t*>(v) | (uint32_t) * reinterpret_cast<const uint16_t*>(v + TOKEN) << 16;
                    }
                    stream::mma_bf16(O[e], p[0][2 * s], p[1][2 * s], p[0][2 * s + 1], p[1][2 * s + 1], w[0], w[1]);
                }
            }
        }
        __syncthreads();  // all have read this stage before the next turn copies into it
    }
    if (!mine) return;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float r = __fdiv_rn(1.f, __shfl_sync(0xffffffffu, l[h], lane & ~3));
        const size_t at = (size_t)(b * BLOCK + c8 + 8 * h) * ldy + (kvh * PER + warp) * HD + 2 * t;
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const float x = __fmul_rn(O[e][2 * h], r), z = __fmul_rn(O[e][2 * h + 1], r);
            if constexpr (EXIT)
                *reinterpret_cast<float2*>(static_cast<float*>(y) + at + 8 * e) = make_float2(x, z);
            else
                *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(y) + at + 8 * e) = bf16_pair(x, z);
        }
    }
}

}  // namespace musedatt

// q     [rows][32][128] BF16, own [rows][8][K 128 | V 128] BF16: muse_draft_heads wrote both, 16 rows for each block of places
// ring  [lane][layer 5][8][slot 2048][K 128 | V 128] BF16; layer: 0 .. 4
// list  [blocks] {lane, n, .., ..} as muse_draft_blocks writes it; a lane below 0: nothing is written
// y     [rows][ldy] BF16: 4,096 for a row, the input of the drafter's attn.out
// Grid (blocks, 8), 256 threads, 67,584 bytes of shared memory.
extern "C" __global__ void __launch_bounds__(256, 1)
muse_draft_attend(const uint16_t* q, const uint16_t* own, const uint16_t* ring, int layer, const int4* list, uint16_t* y, int ldy) {
    extern __shared__ __align__(16) char smem_raw[];
    musedatt::attend<false>(q, own, ring, layer, list, y, ldy, smem_raw);
}

// The test exit: y in FP32, before its rounding. No engine calls it.
extern "C" __global__ void __launch_bounds__(256, 1)
muse_draft_attend_exit(const uint16_t* q, const uint16_t* own, const uint16_t* ring, int layer, const int4* list, float* y, int ldy) {
    extern __shared__ __align__(16) char smem_raw[];
    musedatt::attend<true>(q, own, ring, layer, list, y, ldy, smem_raw);
}
