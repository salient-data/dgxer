// The matrix product of decode: y[m][n] = scale2 * sum over k of x[m][k] * W[n][k], NVFP4 weights, BF16 activations,
// 1 to 64 rows.
//
// One kernel serves the five uses: attn.in, attn.out, mlp.in with SwiGLU, mlp.out and the output head. The weights are
// tiles of 32 rows x 128 inputs, the tile that
// ../moe.cu calls T4.
//
// Work. A unit is 64 weight rows over all inputs: two rows of tiles, "sides" 0 and 1. For SwiGLU side 0 holds 32 gate
// rows and side 1 the same 32 up rows, else the two follow each other. A block runs its units one after the other as a
// single stream of steps, 128 inputs each: two tiles and the activations of all rows go to shared memory, STAGES steps
// in flight. Of the 8 warps, warp w multiplies activation rows 16 (w / 2) .. + 15 by rows 16 (w % 2) .. + 15 of both
// tiles.
//
// Order of the sum. Every output is one chain of mma.m16n8k16 through the accumulator operand, along rising groups of
// 32 inputs, two steps each: inputs 8t .. 8t + 3 of the group for t = 0 .. 3, then 8t + 4 .. 8t + 7. No partial sum is
// ever added to another one, so the bits of a row do not depend on the other rows, their number, or the grid. scale2
// multiplies the finished sum.
//
// Launch: any grid (48 blocks), 256 threads, MUSE_GEMV_SMEM bytes of shared memory. PDL: the first weight copies go out
// before the wait for the activations.
#include "common.cuh"
#include "stream.cuh"
#include "nvfp4.cuh"

#define MUSE_GEMV_ROWS 64
#define MUSE_GEMV_STAGES 4  // steps in flight to shared memory
#define MUSE_GEMV_AHEAD 8   // steps that the weights are called into L2 before their copy

namespace musegemv {

constexpr int TILE_K = 128, TILE_U4 = 144, TILE_LINES = TILE_U4 * 16 / 128;
constexpr int NS = MUSE_GEMV_STAGES;

struct Stage {
    uint4 w[2][TILE_U4];                          // the two tiles, as packed
    uint4 x[MUSE_GEMV_ROWS / 16][2][4][32];       // [16 rows][rows g or g + 8][32 inputs][lane 4g + t]: inputs 8t .. 8t + 7
};
static_assert(sizeof(Stage) == 20992, "dgx_kernels::muse::GEMV_SMEM_BYTES mirrors it");

struct Args {
    const uint4* w;
    int tile_rows, tiles;  // rows of tiles; tiles in one of them (inputs / 128)
    float scale2;
    const uint16_t* x;     // [rows][ldx] BF16
    int ldx, rows;
    int ldy;
};

// The packed tile `side` of unit u at step kt.
template <bool SWIGLU>
__device__ __forceinline__ const uint4* tile(const Args& a, int u, int side, int kt) {
    const int tr = SWIGLU ? u + side * (a.tile_rows / 2) : 2 * u + side;
    return a.w + ((size_t)tr * a.tiles + kt) * TILE_U4;
}

template <bool SWIGLU>
__device__ __forceinline__ void copy_weights(const Args& a, Stage& st, int u, int kt) {
    for (int c = threadIdx.x; c < 2 * TILE_U4; c += 256) {
        const int side = c >= TILE_U4, i = c - side * TILE_U4;
        muse::cp_async16(&st.w[side][i], tile<SWIGLU>(a, u, side, kt) + i);
    }
}

__device__ __forceinline__ void copy_activations(const Args& a, Stage& st, int kt) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int m = (warp >> 1) * 16 + (warp & 1) * 8 + g;
    if (m >= a.rows) return;  // these places stay zero
    const uint16_t* row = a.x + (size_t)m * a.ldx + kt * TILE_K + 8 * t;
#pragma unroll
    for (int q = 0; q < 4; ++q) muse::cp_async16(&st.x[warp >> 1][warp & 1][q][lane], row + 32 * q);
}

template <bool SWIGLU>
__device__ __forceinline__ void call_into_l2(const Args& a, int u, int kt) {
    const int side = threadIdx.x / TILE_LINES;
    if (side < 2) muse::prefetch_l2(tile<SWIGLU>(a, u, side, kt) + (threadIdx.x - side * TILE_LINES) * 8);
}

// Calls out(m, u, r, v0, v1) for m < rows and r < 32: the finished sums, before scale2, of row r of unit u's two sides.
// For SwiGLU these are the gate sum and the up sum of one inner value, so they meet in one thread without an exchange.
template <bool SWIGLU, class Out>
__device__ __forceinline__ void run(const Args& a, Stage* s, Out&& out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int mg = warp >> 1, half = warp & 1;
    const int units = a.tile_rows / 2, nk = a.tiles;
    const int u0 = stream::split_begin(units, blockIdx.x, gridDim.x), u1 = stream::split_begin(units, blockIdx.x + 1, gridDim.x);
    const int n = (u1 - u0) * nk;
    if (n == 0) return;  // the same for the whole block

    // Rows that do not exist are zero in every stage.
    if (mg * 16 + half * 8 + g >= a.rows)
        for (int i = 0; i < NS; ++i)
            for (int q = 0; q < 4; ++q) s[i].x[mg][half][q][lane] = make_uint4(0, 0, 0, 0);

    for (int i = 0; i < NS - 1; ++i) copy_weights<SWIGLU>(a, s[i], u0 + i / nk, i % nk);
    for (int i = NS - 1; i < NS - 1 + MUSE_GEMV_AHEAD && i < n; ++i) call_into_l2<SWIGLU>(a, u0 + i / nk, i % nk);
    stream::pdl_wait_after_issue();
    // Copy group i holds the activations of step i; the first one also the weights of the first NS - 1 steps.
    for (int i = 0; i < NS - 1; ++i) {
        copy_activations(a, s[i], i % nk);
        muse::cp_async_commit();
    }
    pdl_launch_dependents();

    float acc[2][2][4];  // [side][8 rows of the 16][element of the mma's result]
    for (int i = 0; i < n; ++i) {
        const int next = i + NS - 1, u = u0 + i / nk, kt = i % nk;
        if (next < n) {
            copy_weights<SWIGLU>(a, s[next % NS], u0 + next / nk, next % nk);
            copy_activations(a, s[next % NS], next % nk);
        }
        muse::cp_async_commit();
        if (next + MUSE_GEMV_AHEAD < n) call_into_l2<SWIGLU>(a, u0 + (next + MUSE_GEMV_AHEAD) / nk, (next + MUSE_GEMV_AHEAD) % nk);
        muse::cp_async_wait<NS - 1>();  // i + NS groups are out, so step i has landed
        __syncthreads();

        if (kt == 0)
#pragma unroll
            for (int e = 0; e < 16; ++e) acc[e >> 3][e >> 2 & 1][e & 3] = 0.f;
        if (mg * 16 < a.rows) {
            const Stage& st = s[i % NS];
            uint4 sc[2];
#pragma unroll
            for (int side = 0; side < 2; ++side) sc[side] = st.w[side][128 + 2 * g + (t >> 1)];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 a0 = st.x[mg][0][q][lane], a1 = st.x[mg][1][q][lane];
#pragma unroll
                for (int side = 0; side < 2; ++side) {
                    const uint2 codes = reinterpret_cast<const uint2*>(&st.w[side][q * 32 + lane])[half];
                    const uint32_t sw = muse::part(sc[side], q);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t w = j ? codes.y : codes.x;
                        // Byte 2 half + j of sw: the block scale of rows 8 (2 half + j) + g, in both halves of a BF16 pair.
                        const uint32_t two = muse::fp8x2(j ? sw >> 8 : sw), f = half ? __byte_perm(two, 0, 0x3232) : __byte_perm(two, 0, 0x1010);
                        stream::mma_bf16(acc[side][j], a0.x, a1.x, a0.y, a1.y, muse::fp4x2(w, 0, f), muse::fp4x2(w, 4, f));
                        stream::mma_bf16(acc[side][j], a0.z, a1.z, a0.w, a1.w, muse::fp4x2(w, 8, f), muse::fp4x2(w, 12, f));
                    }
                }
            }
            if (kt == nk - 1)
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int m = mg * 16 + g + 8 * (e >> 1), r = 16 * half + 8 * j + 2 * t + (e & 1);
                        if (m < a.rows) out(m, u, r, acc[0][j][e], acc[1][j][e]);
                    }
        }
        __syncthreads();  // all have read stage i % NS before the next turn copies into it
    }
}

__device__ __forceinline__ float silu_times(float g, float u) { return g / (1.f + expf(-g)) * u; }

}  // namespace musegemv

#define MUSE_GEMV_STAGES_SMEM                       \
    extern __shared__ __align__(16) char smem_raw[]; \
    musegemv::Stage* s = reinterpret_cast<musegemv::Stage*>(smem_raw)

// y [rows][ldy] FP32: output n of a use without SwiGLU, all tile_rows * 32 of them. It is the value before any rounding,
// so it is also the form that G5 judges.
extern "C" __global__ void __launch_bounds__(256)
muse_gemv(const uint4* w, int tile_rows, int tiles, float scale2, const uint16_t* x, int ldx, int rows, float* y, int ldy) {
    MUSE_GEMV_STAGES_SMEM;
    const musegemv::Args a{w, tile_rows, tiles, scale2, x, ldx, rows, ldy};
    musegemv::run<false>(a, s, [&](int m, int u, int r, float v0, float v1) {
        float* p = y + (size_t)m * ldy + u * 64 + r;
        p[0] = v0 * scale2;
        p[32] = v1 * scale2;
    });
}

// y [rows][ldy] BF16: silu(gate) * up for each inner value, rounded once.
extern "C" __global__ void __launch_bounds__(256)
muse_gemv_swiglu(const uint4* w, int tile_rows, int tiles, float scale2, const uint16_t* x, int ldx, int rows, uint16_t* y, int ldy) {
    MUSE_GEMV_STAGES_SMEM;
    const musegemv::Args a{w, tile_rows, tiles, scale2, x, ldx, rows, ldy};
    musegemv::run<true>(a, s, [&](int m, int u, int r, float g, float v) {
        const __nv_bfloat16 b = __float2bfloat16_rn(musegemv::silu_times(g * scale2, v * scale2));
        y[(size_t)m * ldy + u * 32 + r] = *reinterpret_cast<const uint16_t*>(&b);
    });
}

// The test exit of muse_gemv_swiglu, y [3][rows][ldy] FP32: the gate sums, the up sums, and the product before its
// rounding. No engine calls it.
extern "C" __global__ void __launch_bounds__(256)
muse_gemv_swiglu_exit(const uint4* w, int tile_rows, int tiles, float scale2, const uint16_t* x, int ldx, int rows, float* y, int ldy) {
    MUSE_GEMV_STAGES_SMEM;
    const musegemv::Args a{w, tile_rows, tiles, scale2, x, ldx, rows, ldy};
    musegemv::run<true>(a, s, [&](int m, int u, int r, float g, float v) {
        const size_t one = (size_t)rows * ldy, at = (size_t)m * ldy + u * 32 + r;
        y[at] = g * scale2;
        y[one + at] = v * scale2;
        y[2 * one + at] = musegemv::silu_times(g * scale2, v * scale2);
    });
}
