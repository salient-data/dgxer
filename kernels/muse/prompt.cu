// Muse Glimmer's matrix products for long prompts, 1 to 4,096 rows a launch.
//
//   muse_gemm16         NVFP4 weights x BF16 activations: attn.in, attn.out
//   muse_quant          rows of BF16 values to NVFP4, with one scale for each row
//   muse_gemm4          NVFP4 weights x NVFP4 activations: mlp.out
//   muse_gemm4_swiglu   the same with silu(gate) x up behind it: mlp.in; _exit gives its sums and the product in FP32
//
// The weights are the packed tiles of gemv.cu, 32 rows x 128 inputs.
//
// Order of the sums. muse_gemm16 forms every output by the same chain as muse_gemv, step by step, so its bits are those of muse_gemv.
// muse_gemm4 forms one chain of mma.m16n8k64 along rising groups of 64 inputs. Both multiply only the finished sum by the matrix's global
// scale. So a row's bits depend neither on the other rows nor on their number or the grid.
//
// Work. A unit is a group of weight tiles over all inputs, for 128 prompt rows. The units of one weight group stand side by side, so
// the blocks that run at the same time read the same weights, once from DRAM and then from L2. A block runs its units one after the other
// as a single stream of steps. Rows that do not exist are read as row 0 and never written.
#include "common.cuh"
#include "stream.cuh"
#include "nvfp4.cuh"
#include "nvfp4_actquant.cuh"

namespace musepf {

constexpr int THREADS = 512, MT = 128, TILE_U4 = 144, TILE_LINES = TILE_U4 * 16 / 128, AHEAD = 6;

// Which weight group and which 128 rows unit u is.
struct Unit {
    int group, rows0;
    __device__ __forceinline__ Unit(int u, int row_tiles) : group(u / row_tiles), rows0(u % row_tiles * MT) {}
};
__device__ __forceinline__ int own_units(int units) { return units > (int)blockIdx.x ? (units - blockIdx.x + gridDim.x - 1) / gridDim.x : 0; }

// ------------------------------------------------------------------------------------------------ NVFP4 weights x BF16 activations

namespace w4a16 {

constexpr int NS = 4, STAGES = 4, HALF_U4 = 64 + 16;  // tiles of a unit; steps in flight; a tile's codes for 64 inputs, and its scales

struct Stage {
    uint4 w[NS][HALF_U4];
    uint4 x[MT / 16][2][2][32];  // [16 rows][rows g or g + 8][32 inputs][lane 4g + t]: inputs 8t .. 8t + 7
};
static_assert(sizeof(Stage) == 21504, "dgx_kernels::muse::GEMM16_SMEM_BYTES mirrors it");

}  // namespace w4a16

// ----------------------------------------------------------------------------------------------- NVFP4 weights x NVFP4 activations

namespace w4a4 {

constexpr int NS = 8, STAGES = 3, AROW = 80;  // bytes of a row's 128 codes in shared memory, padded against bank conflicts

struct Stage {
    uint4 w[NS][TILE_U4];
    uint8_t a[MT][AROW];
    uint8_t s[MT][8];
};
static_assert(sizeof(Stage) == 29696, "dgx_kernels::muse::GEMM4_SMEM_BYTES mirrors it");

// Four matrices of 8 rows x 16 bytes; lane 4g + t gets word t of row g of each.
__device__ __forceinline__ uint4 ldsm4(const void* p) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
    return v;
}
__device__ __forceinline__ void cp_async8(void* smem, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(g));
}

struct Args {
    const uint4* w;
    int tile_rows, tiles;
    float scale2;
    const uint8_t *xq, *xs;  // [rows][tiles * 64] codes, [rows][tiles * 8] block scales, by muse_quant
    const float* in;         // [rows] its scale for each row
    int rows, ldy;
};

// Calls out(m, r, v) for m < rows with the finished sums times the row's and the matrix's scale. Without SwiGLU r is the output's number and
// v[0 .. 1] are outputs r and r + 1. With it r is the inner value's number, v[0 .. 1] are gate sums and v[2 .. 3] up sums of r and r + 1.
template <bool SWIGLU, class Out>
__device__ __forceinline__ void run(const Args& a, Stage* st, Out&& out) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wn = warp & 7, wm = warp >> 3;  // the warp's 32 outputs, and its 64 rows
    const int nk = a.tiles, row_tiles = (a.rows + MT - 1) / MT, groups = a.tile_rows / NS;
    const int steps = own_units(groups * row_tiles) * nk;

    // Tile `slot` of a weight group at inputs 128 kt. With SwiGLU slots 0 .. 3 are gate tiles and 4 .. 7 the up tiles of the same inner values.
    auto tile = [&](int group, int slot, int kt) {
        const int tr = SWIGLU ? group * (NS / 2) + (slot & 3) + (slot >> 2) * (a.tile_rows / 2) : group * NS + slot;
        return a.w + ((size_t)tr * nk + kt) * TILE_U4;
    };
    auto issue = [&](int i) {
        if (i < steps) {
            const Unit u(blockIdx.x + i / nk * gridDim.x, row_tiles);
            const int kt = i % nk;
            Stage& s = st[i % STAGES];
            for (int c = tid; c < NS * TILE_U4; c += THREADS) muse::cp_async16(&s.w[c / TILE_U4][c % TILE_U4], tile(u.group, c / TILE_U4, kt) + c % TILE_U4);
            const int m = u.rows0 + (tid >> 2), row = m < a.rows ? m : 0;
            muse::cp_async16(&s.a[tid >> 2][16 * (tid & 3)], a.xq + ((size_t)row * nk + kt) * 64 + 16 * (tid & 3));
            if (tid < MT) {
                const int m8 = u.rows0 + tid;
                cp_async8(s.s[tid], a.xs + ((size_t)(m8 < a.rows ? m8 : 0) * nk + kt) * 8);
            }
        }
        muse::cp_async_commit();
    };
    auto call_into_l2 = [&](int i) {
        if (i >= steps || tid >= NS * TILE_LINES) return;
        const Unit u(blockIdx.x + i / nk * gridDim.x, row_tiles);
        muse::prefetch_l2(tile(u.group, tid / TILE_LINES, i % nk) + tid % TILE_LINES * 8);
    };

    for (int i = 0; i < AHEAD; ++i) call_into_l2(i);
    for (int i = 0; i < STAGES - 1; ++i) issue(i);

    float acc[4][4][4];  // [16 rows][8 outputs][element of the mma's result]
    for (int i = 0; i < steps; ++i) {
        issue(i + STAGES - 1);
        call_into_l2(i + AHEAD);
        muse::cp_async_wait<STAGES - 1>();
        __syncthreads();
        if (i % nk == 0)
#pragma unroll
            for (int e = 0; e < 64; ++e) acc[e >> 4][e >> 2 & 3][e & 3] = 0.f;
        const Stage& s = st[i % STAGES];
#pragma unroll
        for (int k = 0; k < 2; ++k) {  // inputs 64 k .. 64 k + 63 of the tile
            uint4 af[4];
            uint32_t sfa[4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r = wm * 64 + mi * 16;
                af[mi] = ldsm4(&s.a[r + (lane & 15)][32 * k + 16 * (lane >> 4)]);
                sfa[mi] = *reinterpret_cast<const uint32_t*>(&s.s[r + g + 8 * (lane & 1)][4 * k]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // Eight outputs: rows 8 jj .. of one tile. With SwiGLU j = 0, 1 are of the gate tile and j = 2, 3 the same rows of the up tile.
                const uint4* bt = s.w[SWIGLU ? (wn >> 1) + 4 * (j >> 1) : wn];
                const int jj = SWIGLU ? 2 * (wn & 1) + (j & 1) : j;
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&bt[2 * k * 32 + lane])[jj], b1 = reinterpret_cast<const uint32_t*>(&bt[(2 * k + 1) * 32 + lane])[jj];
                const uint32_t *c0 = reinterpret_cast<const uint32_t*>(&bt[128 + 2 * g]), *c1 = c0 + 4;
                const uint32_t pick = 0x0040 + jj * 0x0011;  // byte jj of the first word, byte jj of the second
                const uint32_t sfb = __byte_perm(__byte_perm(c0[2 * k], c1[2 * k], pick), __byte_perm(c0[2 * k + 1], c1[2 * k + 1], pick), 0x5410);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) muse::mma_fp4(acc[mi][j], af[mi].x, af[mi].y, af[mi].z, af[mi].w, b0, b1, sfa[mi], sfb);
            }
        }
        if (i % nk == nk - 1) {
            const Unit u(blockIdx.x + i / nk * gridDim.x, row_tiles);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int m = u.rows0 + wm * 64 + mi * 16 + g + 8 * h;
                    if (m >= a.rows) continue;
                    const float alpha = __fmul_rn(__ldcg(a.in + m), a.scale2);
#pragma unroll
                    for (int j = 0; j < (SWIGLU ? 2 : 4); ++j) {
                        const float *p = &acc[mi][j][2 * h], *up = &acc[mi][(j + 2) & 3][2 * h];
                        const float v[4] = {p[0] * alpha, p[1] * alpha, up[0] * alpha, up[1] * alpha};
                        out(m, SWIGLU ? (u.group * (NS / 2) + (wn >> 1)) * 32 + 16 * (wn & 1) + 8 * j + 2 * t : (u.group * NS + wn) * 32 + 8 * j + 2 * t, v);
                    }
                }
        }
        __syncthreads();  // all have read stage i % STAGES before the next turn copies into it
    }
}

// silu(g) u, as musegemv::silu_times of gemv.cu.
__device__ __forceinline__ float silu_times(float g, float u) { return g / (1.f + expf(-g)) * u; }

}  // namespace w4a4

}  // namespace musepf

// y [rows][ldy] FP32: the arguments and the outputs of muse_gemv, for up to 4,096 rows, and its bits.
extern "C" __global__ void __launch_bounds__(musepf::THREADS, 1)
muse_gemm16(const uint4* w, int tile_rows, int tiles, float scale2, const uint16_t* x, int ldx, int rows, float* y, int ldy) {
    using namespace musepf;
    using namespace musepf::w4a16;
    extern __shared__ __align__(16) char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wn = warp & 3, wm = warp >> 2;  // the warp's tile, and its 32 rows
    const int nk = 2 * tiles, row_tiles = (rows + MT - 1) / MT, groups = tile_rows / NS;  // a step brings 64 inputs
    pdl_wait();
    const int steps = own_units(groups * row_tiles) * nk;

    auto tile = [&](int group, int slot, int k) { return w + ((size_t)(group * NS + slot) * tiles + (k >> 1)) * TILE_U4; };
    auto issue = [&](int i) {
        if (i < steps) {
            const Unit u(blockIdx.x + i / nk * gridDim.x, row_tiles);
            const int k = i % nk;
            Stage& s = st[i % STAGES];
            if (tid < NS * HALF_U4) {
                const int slot = tid / HALF_U4, c = tid % HALF_U4;
                muse::cp_async16(&s.w[slot][c], tile(u.group, slot, k) + (c < 64 ? 64 * (k & 1) + c : 64 + c));
            }
            // Threads by warp: 8 rows each, both groups of 32 inputs.
            const int mg = warp >> 1, half = warp & 1, m = u.rows0 + mg * 16 + half * 8 + g;
            const uint16_t* p = x + (size_t)(m < rows ? m : 0) * ldx + k * 64 + 8 * t;
#pragma unroll
            for (int q = 0; q < 2; ++q) muse::cp_async16(&s.x[mg][half][q][lane], p + 32 * q);
        }
        muse::cp_async_commit();
    };
    auto call_into_l2 = [&](int i) {  // every second step brings a new tile
        if (i >= steps || (i & 1) || tid >= NS * TILE_LINES) return;
        const Unit u(blockIdx.x + i / nk * gridDim.x, row_tiles);
        muse::prefetch_l2(tile(u.group, tid / TILE_LINES, i % nk) + tid % TILE_LINES * 8);
    };

    for (int i = 0; i < 2 * AHEAD; ++i) call_into_l2(i);
    for (int i = 0; i < STAGES - 1; ++i) issue(i);

    float acc[2][4][4];  // [16 rows][8 outputs][element of the mma's result]
    for (int i = 0; i < steps; ++i) {
        issue(i + STAGES - 1);
        call_into_l2(i + 2 * AHEAD);
        muse::cp_async_wait<STAGES - 1>();
        __syncthreads();
        if (i % nk == 0)
#pragma unroll
            for (int e = 0; e < 32; ++e) acc[e >> 4][e >> 2 & 3][e & 3] = 0.f;
        const Stage& s = st[i % STAGES];
        const uint4 sc = s.w[wn][64 + 2 * g + (t >> 1)];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint4 codes = s.w[wn][q * 32 + lane];
            const uint32_t sw = i & 1 ? (q ? sc.w : sc.z) : (q ? sc.y : sc.x);
            const uint32_t two[2] = {muse::fp8x2(sw), muse::fp8x2(sw >> 8)};
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 a0 = s.x[2 * wm + mi][0][q][lane], a1 = s.x[2 * wm + mi][1][q][lane];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t c = muse::part(codes, j), f = j >> 1 ? __byte_perm(two[j & 1], 0, 0x3232) : __byte_perm(two[j & 1], 0, 0x1010);
                    stream::mma_bf16(acc[mi][j], a0.x, a1.x, a0.y, a1.y, muse::fp4x2(c, 0, f), muse::fp4x2(c, 4, f));
                    stream::mma_bf16(acc[mi][j], a0.z, a1.z, a0.w, a1.w, muse::fp4x2(c, 8, f), muse::fp4x2(c, 12, f));
                }
            }
        }
        if (i % nk == nk - 1) {
            const Unit u(blockIdx.x + i / nk * gridDim.x, row_tiles);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int m = u.rows0 + (2 * wm + mi) * 16 + g + 8 * h;
                    if (m >= rows) continue;
                    float* p = y + (size_t)m * ldy + (u.group * NS + wn) * 32 + 2 * t;
#pragma unroll
                    for (int j = 0; j < 4; ++j) *reinterpret_cast<float2*>(p + 8 * j) = make_float2(acc[mi][j][2 * h] * scale2, acc[mi][j][2 * h + 1] * scale2);
                }
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

// x [rows][ldx] BF16, n values of each row are taken, a multiple of 16. Out: xq [rows][n / 2] codes, xs [rows][n / 16] block scales, in [rows].
// Grid: a block for each row, 256 threads.
//
//   gs    = min((1 / largest magnitude of the row) * 2688, 2^100): two roundings, the reciprocal first. The cap acts on rows below 2.2e-27, so that no
//           later step overflows or loses digits
//   in    = 1 / gs;  NaN if a value of the row is infinite or NaN, so that every output of the row becomes NaN
//   block = the nearest E4M3 value to (largest magnitude of 16 values) * (1 / 6) * gs, ties to even; at most 2^-10 gives 0
//   code  = the nearest E2M1 value to x * (1 / (block in)), ties to even
//
// Every step is rounded once, in this order: the one of vLLM's reference form with a scale for each token,
// whose cap is the largest FP32 value; there a row below about 1e-35 gives 0 times infinity. The two last lines are
// nvfp4_actquant.cuh, which the prefill of the Qwen models uses as well. With this row scale no block needs a scale above 448, so nothing is cut off.
extern "C" __global__ void __launch_bounds__(256)
muse_quant(const uint16_t* x, int ldx, int rows, int n, uint8_t* xq, uint8_t* xs, float* in) {
    __shared__ uint32_t red[8];
    __shared__ float gs, gs_inv;
    pdl_wait();
    const int row = blockIdx.x, tid = threadIdx.x, blocks = n / 16;
    if (row >= rows) return;
    const uint4* p = reinterpret_cast<const uint4*>(x + (size_t)row * ldx);
    // Magnitudes as bits of FP32: they rise with the value, and infinity and NaN stand above all.
    auto read = [&](int b, uint32_t (&w)[8]) {
        const uint4 u = __ldcg(p + 2 * b), v = __ldcg(p + 2 * b + 1);
        w[0] = u.x, w[1] = u.y, w[2] = u.z, w[3] = u.w, w[4] = v.x, w[5] = v.y, w[6] = v.z, w[7] = v.w;
        uint32_t most = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) most = max(most, max(w[i] << 16 & 0x7fff0000u, w[i] & 0x7fff0000u));
        return most;
    };
    uint32_t w[8], most = 0;
    for (int b = tid; b < blocks; b += 256) most = max(most, read(b, w));
#pragma unroll
    for (int o = 16; o; o >>= 1) most = max(most, __shfl_xor_sync(0xffffffffu, most, o));
    if ((tid & 31) == 0) red[tid >> 5] = most;
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < 8; ++i) most = max(most, red[i]);
        gs = fminf(__fmul_rn(__fdiv_rn(1.f, __uint_as_float(most)), 2688.f), 0x1p100f);
        gs_inv = most >= 0x7f800000u ? __uint_as_float(0x7fc00000u) : __fdiv_rn(1.f, gs);
        in[row] = gs_inv;
    }
    __syncthreads();
    for (int b = tid; b < blocks; b += 256) {
        float mul;
        const uint32_t e = nvfp4act::block_scale(__uint_as_float(read(b, w)), gs, gs_inv, &mul);
        uint32_t codes[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[2 * i] = __fmul_rn(__uint_as_float(w[4 * h + i] << 16), mul);
                v[2 * i + 1] = __fmul_rn(__uint_as_float(w[4 * h + i] & 0xffff0000u), mul);
            }
            codes[h] = muse::fp4_word(v);
        }
        *reinterpret_cast<uint2*>(xq + (size_t)row * (n / 2) + 8 * b) = make_uint2(codes[0], codes[1]);
        xs[(size_t)row * blocks + b] = (uint8_t)e;
    }
    pdl_launch_dependents();
}

#define MUSE_GEMM4(OUT)                                                                          \
    extern __shared__ __align__(16) char smem_raw[];                                             \
    pdl_wait();                                                                                  \
    const musepf::w4a4::Args a{w, tile_rows, tiles, scale2, xq, xs, in, rows, ldy};              \
    musepf::w4a4::run<OUT>(a, reinterpret_cast<musepf::w4a4::Stage*>(smem_raw), [&](int m, int r, const float (&v)[4])

// y [rows][ldy] FP32, all tile_rows * 32 outputs before any further rounding.
extern "C" __global__ void __launch_bounds__(musepf::THREADS, 1)
muse_gemm4(const uint4* w, int tile_rows, int tiles, float scale2, const uint8_t* xq, const uint8_t* xs, const float* in, int rows, float* y, int ldy) {
    MUSE_GEMM4(false) { *reinterpret_cast<float2*>(y + (size_t)m * ldy + r) = make_float2(v[0], v[1]); });
    pdl_launch_dependents();
}

// y [rows][ldy] BF16: silu(gate) x up for each inner value, rounded once.
extern "C" __global__ void __launch_bounds__(musepf::THREADS, 1)
muse_gemm4_swiglu(const uint4* w, int tile_rows, int tiles, float scale2, const uint8_t* xq, const uint8_t* xs, const float* in, int rows, uint16_t* y, int ldy) {
    MUSE_GEMM4(true) {
        const __nv_bfloat162 b = __floats2bfloat162_rn(musepf::w4a4::silu_times(v[0], v[2]), musepf::w4a4::silu_times(v[1], v[3]));
        *reinterpret_cast<uint32_t*>(y + (size_t)m * ldy + r) = *reinterpret_cast<const uint32_t*>(&b);
    });
    pdl_launch_dependents();
}

// The test exit of muse_gemm4_swiglu, y [3][rows][ldy] FP32: gate sums, up sums, product. No engine calls it.
extern "C" __global__ void __launch_bounds__(musepf::THREADS, 1)
muse_gemm4_swiglu_exit(const uint4* w, int tile_rows, int tiles, float scale2, const uint8_t* xq, const uint8_t* xs, const float* in, int rows, float* y, int ldy) {
    MUSE_GEMM4(true) {
        const size_t one = (size_t)rows * ldy, at = (size_t)m * ldy + r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            y[at + i] = v[i];
            y[one + at + i] = v[2 + i];
            y[2 * one + at + i] = musepf::w4a4::silu_times(v[i], v[2 + i]);
        }
    });
    pdl_launch_dependents();
}
#undef MUSE_GEMM4
