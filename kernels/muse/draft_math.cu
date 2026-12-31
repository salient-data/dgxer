// What Muse Glimmer's drafter (DFlash2) computes beside its NVFP4 products and its attention. The products are muse_gemv's, which gives FP32 sums
// before any rounding; every rounding that belongs to the drafter stands here.
// bf(v) is v rounded to BF16.
//
//   muse_draft_embed   x = bf(row of the token), without a norm
//   muse_draft_norm    x = bf(bf(v / rms(v)) * w), and h = bf(v). v in FP32; rounded before the norm or behind it, as the caller says
//   muse_draft_heads   q, k = bf(turn(bf(bf(v / rms(v)) * w))) with v = bf(sum), v = bf(sum)
//   muse_draft_gemm    y = bf(x W^T), weights in BF16
//   muse_draft_conv    y = bf((base0 + d0) x + (base1 + d1) x of the place before)
//   muse_draft_conv_add  the same on bf(x), and its result added to h, in FP32
//   muse_draft_silu    y = bf(bf(silu(bf(gate))) * bf(up))
//   muse_draft_top     the 16 largest of bf(z), equal values by the lower token
//   muse_draft_walk    the choices of a block, 15 or fewer, each from the token chosen before it
//
// Every step but the tensor cores' products and expf is one that IEEE 754 fixes and is written with an intrinsic that the compiler never fuses, so a
// CPU computes the same bits. A plain `a * b + c` has no place in this file. A row, or a block of 16 places, depends on no other one.
#include "common.cuh"
#include "stream.cuh"
#include "nvfp4.cuh"

namespace musedm {

constexpr int H = dgx_shape::HIDDEN, HD = dgx_shape::HEAD_DIM, NQ = 32, NKV = 8, BLOCK = 16, DRAFTS = BLOCK - 1, VOCAB = 202048;
constexpr int PER = 16, ROW_THREADS = H / PER, WARPS = ROW_THREADS / 32;  // a row's values for a thread, as in norm.cu
constexpr int GROUPS = H / PER, SIDE = 2 * GROUPS;                        // a convolution's groups of 16 values; one side: two taps
constexpr int HEAD_WARPS = (NQ + NKV) / 2, HEAD_THREADS = 32 * HEAD_WARPS, HALF = 1024;
constexpr int INNER = 19968, TOP = 16, RANK = 256;
constexpr float EPS = 1e-5f, FINITE = 3.4028234663852886e38f;
static_assert(H == 6656 && HD == 128 && ROW_THREADS == 416 && WARPS == 13 && HEAD_THREADS == 640, "dgx_kernels::muse::draft mirrors them");

__device__ __forceinline__ uint16_t to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float from_bf16(uint32_t bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ float bf(float v) { return from_bf16(to_bf16(v)); }
__device__ __forceinline__ float nan() { return __uint_as_float(0x7fc00000u); }
__device__ __forceinline__ float ld_bf16(const uint16_t* p) { return from_bf16(stream::ld_act_u16(p)); }

// This thread's 16 values of a row: 16 t .. 16 t + 15.
__device__ __forceinline__ void load_bf16(float (&v)[PER], const uint16_t* row) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 w = stream::ld_act_u4(row + threadIdx.x * PER + 8 * i);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t p = muse::part(w, j);
            v[8 * i + 2 * j] = from_bf16(p & 0xffffu);
            v[8 * i + 2 * j + 1] = from_bf16(p >> 16);
        }
    }
}
__device__ __forceinline__ void load_f32(float (&v)[PER], const float* row) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 w = stream::ld_act_u4(row + threadIdx.x * PER + 4 * i);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[4 * i + j] = __uint_as_float(muse::part(w, j));
    }
}
__device__ __forceinline__ void store_bf16(uint16_t* row, const float (&v)[PER]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = to_bf16(v[8 * i + 2 * j]) | (uint32_t)to_bf16(v[8 * i + 2 * j + 1]) << 16;
        reinterpret_cast<uint4*>(row + threadIdx.x * PER)[i] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// This thread's 16 values of a place's convolution. x: the place's values, before: those of the place before it, or null for a block's first place.
// base [2 taps][H], d [2 taps][GROUPS]: one side of the weights and of the place's coefficients. Tap 0 belongs to the place itself.
__device__ __forceinline__ void conv(float (&y)[PER], const float (&x)[PER], const float* before, const uint16_t* base, const uint16_t* d) {
    const float d0 = ld_bf16(d + threadIdx.x), d1 = ld_bf16(d + GROUPS + threadIdx.x);
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int at = threadIdx.x * PER + i;
        y[i] = __fmul_rn(__fadd_rn(from_bf16(__ldg(base + at)), d0), x[i]);
        if (before) y[i] = __fadd_rn(y[i], __fmul_rn(__fadd_rn(from_bf16(__ldg(base + H + at)), d1), before[i]));
        y[i] = bf(y[i]);
    }
}

// A token's score, larger first, and of equal scores the lower token: one number, and no two tokens share one. Minus zero counts as zero, as in a
// comparison. NaN stands above all, so that a faulty row stays visible; its tokens exist all the same.
__device__ __forceinline__ unsigned long long rank_of(float z, int token) {
    const float v = __fadd_rn(bf(z), 0.f);
    const uint32_t u = __float_as_uint(v), key = isnan(v) ? 0xffffffffu : (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (unsigned long long)(key >> 16) << 32 | (uint32_t)~token;
}
__device__ __forceinline__ uint16_t score_of(unsigned long long r) {
    const uint32_t key = (uint32_t)(r >> 32);
    if (key == 0xffffu) return 0x7fc0;
    return (uint16_t)((key & 0x8000u) ? (key & 0x7fffu) : ~key);
}

// The largest value of the block's threads.
template <int W>
__device__ __forceinline__ unsigned long long block_max(unsigned long long v, unsigned long long* sm) {
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const unsigned long long u = __shfl_xor_sync(0xffffffffu, v, o);
        v = u > v ? u : v;
    }
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    v = sm[0];
#pragma unroll
    for (int w = 1; w < W; ++w) v = sm[w] > v ? sm[w] : v;
    __syncthreads();
    return v;
}

}  // namespace musedm

// tokens [rows], codes [vocab][H / 2] and scales [vocab][H / 16] bytes: the big model's embedding, as muse_embed reads it. x [rows][ldx] BF16.
// Grid (rows), 416 threads. A token that does not exist gives a row of NaN.
extern "C" __global__ void __launch_bounds__(musedm::ROW_THREADS)
muse_draft_embed(const int32_t* tokens, const uint8_t* codes, const uint8_t* scales, float scale2, uint16_t* x, int ldx) {
    using namespace musedm;
    pdl_wait();
    pdl_launch_dependents();
    const uint32_t token = stream::ld_act_u32(tokens + blockIdx.x);
    float v[PER];
    if (token < (uint32_t)VOCAB) {
        const uint2 c = __ldg(reinterpret_cast<const uint2*>(codes + (size_t)token * (H / 2)) + threadIdx.x);
        const uint32_t s = __ldg(scales + (size_t)token * (H / 16) + threadIdx.x), se = s >> 3 & 15, sf = s & 7;
        const float scale = se ? __uint_as_float(se + 120 << 23 | sf << 20) : (float)sf * 0.001953125f;  // E4M3 without its sign
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const uint32_t code = (i < 8 ? c.x : c.y) >> 4 * (i & 7), e = code >> 1 & 3, f = code & 1;
            const float mag = e ? __uint_as_float(e + 126 << 23 | f << 22) : 0.5f * (float)f;
            v[i] = __fmul_rn(__fmul_rn(code & 8 ? -mag : mag, scale), scale2);  // the first product is exact
        }
    } else {
#pragma unroll
        for (int i = 0; i < PER; ++i) v[i] = nan();
    }
    store_bf16(x + (size_t)blockIdx.x * ldx, v);
}

// v [rows][ldv] FP32. rounded != 0: the norm reads bf(v), as behind the projection of the five states; 0: it reads v itself, as the layers do with their
// running state. w [H] BF16: the whole gain. x [rows][ldx] BF16. h [rows][ldh] BF16 gets bf(v); null: not wanted.
// Grid (rows), 416 threads. Rows start at multiples of 16 bytes. The sum's order is that of norm.cu.
extern "C" __global__ void __launch_bounds__(musedm::ROW_THREADS)
muse_draft_norm(const float* v, int ldv, int rounded, const uint16_t* w, uint16_t* x, int ldx, uint16_t* h, int ldh) {
    using namespace musedm;
    __shared__ float sm[WARPS];
    pdl_wait();
    pdl_launch_dependents();
    float u[PER];
    load_f32(u, v + (size_t)blockIdx.x * ldv);
    if (h) store_bf16(h + (size_t)blockIdx.x * ldh, u);
    if (rounded)
#pragma unroll
        for (int i = 0; i < PER; ++i) u[i] = bf(u[i]);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) s = __fmaf_rn(u[i], u[i], s);
#pragma unroll
    for (int o = 16; o; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = s;
    __syncthreads();
    s = sm[0];
#pragma unroll
    for (int i = 1; i < WARPS; ++i) s = __fadd_rn(s, sm[i]);
    const float r = s <= FINITE ? __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, (float)H), EPS))) : nan();
#pragma unroll
    for (int i = 0; i < PER; ++i) u[i] = __fmul_rn(bf(__fmul_rn(u[i], r)), from_bf16(__ldg(w + threadIdx.x * PER + i)));
    store_bf16(x + (size_t)blockIdx.x * ldx, u);
}

// y     [rows][ldy] FP32: sums of keys (1,024 values), values (1,024) and queries (4,096), in the order of the pack's entry D{l}.attn.in
// list  blocks != 0: [n] {lane, position of the first place, .., ..} as muse_draft_blocks writes it, row m is place m % 16 of block m / 16;
//       blocks == 0: [n] {first row, rows, position of the first row, lane}, the rows of a pass
// turn  the big model's two tables, as muse_prep reads them; w [2][128] BF16: the gains of queries, then of keys
// q     [rows][32][128] BF16; null: the rows have no queries
// kv    the row's first value: [ldkv a row] of [8 heads][K 128 | V 128] BF16, at multiples of 16 bytes
// A row that belongs to nobody writes nothing. Grid (rows), 640 threads: warp w takes head w, then head w + 20; 0 .. 7 are keys, 8 .. 39 queries.
extern "C" __global__ void __launch_bounds__(musedm::HEAD_THREADS)
muse_draft_heads(const float* y, int ldy, const int4* list, int n, int blocks, const float2* turn, const uint16_t* w, uint16_t* q, uint16_t* kv, int ldkv) {
    using namespace musedm;
    pdl_wait();
    pdl_launch_dependents();
    const int row = blockIdx.x, warp = threadIdx.x >> 5, t = threadIdx.x & 31;
    int pos = -1;
    if (blocks) {
        if (row / BLOCK < n) {
            const uint4 d = stream::ld_act_u4(list + row / BLOCK);
            if ((int)d.x >= 0) pos = (int)d.y + row % BLOCK;
        }
    } else {
        for (int s = 0; s < n; ++s) {
            const uint4 d = stream::ld_act_u4(list + s);
            if (row >= (int)d.x && row < (int)(d.x + d.y)) pos = (int)d.z + row - (int)d.x;
        }
    }
    if (pos < 0) return;
    const float* in = y + (size_t)row * ldy;
    uint16_t* pieces = kv + (size_t)row * ldkv;

    float co[2], si[2];  // the values 2t and 2t + 1 of a head turn by these
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 hi = __ldg(turn + (pos / HALF) * 64 + 2 * t + i), lo = __ldg(turn + (HALF + pos % HALF) * 64 + 2 * t + i);
        co[i] = __fmaf_rn(hi.x, lo.x, -__fmul_rn(hi.y, lo.y));
        si[i] = __fmaf_rn(hi.y, lo.x, __fmul_rn(hi.x, lo.y));
    }
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int head = warp + part * HEAD_WARPS;
        const bool key = head < NKV;
        if (!key && !q) continue;
        const float* from = in + (key ? head * HD : (2 * NKV + head - NKV) * HD);
        const uint16_t* gain = w + (key ? HD : 0);
        float v[4];  // values 2t, 2t + 1, 2t + 64, 2t + 65
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = bf(__uint_as_float(stream::ld_act_u32(from + 2 * t + (i & 1) + 64 * (i >> 1))));
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) s = __fmaf_rn(v[i], v[i], s);
#pragma unroll
        for (int o = 16; o; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
        const float r = s <= FINITE ? __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, (float)HD), EPS))) : nan();
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = bf(__fmul_rn(bf(__fmul_rn(v[i], r)), from_bf16(__ldg(gain + 2 * t + (i & 1) + 64 * (i >> 1)))));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float a = v[i], b = v[2 + i];
            v[i] = __fmaf_rn(a, co[i], -__fmul_rn(b, si[i]));
            v[2 + i] = __fmaf_rn(b, co[i], __fmul_rn(a, si[i]));
        }
        uint16_t* out = key ? pieces + head * (2 * HD) : q + ((size_t)row * NQ + head - NKV) * HD;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            *reinterpret_cast<uint32_t*>(out + 2 * t + 64 * i) = to_bf16(v[2 * i]) | (uint32_t)to_bf16(v[2 * i + 1]) << 16;
    }
    // The values: warps 0 to 15, 64 of a head's 128 each.
    if (warp < 2 * NKV) {
        const int head = warp >> 1, at = (warp & 1) * 64 + 2 * t;
        const float* from = in + (NKV + head) * HD + at;
        const float a = __uint_as_float(stream::ld_act_u32(from)), b = __uint_as_float(stream::ld_act_u32(from + 1));
        *reinterpret_cast<uint32_t*>(pieces + head * (2 * HD) + HD + at) = to_bf16(a) | (uint32_t)to_bf16(b) << 16;
    }
}

// x [rows][ldx] BF16, w [outputs][inputs] BF16 as the checkpoint stores it, y [rows][ldy] BF16. inputs in whole 32, outputs in whole 64, rows at
// multiples of 16 bytes, ldy even. Each step of 16 inputs is one mma from zero; the steps' sums add up in FP32, rising. So a row's bits depend on no
// other row. Grid (outputs / 64, rows / 64 rounded up), 128 threads: 2 x 2 warps with 32 rows and 32 outputs each.
extern "C" __global__ void __launch_bounds__(128)
muse_draft_gemm(const uint16_t* x, int ldx, int rows, const uint16_t* w, int inputs, uint16_t* y, int ldy) {
    using namespace musedm;
    constexpr int TILE = 64, STEP = 32, PAD = 40;  // 8 rows of a fragment lie in different banks
    __shared__ __align__(16) uint16_t sx[TILE][PAD], sw[TILE][PAD];
    const int n0 = blockIdx.x * TILE, m0 = blockIdx.y * TILE, tid = threadIdx.x, warp = tid >> 5, g = (tid & 31) >> 2, t = tid & 3;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    pdl_wait();
    pdl_launch_dependents();
    float acc[2][4][4];
#pragma unroll
    for (int e = 0; e < 32; ++e) acc[e >> 4][e >> 2 & 3][e & 3] = 0.f;
    for (int k = 0; k < inputs; k += STEP) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = (tid >> 2) + 32 * h, c = 8 * t;
            *reinterpret_cast<uint4*>(&sx[r][c]) = m0 + r < rows ? stream::ld_act_u4(x + (size_t)(m0 + r) * ldx + k + c) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sw[r][c]) = ld_stream_u4(reinterpret_cast<const uint4*>(w + (size_t)(n0 + r) * inputs + k + c));
        }
        __syncthreads();
        auto word = [](const uint16_t* p) { return *reinterpret_cast<const uint32_t*>(p); };
#pragma unroll
        for (int s = 0; s < STEP; s += 16)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = wm + 16 * i + g, n = wn + 8 * j + g;
                    float d[4] = {0.f, 0.f, 0.f, 0.f};
                    stream::mma_bf16(d, word(&sx[r][s + 2 * t]), word(&sx[r + 8][s + 2 * t]), word(&sx[r][s + 2 * t + 8]), word(&sx[r + 8][s + 2 * t + 8]),
                                     word(&sw[n][s + 2 * t]), word(&sw[n][s + 2 * t + 8]));
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] = __fadd_rn(acc[i][j][e], d[e]);
                }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + wm + 16 * i + 8 * h + g;
            if (m < rows)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    *reinterpret_cast<uint32_t*>(y + (size_t)m * ldy + n0 + wn + 8 * j + 2 * t) =
                        to_bf16(acc[i][j][2 * h]) | (uint32_t)to_bf16(acc[i][j][2 * h + 1]) << 16;
        }
}

// x [rows][ldx] BF16, rows in whole blocks of 16 places. base [2 taps][H], d [rows][ldd]: the coefficients of one side, [2 taps][416] at the row's
// start. y [rows][ldy] BF16. Grid (rows), 416 threads.
extern "C" __global__ void __launch_bounds__(musedm::ROW_THREADS)
muse_draft_conv(const uint16_t* x, int ldx, const uint16_t* base, const uint16_t* d, int ldd, uint16_t* y, int ldy) {
    using namespace musedm;
    pdl_wait();
    pdl_launch_dependents();
    const size_t m = blockIdx.x;
    const bool first = m % BLOCK == 0;
    float v[PER], b[PER], out[PER];
    load_bf16(v, x + m * ldx);
    if (!first) load_bf16(b, x + (m - 1) * ldx);
    conv(out, v, first ? nullptr : b, base, d + m * ldd);
    store_bf16(y + m * ldy, out);
}

// x [rows][ldx] FP32: the sums of the part's last product, rounded here first. h [rows][ldh] BF16: the state before the part. out [rows][ldo] FP32:
// h + the convolution, one addition, not rounded further: the next norm reads it as it is. The rest as in muse_draft_conv.
extern "C" __global__ void __launch_bounds__(musedm::ROW_THREADS)
muse_draft_conv_add(const float* x, int ldx, const uint16_t* base, const uint16_t* d, int ldd, const uint16_t* h, int ldh, float* out, int ldo) {
    using namespace musedm;
    pdl_wait();
    pdl_launch_dependents();
    const size_t m = blockIdx.x;
    const bool first = m % BLOCK == 0;
    float v[PER], b[PER], y[PER];
    load_f32(v, x + m * ldx);
    if (!first) load_f32(b, x + (m - 1) * ldx);
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        v[i] = bf(v[i]);
        if (!first) b[i] = bf(b[i]);
    }
    conv(y, v, first ? nullptr : b, base, d + m * ldd);
    load_bf16(v, h + m * ldh);
#pragma unroll
    for (int i = 0; i < PER / 4; ++i)
        reinterpret_cast<float4*>(out + m * ldo + threadIdx.x * PER)[i] =
            make_float4(__fadd_rn(v[4 * i], y[4 * i]), __fadd_rn(v[4 * i + 1], y[4 * i + 1]), __fadd_rn(v[4 * i + 2], y[4 * i + 2]), __fadd_rn(v[4 * i + 3], y[4 * i + 3]));
}

// y [rows][ldy] FP32: 19,968 sums of the gate, then 19,968 of up. x [rows][ldx] BF16. Minus infinity in the gate gives NaN, as infinity by infinity
// does: it was a fault already. Grid (rows), 416 threads.
extern "C" __global__ void __launch_bounds__(musedm::ROW_THREADS)
muse_draft_silu(const float* y, int ldy, uint16_t* x, int ldx) {
    using namespace musedm;
    pdl_wait();
    pdl_launch_dependents();
    const float* row = y + (size_t)blockIdx.x * ldy;
    for (int i = threadIdx.x; i < INNER / 4; i += ROW_THREADS) {
        const uint4 a = stream::ld_act_u4(row + 4 * i), b = stream::ld_act_u4(row + INNER + 4 * i);
        uint32_t o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g = bf(__uint_as_float(muse::part(a, j)));
            const float s = bf(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))));
            o[j] = to_bf16(__fmul_rn(s, bf(__uint_as_float(muse::part(b, j)))));
        }
        *reinterpret_cast<uint2*>(x + (size_t)blockIdx.x * ldx + 4 * i) = make_uint2(o[0] | o[1] << 16, o[2] | o[3] << 16);
    }
}

// z [rows][ldz] FP32: the head's sums over 202,048 tokens. top, value [rows][16]: the tokens of the 16 largest bf(z) and those values in BF16, the
// largest first, equal ones by the lower token. Grid (rows), 1,024 threads.
//
// Each thread finds the largest of its 198 or fewer tokens. The 16th largest of these 1,024 is a mark below which none of the row's 16 largest lies, and
// only 16 threads have tokens at or above it. So the second look finds at most 16 x 198 candidates, whatever the row holds.
extern "C" __global__ void __launch_bounds__(1024)
muse_draft_top(const float* z, int ldz, int32_t* top, uint16_t* value) {
    using namespace musedm;
    constexpr int THREADS = 1024, W = THREADS / 32, MOST = TOP * ((VOCAB + THREADS - 1) / THREADS);
    __shared__ unsigned long long list[MOST], sm[W];
    __shared__ int count;
    pdl_wait();
    pdl_launch_dependents();
    const float* row = z + (size_t)blockIdx.x * ldz;
    unsigned long long mine = 0, mark = ~0ull;  // 0: no token has it
    for (int i = threadIdx.x; i < VOCAB; i += THREADS) {
        const unsigned long long r = rank_of(__uint_as_float(stream::ld_act_u32(row + i)), i);
        mine = r > mine ? r : mine;
    }
#pragma unroll 1
    for (int i = 0; i < TOP; ++i) mark = block_max<W>(mine < mark ? mine : 0, sm);
    if (threadIdx.x == 0) count = 0;
    __syncthreads();
    if (mine >= mark)
        for (int i = threadIdx.x; i < VOCAB; i += THREADS) {
            const unsigned long long r = rank_of(__uint_as_float(stream::ld_act_u32(row + i)), i);
            if (r >= mark) list[atomicAdd(&count, 1)] = r;
        }
    __syncthreads();
    const int n = count;
    unsigned long long last = ~0ull;
#pragma unroll 1
    for (int c = 0; c < TOP; ++c) {
        unsigned long long most = 0;
        for (int i = threadIdx.x; i < n; i += THREADS)
            if (list[i] < last && list[i] > most) most = list[i];
        last = block_max<W>(most, sm);
        if (threadIdx.x == 0) {
            top[(size_t)blockIdx.x * TOP + c] = (int32_t)~(uint32_t)last;
            value[(size_t)blockIdx.x * TOP + c] = score_of(last);
        }
    }
}

// The selector. top, value [blocks][places][16] as muse_draft_top writes them, s [blocks][places][256] BF16: the places' vectors, pred and succ
// [202,048][256] BF16, list [blocks] {lane, position, last accepted token, ..}. The score of candidate t at a place is its value plus
// sum over i of succ[t][i] * bf(pred[last][i] * s[i]), and `last` is the token chosen at the place before; at the first place the last accepted one.
// The largest score wins, of equal ones the first candidate; the first NaN wins over all. out [blocks][15]: the drafts. They are tokens of `top`, so
// they exist whatever the scores are. scores [blocks][places][16] FP32 for the tests; null: not wanted.
// places: 1 .. 15, the first ones of each block. Behind them out holds -1, which is no token: muse_draft_store ends a session's drafts there.
// Order of the sum: a lane adds its 8 values, fused, rising; then the lanes over 16, 8, 4, 2, 1; then the value.
// Grid (blocks), 512 threads: a warp for each candidate.
extern "C" __global__ void __launch_bounds__(512)
muse_draft_walk(const int32_t* top, const uint16_t* value, const uint16_t* s, const uint16_t* pred, const uint16_t* succ, const int4* list, int places,
                int32_t* out, float* scores) {
    using namespace musedm;
    __shared__ float sm[TOP];
    __shared__ int chosen;
    pdl_wait();
    pdl_launch_dependents();
    const int c = threadIdx.x >> 5, at = (threadIdx.x & 31) * 8;
    const size_t b = blockIdx.x;
    // A token that does not exist cannot come from the big model; the table is not read behind its end all the same.
    uint32_t last = min(stream::ld_act_u4(list + b).z, (uint32_t)VOCAB - 1);
#pragma unroll 1
    for (int p = 0; p < places; ++p) {
        const size_t place = b * places + p;
        const uint32_t token = stream::ld_act_u32(top + place * TOP + c);
        const uint4 a = __ldg(reinterpret_cast<const uint4*>(pred + (size_t)last * RANK + at)), e = __ldg(reinterpret_cast<const uint4*>(succ + (size_t)token * RANK + at));
        const uint4 v = stream::ld_act_u4(s + place * RANK + at);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t x = muse::part(a, i >> 1), y = muse::part(e, i >> 1), q = muse::part(v, i >> 1);
            const int sh = 16 * (i & 1);
            sum = __fmaf_rn(from_bf16(y >> sh & 0xffffu), bf(__fmul_rn(from_bf16(x >> sh & 0xffffu), from_bf16(q >> sh & 0xffffu))), sum);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
        if ((threadIdx.x & 31) == 0) {
            sm[c] = __fadd_rn(ld_bf16(value + place * TOP + c), sum);
            if (scores) scores[place * TOP + c] = sm[c];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int i = 1; i < TOP && !isnan(sm[best]); ++i)
                if (isnan(sm[i]) || sm[i] > sm[best]) best = i;
            chosen = (int)stream::ld_act_u32(top + place * TOP + best);
            out[b * DRAFTS + p] = chosen;
        }
        __syncthreads();
        last = (uint32_t)chosen;
        __syncthreads();  // all have read it before it is written again
    }
    if (threadIdx.x == 0)
        for (int p = places; p < DRAFTS; ++p) out[b * DRAFTS + p] = -1;
}
