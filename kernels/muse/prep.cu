// Muse Glimmer's queries, keys and values between their matrix product and the attention.
//
//   muse_prep  q = bf16(turn(3.87 RMS(q, 1e-5))),  k = bf16(turn(RMS(k, 1e-5))),  v = bf16(v); k and v go to their page.
//
// The norm is that of one head. Only window layers turn. As in norm.cu every step is fixed by IEEE 754 and never fused by
// the compiler; tests/muse_prep.rs compares all bits with a CPU.
//
// The turn. Value j of a head pairs with value j + 64, a = v[j], b = v[j + 64], and turns by position * 500000^(-j / 64):
//   a' = a cos - b sin,  b' = b cos + a sin
// The angle of a position p is the sum of the angles of 1024 (p / 1024) and of p % 1024. So two tables of 1,024 rows serve
// all 1,048,576 positions, with cosine and sine of the sum from the addition theorem.
//
// Work. One block for each row, 17 warps: warp w takes head w, then head w + 17 (0 .. 31 queries, 32 and 33 keys).
#include "common.cuh"
#include "stream.cuh"

namespace museprep {

constexpr int HD = dgx_shape::HEAD_DIM, NQ = dgx_shape::NQ, NKV = dgx_shape::NKV, PAGE = 64, HALF = 1024;
constexpr int WARPS = (NQ + NKV) / 2, THREADS = WARPS * 32;
static_assert(HD == 128 && NQ == 32 && NKV == 2 && THREADS == 544, "dgx_kernels::muse::PREP_THREADS mirrors it");

__device__ __forceinline__ uint16_t to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

}  // namespace museprep

// y     [rows][ldy] FP32: q (4,096 values), k (256), v (256), and the gate, which stays
// seqs  [n_seq] {first row, rows, position of the first row, not read}; table [n_seq][width]: a sequence's pages
// turn  float2 {cosine, sine} [2][1024][64]: positions 1024 i, then positions i. Null in a global layer
// q     [rows][32][128] BF16
// kv    [pages][2 heads][64 tokens][K 128 | V 128] BF16: this layer's pages
// A row that belongs to no sequence writes nothing. Grid: rows.
extern "C" __global__ void __launch_bounds__(museprep::THREADS)
muse_prep(const float* y, int ldy, const int4* seqs, int n_seq, const int* table, int width, const float2* turn, uint16_t* q, uint16_t* kv) {
    using namespace museprep;
    pdl_wait();
    pdl_launch_dependents();
    const int row = blockIdx.x, warp = threadIdx.x >> 5, t = threadIdx.x & 31;
    int seq = -1, pos = 0;
    for (int s = 0; s < n_seq; ++s) {
        const uint4 d = stream::ld_act_u4(seqs + s);
        if (row >= (int)d.x && row < (int)(d.x + d.y)) {
            seq = s;
            pos = (int)d.z + row - (int)d.x;
        }
    }
    if (seq < 0) return;
    const size_t page = stream::ld_act_u32(table + (size_t)seq * width + pos / PAGE);
    uint16_t* slot = kv + (page * NKV * PAGE + pos % PAGE) * (2 * HD);  // of head 0; head 1 is PAGE tokens further
    const float* in = y + (size_t)row * ldy;

    // The values 2t and 2t + 1 of a head turn by these.
    float co[2], si[2];
    if (turn) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 hi = __ldg(turn + (pos / HALF) * 64 + 2 * t + i), lo = __ldg(turn + (HALF + pos % HALF) * 64 + 2 * t + i);
            co[i] = __fmaf_rn(hi.x, lo.x, -__fmul_rn(hi.y, lo.y));
            si[i] = __fmaf_rn(hi.y, lo.x, __fmul_rn(hi.x, lo.y));
        }
    }

#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int head = warp + part * WARPS;
        float v[4];  // values 2t, 2t + 1, 2t + 64, 2t + 65
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __uint_as_float(stream::ld_act_u32(in + head * HD + 2 * t + (i & 1) + 64 * (i >> 1)));
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) s = __fmaf_rn(v[i], v[i], s);
#pragma unroll
        for (int o = 16; o; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
        float r = __uint_as_float(0x7fc00000u);  // as in norm.cu
        if (s <= 3.4028234663852886e38f) r = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, (float)HD), 1e-5f)));
        if (head < NQ) r = __fmul_rn(3.87f, r);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], r);
        if (turn)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float a = v[i], b = v[2 + i];
                v[i] = __fmaf_rn(a, co[i], -__fmul_rn(b, si[i]));
                v[2 + i] = __fmaf_rn(b, co[i], __fmul_rn(a, si[i]));
            }
        uint16_t* out = head < NQ ? q + ((size_t)row * NQ + head) * HD : slot + (size_t)(head - NQ) * PAGE * (2 * HD);
#pragma unroll
        for (int i = 0; i < 2; ++i)
            *reinterpret_cast<uint32_t*>(out + 2 * t + 64 * i) = to_bf16(v[2 * i]) | (uint32_t)to_bf16(v[2 * i + 1]) << 16;
    }

    // The values: warps 0 to 3, 64 of a head's 128 each.
    if (warp < 2 * NKV) {
        const int head = warp >> 1, d = (warp & 1) * 64 + 2 * t;
        const float* vin = in + (NQ + NKV + head) * HD + d;
        const float a = __uint_as_float(stream::ld_act_u32(vin)), b = __uint_as_float(stream::ld_act_u32(vin + 1));
        *reinterpret_cast<uint32_t*>(slot + (size_t)head * PAGE * (2 * HD) + HD + d) = to_bf16(a) | (uint32_t)to_bf16(b) << 16;
    }
}
