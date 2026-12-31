// Muse Glimmer's norms and token embedding, one block for each row.
//
//   muse_norm      x = bf16(RMS(h, 1e-5) * g)
//   muse_norm_add  h = bf16(h + RMS(a, 1e-8) * g),  then  x = bf16(RMS(h, 1e-5) * g2)
//   muse_embed     x = bf16(RMS(row of the token, 1e-5))
//
// RMS(v, e) = v / sqrt(mean(v * v) + e). Every step is one that IEEE 754 fixes and is written with an intrinsic that the
// compiler never fuses, so a CPU computes the same bits: tests/muse_norm.rs does, and compares all of them. A plain
// `a * b + c` has no place in this file.
//
// Order of the sum: thread t adds the squares of the values 16 t .. 16 t + 15 (fused, rising), then the lanes of a warp add
// up over the distances 16, 8, 4, 2, 1, then the 13 warps one after the other. A row depends on no other row.
#include "common.cuh"
#include "stream.cuh"
#include "nvfp4.cuh"

namespace musenorm {

constexpr int H = dgx_shape::HIDDEN, PER = 16, THREADS = H / PER, WARPS = THREADS / 32;
static_assert(H == 6656 && THREADS == 416 && WARPS * 32 == THREADS, "dgx_kernels::muse::NORM_THREADS mirrors it");
constexpr float EPS = 1e-5f, EPS_POST = 1e-8f;

__device__ __forceinline__ uint16_t to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float from_bf16(uint32_t bits) { return __uint_as_float(bits << 16); }

// This thread's 16 BF16 values of a row that another kernel wrote.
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

// 1 / sqrt(mean of squares + eps) for the row of which this thread holds v. A sum that is not finite gives NaN: 1 / infinity
// would turn such a row into zeros, and nobody would see it.
__device__ __forceinline__ float inverse(const float (&v)[PER], float eps, float* sm) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) s = __fmaf_rn(v[i], v[i], s);
#pragma unroll
    for (int o = 16; o; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = s;
    __syncthreads();
    s = sm[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) s = __fadd_rn(s, sm[w]);
    __syncthreads();  // sm may be written again
    if (!(s <= 3.4028234663852886e38f)) return __uint_as_float(0x7fc00000u);
    return __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, (float)H), eps)));
}

// The gain of place i: the stored w itself, or 1 + w.
__device__ __forceinline__ float gain(const uint16_t* w, int i, bool whole) {
    const float g = from_bf16(__ldg(w + threadIdx.x * PER + i));
    return whole ? g : __fadd_rn(1.f, g);
}

__device__ __forceinline__ void store(uint16_t* row, const uint16_t (&b)[PER]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint16_t* p = b + 8 * i;
        reinterpret_cast<uint4*>(row + threadIdx.x * PER)[i] =
            make_uint4(p[0] | (uint32_t)p[1] << 16, p[2] | (uint32_t)p[3] << 16, p[4] | (uint32_t)p[5] << 16, p[6] | (uint32_t)p[7] << 16);
    }
}

__device__ __forceinline__ void norm(const float (&v)[PER], const uint16_t* w, bool whole, uint16_t* x, float* sm) {
    const float r = inverse(v, EPS, sm);
    uint16_t b[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) b[i] = to_bf16(__fmul_rn(__fmul_rn(v[i], r), gain(w, i, whole)));
    store(x, b);
}

}  // namespace musenorm

// h [rows][ldh] BF16, w [H] BF16, x [rows][ldx] BF16. whole != 0: w is the gain itself (the final norm). Grid: rows.
// Rows start at multiples of 16 bytes.
extern "C" __global__ void __launch_bounds__(musenorm::THREADS)
muse_norm(const uint16_t* h, int ldh, const uint16_t* w, int whole, uint16_t* x, int ldx) {
    using namespace musenorm;
    __shared__ float sm[WARPS];
    pdl_wait();
    pdl_launch_dependents();
    float v[PER];
    load_bf16(v, h + (size_t)blockIdx.x * ldh);
    norm(v, w, whole != 0, x + (size_t)blockIdx.x * ldx, sm);
}

// a [rows][lda] FP32: the result of the attention's or the MLP's last product. h is read and written. w: the gain after that
// part, w2: the gain before the next one, with whole2 as in muse_norm. The second norm reads the rounded h. Grid: rows.
extern "C" __global__ void __launch_bounds__(musenorm::THREADS)
muse_norm_add(uint16_t* h, int ldh, const float* a, int lda, const uint16_t* w, const uint16_t* w2, int whole2, uint16_t* x, int ldx) {
    using namespace musenorm;
    __shared__ float sm[WARPS];
    pdl_wait();
    pdl_launch_dependents();
    const size_t m = blockIdx.x;
    float v[PER], u[PER];
#pragma unroll
    for (int i = 0; i < PER / 4; ++i) {
        const uint4 q = stream::ld_act_u4(a + m * lda + threadIdx.x * PER + 4 * i);
#pragma unroll
        for (int j = 0; j < 4; ++j) u[4 * i + j] = __uint_as_float(muse::part(q, j));
    }
    load_bf16(v, h + m * ldh);
    const float r = inverse(u, EPS_POST, sm);
    uint16_t b[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        b[i] = to_bf16(__fmaf_rn(__fmul_rn(u[i], r), gain(w, i, false), v[i]));
        v[i] = from_bf16(b[i]);
    }
    store(h + m * ldh, b);
    norm(v, w2, whole2 != 0, x + m * ldx, sm);
}

// tokens [rows], codes [vocab][H / 2] bytes and scales [vocab][H / 16] bytes as the checkpoint stores them: input c is the low
// half of byte c / 2 for an even c; one E4M3 byte for 16 inputs. x [rows][ldx] BF16. Grid: rows.
extern "C" __global__ void __launch_bounds__(musenorm::THREADS)
muse_embed(const int* tokens, const uint8_t* codes, const uint8_t* scales, float scale2, uint16_t* x, int ldx) {
    using namespace musenorm;
    __shared__ float sm[WARPS];
    pdl_wait();
    pdl_launch_dependents();
    const size_t token = stream::ld_act_u32(tokens + blockIdx.x);
    const uint2 c = __ldg(reinterpret_cast<const uint2*>(codes + token * (H / 2)) + threadIdx.x);
    const uint32_t s = __ldg(scales + token * (H / 16) + threadIdx.x);
    // E4M3 without its sign, which a scale never has.
    const uint32_t se = s >> 3 & 15, sf = s & 7;
    const float scale = se ? __uint_as_float(se + 120 << 23 | sf << 20) : (float)sf * 0.001953125f;
    float v[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const uint32_t code = (i < 8 ? c.x : c.y) >> 4 * (i & 7), e = code >> 1 & 3, f = code & 1;
        const float mag = e ? __uint_as_float(e + 126 << 23 | f << 22) : 0.5f * (float)f;
        v[i] = __fmul_rn(__fmul_rn(code & 8 ? -mag : mag, scale), scale2);  // the first product is exact
    }
    const float r = inverse(v, EPS, sm);
    uint16_t b[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) b[i] = to_bf16(__fmul_rn(v[i], r));
    store(x + (size_t)blockIdx.x * ldx, b);
}
