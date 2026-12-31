// The matrix product of the picture encoders, and the small functions that their kernels share: one text for kernels/vision.cu (Qwen) and
// kernels/muse/vision.cu (Muse Glimmer). A file may define three macros before it includes this one. Without them the product is Qwen's.
//   VIT_GEMM            the kernel's name
//   VIT_GEMM_MORE       parameters behind `mode`, with the comma in front
//   VIT_GEMM_SUM(s, n)  what is rounded to BF16 for output n, from the sum s of the products
#pragma once
#include "common.cuh"
#include "stream.cuh"

#ifndef VIT_GEMM
#define VIT_GEMM vit_gemm
#define VIT_GEMM_MORE
#define VIT_GEMM_SUM(s, n) s + load_bf16(bias + n)
#endif

namespace vit {

using bf16 = __nv_bfloat16;

__device__ __forceinline__ unsigned shared_addr(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
// 16 bytes of global memory into shared memory; with bytes = 0, 16 zeros.
__device__ __forceinline__ void copy16(void* shared, const void* global, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared_addr(shared)), "l"(global), "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
// Waits for every committed copy group but the latest one, or for every group.
__device__ __forceinline__ void copy_wait_but_one() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
__device__ __forceinline__ void copy_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

__device__ __forceinline__ float widen(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ float load_bf16(const bf16* p) { return widen(stream::ld_act_u16(p)); }
// Two consecutive shared-memory halfwords as one mma register.
__device__ __forceinline__ uint32_t shared_pair(const uint16_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b);
}

// c += a b for one m16n8k16 tile, BF16 inputs, FP32 accumulation. With lane = 4 g + q:
//   a: rows g, g + 8 x inputs 2q, 2q + 1, then the same rows x inputs 2q + 8, 2q + 9
//   b: column g x inputs 2q, 2q + 1, then 2q + 8, 2q + 9
//   c: (g, 2q), (g, 2q + 1), (g + 8, 2q), (g + 8, 2q + 1)
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ---------------------------------------------------------------------------
// GEMM: one 128 x 64 output tile per CTA (8 warps of 32 x 32), K in steps of
// 32 through two shared-memory stages filled by cp.async. K % 8 == 0; rows,
// inputs and columns past the end are filled with zeros, so M and N are free.
// ---------------------------------------------------------------------------
constexpr int TILE_M = 128, TILE_N = 64, CHUNK = 32;
constexpr int PITCH = CHUNK + 8;  // halfwords; the padding keeps the fragment loads off shared-memory bank conflicts
constexpr int PLAIN = 0, ADD = 1, GELU_TANH = 2, GELU = 3;

// y[M][N] = epilogue(x[M][K] w[N][K]^T + bias[N]); with a factor the sum is multiplied by it before the bias. The sum over K is FP32, in input order. With h = bf16(sum + bias):
//   mode PLAIN      y = h
//   mode ADD        y = bf16(res + h)      (res [M][N]; res may be y)
//   mode GELU_TANH  y = bf16(gelu_tanh(h))
//   mode GELU       y = bf16(gelu(h))      (erf form)
// Grid (ceil(M / 128), ceil(N / 64)), 256 threads.
extern "C" __global__ void __launch_bounds__(256)
VIT_GEMM(const bf16* x, const bf16* w, const bf16* bias, const bf16* res, bf16* y, int M, int K, int N, int mode VIT_GEMM_MORE) {
    pdl_wait();
    __shared__ __align__(16) uint16_t sa[2][TILE_M][PITCH];
    __shared__ __align__(16) uint16_t sb[2][TILE_N][PITCH];
    const int m0 = blockIdx.x * TILE_M, n0 = blockIdx.y * TILE_N;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    constexpr int PARTS = CHUNK / 8;  // 16-byte pieces of one row of a chunk
    auto issue = [&](int c) {
        const int s = c & 1;
        for (int i = threadIdx.x; i < (TILE_M + TILE_N) * PARTS; i += 256) {
            const bool is_a = i < TILE_M * PARTS;
            const int j = is_a ? i : i - TILE_M * PARTS;
            const int r = j / PARTS, part = j % PARTS;
            const int row = (is_a ? m0 : n0) + r, rows = is_a ? M : N, k = c * CHUNK + 8 * part;
            const bool ok = row < rows && k < K;
            const bf16* src = (is_a ? x : w) + (ok ? (size_t)row * K + k : 0);
            uint16_t* dst = is_a ? &sa[s][r][8 * part] : &sb[s][r][8 * part];
            copy16(dst, src, ok ? 16 : 0);
        }
        copy_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 4; ni++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[mi][ni][e] = 0.f;

    const int chunks = (K + CHUNK - 1) / CHUNK;
    issue(0);
    for (int c = 0; c < chunks; c++) {
        if (c + 1 < chunks) {
            issue(c + 1);
            copy_wait_but_one();
        } else {
            copy_wait_all();
        }
        __syncthreads();
        const int s = c & 1;
#pragma unroll
        for (int step = 0; step < 2; step++) {
            const int k = 16 * step + 2 * q;
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int r = wm * 32 + mi * 16 + g;
                a[mi][0] = shared_pair(&sa[s][r][k]);
                a[mi][1] = shared_pair(&sa[s][r + 8][k]);
                a[mi][2] = shared_pair(&sa[s][r][k + 8]);
                a[mi][3] = shared_pair(&sa[s][r + 8][k + 8]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int n = wn * 32 + ni * 8 + g;
                b[ni][0] = shared_pair(&sb[s][n][k]);
                b[ni][1] = shared_pair(&sb[s][n][k + 8]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ni++)
#pragma unroll
                for (int mi = 0; mi < 2; mi++) mma(acc[mi][ni], a[mi], b[ni][0], b[ni][1]);
        }
        __syncthreads();  // every warp is done with this stage before the next copy into it
    }

#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 4; ni++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = m0 + wm * 32 + mi * 16 + g + 8 * (e >> 1);
                const int n = n0 + wn * 32 + ni * 8 + 2 * q + (e & 1);
                if (r >= M || n >= N) continue;
                const size_t at = (size_t)r * N + n;
                float v = __bfloat162float(__float2bfloat16_rn(VIT_GEMM_SUM(acc[mi][ni][e], n)));
                if (mode == ADD) {
                    v = load_bf16(res + at) + v;
                } else if (mode == GELU_TANH) {
                    v = 0.5f * v * (1.f + tanhf(0.79788456f * (v + 0.044715f * v * v * v)));
                } else if (mode == GELU) {
                    v = 0.5f * v * (1.f + erff(v * 0.70710678f));
                }
                y[at] = __float2bfloat16_rn(v);
            }
}

}  // namespace vit
