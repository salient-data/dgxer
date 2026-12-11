// PLE key/value projection for prefill (kernel family ple_pf_): ple_kv
// (kernels/ple.cu) for many rows. key[r] = e[r] @ key_proj^T (10240),
// value[r] = e[r] @ value_proj^T (2560), e = bf16(e8 * scale), BF16 out, FP32
// accumulate, key and value as one merged projection. The weights are ple_kv's tiled layout
// (dgx_ple::kv_weights::tile): per 16-row tile and 64-wide k-block, lane
// (g, t) holds row g at k = 16t .. 16t + 7 and 16t + 8 .. +15 (vectors j = 0,
// 1) and row g + 8 likewise (j = 2, 3). Those vectors are mma A fragments for
// the four k16 steps of the block, with step s using elements 2s, 2s + 1 of
// each vector; the activations (the B operand) are read with the same k order.
//
// ple_pf_kv: grid (ceil(rows / 256), 100) x 256 threads. A CTA computes 128
// outputs (8 tiles, a warp per tile) for 256 rows (32 n8 tiles), the k-blocks
// in sequence; the rows' e8 for the next k-block is loaded into registers
// while the current one multiplies. blockIdx.x (rows) is the innermost index, so CTAs
// that share a weight tile run together and share it through L2.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"
#include "stream.cuh"

namespace ple_pf {
using stream::ld_act_u4;
using stream::ld_act_u32;

constexpr int H = 2560, C = 4 * H;
constexpr int KB = H / 64;                  // 40 k-blocks
constexpr int ROWS = 256;                   // rows per CTA
constexpr int NT = ROWS / 8;                // n8 tiles per warp
constexpr int OUT_TILES = 8;                // 16-output tiles per CTA (one per warp)
constexpr int LDB = 64 + 2;                 // bf16 row stride of the staged block: 33 words, conflict-free
constexpr int SMEM = 2 * ROWS * LDB * 2;    // double-buffered staged k-block: 67,584 bytes
constexpr int LOADS = ROWS * 64 / 16 / 256; // 16-byte e8 pieces per thread per k-block (4)
static_assert(SMEM == 67584, "PLE_PF_KV_SMEM in crates/kernels/src/lib.rs");

__device__ __forceinline__ uint32_t fp8x2_dequant(uint32_t v16, float scale) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t)v16));
    const float2 f = __half22float2(*reinterpret_cast<__half2*>(&h2));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * scale, f.y * scale);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

}  // namespace ple_pf

// e8: [rows][2560] FP8 (ple_gather). w_tiled: ple_kv's tiled [key_proj; value_proj].
// key: [rows][10240], value: [rows][2560] bf16. Grid (ceil(rows / 256), 100) x 256,
// ple_pf::SMEM bytes of dynamic shared memory.
// NV: e8 holds NVFP4 tokens of ple_gather_nvfp4 ([rows][1536]) and scale is
// weight_scale_2; each 16-value piece is 8 code bytes and one scale byte.
template <bool NV>
__device__ __forceinline__ void pf_kv_body(const uint8_t* e8, float scale, int rows, const uint4* __restrict__ w_tiled,
                                           __nv_bfloat16* key, __nv_bfloat16* value) {
    using namespace ple_pf;
    extern __shared__ __align__(16) uint32_t bs[];  // [2][ROWS][LDB / 2] bf16 pairs
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.x * ROWS;
    const int tile = blockIdx.y * OUT_TILES + warp;  // 16 outputs: 16 tile .. +15 of [key; value]
    const uint4* wl = w_tiled + (size_t)tile * KB * 128 + lane;
    uint4 a_next[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) a_next[j] = ld_stream_u4(wl + 32 * j);
    pdl_wait();
    pdl_launch_dependents();
    // Thread's e8 pieces of a k-block: piece p = tid + 256 i -> row p / 4, 16 bytes at 16 (p % 4).
    auto load_e = [&](int kb, uint4 (&v)[LOADS]) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const int p = tid + 256 * i, r = p / 4;
            if constexpr (NV) {
                // x, y: the piece's 8 code bytes; z: its scale byte.
                v[i] = make_uint4(0, 0, 0, 0);
                if (r0 + r < rows) {
                    const int k0 = kb * 64 + (p % 4) * 16, h = k0 / 160, j = k0 - h * 160;
                    const uint8_t* row = e8 + (size_t)(r0 + r) * ple::NV_TOKEN + h * ple::NV_ROW;
                    const uint8_t* sp = row + 80 + j / 16;
                    const uint32_t sw = ld_act_u32(reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(sp) & ~uintptr_t(3)));
                    v[i] = make_uint4(ld_act_u32(row + j / 2), ld_act_u32(row + j / 2 + 4),
                                      (sw >> (8 * (reinterpret_cast<uintptr_t>(sp) & 3))) & 0xff, 0);
                }
            } else {
                v[i] = r0 + r < rows ? ld_act_u4(e8 + (size_t)(r0 + r) * H + kb * 64 + (p % 4) * 16) : make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto stage = [&](int buf, const uint4 (&v)[LOADS]) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const int p = tid + 256 * i, r = p / 4, k0 = (p % 4) * 16;
            uint32_t* d = bs + (buf * ROWS + r) * (LDB / 2) + k0 / 2;
            if constexpr (NV) {
                // Pair m (values 2m, 2m+1) is code byte m.
                const float sc = ple::e4m3f(v[i].z) * scale;
#pragma unroll
                for (int m = 0; m < 8; ++m) d[m] = ple::nvfp4x2_dequant(((m < 4 ? v[i].x : v[i].y) >> (8 * (m & 3))) & 0xff, sc);
            } else {
                const uint32_t w[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    d[2 * q] = fp8x2_dequant(w[q] & 0xffffu, scale);
                    d[2 * q + 1] = fp8x2_dequant(w[q] >> 16, scale);
                }
            }
        }
    };
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    uint4 ev[LOADS];
    load_e(0, ev);
    stage(0, ev);
    __syncthreads();
    for (int kb = 0; kb < KB; ++kb) {
        const int buf = kb & 1;
        uint4 a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = a_next[j];
        if (kb + 1 < KB) {
#pragma unroll
            for (int j = 0; j < 4; ++j) a_next[j] = ld_stream_u4(wl + (kb + 1) * 128 + 32 * j);
            load_e(kb + 1, ev);
        }
        const uint32_t* aw = reinterpret_cast<const uint32_t*>(a);  // a[j] word s = pair 2s, 2s + 1
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t af[4] = {aw[0 * 4 + s], aw[2 * 4 + s], aw[1 * 4 + s], aw[3 * 4 + s]};
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint32_t* br = bs + (buf * ROWS + nt * 8 + g) * (LDB / 2) + 8 * t + s;
                mma_bf16(acc[nt], af, br[0], br[4]);
            }
        }
        if (kb + 1 < KB) stage(buf ^ 1, ev);
        __syncthreads();
    }
    // acc[nt]: outputs 16 tile + g (+8), rows nt * 8 + 2t (+1).
    const int f0 = tile * 16;
    const bool is_key = f0 < C;
    __nv_bfloat16* out = is_key ? key : value;
    const int ld = is_key ? C : H, f = (is_key ? f0 : f0 - C) + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = r0 + nt * 8 + 2 * t + (e & 1);
            if (r < rows) out[(size_t)r * ld + f + (e >> 1) * 8] = __float2bfloat16(acc[nt][e]);
        }
}

extern "C" __global__ void __launch_bounds__(256, 1)
ple_pf_kv(const uint8_t* e8, float scale, int rows, const uint4* __restrict__ w_tiled, __nv_bfloat16* key,
          __nv_bfloat16* value) {
    pf_kv_body<false>(e8, scale, rows, w_tiled, key, value);
}

extern "C" __global__ void __launch_bounds__(256, 1)
ple_pf_kv_nvfp4(const uint8_t* e4, float scale2, int rows, const uint4* __restrict__ w_tiled, __nv_bfloat16* key,
                __nv_bfloat16* value) {
    pf_kv_body<true>(e4, scale2, rows, w_tiled, key, value);
}

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda_bf16.h>, <cuda_fp16.h>.
 * Salient Data licenses its contributions to dgxer under Apache License 2.0. NVIDIA retains its rights in
 * incorporated CUDA Toolkit material; THIRD_PARTY_NOTICES.md identifies that material and its terms. The
 * headers' license requires the following Disclaimer and U.S. Government End Users Notice in the user
 * documentation and in internal comments to the code. They are reproduced verbatim from the headers.
 *
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
 * SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE.  IT IS
 * PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
 * NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
 * DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
 * NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
 * SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
 * DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
 * ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THESE LICENSED DELIVERABLES.
 *
 * U.S. Government End Users.  These Licensed Deliverables are a
 * "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
 * 1995), consisting of "commercial computer software" and "commercial
 * computer software documentation" as such terms are used in 48
 * C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government
 * only as a commercial end item.  Consistent with 48 C.F.R.12.212 and
 * 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
 * U.S. Government End Users acquire the Licensed Deliverables with
 * only those rights set forth herein.
 */
