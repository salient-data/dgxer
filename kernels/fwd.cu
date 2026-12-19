// Glue kernels of the forward pass (family prefix `fwd_`): the token
// embedding into the 4-stream residual, and the hyper-connection combine of a
// block output that is not combined by its producer (the MoE output).
//
//   fwd_embed    X[m][s*2560 + d] = embed[token[m]][d] for the 4 streams s
//                (one embedding row copied into each of the 4 streams)
//   fwd_combine  X[m][s*2560 + n] = bf16(X + bf16(y[m][n]) * 2 sigmoid(inj[m][s] / 4))
//                (the MoE output y is a BF16 tensor in the model's definition,
//                so its FP32 sum is rounded to BF16 before the combine)
//
// Both read only the previous kernel's outputs after griddepcontrol.wait.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "common.cuh"
#include "shapes.cuh"

namespace fwd {
constexpr int HC = dgx_shape::HC, HS = dgx_shape::HIDDEN;
constexpr int EMBED_THREADS = HS / 8;  // 16 bytes per thread
}

// tokens [rows] int32, embed [vocab][HS] bf16, X [rows][ldX] bf16. Grid (rows, 4) x HS/8: each thread 16 bytes.
extern "C" __global__ void __launch_bounds__(fwd::EMBED_THREADS)
fwd_embed(const int* tokens, const __nv_bfloat16* embed, __nv_bfloat16* X, int ldX) {
    using namespace fwd;
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.x, s = blockIdx.y, c = threadIdx.x;  // 320 x 8 bf16 = 2560
    const int tok = *(volatile const int*)(tokens + m);
    const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)tok * HS)[c];
    reinterpret_cast<uint4*>(X + (size_t)m * ldX + s * HS)[c] = v;
}

// X [rows][ldX] bf16, y [rows][2560] f32, inj [rows][ldinj] bf16 (4 used). Grid (rows, 10) x 256.
extern "C" __global__ void __launch_bounds__(256)
fwd_combine(__nv_bfloat16* X, int ldX, const float* y, const __nv_bfloat16* inj, int ldinj) {
    using namespace fwd;
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.x, n = blockIdx.y * 256 + threadIdx.x;
    const float v = __bfloat162float(__float2bfloat16(*(volatile const float*)(y + (size_t)m * HS + n)));
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const float l = __bfloat162float(*(volatile const __nv_bfloat16*)(inj + (size_t)m * ldinj + s));
        const float g = 2.f / (1.f + __expf(-l * 0.25f));
        __nv_bfloat16* p = X + (size_t)m * ldX + s * HS + n;
        *p = __float2bfloat16(__bfloat162float(*p) + v * g);
    }
}

// Debug (speculation tests): the QSA sequence descriptors {row_start, n_rows, pos0, ring}
// expanded to one descriptor per row, {r, 1, pos0 + r - row_start, ring}, so attention
// can run one row per launch exactly as a one-row step does. out: [rows] int4.
// Grid 1 x 32.
extern "C" __global__ void __launch_bounds__(32)
fwd_qsa_rows(const int4* seqs, int n_seq, int4* out) {
    pdl_wait();
    pdl_launch_dependents();
    for (int s = 0; s < n_seq; ++s) {
        const volatile int* sd = reinterpret_cast<const volatile int*>(seqs + s);
        const int start = sd[0], n = sd[1], pos0 = sd[2], ring = sd[3];
        for (int r = threadIdx.x; r < n; r += 32) out[start + r] = make_int4(start + r, 1, pos0 + r, ring);
    }
}

// The QSA sequence descriptors {row_start, n_rows, pos0, ring} split for
// qsa_attend_*_p2 / _p4: sequence s becomes pieces P s .. P s + P - 1
// (P = `pieces`, 2 or 4) of at most 9 rows (qsa::ATT_ROWS). Up to 18 rows: the
// first n_rows - n_rows / 2 rows and the rest when n_rows > 9, else all rows,
// then empty pieces (so P = 4 splits these the same way as P = 2). Above 18 rows
// (P = 4, n_rows <= 36): four consecutive pieces of n_rows / 4 rows, the first
// n_rows % 4 of them one row more. out: [P n_seq] int4. Grid 1 x 32.
extern "C" __global__ void __launch_bounds__(32)
fwd_qsa_pieces(const int4* seqs, int n_seq, int pieces, int4* out) {
    pdl_wait();
    pdl_launch_dependents();
    for (int s = threadIdx.x; s < n_seq; s += 32) {
        const volatile int* sd = reinterpret_cast<const volatile int*>(seqs + s);
        const int start = sd[0], n = sd[1], pos0 = sd[2], ring = sd[3];
        int at = 0;
        for (int p = 0; p < pieces; ++p) {
            int m;
            if (n > 18) m = n / 4 + (p < n % 4);
            else if (p == 0) m = n > 9 ? n - n / 2 : n;
            else m = n - at;
            out[pieces * s + p] = make_int4(start + at, m, pos0 + at, ring);
            at += m;
        }
    }
}

// Picks the QSA attention path of a captured forward from the rows each
// sequence actually has this round (the speculative round writes the descriptors
// on the device): SWITCH value 1 (fwd_qsa_pieces and the _p2 / _p4 entry points)
// when some sequence has more than `max_rows` rows (qsa::ATT_ROWS), else 0 (the
// fused qsa_attend, one CTA group per sequence, no empty pieces). Both paths give
// the same output for sequences of at most max_rows rows. Grid 1 x 32.
extern "C" __global__ void __launch_bounds__(32)
fwd_qsa_choose(const int4* seqs, int n_seq, int max_rows, cudaGraphConditionalHandle h) {
    pdl_wait();
    pdl_launch_dependents();
    int most = 0;
    for (int s = threadIdx.x; s < n_seq; s += 32) most = max(most, reinterpret_cast<const volatile int*>(seqs + s)[1]);
    for (int o = 16; o > 0; o >>= 1) most = max(most, __shfl_xor_sync(0xffffffffu, most, o));
    if (threadIdx.x == 0) cudaGraphSetConditional(h, most > max_rows ? 1u : 0u);
}

// Prefix-cache snapshots of row-indexed state inside a prefill pass: for the k-th
// boundary row count r_k > 0 of the pass (pos0 + r_k a multiple of snap_every) with
// slot = snap_slot[k] >= 0, copies rows r_k - rows .. r_k - 1, columns col0 .. col0 + width
// of src [n][ld] to dst + slot * dst_stride as [rows][width]: row i of the copy in order
// (ring_mod == 0: the PLE history, oldest first), or at (pos0 + row) % ring_mod (the QSA
// indexer-key ring). Grid (boundaries in the pass, rows) x 128 threads; width % 8 == 0.
extern "C" __global__ void __launch_bounds__(128)
fwd_snap_rows(const __nv_bfloat16* src, int ld, int col0, int width, int pos0, int snap_every, const int* snap_slot,
              int rows, int ring_mod, __nv_bfloat16* dst, long long dst_stride) {
    pdl_wait();
    pdl_launch_dependents();
    const int k = blockIdx.x, i = blockIdx.y;
    const int slot = *(volatile const int*)(snap_slot + k);
    if (slot < 0) return;
    const int first = snap_every - pos0 % snap_every;  // first boundary row count > 0
    const int rk = (pos0 % snap_every == 0 ? snap_every : first) + k * snap_every;
    const int row = rk - rows + i;
    const int at = ring_mod ? (pos0 + row) % ring_mod : i;
    const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)row * ld + col0);
    uint4* d = reinterpret_cast<uint4*>(dst + (size_t)slot * dst_stride + (size_t)at * width);
    for (int c = threadIdx.x; c < width / 8; c += blockDim.x) {
        uint4 v;
        asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(s + c) : "memory");
        d[c] = v;
    }
}

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda_bf16.h>, <cuda_runtime.h>.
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
