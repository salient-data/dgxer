// Kernel gdn_chunk_fwd (kernels/gdn_chunk.cu).
// Chunked Gated DeltaNet prefill (kernel family gdn_chunk_).
//
// The same recurrence as gdn_step (gdn.cu), for one sequence's T prompt rows,
// in the chunked WY form of the gated delta rule (WY representation of the
// per-chunk Householder products), chunk C = 64, state in FP32:
//
//   per chunk, G_i = cumsum of g from the chunk start, Gam_i = exp(G_i):
//   A[i][j] = beta_i (k_i . k_j) exp(G_i - G_j)   (j < i)
//   T       = (I + A)^-1
//   w       = T (beta Gam k),  u = T (beta v)
//   D       = u - w S^T                            (the delta-rule updates)
//   o_i     = Gam_i S q_i + sum_{j <= i} exp(G_i - G_j) (q_i . k_j) D_j
//   S      <- Gam_n S + sum_j exp(G_n - G_j) D_j k_j^T
//
// One kernel, gdn_chunk_fwd: grid 48 (one CTA per value head, clusters of the
// 3 heads that share a key head), 256 threads, chunks in sequence. Per chunk:
//   1. conv + SiLU of the chunk's q, k, v channels (the raw window of the last
//      3 inputs lives in registers across chunks), gates, l2 scales, G;
//   2. K K^T and Q K^T on tensor cores (FP16 operands, FP32 accumulate), with
//      the l2 scales and decays applied in FP32 to give A and the masked
//      attention matrix;
//   3. T = (I + A)^-1 in FP32 by 16 x 16 blocks;
//   4. w = T diag(beta Gam kscale) K, u = T diag(beta) V on tensor cores;
//   5. per warp, 16 of the 128 value rows of S (FP32, in registers):
//      D^T = u^T - S w^T, o^T = S Q^T diag(Gam qscale) + D^T att^T,
//      S = Gam_n S + D^T diag(kscale exp(G_n - G)) K, with S and D^T reused
//      from the accumulators as A operands;
//   6. bf16(o), the gated RMS norm with z, and the core output rows.
// The q and k operands are the BF16 conv outputs (exact in FP16) with FP32 l2
// scales applied after the products, as the decode step normalises in FP32.
// SiLU, the output gate and the decays use __expf / __fdividef (gdn_step: expf
// and IEEE division), which moves an occasional BF16 output by one step.
//
// After the last chunk the CTA writes its slice of the state slot and the conv
// window (v channels; q/k channels by the first head of each cluster, after a
// cluster barrier that follows every CTA's read of the old window). State
// snapshots go out at every row count r with (pos0 + r) % snap_every == 0.
//
// Reads of the previous kernel's outputs come after pdl_wait() via ld_act_*.
// Test fixture: see crates/TEST-FIXTURES.md.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"
#include "stream.cuh"
#include "shapes.cuh"

namespace gdn_chunk {
using stream::ld_act_bf16;
using stream::ld_act_u32;

constexpr int NK = dgx_shape::NK, NV = dgx_shape::NV, D = dgx_shape::GDN_DIM;
constexpr int QKV = 2 * NK * D + NV * D;  // 10240 conv channels
constexpr int Z_OFF = QKV, A_OFF = Z_OFF + NV * D, B_OFF = A_OFF + NV;
constexpr int C = 64;                     // chunk
constexpr int THREADS = 256;
constexpr int LD = D + 8;                 // f16 row stride of the [C][D] operands (272 bytes)
constexpr int LDA = C + 1;                // f32 row stride of A / T
constexpr int LDT = C + 8;                // f16 row stride of the attention matrix

// Dynamic shared memory.
constexpr int SM_Q = 0;                           // f16 [C][LD] q conv outputs
constexpr int SM_K = SM_Q + C * LD * 2;           // f16 [C][LD] k conv outputs
constexpr int SM_V = SM_K + C * LD * 2;           // f16 [C][LD] v conv outputs, then u
constexpr int SM_R1 = SM_V + C * LD * 2;          // f32 [C][LDA] A then T; then f16 [C][LD] w; then bf16 o [i][v]
constexpr int SM_TMP = SM_R1 + C * LD * 2;        // f32 [4][16][16] diagonal inverses, [3][16][16] partial sums
constexpr int SM_ATT = SM_TMP + 7 * 256 * 4;      // f16 [C][LDT] masked q.k decay
constexpr int SM_SC = SM_ATT + C * LDT * 2;       // f32 [7][C]: G, Gam, qscale, kscale, beta, g, S-update weight
constexpr int SM_RSQ = SM_SC + 7 * C * 4;         // f32 [8][C] per-warp sums of o^2
constexpr int SMEM = SM_RSQ + 8 * C * 4;          // 89,856 bytes
static_assert(SMEM == 89856, "GDN_CHUNK_SMEM in crates/kernels/src/lib.rs");
static_assert(C * LDA * 4 <= C * LD * 2, "A / T fit region R1");

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) x += __shfl_xor_sync(0xffffffffu, x, m);
    return x;
}

__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t lds32(const void* p) { return *reinterpret_cast<const uint32_t*>(p); }

// d += a (16 x 16, row) * b (16 x 8, col), FP16 in, FP32 accumulate.
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// B fragment (16 x 8) of a row-major [k][n] f16 matrix: rows k0.., columns n0.. (row stride ld halves).
__device__ __forceinline__ void ldsm_b_trans(uint32_t& b0, uint32_t& b1, const __half* base, int ld, int k0, int n0, int lane) {
    const __half* p = base + (k0 + (lane & 15)) * ld + n0;
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(a));
}

__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

__device__ __forceinline__ void unpack_bf2(uint32_t p, float& lo, float& hi) {
    lo = __uint_as_float(p << 16);
    hi = __uint_as_float(p & 0xffff0000u);
}

}  // namespace gdn_chunk

// proj:    [T][proj_stride] bf16, columns as gdn_step (x | z | a | b).
// conv:    [3][10240] bf16, the sequence's conv window (oldest first): read, then replaced.
// state:   [48][128 (v)][128 (k)] bf16, the sequence's state slot: read, then replaced.
// conv_w:  [10240][4] bf16.  A_log, dt_bias: [48] bf16.  norm_w: [128] bf16.
// core:    [T][48][128] bf16 = bf16(rmsnorm(bf16(o)) * norm_w * sigmoid(z)).
// Snapshots (snap_every > 0, a multiple of 64; pos0, the position of row 0, a multiple of 64):
// at the k-th row count r > 0 with (pos0 + r) % snap_every == 0, with slot = snap_slot[k]
// (-1: skip), the state goes to snaps + slot * snap_stride ([48][128][128] bf16) and the
// conv window (the 3 raw inputs before the boundary) to snap_conv + slot * conv_stride
// ([3][10240] bf16). At every boundary (slot -1 included) the running state is then rounded
// to BF16. Unused (not read) when snap_every == 0.
// Grid 48 x 256 threads, cluster (3, 1, 1), SMEM bytes of dynamic shared memory.
extern "C" __global__ void __cluster_dims__(dgx_shape::GDN_RATIO, 1, 1) __launch_bounds__(256, 1)
gdn_chunk_fwd(const __nv_bfloat16* proj, int proj_stride, int T, __nv_bfloat16* conv, const __nv_bfloat16* conv_w,
              const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_w,
              __nv_bfloat16* state, __nv_bfloat16* core, __nv_bfloat16* snaps, int pos0, int snap_every,
              const int* snap_slot, long long snap_stride, __nv_bfloat16* snap_conv, long long conv_stride) {
    using namespace gdn_chunk;
    extern __shared__ __align__(16) unsigned char smem[];
    __half* Qs = reinterpret_cast<__half*>(smem + SM_Q);
    __half* Ks = reinterpret_cast<__half*>(smem + SM_K);
    __half* Vs = reinterpret_cast<__half*>(smem + SM_V);                 // later u
    float* Af = reinterpret_cast<float*>(smem + SM_R1);                   // A, then T in place
    __half* Ws = reinterpret_cast<__half*>(smem + SM_R1);                 // later w
    __nv_bfloat16* Os = reinterpret_cast<__nv_bfloat16*>(smem + SM_R1);   // later bf16(o) [i][v]
    float* tdiag = reinterpret_cast<float*>(smem + SM_TMP);               // [4][16][16]
    float* tpart = tdiag + 4 * 256;                                       // [3][16][16]
    __half* ATT = reinterpret_cast<__half*>(smem + SM_ATT);
    float* Gs = reinterpret_cast<float*>(smem + SM_SC);
    float* Gam = Gs + C;
    float* qsc = Gam + C;
    float* ksc = qsc + C;
    float* beta = ksc + C;
    float* gs = beta + C;
    float* ewt = gs + C;
    float* rsq = reinterpret_cast<float*>(smem + SM_RSQ);

    const int hv = blockIdx.x, kh = hv / dgx_shape::GDN_RATIO, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int g8 = lane >> 2, c2 = (lane & 3) * 2;  // mma fragment row and column pair
    const int v0 = warp * 16;                       // this warp's value rows of S
    const float a_log = __bfloat162float(A_log[hv]), dtb = __bfloat162float(dt_bias[hv]);

    // Conv threads: 192 threads x 2 channels of the 384 (q | k | v of this head).
    const bool conv_thread = tid < 192;
    const int lc = tid * 2;
    const int grp = lc / D, ld0 = lc % D;  // 0 q, 1 k, 2 v; column within
    const int gch = grp == 0 ? kh * D + ld0 : grp == 1 ? NK * D + kh * D + ld0 : 2 * NK * D + hv * D + ld0;
    __half* ydst = grp == 0 ? Qs : grp == 1 ? Ks : Vs;
    float cw[2][4] = {};
    if (conv_thread)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int t = 0; t < 4; ++t) cw[e][t] = __bfloat162float(conv_w[(gch + e) * 4 + t]);

    pdl_wait();
    pdl_launch_dependents();
    // Raw window (3 previous inputs, oldest first) in registers.
    float win[3][2] = {};
    if (conv_thread)
#pragma unroll
        for (int t = 0; t < 3; ++t) unpack_bf2(ld_act_u32(conv + (size_t)t * QKV + gch), win[t][0], win[t][1]);
    // The state slice: S[v0 + g8 (+8)][nt * 8 + c2 (+1)] in s[nt][0..3].
    float s[16][4];
    {
        const __nv_bfloat16* st = state + (size_t)hv * D * D;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            unpack_bf2(ld_act_u32(st + (size_t)(v0 + g8) * D + nt * 8 + c2), s[nt][0], s[nt][1]);
            unpack_bf2(ld_act_u32(st + (size_t)(v0 + g8 + 8) * D + nt * 8 + c2), s[nt][2], s[nt][3]);
        }
    }
    // Every CTA of the cluster has read the old conv window before anyone replaces it.
    cluster_sync();

    int snap = 0;
    for (int r0 = 0; r0 < T; r0 += C) {
        const int n = min(C, T - r0);
        // ---- 1. conv, gates ----
        if (conv_thread) {
            // Rows in batches of 8: all loads first, so their latencies overlap.
#pragma unroll 1
            for (int rb = 0; rb < C; rb += 8) {
                uint32_t xr[8];
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    xr[k] = rb + k < n ? ld_act_u32(proj + (size_t)(r0 + rb + k) * proj_stride + gch) : 0u;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int r = rb + k;
                    float y0 = 0.f, y1 = 0.f;
                    if (r < n) {
                        float x0, x1;
                        unpack_bf2(xr[k], x0, x1);
                        const float a0 = win[0][0] * cw[0][0] + win[1][0] * cw[0][1] + win[2][0] * cw[0][2] + x0 * cw[0][3];
                        const float a1 = win[0][1] * cw[1][0] + win[1][1] * cw[1][1] + win[2][1] * cw[1][2] + x1 * cw[1][3];
                        y0 = __bfloat162float(__float2bfloat16(__fdividef(a0, 1.f + __expf(-a0))));
                        y1 = __bfloat162float(__float2bfloat16(__fdividef(a1, 1.f + __expf(-a1))));
                        win[0][0] = win[1][0]; win[1][0] = win[2][0]; win[2][0] = x0;
                        win[0][1] = win[1][1]; win[1][1] = win[2][1]; win[2][1] = x1;
                    }
                    *reinterpret_cast<__half2*>(ydst + r * LD + ld0) = __floats2half2_rn(y0, y1);
                }
            }
        } else {
            const int r = tid - 192;  // 64 threads, one row each
            float g = 0.f, b = 0.f;
            if (r < n) {
                const __nv_bfloat16* pr = proj + (size_t)(r0 + r) * proj_stride;
                const float a = ld_act_bf16(pr + A_OFF + hv), bb = ld_act_bf16(pr + B_OFF + hv);
                const float xg = a + dtb;
                g = -expf(a_log) * (xg <= 20.f ? log1pf(expf(xg)) : xg);
                b = 1.f / (1.f + expf(-bb));
            }
            gs[r] = g;
            beta[r] = b;
        }
        __syncthreads();
        // l2 scales (warp per row) and the cumulative decay (warp 0).
        for (int r = warp; r < C; r += 8) {
            float sq = 0.f, sk = 0.f;
#pragma unroll
            for (int d = lane; d < D; d += 32) {
                const float q = __half2float(Qs[r * LD + d]), k = __half2float(Ks[r * LD + d]);
                sq += q * q;
                sk += k * k;
            }
            sq = warp_sum(sq);
            sk = warp_sum(sk);
            if (lane == 0) {
                qsc[r] = r < n ? rsqrtf(sq + 1e-6f) * 0.08838834764831845f : 0.f;  // 128^-0.5
                ksc[r] = r < n ? rsqrtf(sk + 1e-6f) : 0.f;
            }
        }
        if (warp == 0) {
            float a = gs[lane], b = gs[lane + 32];
#pragma unroll
            for (int m = 1; m < 32; m <<= 1) {
                const float ta = __shfl_up_sync(0xffffffffu, a, m), tb = __shfl_up_sync(0xffffffffu, b, m);
                if (lane >= m) a += ta, b += tb;
            }
            b += __shfl_sync(0xffffffffu, a, 31);
            Gs[lane] = a;
            Gs[lane + 32] = b;
            Gam[lane] = expf(a);
            Gam[lane + 32] = expf(b);
        }
        __syncthreads();
        // Prefetch the next chunk's inputs into L2 while this chunk computes: per row, the
        // 128-byte lines of this head's q, k, v, z channels and its a, b gates.
        if (r0 + C < T) {
            const int n2 = min(C, T - r0 - C);
            for (int e = tid; e < n2 * 10; e += THREADS) {
                const int r = e / 10, l = e % 10;
                const int col = l < 2 ? kh * D + l * 64 : l < 4 ? NK * D + kh * D + (l - 2) * 64
                              : l < 6 ? 2 * NK * D + hv * D + (l - 4) * 64 : l < 8 ? Z_OFF + hv * D + (l - 6) * 64
                              : l == 8 ? A_OFF + hv : B_OFF + hv;
                prefetch_l2(proj + (size_t)(r0 + C + r) * proj_stride + col);
            }
        }
        // ---- 2. A = beta_i ks_i ks_j e^(G_i - G_j) K K^T (j < i); att = qs_i ks_j e^(G_i - G_j) Q K^T (j <= i) ----
        {
            const int mt = warp & 3;
            const bool is_att = warp >= 4;
            const __half* Am = is_att ? Qs : Ks;
            float acc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t a[4];
                const __half* ar = Am + (mt * 16 + g8) * LD + kk * 16 + c2;
                a[0] = lds32(ar);
                a[1] = lds32(ar + 8 * LD);
                a[2] = lds32(ar + 8);
                a[3] = lds32(ar + 8 * LD + 8);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt > 2 * mt + 1) continue;  // above the diagonal block: zero
                    const __half* br = Ks + (nt * 8 + g8) * LD + kk * 16 + c2;
                    mma(acc[nt], a, lds32(br), lds32(br + 8));
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = mt * 16 + g8 + (e >> 1) * 8, j = nt * 8 + c2 + (e & 1);
                    float v = 0.f;
                    if (is_att) {
                        if (j <= i && i < n) v = acc[nt][e] * qsc[i] * ksc[j] * __expf(Gs[i] - Gs[j]);
                        ATT[i * LDT + j] = __float2half_rn(v);
                    } else {
                        if (j < i && i < n) v = acc[nt][e] * beta[i] * ksc[i] * ksc[j] * __expf(Gs[i] - Gs[j]);
                        Af[i * LDA + j] = v;
                    }
                }
        }
        __syncthreads();
        // ---- 3. T = (I + A)^-1, in place, by 16 x 16 blocks ----
        if (tid < 64) {  // diagonal blocks: thread = (block, column), forward substitution
            const int b = tid / 16, j = tid % 16;
            float x[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float v = i == j ? 1.f : 0.f;
#pragma unroll
                for (int m = 0; m < 16; ++m)
                    if (m >= j && m < i) v -= Af[(b * 16 + i) * LDA + b * 16 + m] * x[m];
                x[i] = i >= j ? v : 0.f;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) tdiag[b * 256 + i * 16 + j] = x[i];
        }
        __syncthreads();
        for (int e = tid; e < 4 * 256; e += THREADS) {  // diagonal blocks of T into place
            const int b = e / 256, i = (e / 16) % 16, j = e % 16;
            Af[(b * 16 + i) * LDA + b * 16 + j] = tdiag[e];
        }
        for (int bi = 1; bi < 4; ++bi) {
            __syncthreads();
            // X[bj] = sum_{m = 16 bj}^{16 bi - 1} A[bi][m] T[m][bj], for bj < bi (rows < 16 bi of T are final).
            for (int e = tid; e < bi * 256; e += THREADS) {
                const int bj = e / 256, i = (e / 16) % 16, j = e % 16;
                float v = 0.f;
                for (int m = bj * 16; m < bi * 16; ++m) v += Af[(bi * 16 + i) * LDA + m] * Af[m * LDA + bj * 16 + j];
                tpart[e] = v;
            }
            __syncthreads();
            // T[bi][bj] = -T[bi][bi] X[bj].
            for (int e = tid; e < bi * 256; e += THREADS) {
                const int bj = e / 256, i = (e / 16) % 16, j = e % 16;
                float v = 0.f;
#pragma unroll
                for (int m = 0; m < 16; ++m) v -= tdiag[bi * 256 + i * 16 + m] * tpart[bj * 256 + m * 16 + j];
                Af[(bi * 16 + i) * LDA + bj * 16 + j] = v;
            }
        }
        __syncthreads();
        // ---- 4. w = T diag(beta Gam ks) K, u = T diag(beta) V ----
        {
            const int mt = warp & 3, n0 = (warp >> 2) * 8;  // 16 rows x 8 of the 16 column tiles
            float aw[8][4], au[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) aw[nt][e] = au[nt][e] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t a_w[4], a_u[4];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int i = mt * 16 + g8 + (h & 1) * 8, j = kk * 16 + c2 + (h >> 1) * 8;
                    const float t0 = Af[i * LDA + j], t1 = Af[i * LDA + j + 1];
                    a_u[h] = pack_h2(t0 * beta[j], t1 * beta[j + 1]);
                    a_w[h] = pack_h2(t0 * beta[j] * Gam[j] * ksc[j], t1 * beta[j + 1] * Gam[j + 1] * ksc[j + 1]);
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    ldsm_b_trans(b0, b1, Ks, LD, kk * 16, (n0 + nt) * 8, lane);
                    mma(aw[nt], a_w, b0, b1);
                    ldsm_b_trans(b0, b1, Vs, LD, kk * 16, (n0 + nt) * 8, lane);
                    mma(au[nt], a_u, b0, b1);
                }
            }
            __syncthreads();  // every read of T and V is done
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int i = mt * 16 + g8, d = (n0 + nt) * 8 + c2;
                *reinterpret_cast<__half2*>(Ws + i * LD + d) = __floats2half2_rn(aw[nt][0], aw[nt][1]);
                *reinterpret_cast<__half2*>(Ws + (i + 8) * LD + d) = __floats2half2_rn(aw[nt][2], aw[nt][3]);
                *reinterpret_cast<__half2*>(Vs + i * LD + d) = __floats2half2_rn(au[nt][0], au[nt][1]);
                *reinterpret_cast<__half2*>(Vs + (i + 8) * LD + d) = __floats2half2_rn(au[nt][2], au[nt][3]);
            }
        }
        if (tid < C) ewt[tid] = tid < n ? ksc[tid] * expf(Gs[n - 1] - Gs[tid]) : 0.f;
        __syncthreads();
        // ---- 5. this warp's 16 value rows ----
        uint32_t sa[8][4];  // S as A fragments (rows v, K = k)
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            sa[kk][0] = pack_h2(s[2 * kk][0], s[2 * kk][1]);
            sa[kk][1] = pack_h2(s[2 * kk][2], s[2 * kk][3]);
            sa[kk][2] = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            sa[kk][3] = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
        }
        float dt[8][4], o[8][4];  // D^T and o^T: rows v, columns i
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) dt[nt][e] = o[nt][e] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const __half* wr = Ws + (nt * 8 + g8) * LD + kk * 16 + c2;
                mma(dt[nt], sa[kk], lds32(wr), lds32(wr + 8));
                const __half* qr = Qs + (nt * 8 + g8) * LD + kk * 16 + c2;
                mma(o[nt], sa[kk], lds32(qr), lds32(qr + 8));
            }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int v = v0 + g8 + (e >> 1) * 8, i = nt * 8 + c2 + (e & 1);
                dt[nt][e] = __half2float(Vs[i * LD + v]) - dt[nt][e];  // D^T = u^T - S w^T
                o[nt][e] *= Gam[i] * qsc[i];
            }
        // o^T += D^T att^T;  S = Gam_n S + D^T diag(ewt) K.
        const float gam_n = Gam[n - 1];
#pragma unroll
        for (int nt = 0; nt < 16; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[nt][e] *= gam_n;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t da[4], de[4];
            const int j0 = kk * 16 + c2, j1 = j0 + 8;
            da[0] = pack_h2(dt[2 * kk][0], dt[2 * kk][1]);
            da[1] = pack_h2(dt[2 * kk][2], dt[2 * kk][3]);
            da[2] = pack_h2(dt[2 * kk + 1][0], dt[2 * kk + 1][1]);
            da[3] = pack_h2(dt[2 * kk + 1][2], dt[2 * kk + 1][3]);
            de[0] = pack_h2(dt[2 * kk][0] * ewt[j0], dt[2 * kk][1] * ewt[j0 + 1]);
            de[1] = pack_h2(dt[2 * kk][2] * ewt[j0], dt[2 * kk][3] * ewt[j0 + 1]);
            de[2] = pack_h2(dt[2 * kk + 1][0] * ewt[j1], dt[2 * kk + 1][1] * ewt[j1 + 1]);
            de[3] = pack_h2(dt[2 * kk + 1][2] * ewt[j1], dt[2 * kk + 1][3] * ewt[j1 + 1]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const __half* ar = ATT + (nt * 8 + g8) * LDT + kk * 16 + c2;
                mma(o[nt], da, lds32(ar), lds32(ar + 8));
            }
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                uint32_t b0, b1;
                ldsm_b_trans(b0, b1, Ks, LD, kk * 16, nt * 8, lane);
                mma(s[nt], de, b0, b1);
            }
        }
        __syncthreads();  // every read of w (region R1) is done
        // ---- 6. bf16(o) staged as [i][v], per-row sums of squares ----
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {  // column i = nt * 8 + c2 + h
                const __nv_bfloat16 lo = __float2bfloat16(o[nt][h]), hi = __float2bfloat16(o[nt][2 + h]);
                const int i = nt * 8 + c2 + h;
                Os[i * LD + v0 + g8] = lo;
                Os[i * LD + v0 + g8 + 8] = hi;
                const float fl = __bfloat162float(lo), fh = __bfloat162float(hi);
                float x = fl * fl + fh * fh;
                x += __shfl_xor_sync(0xffffffffu, x, 4);
                x += __shfl_xor_sync(0xffffffffu, x, 8);
                x += __shfl_xor_sync(0xffffffffu, x, 16);
                if (g8 == 0) rsq[warp * C + i] = x;
            }
        __syncthreads();
        {
            // n rows x 64 column pairs over 256 threads: 16 per thread, in two rounds of 8
            // with the z loads of a round first.
            constexpr int PER = C * (D / 2) / THREADS, HALF = PER / 2;
#pragma unroll 1
            for (int k0 = 0; k0 < PER; k0 += HALF) {
                uint32_t zr[HALF];
#pragma unroll
                for (int k = 0; k < HALF; ++k) {
                    const int e = tid + (k0 + k) * THREADS, i = e / (D / 2), d = (e % (D / 2)) * 2;
                    zr[k] = i < n ? ld_act_u32(proj + (size_t)(r0 + i) * proj_stride + Z_OFF + hv * D + d) : 0u;
                }
#pragma unroll
                for (int k = 0; k < HALF; ++k) {
                    const int e = tid + (k0 + k) * THREADS, i = e / (D / 2), d = (e % (D / 2)) * 2;
                    if (i >= n) continue;
                    float ss = 0.f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) ss += rsq[w * C + i];
                    const float rr = rsqrtf(ss / D + 1e-6f);
                    float z0, z1;
                    unpack_bf2(zr[k], z0, z1);
                    const float o0 = __bfloat162float(Os[i * LD + d]), o1 = __bfloat162float(Os[i * LD + d + 1]);
                    const float c0 = __fdividef(o0 * rr * __bfloat162float(norm_w[d]), 1.f + __expf(-z0));
                    const float c1 = __fdividef(o1 * rr * __bfloat162float(norm_w[d + 1]), 1.f + __expf(-z1));
                    *reinterpret_cast<__nv_bfloat162*>(core + ((size_t)(r0 + i) * NV + hv) * D + d) = __floats2bfloat162_rn(c0, c1);
                }
            }
        }
        if (snap_every > 0 && (pos0 + r0 + n) % snap_every == 0) {
            const int slot = *(volatile const int*)(snap_slot + snap);
            if (slot >= 0) {
                __nv_bfloat16* sp = snaps + (size_t)slot * snap_stride + (size_t)hv * D * D;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    *reinterpret_cast<__nv_bfloat162*>(sp + (size_t)(v0 + g8) * D + nt * 8 + c2) = __floats2bfloat162_rn(s[nt][0], s[nt][1]);
                    *reinterpret_cast<__nv_bfloat162*>(sp + (size_t)(v0 + g8 + 8) * D + nt * 8 + c2) = __floats2bfloat162_rn(s[nt][2], s[nt][3]);
                }
                // The conv window: v channels by every head, q and k by the key head's first.
                if (conv_thread && (grp == 2 || hv % dgx_shape::GDN_RATIO == 0)) {
                    __nv_bfloat16* cp = snap_conv + (size_t)slot * conv_stride;
#pragma unroll
                    for (int t = 0; t < 3; ++t)
                        *reinterpret_cast<__nv_bfloat162*>(cp + (size_t)t * QKV + gch) = __floats2bfloat162_rn(win[t][0], win[t][1]);
                }
            }
            // Round the running state to BF16 at every boundary (slot -1 too), as a snapshot
            // and a pass end store it: a pass resumed from a snapshot then continues from
            // exactly the state the uninterrupted pass carries on with.
#pragma unroll
            for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) s[nt][e] = __bfloat162float(__float2bfloat16_rn(s[nt][e]));
            ++snap;
        }
        __syncthreads();  // the next chunk overwrites Q, K, V and R1
    }
    {
        __nv_bfloat16* st = state + (size_t)hv * D * D;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(st + (size_t)(v0 + g8) * D + nt * 8 + c2) = __floats2bfloat162_rn(s[nt][0], s[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(st + (size_t)(v0 + g8 + 8) * D + nt * 8 + c2) = __floats2bfloat162_rn(s[nt][2], s[nt][3]);
        }
    }
    // The new conv window: v channels by every head, q and k channels by the first head of the key head.
    if (conv_thread && (grp == 2 || hv % dgx_shape::GDN_RATIO == 0))
#pragma unroll
        for (int t = 0; t < 3; ++t)
            *reinterpret_cast<__nv_bfloat162*>(conv + (size_t)t * QKV + gch) = __floats2bfloat162_rn(win[t][0], win[t][1]);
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
