// Kernel gdn_step (kernels/gdn.cu).
// Gated DeltaNet recurrent step for decode and speculative verify rows.
//
// One launch runs one GDN layer for every sequence in the batch. Per value
// head hv (48) and sequence, one CTA holds the 128 x 128 state in registers
// (FP32), reads it once and writes it at most once. The three CTAs of value
// heads 3k..3k+2 share key head k and form a thread-block cluster, so the
// writer of the shared q/k channel state can wait until its two siblings have
// read the old state.
//
// Maths (the gated delta rule with sigmoid gating, per row):
//   x      = in_proj_qkv row (10240 = q 16x128 | k 16x128 | v 48x128)
//   y      = bf16(silu(sum_i w[c][i] * window[c][i]))   window = 3 previous x, then x
//   q, k   = l2norm(y_q), l2norm(y_k) (eps 1e-6 inside rsqrt); q *= 128^-0.5
//   g      = -exp(A_log) * softplus(a + dt_bias)  (threshold 20); beta = sigmoid(b)
//   H     *= exp(g);  v' = beta * (v - H k);  H += v' k^T;  o = H q
//   out    = bf16(rmsnorm(bf16(o)) * norm_w * sigmoid(z))   (eps 1e-6)
// Value head hv reads key head hv / 3.
//
// Deferred commit. Each sequence's descriptor carries n_replay: the number of
// rows of the previous launch that the sampler accepted. Those rows' raw
// inputs (x, a, b) sit in the sequence's pending buffer. The CTA first replays
// them into the committed state, then runs the new rows. With commit == 0 it
// writes the state as of the replayed rows (only if n_replay > 0) and saves the
// new rows' raw inputs as the next pending rows. With commit == 1 it writes the
// state after every row and saves nothing (prefill tails, speculation off).
// Outputs are produced for new rows only.
//
// Passes. A launch takes up to 32 replay and 32 new rows (a 31-draft
// copy window lands 32 rows); shared memory holds PASS = 32 rows, so the CTA
// runs the replay + new rows in passes of at most PASS rows, the state staying
// in registers across them and the last 3 raw rows of a pass becoming the next
// pass's conv window. A launch of at most PASS rows is one pass, the same
// arithmetic in the same order as before. Pending rows are written from proj
// after the last pass, once every CTA of the cluster has read the old ones.
#include <cuda_bf16.h>

#include "common.cuh"
#include "shapes.cuh"

namespace gdn {

// A per-launch descriptor (int4) written by the host or by an earlier kernel of the
// graph: read after griddepcontrol.wait with a cacheable load (asm volatile keeps it
// after the wait; a C volatile load would bypass the caches and cost a host-memory
// round trip per thread, since the descriptors live in host-mapped memory).
__device__ __forceinline__ int4 ld_desc(const int4* p) {
    int4 v;
    asm volatile("ld.global.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// rc48 fix A: as qsa::gs_live (rc48-l64iq, qsa.cu), for gdn_step_gs. The live items of a grid-stride kernel, found in parallel. Every thread of the CTA calls it (blockDim a
// multiple of 32, at most 1024); thread i tests items i, i + blockDim, ... with `live(i)` (each test is one descriptor
// load, all of them in flight together), and the live items are listed in index order in shared memory, so every CTA of
// the grid builds the same list and CTA z takes list entries z, z + G, ... Replaces a serial scan in which each CTA
// loaded nz / G descriptors one after another (about 1 us each), most of them idle lanes'. Returns the list; n_live is
// the live count. A count above GS_CAP lists only the first GS_CAP: the caller then strides over all nz items as before.
constexpr int GS_CAP = 256;
template <typename Live>
__device__ __forceinline__ const int* gs_live(int nz, Live live, int& n_live) {
    __shared__ int s_list[GS_CAP];
    __shared__ int s_warp[32];
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, nw = blockDim.x >> 5;
    int base = 0;
    for (int c0 = 0; c0 < nz; c0 += blockDim.x) {
        const int i = c0 + tid;
        const bool p = i < nz && live(i);
        const unsigned m = __ballot_sync(0xffffffffu, p);
        if (l == 0) s_warp[w] = __popc(m);
        __syncthreads();
        int off = base, tot = 0;
        for (int k = 0; k < nw; ++k) {
            const int c = s_warp[k];
            off += k < w ? c : 0;
            tot += c;
        }
        const int pos = off + __popc(m & ((1u << l) - 1u));
        if (p && pos < GS_CAP) s_list[pos] = i;
        base += tot;
        __syncthreads();  // s_warp is rewritten by the next chunk; s_list is read by the caller
    }
    n_live = base;
    return s_list;
}

constexpr int NK = dgx_shape::NK;            // key heads
constexpr int NV = dgx_shape::NV;            // value heads
constexpr int D = dgx_shape::GDN_DIM;        // head dim (key and value)
constexpr int QKV = 2 * NK * D + NV * D;     // 10240 conv channels
constexpr int Z_OFF = QKV;                   // z: 48 x 128
constexpr int A_OFF = Z_OFF + NV * D;        // a: 48
constexpr int B_OFF = A_OFF + NV;            // b: 48
constexpr int PEND_W = QKV + 2 * NV;         // pending row: x | a | b
constexpr int MAX_ROWS = 32;                 // pending rows per sequence: replay rows, uncommitted new rows
constexpr int MAX_T = 2 * MAX_ROWS;          // replay + new rows in one launch
constexpr int PASS = 32;                     // rows per pass (shared memory)
constexpr int CH = 3 * D;                    // channels one CTA convolves: q, k (key head), v (value head)
constexpr int THREADS = 256;
constexpr int SEG = D / 8;                   // 16-byte vectors per 128-channel segment

// Dynamic shared memory layout.
// Per pass: row i of the pass is the launch's row t0 + i.
constexpr int SM_RAW = 0;                                  // bf16 [PASS + 3][CH] raw conv inputs (3 window rows first)
constexpr int SM_Y = SM_RAW + (PASS + 3) * CH * 2;         // bf16 [PASS][CH] conv outputs
constexpr int SM_W = SM_Y + PASS * CH * 2;                 // f32 [CH][4] conv weights
constexpr int SM_O = SM_W + CH * 4 * 4;                    // bf16 [PASS][D] recurrent outputs
constexpr int SM_Z = SM_O + PASS * D * 2;                  // bf16 [PASS][D] output gate z of the new rows
constexpr int SM_SCAL = SM_Z + PASS * D * 2;               // f32 [6][PASS]: q scale, k scale, decay, beta, a, b
constexpr int SMEM = SM_SCAL + 6 * PASS * 4;               // 74752 bytes


__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) x += __shfl_xor_sync(0xffffffffu, x, m);
    return x;
}

__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Channel c of the CTA's 384 (q | k | v) mapped to its index in the 10240 conv channels.
__device__ __forceinline__ int channel(int c, int kh, int hv) {
    return c < D ? kh * D + c : c < 2 * D ? NK * D + kh * D + (c - D) : 2 * NK * D + hv * D + (c - 2 * D);
}

}  // namespace gdn

// proj:    [rows][proj_stride] bf16; columns x 0..10239 | z | a | b (see gdn:: offsets).
// seqs:    per sequence {row_start, n_rows, slot, n_replay}; n_replay <= 32; n_rows <= 32, or
//          <= 64 - n_replay with commit.
// state:   [slots][48][128 (v)][128 (k)] bf16.   conv: [slots][3][10240] bf16, oldest first.
// pend:    [slots][32][10336] bf16.
// conv_w:  [10240][4] bf16.  A_log, dt_bias: [48] bf16.  norm_w: [128] bf16.
// out:     [rows][48][128] bf16, rows of new inputs only.
// PDL: seqs, the weights, the state, the conv state and the pending rows are
// read before griddepcontrol.wait, so the kernel launched just before this one
// must not write them (they come from the host or from an earlier round). proj
// is read only after the wait, through a pointer without __restrict__ so it is
// never a non-coherent load (checked in the SASS).
// Grid (48, n_seq), cluster (3, 1, 1), 256 threads, gdn::SMEM (74752) bytes of dynamic shared memory.
//
// Phases: (1) issue the state loads, stage raw inputs; (2) conv, norms and gates
// for every row at once, while the state loads are in flight; (3) the recurrence
// in registers, two threads per state row, no block barriers; (4) output norm
// for every emitted row; (5) state, conv-state and pending writes.
extern "C" __global__ void __cluster_dims__(dgx_shape::GDN_RATIO, 1, 1) __launch_bounds__(gdn::THREADS, 1)
gdn_step(const __nv_bfloat16* proj, int proj_stride, const int4* seqs, int flags,
         __nv_bfloat16* __restrict__ state, __nv_bfloat16* __restrict__ conv, __nv_bfloat16* __restrict__ pend,
         const __nv_bfloat16* __restrict__ conv_w, const __nv_bfloat16* __restrict__ A_log,
         const __nv_bfloat16* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ norm_w,
         __nv_bfloat16* __restrict__ out) {
    // flags bit 0: commit (see above); bit 1: debug, round the state to BF16 after every
    // row, so R rows give the same state and outputs as R one-row launches (speculation
    // tests). Off in production: the state stays FP32 across the launch's rows.
    const int commit = flags & 1;
    const bool round_rows = (flags & 2) != 0;
    using namespace gdn;
    extern __shared__ __align__(16) unsigned char smem[];
    auto s_raw = reinterpret_cast<__nv_bfloat16(*)[CH]>(smem + SM_RAW);
    auto s_y = reinterpret_cast<__nv_bfloat16(*)[CH]>(smem + SM_Y);
    auto s_w = reinterpret_cast<float(*)[4]>(smem + SM_W);
    auto s_o = reinterpret_cast<__nv_bfloat16(*)[D]>(smem + SM_O);
    auto s_z = reinterpret_cast<__nv_bfloat16(*)[D]>(smem + SM_Z);
    float* s_qs = reinterpret_cast<float*>(smem + SM_SCAL);
    float* s_ks = s_qs + PASS;
    float* s_decay = s_ks + PASS;
    float* s_beta = s_decay + PASS;
    float* s_a = s_beta + PASS;
    float* s_b = s_a + PASS;

    const int hv = blockIdx.x, kh = hv / dgx_shape::GDN_RATIO, tid = threadIdx.x;
    const bool qk_owner = hv % dgx_shape::GDN_RATIO == 0;
    // Column of segment g (0 q, 1 k, 2 v) within the 10240 conv channels.
    auto seg_col = [&](int g) { return g == 0 ? kh * D : g == 1 ? NK * D + kh * D : 2 * NK * D + hv * D; };

    // Per-layer constants, loaded up front so no later phase waits on them.
    const float neg_A = -expf(__bfloat162float(A_log[hv]));
    const float dtb = __bfloat162float(dt_bias[hv]);
    const uint2 nw = *reinterpret_cast<const uint2*>(norm_w + (tid & 31) * 4);

    for (int c = tid; c < CH; c += THREADS) {
        const uint2 w = *reinterpret_cast<const uint2*>(conv_w + (size_t)channel(c, kh, hv) * 4);
        s_w[c][0] = __uint_as_float(w.x << 16);
        s_w[c][1] = __uint_as_float(w.x & 0xffff0000u);
        s_w[c][2] = __uint_as_float(w.y << 16);
        s_w[c][3] = __uint_as_float(w.y & 0xffff0000u);
    }

    // The next kernel may start its own pre-wait loads now; it still waits for
    // this grid to finish before reading anything this kernel writes.
    pdl_launch_dependents();
    pdl_wait();
    // After the wait: the descriptors (a kernel in the same graph may write them,
    // e.g. the speculative round's input kernel), the state, conv window and
    // pending rows (written by earlier launches of this kernel), and proj.
    const int4 sd = ld_desc(seqs + blockIdx.y);
    const int slot = sd.z, n_rep = min(sd.w, MAX_ROWS);
    const int row_start = sd.x, n_new = min(sd.y, commit ? MAX_T - n_rep : MAX_ROWS);
    const int T = n_rep + n_new;
    // A sequence with no rows to replay or run (an off lane of a speculative round, whose
    // descriptor is {.., 0, lane, 0}) reads and writes nothing below: with T == 0 the pass
    // loop is skipped, `committed` is 0 (no conv write), store_h never runs and n_new == 0
    // writes no pending rows. Return before the 32 KB state load. The three CTAs of a cluster
    // share blockIdx.y, so the whole cluster returns and no cluster barrier waits on a
    // missing CTA. (rc48-l64a: a 64-lane round otherwise loads 48 x 32 KB per idle lane per
    // GDN layer.)
    if (T == 0) return;
    // (1) State row v = tid / 2, key half (tid & 1) * 64.
    const int vrow = tid >> 1, k0 = (tid & 1) * 64;
    __nv_bfloat16* hp = state + (((size_t)slot * NV + hv) * D + vrow) * D + k0;
    uint4 hw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hw[i] = reinterpret_cast<const uint4*>(hp)[i];

    const __nv_bfloat16* cs = conv + (size_t)slot * 3 * QKV;
    const __nv_bfloat16* ps = pend + (size_t)slot * MAX_ROWS * PEND_W;
    const int g0 = qk_owner ? 0 : 2;
    const int committed = commit ? T : n_rep;
    float H[64];
    auto store_h = [&]() {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint4 w;
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
            for (int j = 0; j < 4; ++j) p[j] = __floats2bfloat162_rn(H[i * 8 + j * 2], H[i * 8 + j * 2 + 1]);
            reinterpret_cast<uint4*>(hp)[i] = w;
        }
    };

    for (int t0 = 0; t0 < T; t0 += PASS) {
        const int n = min(PASS, T - t0);
        // Window rows: the conv state in the first pass, else the previous pass's last 3 raw rows.
        if (t0 == 0) {
            for (int i = tid; i < 3 * 3 * SEG; i += THREADS) {
                const int r = i / (3 * SEG), g = (i / SEG) % 3, c = i % SEG;
                reinterpret_cast<uint4*>(&s_raw[r][g * D])[c] = reinterpret_cast<const uint4*>(cs + r * QKV + seg_col(g))[c];
            }
        } else {
            __syncthreads();  // the previous pass is done with s_raw
            for (int i = tid; i < 3 * CH / 8; i += THREADS) {
                const int r = i / (CH / 8), c = i % (CH / 8);
                reinterpret_cast<uint4*>(&s_raw[r][0])[c] = reinterpret_cast<const uint4*>(&s_raw[PASS + r][0])[c];
            }
            __syncthreads();
        }
        // Replay rows (t < n_rep) from the pending buffer, new rows from proj.
        for (int i = tid; i < n * 3 * SEG; i += THREADS) {
            const int l = i / (3 * SEG), g = (i / SEG) % 3, c = i % SEG, t = t0 + l;
            const __nv_bfloat16* src = t < n_rep ? ps + t * PEND_W : proj + (size_t)(row_start + t - n_rep) * proj_stride;
            reinterpret_cast<uint4*>(&s_raw[3 + l][g * D])[c] = reinterpret_cast<const uint4*>(src + seg_col(g))[c];
        }
        if (tid < n) {
            const int t = t0 + tid;
            if (t < n_rep) {
                s_a[tid] = __bfloat162float(ps[t * PEND_W + QKV + hv]);
                s_b[tid] = __bfloat162float(ps[t * PEND_W + QKV + NV + hv]);
            } else {
                const __nv_bfloat16* r = proj + (size_t)(row_start + t - n_rep) * proj_stride;
                s_a[tid] = __bfloat162float(r[A_OFF + hv]);
                s_b[tid] = __bfloat162float(r[B_OFF + hv]);
            }
        }
        // z of the pass's new rows, at their pass index.
        const int l_new = max(n_rep - t0, 0);
        for (int i = tid; i < max(n - l_new, 0) * SEG; i += THREADS) {
            const int l = l_new + i / SEG, c = i % SEG;
            reinterpret_cast<uint4*>(&s_z[l][0])[c] =
                reinterpret_cast<const uint4*>(proj + (size_t)(row_start + t0 + l - n_rep) * proj_stride + Z_OFF + hv * D)[c];
        }
        // Every CTA of the cluster has read the old conv state and this pass's
        // pending rows; from here on the owners may overwrite the conv state.
        cluster_sync();
        __syncthreads();

        // (2) Causal conv + SiLU, two channels per thread, sliding over the rows.
        if (tid < CH / 2) {
            const int c = tid * 2;
            float w0[4], w1[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w0[i] = s_w[c][i];
                w1[i] = s_w[c + 1][i];
            }
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw[0][c]));
            float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw[1][c]));
            float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw[2][c]));
            for (int t = 0; t < n; ++t) {
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw[3 + t][c]));
                float a0 = 0.f, a1 = 0.f;
                a0 += w0[0] * x0.x; a0 += w0[1] * x1.x; a0 += w0[2] * x2.x; a0 += w0[3] * x3.x;
                a1 += w1[0] * x0.y; a1 += w1[1] * x1.y; a1 += w1[2] * x2.y; a1 += w1[3] * x3.y;
                *reinterpret_cast<__nv_bfloat162*>(&s_y[t][c]) =
                    __floats2bfloat162_rn(a0 / (1.f + expf(-a0)), a1 / (1.f + expf(-a1)));
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
        }
        __syncthreads();
        // L2 norms of q and k: one warp per (row, q or k); gates: one thread per row.
        {
            const int warp = tid >> 5, lane = tid & 31;
            for (int job = warp; job < 2 * n; job += THREADS / 32) {
                const int t = job >> 1, g = job & 1;
                const uint2 w = *reinterpret_cast<const uint2*>(&s_y[t][g * D + lane * 4]);
                const float y0 = __uint_as_float(w.x << 16), y1 = __uint_as_float(w.x & 0xffff0000u);
                const float y2 = __uint_as_float(w.y << 16), y3 = __uint_as_float(w.y & 0xffff0000u);
                const float ss = warp_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
                if (lane == 0) (g ? s_ks : s_qs)[t] = rsqrtf(ss + 1e-6f) * (g ? 1.f : 0.08838834764831845f);
            }
            if (tid < n) {
                const float x = s_a[tid] + dtb;
                const float sp = x <= 20.f ? logf(1.f + expf(x)) : x;
                s_decay[tid] = expf(neg_A * sp);
                s_beta[tid] = 1.f / (1.f + expf(-s_b[tid]));
            }
        }

        if (t0 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&hw[i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(p[j]);
                    H[i * 8 + j * 2] = f.x;
                    H[i * 8 + j * 2 + 1] = f.y;
                }
            }
        }
        __syncthreads();

        // (3) Recurrence. H *= e^g; v' = beta (v - H k); H += v' k^T; o = H q.
        for (int l = 0; l < n; ++l) {
            const int t = t0 + l;
            const float ks = s_ks[l], decay = s_decay[l], beta = s_beta[l];
            float k[64];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 w = reinterpret_cast<const uint4*>(&s_y[l][D + k0])[i];
                const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    k[i * 8 + 2 * j] = __uint_as_float(u[j] << 16) * ks;
                    k[i * 8 + 2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u) * ks;
                }
            }
            float mem = 0.f;
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                H[i] *= decay;
                mem += H[i] * k[i];
            }
            mem += __shfl_xor_sync(0xffffffffu, mem, 1);
            const float vn = (__bfloat162float(s_y[l][2 * D + vrow]) - mem) * beta;
#pragma unroll
            for (int i = 0; i < 64; ++i) H[i] += vn * k[i];
            if (t >= n_rep) {
                const float qs = s_qs[l];
                float o = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint4 w = reinterpret_cast<const uint4*>(&s_y[l][k0])[i];
                    const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        o += H[i * 8 + 2 * j] * (__uint_as_float(u[j] << 16) * qs);
                        o += H[i * 8 + 2 * j + 1] * (__uint_as_float(u[j] & 0xffff0000u) * qs);
                    }
                }
                o += __shfl_xor_sync(0xffffffffu, o, 1);
                if ((tid & 1) == 0) s_o[l][vrow] = __float2bfloat16(o);
            }
            if (round_rows) {
#pragma unroll
                for (int i = 0; i < 64; ++i) H[i] = __bfloat162float(__float2bfloat16_rn(H[i]));
            }
            if (!commit && t == n_rep - 1) store_h();
        }
        if (commit && t0 + n == T) store_h();
        __syncthreads();

        // (4) Gated RMSNorm of the pass's new rows, one warp per row.
        {
            const int warp = tid >> 5, lane = tid & 31;
            const float w4[4] = {__uint_as_float(nw.x << 16), __uint_as_float(nw.x & 0xffff0000u),
                                 __uint_as_float(nw.y << 16), __uint_as_float(nw.y & 0xffff0000u)};
            for (int l = l_new + warp; l < n; l += THREADS / 32) {
                const size_t row = (size_t)(row_start + t0 + l - n_rep);
                const uint2 ow = *reinterpret_cast<const uint2*>(&s_o[l][lane * 4]);
                const uint2 zw = *reinterpret_cast<const uint2*>(&s_z[l][lane * 4]);
                const float o4[4] = {__uint_as_float(ow.x << 16), __uint_as_float(ow.x & 0xffff0000u),
                                     __uint_as_float(ow.y << 16), __uint_as_float(ow.y & 0xffff0000u)};
                const float z4[4] = {__uint_as_float(zw.x << 16), __uint_as_float(zw.x & 0xffff0000u),
                                     __uint_as_float(zw.y << 16), __uint_as_float(zw.y & 0xffff0000u)};
                const float inv = rsqrtf(warp_sum(o4[0] * o4[0] + o4[1] * o4[1] + o4[2] * o4[2] + o4[3] * o4[3]) *
                                             (1.f / D) + 1e-6f);
                float r[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) r[i] = o4[i] * inv * w4[i] * (1.f / (1.f + expf(-z4[i])));
                uint2 res;
                *reinterpret_cast<__nv_bfloat162*>(&res.x) = __floats2bfloat162_rn(r[0], r[1]);
                *reinterpret_cast<__nv_bfloat162*>(&res.y) = __floats2bfloat162_rn(r[2], r[3]);
                *reinterpret_cast<uint2*>(out + row * (NV * D) + hv * D + lane * 4) = res;
            }
        }

        // (5) Conv state as of the committed rows (all rows with commit, else the
        // replayed ones), in the pass holding the last committed row: raw row t
        // sits at pass index 3 + t - t0, the window rows before it.
        if (committed > t0 && committed <= t0 + n) {
            __nv_bfloat16* cw = conv + (size_t)slot * 3 * QKV;
            for (int i = tid; i < 3 * (3 - g0) * SEG; i += THREADS) {
                const int r = i / ((3 - g0) * SEG), g = g0 + (i / SEG) % (3 - g0), c = i % SEG;
                reinterpret_cast<uint4*>(cw + r * QKV + seg_col(g))[c] =
                    reinterpret_cast<const uint4*>(&s_raw[committed - t0 + r][g * D])[c];
            }
        }
    }
    // Pending rows for the next launch: the new rows' raw inputs, read again from
    // proj (the values the passes staged). Every CTA of the cluster read the old
    // pending rows before the last pass's cluster barrier.
    if (!commit) {
        __nv_bfloat16* pw = pend + (size_t)slot * MAX_ROWS * PEND_W;
        for (int i = tid; i < n_new * (3 - g0) * SEG; i += THREADS) {
            const int t = i / ((3 - g0) * SEG), g = g0 + (i / SEG) % (3 - g0), c = i % SEG;
            reinterpret_cast<uint4*>(pw + t * PEND_W + seg_col(g))[c] =
                reinterpret_cast<const uint4*>(proj + (size_t)(row_start + t) * proj_stride + seg_col(g))[c];
        }
        if (tid < n_new) {
            const __nv_bfloat16* r = proj + (size_t)(row_start + tid) * proj_stride;
            pw[tid * PEND_W + QKV + hv] = r[A_OFF + hv];
            pw[tid * PEND_W + QKV + NV + hv] = r[B_OFF + hv];
        }
    }
}
// gdn_step_gs (rc48-l64w): gdn_step with grid (48, G), any 1 <= G <= n_seq, and n_seq passed: block row y runs
// sequences y, y + G, ... < n_seq in turn (grid-stride). The speculative round launches it with G = min(rows,
// lanes), so a round of few rows no longer launches 48 clusters per configured lane, most of them idle. The body
// is gdn_step's, line for line, inside the sequence loop (T == 0: next sequence); keep the two in step. gdn_step
// itself is unchanged, so its SASS is d8b2bdc0's.
extern "C" __global__ void __cluster_dims__(dgx_shape::GDN_RATIO, 1, 1) __launch_bounds__(gdn::THREADS, 1)
gdn_step_gs(const __nv_bfloat16* proj, int proj_stride, const int4* seqs, int flags,
         __nv_bfloat16* __restrict__ state, __nv_bfloat16* __restrict__ conv, __nv_bfloat16* __restrict__ pend,
         const __nv_bfloat16* __restrict__ conv_w, const __nv_bfloat16* __restrict__ A_log,
         const __nv_bfloat16* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ norm_w,
         __nv_bfloat16* __restrict__ out, int n_seq) {
    // flags bit 0: commit (see above); bit 1: debug, round the state to BF16 after every
    // row, so R rows give the same state and outputs as R one-row launches (speculation
    // tests). Off in production: the state stays FP32 across the launch's rows.
    const int commit = flags & 1;
    const bool round_rows = (flags & 2) != 0;
    using namespace gdn;
    extern __shared__ __align__(16) unsigned char smem[];
    auto s_raw = reinterpret_cast<__nv_bfloat16(*)[CH]>(smem + SM_RAW);
    auto s_y = reinterpret_cast<__nv_bfloat16(*)[CH]>(smem + SM_Y);
    auto s_w = reinterpret_cast<float(*)[4]>(smem + SM_W);
    auto s_o = reinterpret_cast<__nv_bfloat16(*)[D]>(smem + SM_O);
    auto s_z = reinterpret_cast<__nv_bfloat16(*)[D]>(smem + SM_Z);
    float* s_qs = reinterpret_cast<float*>(smem + SM_SCAL);
    float* s_ks = s_qs + PASS;
    float* s_decay = s_ks + PASS;
    float* s_beta = s_decay + PASS;
    float* s_a = s_beta + PASS;
    float* s_b = s_a + PASS;

    const int hv = blockIdx.x, kh = hv / dgx_shape::GDN_RATIO, tid = threadIdx.x;
    const bool qk_owner = hv % dgx_shape::GDN_RATIO == 0;
    // Column of segment g (0 q, 1 k, 2 v) within the 10240 conv channels.
    auto seg_col = [&](int g) { return g == 0 ? kh * D : g == 1 ? NK * D + kh * D : 2 * NK * D + hv * D; };

    // Per-layer constants, loaded up front so no later phase waits on them.
    const float neg_A = -expf(__bfloat162float(A_log[hv]));
    const float dtb = __bfloat162float(dt_bias[hv]);
    const uint2 nw = *reinterpret_cast<const uint2*>(norm_w + (tid & 31) * 4);

    for (int c = tid; c < CH; c += THREADS) {
        const uint2 w = *reinterpret_cast<const uint2*>(conv_w + (size_t)channel(c, kh, hv) * 4);
        s_w[c][0] = __uint_as_float(w.x << 16);
        s_w[c][1] = __uint_as_float(w.x & 0xffff0000u);
        s_w[c][2] = __uint_as_float(w.y << 16);
        s_w[c][3] = __uint_as_float(w.y & 0xffff0000u);
    }

    // The next kernel may start its own pre-wait loads now; it still waits for
    // this grid to finish before reading anything this kernel writes.
    pdl_launch_dependents();
    pdl_wait();
    // After the wait: the descriptors (a kernel in the same graph may write them,
    // e.g. the speculative round's input kernel), the state, conv window and
    // pending rows (written by earlier launches of this kernel), and proj.
    // gdn_step_gs: sequences blockIdx.y, + gridDim.y, ... < n_seq, one after another. The three CTAs of a
    // cluster share blockIdx.y, so they take the same sequences and the same cluster barriers.
    // rc48 fix A (GS64N-r: 'instruction scaling', the serial descriptor scan): the sequences with rows, listed in
    // parallel (gs_live, as rc48-l64iq's qsa fix); block row y takes list entries y, y + G, ... Every CTA of a cluster
    // builds the same list (same descriptors, same order), so the three take the same sequences and the same cluster
    // barriers. The live test is the loop's T > 0 below, verbatim. A count above GS_CAP strides over all n_seq.
    int n_live;
    const int* live = gs_live(n_seq, [&](int i) {
        const int4 d = ld_desc(seqs + i);
        const int r = min(d.w, MAX_ROWS);
        return r + min(d.y, commit ? MAX_T - r : MAX_ROWS) > 0;
    }, n_live);
    const bool listed = n_live <= GS_CAP;
    for (int k = blockIdx.y; k < (listed ? n_live : n_seq); k += gridDim.y) {
    const int sy = listed ? live[k] : k;
    const int4 sd = ld_desc(seqs + sy);
    const int slot = sd.z, n_rep = min(sd.w, MAX_ROWS);
    const int row_start = sd.x, n_new = min(sd.y, commit ? MAX_T - n_rep : MAX_ROWS);
    const int T = n_rep + n_new;
    // A sequence with no rows to replay or run (an off lane of a speculative round, whose
    // descriptor is {.., 0, lane, 0}) reads and writes nothing below: with T == 0 the pass
    // loop is skipped, `committed` is 0 (no conv write), store_h never runs and n_new == 0
    // writes no pending rows. Return before the 32 KB state load. The three CTAs of a cluster
    // share blockIdx.y, so the whole cluster returns and no cluster barrier waits on a
    // missing CTA. (rc48-l64a: a 64-lane round otherwise loads 48 x 32 KB per idle lane per
    // GDN layer.)
    if (T == 0) continue;
    // (1) State row v = tid / 2, key half (tid & 1) * 64.
    const int vrow = tid >> 1, k0 = (tid & 1) * 64;
    __nv_bfloat16* hp = state + (((size_t)slot * NV + hv) * D + vrow) * D + k0;
    uint4 hw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hw[i] = reinterpret_cast<const uint4*>(hp)[i];

    const __nv_bfloat16* cs = conv + (size_t)slot * 3 * QKV;
    const __nv_bfloat16* ps = pend + (size_t)slot * MAX_ROWS * PEND_W;
    const int g0 = qk_owner ? 0 : 2;
    const int committed = commit ? T : n_rep;
    float H[64];
    auto store_h = [&]() {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint4 w;
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
            for (int j = 0; j < 4; ++j) p[j] = __floats2bfloat162_rn(H[i * 8 + j * 2], H[i * 8 + j * 2 + 1]);
            reinterpret_cast<uint4*>(hp)[i] = w;
        }
    };

    for (int t0 = 0; t0 < T; t0 += PASS) {
        const int n = min(PASS, T - t0);
        // Window rows: the conv state in the first pass, else the previous pass's last 3 raw rows.
        if (t0 == 0) {
            for (int i = tid; i < 3 * 3 * SEG; i += THREADS) {
                const int r = i / (3 * SEG), g = (i / SEG) % 3, c = i % SEG;
                reinterpret_cast<uint4*>(&s_raw[r][g * D])[c] = reinterpret_cast<const uint4*>(cs + r * QKV + seg_col(g))[c];
            }
        } else {
            __syncthreads();  // the previous pass is done with s_raw
            for (int i = tid; i < 3 * CH / 8; i += THREADS) {
                const int r = i / (CH / 8), c = i % (CH / 8);
                reinterpret_cast<uint4*>(&s_raw[r][0])[c] = reinterpret_cast<const uint4*>(&s_raw[PASS + r][0])[c];
            }
            __syncthreads();
        }
        // Replay rows (t < n_rep) from the pending buffer, new rows from proj.
        for (int i = tid; i < n * 3 * SEG; i += THREADS) {
            const int l = i / (3 * SEG), g = (i / SEG) % 3, c = i % SEG, t = t0 + l;
            const __nv_bfloat16* src = t < n_rep ? ps + t * PEND_W : proj + (size_t)(row_start + t - n_rep) * proj_stride;
            reinterpret_cast<uint4*>(&s_raw[3 + l][g * D])[c] = reinterpret_cast<const uint4*>(src + seg_col(g))[c];
        }
        if (tid < n) {
            const int t = t0 + tid;
            if (t < n_rep) {
                s_a[tid] = __bfloat162float(ps[t * PEND_W + QKV + hv]);
                s_b[tid] = __bfloat162float(ps[t * PEND_W + QKV + NV + hv]);
            } else {
                const __nv_bfloat16* r = proj + (size_t)(row_start + t - n_rep) * proj_stride;
                s_a[tid] = __bfloat162float(r[A_OFF + hv]);
                s_b[tid] = __bfloat162float(r[B_OFF + hv]);
            }
        }
        // z of the pass's new rows, at their pass index.
        const int l_new = max(n_rep - t0, 0);
        for (int i = tid; i < max(n - l_new, 0) * SEG; i += THREADS) {
            const int l = l_new + i / SEG, c = i % SEG;
            reinterpret_cast<uint4*>(&s_z[l][0])[c] =
                reinterpret_cast<const uint4*>(proj + (size_t)(row_start + t0 + l - n_rep) * proj_stride + Z_OFF + hv * D)[c];
        }
        // Every CTA of the cluster has read the old conv state and this pass's
        // pending rows; from here on the owners may overwrite the conv state.
        cluster_sync();
        __syncthreads();

        // (2) Causal conv + SiLU, two channels per thread, sliding over the rows.
        if (tid < CH / 2) {
            const int c = tid * 2;
            float w0[4], w1[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w0[i] = s_w[c][i];
                w1[i] = s_w[c + 1][i];
            }
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw[0][c]));
            float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw[1][c]));
            float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw[2][c]));
            for (int t = 0; t < n; ++t) {
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_raw[3 + t][c]));
                float a0 = 0.f, a1 = 0.f;
                a0 += w0[0] * x0.x; a0 += w0[1] * x1.x; a0 += w0[2] * x2.x; a0 += w0[3] * x3.x;
                a1 += w1[0] * x0.y; a1 += w1[1] * x1.y; a1 += w1[2] * x2.y; a1 += w1[3] * x3.y;
                *reinterpret_cast<__nv_bfloat162*>(&s_y[t][c]) =
                    __floats2bfloat162_rn(a0 / (1.f + expf(-a0)), a1 / (1.f + expf(-a1)));
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
        }
        __syncthreads();
        // L2 norms of q and k: one warp per (row, q or k); gates: one thread per row.
        {
            const int warp = tid >> 5, lane = tid & 31;
            for (int job = warp; job < 2 * n; job += THREADS / 32) {
                const int t = job >> 1, g = job & 1;
                const uint2 w = *reinterpret_cast<const uint2*>(&s_y[t][g * D + lane * 4]);
                const float y0 = __uint_as_float(w.x << 16), y1 = __uint_as_float(w.x & 0xffff0000u);
                const float y2 = __uint_as_float(w.y << 16), y3 = __uint_as_float(w.y & 0xffff0000u);
                const float ss = warp_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
                if (lane == 0) (g ? s_ks : s_qs)[t] = rsqrtf(ss + 1e-6f) * (g ? 1.f : 0.08838834764831845f);
            }
            if (tid < n) {
                const float x = s_a[tid] + dtb;
                const float sp = x <= 20.f ? logf(1.f + expf(x)) : x;
                s_decay[tid] = expf(neg_A * sp);
                s_beta[tid] = 1.f / (1.f + expf(-s_b[tid]));
            }
        }

        if (t0 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&hw[i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(p[j]);
                    H[i * 8 + j * 2] = f.x;
                    H[i * 8 + j * 2 + 1] = f.y;
                }
            }
        }
        __syncthreads();

        // (3) Recurrence. H *= e^g; v' = beta (v - H k); H += v' k^T; o = H q.
        for (int l = 0; l < n; ++l) {
            const int t = t0 + l;
            const float ks = s_ks[l], decay = s_decay[l], beta = s_beta[l];
            float k[64];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 w = reinterpret_cast<const uint4*>(&s_y[l][D + k0])[i];
                const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    k[i * 8 + 2 * j] = __uint_as_float(u[j] << 16) * ks;
                    k[i * 8 + 2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u) * ks;
                }
            }
            float mem = 0.f;
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                H[i] *= decay;
                mem += H[i] * k[i];
            }
            mem += __shfl_xor_sync(0xffffffffu, mem, 1);
            const float vn = (__bfloat162float(s_y[l][2 * D + vrow]) - mem) * beta;
#pragma unroll
            for (int i = 0; i < 64; ++i) H[i] += vn * k[i];
            if (t >= n_rep) {
                const float qs = s_qs[l];
                float o = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint4 w = reinterpret_cast<const uint4*>(&s_y[l][k0])[i];
                    const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        o += H[i * 8 + 2 * j] * (__uint_as_float(u[j] << 16) * qs);
                        o += H[i * 8 + 2 * j + 1] * (__uint_as_float(u[j] & 0xffff0000u) * qs);
                    }
                }
                o += __shfl_xor_sync(0xffffffffu, o, 1);
                if ((tid & 1) == 0) s_o[l][vrow] = __float2bfloat16(o);
            }
            if (round_rows) {
#pragma unroll
                for (int i = 0; i < 64; ++i) H[i] = __bfloat162float(__float2bfloat16_rn(H[i]));
            }
            if (!commit && t == n_rep - 1) store_h();
        }
        if (commit && t0 + n == T) store_h();
        __syncthreads();

        // (4) Gated RMSNorm of the pass's new rows, one warp per row.
        {
            const int warp = tid >> 5, lane = tid & 31;
            const float w4[4] = {__uint_as_float(nw.x << 16), __uint_as_float(nw.x & 0xffff0000u),
                                 __uint_as_float(nw.y << 16), __uint_as_float(nw.y & 0xffff0000u)};
            for (int l = l_new + warp; l < n; l += THREADS / 32) {
                const size_t row = (size_t)(row_start + t0 + l - n_rep);
                const uint2 ow = *reinterpret_cast<const uint2*>(&s_o[l][lane * 4]);
                const uint2 zw = *reinterpret_cast<const uint2*>(&s_z[l][lane * 4]);
                const float o4[4] = {__uint_as_float(ow.x << 16), __uint_as_float(ow.x & 0xffff0000u),
                                     __uint_as_float(ow.y << 16), __uint_as_float(ow.y & 0xffff0000u)};
                const float z4[4] = {__uint_as_float(zw.x << 16), __uint_as_float(zw.x & 0xffff0000u),
                                     __uint_as_float(zw.y << 16), __uint_as_float(zw.y & 0xffff0000u)};
                const float inv = rsqrtf(warp_sum(o4[0] * o4[0] + o4[1] * o4[1] + o4[2] * o4[2] + o4[3] * o4[3]) *
                                             (1.f / D) + 1e-6f);
                float r[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) r[i] = o4[i] * inv * w4[i] * (1.f / (1.f + expf(-z4[i])));
                uint2 res;
                *reinterpret_cast<__nv_bfloat162*>(&res.x) = __floats2bfloat162_rn(r[0], r[1]);
                *reinterpret_cast<__nv_bfloat162*>(&res.y) = __floats2bfloat162_rn(r[2], r[3]);
                *reinterpret_cast<uint2*>(out + row * (NV * D) + hv * D + lane * 4) = res;
            }
        }

        // (5) Conv state as of the committed rows (all rows with commit, else the
        // replayed ones), in the pass holding the last committed row: raw row t
        // sits at pass index 3 + t - t0, the window rows before it.
        if (committed > t0 && committed <= t0 + n) {
            __nv_bfloat16* cw = conv + (size_t)slot * 3 * QKV;
            for (int i = tid; i < 3 * (3 - g0) * SEG; i += THREADS) {
                const int r = i / ((3 - g0) * SEG), g = g0 + (i / SEG) % (3 - g0), c = i % SEG;
                reinterpret_cast<uint4*>(cw + r * QKV + seg_col(g))[c] =
                    reinterpret_cast<const uint4*>(&s_raw[committed - t0 + r][g * D])[c];
            }
        }
    }
    // Pending rows for the next launch: the new rows' raw inputs, read again from
    // proj (the values the passes staged). Every CTA of the cluster read the old
    // pending rows before the last pass's cluster barrier.
    if (!commit) {
        __nv_bfloat16* pw = pend + (size_t)slot * MAX_ROWS * PEND_W;
        for (int i = tid; i < n_new * (3 - g0) * SEG; i += THREADS) {
            const int t = i / ((3 - g0) * SEG), g = g0 + (i / SEG) % (3 - g0), c = i % SEG;
            reinterpret_cast<uint4*>(pw + t * PEND_W + seg_col(g))[c] =
                reinterpret_cast<const uint4*>(proj + (size_t)(row_start + t) * proj_stride + seg_col(g))[c];
        }
        if (tid < n_new) {
            const __nv_bfloat16* r = proj + (size_t)(row_start + tid) * proj_stride;
            pw[tid * PEND_W + QKV + hv] = r[A_OFF + hv];
            pw[tid * PEND_W + QKV + NV + hv] = r[B_OFF + hv];
        }
    }
    // The next sequence's staging overwrites shared memory this one may still be reading.
    __syncthreads();
    }
}
static_assert(gdn::SMEM == 74752, "keep GDN_STEP_SMEM in crates/kernels/src/lib.rs in sync");

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda_bf16.h>.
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
