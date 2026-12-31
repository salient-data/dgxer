// The vision tower: a 27-block ViT over 16 x 16 patches. BF16 weights and
// activations, FP32 accumulation, softmax in FP32. The model's shapes are fixed
// here (all supported checkpoints share them); only the merger's output width
// differs and is an argument. Host side: crates/engine/src/vision.rs and
// crates/kernels/src/vision.rs.
//
// Symbols (prefix vit_):
//   vit_pos     the position table interpolated to an image's patch grid (vit_pos_steps: see there)
//   vit_norm    LayerNorm over the hidden width
//   vit_rope    2-D rotary embedding of q and k, in place
//   vit_attend  full (non-causal) attention inside one image, online softmax
//   vit_gemm    y = x W^T + bias, with a residual or a GELU on top (in kernels/vit_gemm.cuh)
//
// Every kernel waits for its predecessor before it reads anything, and reads
// its activations with stream::ld_act_* or cp.async (kernels/stream.cuh).
// Rows of x are one patch each, patches in spatial-merge order (2 x 2 blocks
// together). No kernel needs a buffer of P x P values.
#include "stream.cuh"
#include "vit_gemm.cuh"

namespace vit {

constexpr int HIDDEN = 1152, HEADS = 16, HEAD_DIM = 72;
constexpr int QKV = 3 * HIDDEN;  // a row of qkv: q, k, v, each HEADS x HEAD_DIM
constexpr int ROPE_PAIRS = HEAD_DIM / 2, ROPE_FREQS = ROPE_PAIRS / 2;  // 36 pairs: 18 by row, then 18 by column
constexpr int POS_GRID = 48;  // the position table is a POS_GRID x POS_GRID grid

// out [rows][1152]: the position table [48 * 48][1152] interpolated bilinearly at each patch's place in its image.
// ids[m] = row | column << 16; h_scale = 47 / (h - 1), or 0 for h = 1, and w_scale likewise. As in the reference, the
// four weights are computed in FP32 and rounded to BF16, and each product is rounded to BF16. Two ways to add the
// products, both built until a comparison with the reference picks one:
//   vit_pos        the four products are added in FP32, and the sum is rounded to BF16
//   vit_pos_steps  each partial sum is rounded to BF16, from left to right
// Any grid of 256 threads.
template <bool STEPS>
__device__ __forceinline__ void pos_interpolate(const bf16* table, const uint32_t* ids, int rows, float h_scale,
                                                float w_scale, bf16* out) {
    const long long total = (long long)rows * HIDDEN;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int m = (int)(i / HIDDEN), d = (int)(i % HIDDEN);
        const uint32_t id = stream::ld_act_u32(ids + m);
        const float y = (float)(id & 0xffffu) * h_scale, x = (float)(id >> 16) * w_scale;
        const int y0 = (int)floorf(y), x0 = (int)floorf(x);
        const int y1 = min(y0 + 1, POS_GRID - 1), x1 = min(x0 + 1, POS_GRID - 1);
        const float dy = y - (float)y0, dx = x - (float)x0;
        const float w11 = dy * dx, w10 = dy - w11, w01 = dx - w11, w00 = 1.f - dy - w01;
        const float wt[4] = {w00, w01, w10, w11};
        const int at[4] = {y0 * POS_GRID + x0, y0 * POS_GRID + x1, y1 * POS_GRID + x0, y1 * POS_GRID + x1};
        float sum = 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float wc = __bfloat162float(__float2bfloat16_rn(wt[c]));
            sum += __bfloat162float(__float2bfloat16_rn(wc * load_bf16(table + (size_t)at[c] * HIDDEN + d)));
            if (STEPS) sum = __bfloat162float(__float2bfloat16_rn(sum));
        }
        out[i] = __float2bfloat16_rn(sum);
    }
}

extern "C" __global__ void __launch_bounds__(256)
vit_pos(const bf16* table, const uint32_t* ids, int rows, float h_scale, float w_scale, bf16* out) {
    pdl_wait();
    pos_interpolate<false>(table, ids, rows, h_scale, w_scale, out);
}

extern "C" __global__ void __launch_bounds__(256)
vit_pos_steps(const bf16* table, const uint32_t* ids, int rows, float h_scale, float w_scale, bf16* out) {
    pdl_wait();
    pos_interpolate<true>(table, ids, rows, h_scale, w_scale, out);
}

// y[rows][1152] = LayerNorm(x) with gain w, bias b and eps 1e-6, in FP32. Grid ceil(rows / 8), 256 threads: one warp
// per row, lane l takes inputs 4 l .. 4 l + 3 of every 128.
extern "C" __global__ void __launch_bounds__(256)
vit_norm(const bf16* x, const bf16* w, const bf16* b, int rows, bf16* y) {
    pdl_wait();
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= rows) return;
    constexpr int NV = HIDDEN / 128;
    static_assert(HIDDEN % 128 == 0, "a warp takes whole groups of 128 inputs");
    const bf16* row = x + (size_t)m * HIDDEN;
    float v[NV][4];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < NV; j++) {
        const int k = 128 * j + 4 * lane;
        const uint32_t lo = stream::ld_act_u32(row + k), hi = stream::ld_act_u32(row + k + 2);
        v[j][0] = widen(lo & 0xffffu), v[j][1] = widen(lo >> 16);
        v[j][2] = widen(hi & 0xffffu), v[j][3] = widen(hi >> 16);
#pragma unroll
        for (int i = 0; i < 4; i++) sum += v[j][i];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float mean = sum / (float)HIDDEN;
    float var = 0.f;
#pragma unroll
    for (int j = 0; j < NV; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            v[j][i] -= mean;
            var = fmaf(v[j][i], v[j][i], var);
        }
#pragma unroll
    for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
    const float r = rsqrtf(var / (float)HIDDEN + 1e-6f);
#pragma unroll
    for (int j = 0; j < NV; j++) {
        const int k = 128 * j + 4 * lane;
        float o[4];
#pragma unroll
        for (int i = 0; i < 4; i++) o[i] = fmaf(v[j][i] * r, load_bf16(w + k + i), load_bf16(b + k + i));
        uint32_t* out = reinterpret_cast<uint32_t*>(y + (size_t)m * HIDDEN + k);
        out[0] = pack2(o[0], o[1]);
        out[1] = pack2(o[2], o[3]);
    }
}

// Rotates q and k of qkv [rows][3456] in place. Every head's 72 values are 36 pairs (i, i + 36); pair i < 18 turns by
// frequency i at the patch's row, pair i >= 18 by frequency i - 18 at its column. table = cos [max_pos][18] then
// sin [max_pos][18], BF16. A product of two BF16 values is exact in FP32, so each result is rounded twice at most:
// the FP32 sum, then to BF16. Any grid of 256 threads.
extern "C" __global__ void __launch_bounds__(256)
vit_rope(bf16* qkv, const uint32_t* ids, const bf16* table, int max_pos, int rows) {
    pdl_wait();
    constexpr int PER_ROW = 2 * HEADS * ROPE_PAIRS;
    const long long total = (long long)rows * PER_ROW;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int m = (int)(i / PER_ROW), rest = (int)(i % PER_ROW);
        const int head = rest / ROPE_PAIRS, p = rest % ROPE_PAIRS;  // head 0..15: q, 16..31: k
        const uint32_t id = stream::ld_act_u32(ids + m);
        const int pos = p < ROPE_FREQS ? (int)(id & 0xffffu) : (int)(id >> 16);
        const int f = p % ROPE_FREQS;
        const float c = load_bf16(table + (size_t)pos * ROPE_FREQS + f);
        const float s = load_bf16(table + (size_t)(max_pos + pos) * ROPE_FREQS + f);
        bf16* at = qkv + (size_t)m * QKV + head * HEAD_DIM + p;
        const float a = load_bf16(at), b = load_bf16(at + ROPE_PAIRS);
        at[0] = __float2bfloat16_rn(a * c - b * s);
        at[ROPE_PAIRS] = __float2bfloat16_rn(b * c + a * s);
    }
}

// Attention: a CTA serves 64 query rows of one head (4 warps of 16) and reads the image's keys and values in blocks
// of 64 through two shared-memory stages.
constexpr int QROWS = 64, KEYS = 64;
constexpr int K_PITCH = 88;  // halfwords of one key's row in shared memory
constexpr int K_PARTS = 10, V_PARTS = 9;  // 16-byte copies per key: 72 values of k and 8 zeros, 72 of v

// out[row][head] = softmax(q k^T / sqrt(72)) v over the keys of one image: rows [seg0, seg0 + n) of qkv [..][3456].
// Computes the query rows q0 .. q1 - 1 of the image (relative to seg0), into the same rows of out [..][1152].
// q and k are padded from 72 to 80 with zeros for the k16 steps of the mma. Online softmax over the key blocks, so
// memory does not grow with n. The weights P that multiply v are rounded to BF16; their sum is kept in FP32.
// Grid (ceil((q1 - q0) / 64), 16), 128 threads.
extern "C" __global__ void __launch_bounds__(128)
vit_attend(const bf16* qkv, int seg0, int n, int q0, int q1, bf16* out) {
    pdl_wait();
    __shared__ __align__(16) uint16_t sk[2][KEYS][K_PITCH];
    __shared__ __align__(16) uint16_t sv[2][KEYS][K_PITCH];
    const int head = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int first = q0 + blockIdx.x * QROWS + warp * 16 + g;  // this lane's rows: first and first + 8
    const bf16* head_q = qkv + (size_t)seg0 * QKV + head * HEAD_DIM;

    uint32_t qf[5][4];
#pragma unroll
    for (int s = 0; s < 5; s++) {
        const int d = 16 * s + 2 * q;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int row = first + 8 * h;
            const bool ok = row < q1;
            qf[s][h] = ok && d < HEAD_DIM ? stream::ld_act_u32(head_q + (size_t)row * QKV + d) : 0u;
            qf[s][2 + h] = ok && d + 8 < HEAD_DIM ? stream::ld_act_u32(head_q + (size_t)row * QKV + d + 8) : 0u;
        }
    }

    auto issue = [&](int kb) {
        const int s = kb & 1;
        for (int i = threadIdx.x; i < KEYS * (K_PARTS + V_PARTS); i += 128) {
            const int key = i / (K_PARTS + V_PARTS), part = i % (K_PARTS + V_PARTS);
            const int at = kb * KEYS + key;
            const bool ok = at < n;
            const bf16* row = head_q + (size_t)(ok ? at : 0) * QKV;
            if (part < K_PARTS) {
                const bool have = ok && part < V_PARTS;  // the tenth piece of k is the zero padding
                copy16(&sk[s][key][8 * part], row + HIDDEN + 8 * (have ? part : 0), have ? 16 : 0);
            } else {
                const int p = part - K_PARTS;
                copy16(&sv[s][key][8 * p], row + 2 * HIDDEN + 8 * p, ok ? 16 : 0);
            }
        }
        copy_commit();
    };

    const float ninf = -__int_as_float(0x7f800000);
    const float scale = 0.11785113f;  // 72^-0.5
    float m[2] = {ninf, ninf}, l[2] = {0.f, 0.f};
    float o[V_PARTS][4];
#pragma unroll
    for (int j = 0; j < V_PARTS; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[j][e] = 0.f;

    const int blocks = (n + KEYS - 1) / KEYS;
    issue(0);
    for (int kb = 0; kb < blocks; kb++) {
        if (kb + 1 < blocks) {
            issue(kb + 1);
            copy_wait_but_one();
        } else {
            copy_wait_all();
        }
        __syncthreads();
        const int st = kb & 1;

        // S = q k^T over this block: tile t holds keys 8 t .. 8 t + 7.
        float sc[8][4];
#pragma unroll
        for (int t = 0; t < 8; t++)
#pragma unroll
            for (int e = 0; e < 4; e++) sc[t][e] = 0.f;
#pragma unroll
        for (int s = 0; s < 5; s++) {
            const int d = 16 * s + 2 * q;
#pragma unroll
            for (int t = 0; t < 8; t++) mma(sc[t], qf[s], shared_pair(&sk[st][8 * t + g][d]), shared_pair(&sk[st][8 * t + g][d + 8]));
        }

        // Online softmax for this lane's two rows. Keys past n are masked.
        float mx[2] = {ninf, ninf};
#pragma unroll
        for (int t = 0; t < 8; t++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int at = kb * KEYS + 8 * t + 2 * q + (e & 1);
                sc[t][e] = at < n ? sc[t][e] * scale : ninf;
                mx[e >> 1] = fmaxf(mx[e >> 1], sc[t][e]);
            }
        float alpha[2], sum[2] = {0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int x = 1; x <= 2; x <<= 1) mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], x));
            const float top = fmaxf(m[h], mx[h]);  // finite: every block holds at least one key
            alpha[h] = expf(m[h] - top);
            m[h] = top;
        }
#pragma unroll
        for (int t = 0; t < 8; t++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                sc[t][e] = expf(sc[t][e] - m[e >> 1]);
                sum[e >> 1] += sc[t][e];
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int x = 1; x <= 2; x <<= 1) sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], x);
            l[h] = l[h] * alpha[h] + sum[h];
        }
#pragma unroll
        for (int j = 0; j < V_PARTS; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[j][e] *= alpha[e >> 1];

        // o += P v. P's fragment for keys 16 c .. 16 c + 15 is tiles 2 c and 2 c + 1 of this lane's S.
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const uint32_t p[4] = {pack2(sc[2 * c][0], sc[2 * c][1]), pack2(sc[2 * c][2], sc[2 * c][3]),
                                   pack2(sc[2 * c + 1][0], sc[2 * c + 1][1]), pack2(sc[2 * c + 1][2], sc[2 * c + 1][3])};
            const int k = 16 * c + 2 * q;
#pragma unroll
            for (int j = 0; j < V_PARTS; j++) {
                const int d = 8 * j + g;
                const uint32_t b0 = (uint32_t)sv[st][k][d] | ((uint32_t)sv[st][k + 1][d] << 16);
                const uint32_t b1 = (uint32_t)sv[st][k + 8][d] | ((uint32_t)sv[st][k + 9][d] << 16);
                mma(o[j], p, b0, b1);
            }
        }
        __syncthreads();  // every warp is done with this stage before the next copy into it
    }

#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int row = first + 8 * h;
        if (row >= q1) continue;
        bf16* to = out + (size_t)(seg0 + row) * HIDDEN + head * HEAD_DIM;
        const float inv = 1.f / l[h];
#pragma unroll
        for (int j = 0; j < V_PARTS; j++)
            *reinterpret_cast<uint32_t*>(to + 8 * j + 2 * q) = pack2(o[j][2 * h] * inv, o[j][2 * h + 1] * inv);
    }
}

}  // namespace vit
