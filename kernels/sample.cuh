// Shared definitions of the sampling kernels (sample.cu) and the MTP draft
// pick (mtp.cu): the host-mirrored structs (crates/spec, dgx_spec::sample),
// the keyed Philox noise and the fixed-order block reductions.
#pragma once
#include "common.cuh"

namespace samp {

constexpr int MAX_CAND = 64;
constexpr int MAX_OUT = 32;     // tokens per sequence per round: drafts + 1
constexpr int PREP_THREADS = 512;
constexpr int ACC_THREADS = 512;

enum : int32_t {
    MODE_GREEDY = 0,      // argmax only
    MODE_LIST = 1,        // p given as a list of (id, prob)
    MODE_FULL = 2,        // p(x) = kept(x) ? exp(l(x)/T - m) * inv_z : 0
};
// STATUS_NONFINITE: the row's logits hold a NaN or +Inf (sample_prep; non-finite containment).
enum : int32_t { STATUS_OK = 0, STATUS_NEED_FULL = 1, STATUS_NO_TOKEN = 2, STATUS_LANE_OFF = 3, STATUS_NONFINITE = 4 };
// SampleSeq::n_draft of a lane that is off: sample_accept emits
// nothing for it, leaves its last_token, and reports STATUS_LANE_OFF.
constexpr uint32_t SEQ_OFF = 0xFFFFFFFFu;

}  // namespace samp

// Per-sequence parameters for the round. Mirrored in crates/spec (SampleSeq).
struct SampleSeq {
    uint32_t row_start;
    uint32_t n_draft;     // drafts to verify; rows used = n_draft + 1; <= 15
    uint32_t pos0;        // position produced by row_start
    float temperature;    // <= 0: greedy
    int32_t top_k;        // <= 0: off
    float top_p;          // >= 1: off
    float min_p;          // <= 0: off
    uint32_t _pad;
    uint64_t seed;
};

// sample_prep's per-row result. Mirrored in crates/spec (SampleRow).
struct SampleRow {
    int32_t mode;
    int32_t status;
    int32_t argmax;       // greedy token (all modes)
    int32_t n;            // MODE_LIST: entries in ids/p
    float temp;           // MODE_FULL: the temperature T (1 for greedy)
    float m;              // MODE_FULL: max of l/T over allowed tokens
    uint32_t thr_key;     // MODE_FULL: kept iff key(l/T) >= thr_key
    float inv_z;          // MODE_FULL: 1 / sum over kept of exp(l/T - m)
    int32_t ids[samp::MAX_CAND];
    float p[samp::MAX_CAND];
};

// Draft distribution q for the token drafted at each row. Mirrored in crates/spec.
struct SampleDraft {
    const int32_t* tokens;     // [R]: draft token verified at row r (target ids)
    int32_t q_mode;            // 0: one-hot at the token (greedy draft); 1: sparse; 2: dense
    int32_t q_k;               // sparse: entries per row
    const int32_t* q_ids;      // sparse: [R][q_k] target ids, -1 = unused
    const float* q_p;          // sparse: [R][q_k]
    const float* q_dense;      // dense: [R][q_vocab] over the draft vocabulary
    const int32_t* t2d;        // dense: [V] target id -> draft vocabulary row, -1 = absent
    int32_t q_vocab;
    int32_t _pad;
};

// One sequence's result in the host ring. `tag` is written last, after a
// system-scope fence, so a host that sees the round's tag sees the tokens.
struct SampleOut {
    uint32_t tag;
    uint32_t n_tokens;    // accepted drafts + 1 (0 on error)
    int32_t status;
    uint32_t n_accepted;  // drafts accepted
    int32_t tokens[samp::MAX_OUT];
};

namespace samp {

// ---- keyed randomness ---------------------------------------------------------

__device__ __forceinline__ uint4 philox(uint4 c, uint2 k) {
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        const uint32_t lo0 = 0xD2511F53u * c.x, hi0 = __umulhi(0xD2511F53u, c.x);
        const uint32_t lo1 = 0xCD9E8D57u * c.z, hi1 = __umulhi(0xCD9E8D57u, c.z);
        c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k.x += 0x9E3779B9u;
        k.y += 0xBB67AE85u;
    }
    return c;
}

__device__ __forceinline__ uint4 philox_at(uint64_t seed, uint32_t pos, uint32_t group, uint32_t stream) {
    return philox(make_uint4(pos, group, stream, 0), make_uint2((uint32_t)seed, (uint32_t)(seed >> 32)));
}

__device__ __forceinline__ uint32_t word(const uint4& r, int i) {
    return i == 0 ? r.x : i == 1 ? r.y : i == 2 ? r.z : r.w;
}

// Uniform in (0, 1): 24 random bits, centred in their interval.
__device__ __forceinline__ float unit(uint32_t w) { return ((float)(w >> 8) + 0.5f) * (1.0f / 16777216.0f); }

__device__ __forceinline__ float uniform(uint64_t seed, uint32_t pos, uint32_t token, uint32_t stream) {
    return unit(word(philox_at(seed, pos, token >> 2, stream), token & 3));
}

// ---- helpers ------------------------------------------------------------------

// Order-preserving map of a float to u32 (larger float -> larger key).
__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ bool allowed(const uint32_t* mask, int words, int row, int id) {
    return mask == nullptr || ((mask[(size_t)row * words + (id >> 5)] >> (id & 31)) & 1u);
}

// (value, id) with "better" = larger value, then smaller id.
struct Best {
    float v;
    int32_t id;
};
__device__ __forceinline__ Best better(Best a, Best b) {
    return (b.v > a.v || (b.v == a.v && (unsigned)b.id < (unsigned)a.id)) ? b : a;
}

template <int NT>
__device__ Best block_best(Best b, Best* sm) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        Best x{__shfl_xor_sync(0xffffffffu, b.v, o), __shfl_xor_sync(0xffffffffu, b.id, o)};
        b = better(b, x);
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = b;
    __syncthreads();
    Best r = sm[0];
#pragma unroll
    for (int w = 1; w < NT / 32; ++w) r = better(r, sm[w]);
    return r;
}

// Fixed-order sums: warp butterfly, then warp partials in warp order.
template <int NT, typename T>
__device__ T block_sum(T v, T* sm) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    T r = 0;
#pragma unroll
    for (int w = 0; w < NT / 32; ++w) r += sm[w];
    return r;
}

}  // namespace samp
