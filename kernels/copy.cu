// Copy drafts: building, extending and querying the per-lane copy
// index (layout and rules in copy.cuh). The host side is
// crates/engine/src/copy_index.rs. Lane s's history starts at
// hist + s * ctx_max and its table at table + s * (COPY_BUCKET_WORDS << nb_log2);
// hlen[s] is its history length.
#include "common.cuh"
#include "copy.cuh"

// Clears `words` u32 of a table (a lane's, before its prompt build).
extern "C" __global__ void copy_index_clear(uint32_t* table, long long words) {
    pdl_wait();
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < words; i += (long long)gridDim.x * blockDim.x)
        table[i] = 0;
}

// Indexes lane `lane`'s first n history tokens (its prompt, already in hist):
// every end position e in [k, n], one thread each (grid-stride; the result does
// not depend on the order). Thread 0 sets hlen[lane] = n.
extern "C" __global__ void copy_index_build(const uint32_t* hist, uint32_t* table, uint32_t* hlen, int lane, int n,
                                            int ctx_max, int k, int nb_log2) {
    pdl_wait();
    const uint32_t* h = hist + (size_t)lane * ctx_max;
    uint32_t* t = table + ((size_t)lane * COPY_BUCKET_WORDS << nb_log2);
    for (long long e = k + blockIdx.x * (long long)blockDim.x + threadIdx.x; e <= n; e += (long long)gridDim.x * blockDim.x)
        copyix::insert(h, t, (uint32_t)e, k, nb_log2);
    if (blockIdx.x == 0 && threadIdx.x == 0) hlen[lane] = n;
}

// Appends each lane's committed tokens (lane s: n_new[s] tokens at
// toks[s * tok_stride ..]) to its history and indexes the new end positions in
// order. Tokens past ctx_max are dropped. Grid 1 x lanes (rounded up to 32, at most 64): thread s is lane s.
extern "C" __global__ void copy_append(uint32_t* hist, uint32_t* table, uint32_t* hlen, const int32_t* toks,
                                       const uint32_t* n_new, int tok_stride, int lanes, int ctx_max, int k, int nb_log2) {
    pdl_wait();
    const int s = threadIdx.x;
    if (s >= lanes) return;
    uint32_t* h = hist + (size_t)s * ctx_max;
    uint32_t* t = table + ((size_t)s * COPY_BUCKET_WORDS << nb_log2);
    uint32_t n = hlen[s];
    const uint32_t m = n_new[s];
    for (uint32_t j = 0; j < m && n < (uint32_t)ctx_max; ++j) {
        h[n++] = (uint32_t)toks[s * tok_stride + j];
        if (n >= (uint32_t)k) copyix::insert(h, t, n, k, nb_log2);
    }
    hlen[s] = n;
}

// Each lane's copy proposal at its current history length (copyix::lookup):
// out_tok[s * COPY_MAX_W + j] for j < out_n[s], with the chosen end position
// and match length in out_pos[s] / out_len[s] (0 / 0: none). width[s] = 0
// skips the lane (off, silenced or constrained). Grid 1 x lanes (rounded up to 32, at most 64): thread s is lane s.
extern "C" __global__ void copy_propose(const uint32_t* hist, const uint32_t* table, const uint32_t* hlen,
                                        const uint32_t* width, int lanes, int ctx_max, int k, int nb_log2, uint32_t c_min,
                                        int32_t* out_tok, uint32_t* out_n, uint32_t* out_pos, uint32_t* out_len) {
    pdl_wait();
    const int s = threadIdx.x;
    if (s >= lanes) return;
    const uint32_t* h = hist + (size_t)s * ctx_max;
    const uint32_t* t = table + ((size_t)s * COPY_BUCKET_WORDS << nb_log2);
    const copyix::Proposal p = copyix::lookup(h, t, hlen[s], k, nb_log2, width[s], c_min);
    for (uint32_t j = 0; j < p.n; ++j) out_tok[s * COPY_MAX_W + j] = (int32_t)h[p.pos + j];
    out_n[s] = p.n;
    out_pos[s] = p.pos;
    out_len[s] = p.len;
}
