// Copy drafts: per-lane token history and n-gram index on the device.
// Device helpers shared by kernels/copy.cu and the round kernels; the CPU
// reference is crates/engine/src/copy_index.rs (`CpuCopyIndex`), which must
// follow these rules exactly.
//
// History: lane s's tokens (prompt + committed) at hist[s * ctx_max + i].
// Index: per lane 2^nb_log2 buckets of COPY_BUCKET_WORDS u32. A bucket holds
// the COPY_WAYS largest end positions e inserted into it, sorted descending, 0
// = empty; the last word counts inserts (diagnostics only). End position e
// keys the K-gram hist[e - K .. e) and names its continuation hist[e ..). An
// index of length n holds every e in [K, n]. Keys are not stored: a lookup
// confirms a candidate by re-reading the history.
//
// Inserts are lock-free (copy_insert): the value cascades down the slots by
// atomicMax, carrying the displaced smaller value. Each slot only grows and
// every value is either kept or dropped off the end, so the final bucket is the
// COPY_WAYS largest distinct positions in descending order whatever the insert
// order. Lookups therefore depend only on the token sequence, never on thread
// timing (sampled output depends on which drafts are verified).
#pragma once

#include <stdint.h>

#define COPY_WAYS 7
#define COPY_BUCKET_WORDS 8
#define COPY_MAX_K 32
// A proposal's longest continuation; out_tok rows are COPY_MAX_W wide.
#define COPY_MAX_W 32
// A candidate's match is extended backward to at most this many tokens.
#define COPY_MAX_MATCH 32

namespace copyix {

// FNV-1a over the K tokens, then a 64-bit finaliser; the bucket is the low bits.
__device__ __forceinline__ uint32_t bucket_of(const uint32_t* key, int k, int nb_log2) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < k; ++i) {
        h ^= key[i];
        h *= 0x100000001b3ull;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (uint32_t)(h & ((1ull << nb_log2) - 1));
}

// Inserts end position e (K <= e <= the history length) into the lane's table.
__device__ __forceinline__ void insert(const uint32_t* hist, uint32_t* table, uint32_t e, int k, int nb_log2) {
    uint32_t* b = table + (size_t)bucket_of(hist + e - k, k, nb_log2) * COPY_BUCKET_WORDS;
    uint32_t v = e;
    for (int i = 0; i < COPY_WAYS && v != 0; ++i) {
        const uint32_t old = atomicMax(b + i, v);
        v = old < v ? old : v;
    }
    atomicAdd(b + COPY_WAYS, 1u);
}

struct Proposal {
    uint32_t pos;  // the chosen end position p (0: none)
    uint32_t len;  // its match length L (K .. COPY_MAX_MATCH)
    uint32_t n;    // continuation tokens hist[p .. p + n)
};

// The lane's proposal at history length n: among the bucket's positions p < n
// whose K-gram equals the last K tokens, the longest backward match (capped at
// COPY_MAX_MATCH), then the latest p. The continuation is min(width, n - p)
// tokens, so it may overlap the lane's own tail but never passes n. None when
// n < K, nothing matches, or the continuation is shorter than c_min.
__device__ __forceinline__ Proposal lookup(const uint32_t* hist, const uint32_t* table, uint32_t n, int k,
                                           int nb_log2, uint32_t width, uint32_t c_min) {
    Proposal best = {0, 0, 0};
    if (n < (uint32_t)k || width == 0) return best;
    const uint32_t* key = hist + n - k;
    const uint32_t* b = table + (size_t)bucket_of(key, k, nb_log2) * COPY_BUCKET_WORDS;
    for (int i = 0; i < COPY_WAYS; ++i) {
        const uint32_t p = ((volatile const uint32_t*)b)[i];
        if (p == 0) break;  // sorted descending: the rest are empty
        if (p >= n) continue;
        bool eq = true;
        for (int j = 0; j < k && eq; ++j) eq = hist[p - k + j] == key[j];
        if (!eq) continue;
        uint32_t l = k;
        while (l < COPY_MAX_MATCH && l < p && hist[p - l - 1] == hist[n - l - 1]) ++l;
        if (l > best.len) best = {p, l, 0};  // equal length: the earlier (larger) p stays
    }
    if (best.pos == 0) return best;
    uint32_t c = n - best.pos;
    if (c > width) c = width;
    if (c > COPY_MAX_W) c = COPY_MAX_W;
    if (c < c_min) return {0, 0, 0};
    best.n = c;
    return best;
}

}  // namespace copyix
