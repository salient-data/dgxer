// Non-finite scan for the prefix cache (non-finite containment, insert check).
//
// Before the host caches a finished turn's KV pages and its recurrent-state snapshot, it scans the newly cached
// regions for a non-finite value, so that a request whose state went NaN or Inf can never hand that state to a later
// request through the cache. The sampler's per-row check (sample_prep STATUS_NONFINITE) catches every case where the
// non-finite value reaches the output; this scan closes the remaining case, in which it sits only in cached state the
// last sampled row never read.
//
// nonfinite_scan(base, bytes_per_region, regions, n_regions, kind, flag): region i is the bytes_per_region bytes at
// base + regions[i] * bytes_per_region (a KV page index, or a snapshot slot index). kind 0: FP8 E4M3 (non-finite =
// the NaN codes 0x7f / 0xff; E4M3 has no Inf); kind 1: BF16 (exponent all ones: NaN or Inf). Sets *flag = 1 if any
// element is non-finite; never clears it (the host zeroes it before a scan). bytes_per_region is a multiple of 16
// and base 16-byte aligned. Grid (n_regions, any) x 256 threads; each block strides its region in 16-byte vectors.

#include <cstdint>

__device__ __forceinline__ bool nf_fp8_word(uint32_t w) {
    // A byte is 0x7f or 0xff exactly when its low 7 bits are all ones.
#pragma unroll
    for (int b = 0; b < 4; ++b)
        if (((w >> (8 * b)) & 0x7fu) == 0x7fu) return true;
    return false;
}

__device__ __forceinline__ bool nf_bf16_word(uint32_t w) {
    return ((w & 0x7f80u) == 0x7f80u) || (((w >> 16) & 0x7f80u) == 0x7f80u);
}

extern "C" __global__ void __launch_bounds__(256)
nonfinite_scan(const uint8_t* __restrict__ base, unsigned long long bytes_per_region, const uint32_t* __restrict__ regions,
               uint32_t n_regions, uint32_t kind, uint32_t* flag) {
    const uint32_t i = blockIdx.x;
    if (i >= n_regions) return;
    const uint4* r = reinterpret_cast<const uint4*>(base + (unsigned long long)regions[i] * bytes_per_region);
    const unsigned long long n = bytes_per_region / 16;
    bool bad = false;
    for (unsigned long long v = (unsigned long long)blockIdx.y * blockDim.x + threadIdx.x; v < n && !bad;
         v += (unsigned long long)gridDim.y * blockDim.x) {
        const uint4 q = __ldcs(r + v);
        bad = kind == 0 ? (nf_fp8_word(q.x) || nf_fp8_word(q.y) || nf_fp8_word(q.z) || nf_fp8_word(q.w))
                        : (nf_bf16_word(q.x) || nf_bf16_word(q.y) || nf_bf16_word(q.z) || nf_bf16_word(q.w));
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicOr(flag, 1u);
}
