// Streaming-read bandwidth probe: the load pattern every weight-streaming
// kernel uses. Each thread issues UNROLL independent 16-byte non-allocating
// loads per iteration over a grid-stride loop. Launch with a grid that is a
// multiple of the 48 SMs; one 512-thread block per SM saturates DRAM on GB10.
#include "common.cuh"

namespace {
constexpr int UNROLL = 4;
}

// Reads n_vec 16-byte vectors from src. The XOR of everything read goes to
// sink[blockIdx.x] so the compiler cannot drop the loads; callers ignore it.
extern "C" __global__ void __launch_bounds__(512)
dgx_stream_read(const uint4* __restrict__ src, uint64_t n_vec, uint32_t* __restrict__ sink) {
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t acc = 0;
    for (; i + (UNROLL - 1) * stride < n_vec; i += UNROLL * stride) {
        uint4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) v[u] = ld_stream_u4(src + i + u * stride);
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n_vec; i += stride) {
        uint4 v = ld_stream_u4(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // Warp-reduce, then one atomic per warp keeps the sink write negligible.
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) atomicXor(sink + blockIdx.x, acc);
}
