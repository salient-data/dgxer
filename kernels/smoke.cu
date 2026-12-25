// Trivial kernels used by the driver-wrapper smoke tests.
#include "common.cuh"

// out[i] = value + i for i < n.
extern "C" __global__ void dgx_fill_iota_u32(uint32_t* out, uint32_t value, uint32_t n) {
    pdl_wait();
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = value + i;
    pdl_launch_dependents();
}

// out[i] = in[i] * mul + add for i < n. Chained after dgx_fill_iota_u32 to
// check that a PDL launch still observes the previous kernel's writes.
extern "C" __global__ void dgx_affine_u32(const uint32_t* in, uint32_t* out, uint32_t mul,
                                          uint32_t add, uint32_t n) {
    pdl_wait();
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * mul + add;
    pdl_launch_dependents();
}

// Tests of the early launch only: out[i] = in[i] for i < n, written late. It lets the next kernel start at once, spins
// for `cycles` clock cycles, and only then writes. A kernel behind it that reads `out` before its wait reads old data.
// Any one-dimensional grid whose blocks all run at the same time: then every write is late.
extern "C" __global__ void dgx_late_copy_u32(const uint32_t* in, uint32_t* out, uint32_t n, uint32_t cycles) {
    pdl_launch_dependents();
    const long long t0 = clock64();
    while (clock64() - t0 < (long long)cycles) {
    }
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = in[i];
}

// The control of those tests: a copy that reads without waiting for the kernel before it, on purpose. Any
// one-dimensional grid.
extern "C" __global__ void dgx_early_copy_u32(const uint32_t* in, uint32_t* out, uint32_t n) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = in[i];
}
