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
