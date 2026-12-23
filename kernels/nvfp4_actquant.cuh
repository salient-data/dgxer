#pragma once
// NVFP4 activation block scale: device helpers for the prefill MoE quantisers.
//
// global_scales() turns a row's activation input scale into the pair (GS, GSI).
// block_scale() turns the largest magnitude of a 16-value block into the block's
// E4M3 scale byte and the f32 multiplier M that the caller applies to each value
// before the E2M1 conversion.
//
// Every result is bit-contractual. The rules that keep it so:
//   * Each f32 operation is rounded on its own. Products use __fmul_rn and
//     quotients __fdiv_rn, which the compiler never contracts into an FMA and
//     never replaces with an approximation.
//   * The block scale multiplies by RN(1/6); it never divides by 6.
//   * The order of operations below is the required order. Do not reassociate.
//
// Both functions are pure: registers only, no memory, no warp collectives, no
// barriers. Any subset of threads may call them under divergence.

#include <stdint.h>
#include <cuda_fp8.h>

namespace nvfp4act {

// Function A. GS = RN(1 / in_scale). GSI = RN(1 / GS), except that a zero GS
// (either sign) is replaced by 1e8 first, so GSI is then RN(1e-8), not infinity.
// GSI is the reciprocal of the reciprocal; it is not always bit-equal to in_scale.
__device__ __forceinline__ void global_scales(float in_scale, float* gs, float* gs_inv)
{
    const float k_one = 1.0f;
    const float k_zero_guard = 1.0e8f;  // exact in f32: bits 0x4CBEBC20

    const float g = __fdiv_rn(k_one, in_scale);
    const float denom = (g == 0.0f) ? k_zero_guard : g;      // true for +0 and -0
    *gs = g;
    *gs_inv = __fdiv_rn(k_one, denom);
}

// Function B. amax is the block's largest magnitude (>= +0, never NaN at the
// call sites). gs and gs_inv come from global_scales() or from the caller's own
// unguarded pair. Returns the E4M3 code (0..255); *value_mul receives M.
__device__ __forceinline__ uint32_t block_scale(float amax, float gs, float gs_inv, float* value_mul)
{
    const float k_one = 1.0f;
    const float k_sixth = 0x1.555556p-3f;              // RN(1/6), bits 0x3E2AAAAB (exact literal)
    const float k_e4m3_max = 448.0f;
    const float k_zero_guard = 1.0e8f;                // exact in f32: bits 0x4CBEBC20

    // Step 1: two separately rounded products, in this order.
    const float per_six = __fmul_rn(amax, k_sixth);
    const float scaled = __fmul_rn(gs, per_six);

    // Step 2: clamp to [-448, 448]. fmaxf drops a NaN operand, so a NaN product
    // (for example inf * 0) becomes -448 before the upper bound is applied.
    const float clamped = fminf(fmaxf(scaled, -k_e4m3_max), k_e4m3_max);

    // Step 3: saturating round-to-nearest-even to E4M3 (hardware conversion).
    // The input is finite and within range, so saturation never triggers here;
    // the sign of zero is kept (-0 gives 0x80).
    const __nv_fp8_storage_t code = __nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3);

    // Step 4: exact value of the stored byte, then one rounded product with GSI.
    __nv_fp8_e4m3 stored;
    stored.__x = code;
    const float decoded = static_cast<float>(stored);
    const float block_value = __fmul_rn(decoded, gs_inv);

    // Step 5: M = RN(1 / block_value), with a zero (either sign) replaced by 1e8,
    // so a zero scale byte gives M = RN(1e-8) rather than infinity.
    const float denom = (block_value == 0.0f) ? k_zero_guard : block_value;
    *value_mul = __fdiv_rn(k_one, denom);

    return static_cast<uint32_t>(code);
}

}  // namespace nvfp4act

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda_fp8.h>.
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
