// NVFP4 products on the tensor cores, for Muse Glimmer's kernels.
//
// The PTX ISA 9.0 (9.7.14.3) gives the form D = (A * scale_A) * (B * scale_B) + C. It leaves the order and the rounding
// of the sum open.
//
// mma_fp4 has the same instruction and operands as moepf::mma_fp4 of ../moe_prefill.cu, which a Muse build does not
// compile.
#pragma once
#include <stdint.h>

namespace muse {

// D += A * B for one m16n8k64 tile, E2M1 codes with one UE4M3 scale for 16 inputs.
//   a0, a1   the 8 codes of rows g and g + 8 at inputs 8t .. 8t + 7 (lane = 4g + t)
//   a2, a3   the same at inputs 32 + 8t ..
//   b0, b1   column g at inputs 8t .. and 32 + 8t ..
//   sfa      the four scales of row g + 8 * (lane & 1);  sfb: those of column g
// Codes may stand in any order inside a word, if a and b use the same one.
__device__ __forceinline__ void mma_fp4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                        uint32_t sfa, uint32_t sfb) {
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}

// bmul2, fp4x2 and fp8x2 do what moe::bmul2, moe::fp4x2 and moe::fp8x2 of ../moe.cu do, which a Muse build does not compile.

// a * b + (-0) on BF16 pairs: the exact product, if it fits.
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
    return r;
}

// E4M3 bytes 0 and 2 of w as a BF16 pair. The bits land in BF16's exponent and mantissa, 2^120 corrects the exponent.
__device__ __forceinline__ uint32_t fp8x2(uint32_t w) {
    return bmul2(((w & 0x007F007Fu) << 4) | ((w & 0x00800080u) << 8), 0x7B807B80u);
}

// The E2M1 codes at bits s and s + 16 of w, times the BF16 pair f: exact, code x scale has at most 6 significant bits.
__device__ __forceinline__ uint32_t fp4x2(uint32_t w, int s, uint32_t f) {
    const uint32_t v = w >> s;
    return bmul2(bmul2(((v & 0x00070007u) << 6) | ((v & 0x00080008u) << 12), 0x7E807E80u), f);
}

__device__ __forceinline__ uint32_t part(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// Two values to one byte of E2M1 codes, `lo` in the low nibble: nearest, ties to even, cut off at 6.
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
    uint16_t r;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u16.u8 %0, t; }" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
// Eight values to one word of codes in the packed tile's order: value i at nibble {0, 4, 1, 5, 2, 6, 3, 7}[i]. Then both operands of
// mma_fp4 hold the inputs in the same order. e2m1x2 and fp4_word do what moepf::e2m1x2 and moepf::pack_t4 of ../moe_prefill.cu do.
__device__ __forceinline__ uint32_t fp4_word(const float (&v)[8]) {
    return e2m1x2(v[0], v[2]) | e2m1x2(v[4], v[6]) << 8 | e2m1x2(v[1], v[3]) << 16 | e2m1x2(v[5], v[7]) << 24;
}

// 16 bytes from global to shared memory, through L2 only; groups of copies, and the wait until at most N of this
// thread's groups are still out.
__device__ __forceinline__ void cp_async16(void* smem, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(g));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

}  // namespace muse
