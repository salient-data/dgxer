// Model shapes for the kernels, selected at build time by -DDGX_MODEL (crates/kernels/build.rs).
// The values live in shapes.def (both Qwen models) and muse/shapes.def; this header only picks and derives.
#pragma once

#define DGX_MODEL_QWEN38 1
#define DGX_MODEL_QWEN4 2
#define DGX_MODEL_MUSE 3

#if !defined(DGX_MODEL)
#error "DGX_MODEL is not set: build with DGX_MODEL=qwen38, qwen4 or muse (crates/kernels/build.rs passes it)"
#elif DGX_MODEL == DGX_MODEL_QWEN38
#define DGX_SHAPE(name, qwen38, qwen4) constexpr int name = qwen38;
#elif DGX_MODEL == DGX_MODEL_QWEN4
#define DGX_SHAPE(name, qwen38, qwen4) constexpr int name = qwen4;
#elif DGX_MODEL == DGX_MODEL_MUSE
#define DGX_SHAPE(name, value) constexpr int name = value;
#else
#error "DGX_MODEL has an unknown value"
#endif

namespace dgx_shape {
// shapes.def's MAX_CTX is the longest context any build of the kernels serves. crates/kernels/build.rs also compiles
// Qwen4's kernels for a shorter one, with -DDGX_KERNELS_MAX_CTX=<tokens>; the kernels then see that value as MAX_CTX.
#if DGX_MODEL == DGX_MODEL_MUSE
#include "muse/shapes.def"
#elif defined(DGX_KERNELS_MAX_CTX)
#define MAX_CTX MAX_CTX_CEILING
#include "shapes.def"
#undef MAX_CTX
constexpr int MAX_CTX = DGX_KERNELS_MAX_CTX;
static_assert(MAX_CTX < MAX_CTX_CEILING, "DGX_KERNELS_MAX_CTX is for a context shorter than the model's own MAX_CTX");
#else
#include "shapes.def"
#endif

// Derived values.
constexpr int GROUP = NQ / NKV;              // query heads per KV head (GQA)
constexpr int GDN_RATIO = NV / NK;           // GDN value heads per key head
constexpr int GDN_QKV = 2 * NK * GDN_DIM + NV * GDN_DIM;  // conv width: q, k, v
constexpr int GDN_VDIM = NV * GDN_DIM;       // value / z width
constexpr int XW = HC * HIDDEN;              // hyper-connection stream width
constexpr int EXP_PER_LANE = NEXP / 32;      // experts one warp lane scans
// PLE rows. One row is one n-gram head's slice of the embedding: PLE_HEAD values (qwen38 160, qwen4 128).
// Qwen3.8 stores them as FP8 (1 byte a value, plus one BF16 scale for the table); Qwen4 as plain BF16
// (2 bytes a value, no scale). PLE_ROW_BYTES is the row as the gather kernel copies it and ple_kv reads it.
constexpr int PLE_HEAD = PLE_DIM / NGRAM_HEADS;
constexpr bool PLE_BF16 = DGX_MODEL == DGX_MODEL_QWEN4;
constexpr int PLE_ROW_BYTES = PLE_BF16 ? 2 * PLE_HEAD : PLE_HEAD;  // qwen38 160, qwen4 256

static_assert(NQ % NKV == 0, "query heads must split evenly over KV heads");
static_assert(NV % NK == 0, "GDN value heads must split evenly over key heads");
static_assert(NEXP % 32 == 0, "per-lane expert scans assume a multiple of 32 experts");
static_assert(HIDDEN % 256 == 0, "hidden-width kernels assume a multiple of 256");
static_assert(INTER % 128 == 0, "expert GEMM tiles assume a multiple of 128");
static_assert(PLE_DIM % NGRAM_HEADS == 0, "the PLE embedding must split evenly over the n-gram heads");
static_assert(PLE_ROW_BYTES % 16 == 0, "the PLE gather copies a row as whole uint4");
}  // namespace dgx_shape

#undef DGX_SHAPE

// Per-channel FP8 row scales (option A). In Qwen4 builds the
// kernels that read per-channel FP8 weights take one more argument, `rowscale` (f32 per weight row, or nullptr for
// weights without row scales); the K-complete FP32 sum of weight row n is multiplied by rowscale[n] once, before any
// BF16 rounding, quantization or SwiGLU. Qwen3.8 builds compile all of it out: the macros expand to nothing (APPLY
// to its value), so their code is unchanged.
//   DGX_RS_PARAM          ", const float* __restrict__ rowscale" in a parameter list
//   DGX_RS_ARG            ", rowscale" in an argument list
//   DGX_RS_NULL           ", nullptr": a caller whose weights never carry row scales (mixers)
//   DGX_RS_APPLY(v, n)    v * rowscale[n] when rowscale is set, else v
//   DGX_RS_PASS(p)        ", (p)": pass a specific row-scale pointer
//   DGX_RS_ONLY(...)      the arguments in Qwen4 builds, nothing in Qwen3.8 builds
#if DGX_MODEL == DGX_MODEL_QWEN4
#define DGX_RS_PARAM , const float* __restrict__ rowscale
#define DGX_RS_ARG , rowscale
#define DGX_RS_NULL , nullptr
#define DGX_RS_PASS(p) , (p)
#define DGX_RS_ONLY(...) __VA_ARGS__
#define DGX_RS_APPLY(v, n) ((rowscale) ? (v) * __ldg((rowscale) + (n)) : (v))
#else
#define DGX_RS_PARAM
#define DGX_RS_ARG
#define DGX_RS_NULL
#define DGX_RS_PASS(p)
#define DGX_RS_ONLY(...)
#define DGX_RS_APPLY(v, n) (v)
#endif
