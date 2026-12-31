// What moves data for Muse Glimmer's drafter (DFlash2). Nothing here computes a value; every result is equal bits or it is wrong.
//
//   muse_draft_taps    the big model's state behind one of five layers, into its place in the projection's input
//   muse_draft_wide    BF16 rows as FP32: the blocks' embedded tokens become the state that the first norm reads
//   muse_draft_keep    the keys and values of accepted rows, from their waiting place into the session's ring
//   muse_draft_blocks  which sessions get a block of 16 places in this round, and the blocks' tokens
//   muse_draft_store   the drafts that were chosen, into the round's state, where the next round checks them
//
// The round's state is defined in ../round.cu, which knows no layer of a model. The kernels here take the addresses of the
// fields they need, as sample_accept does, so nothing shared changes.
//
// The ring: [lane][layer 5][key-value head 8][slot 2048][K 128 | V 128] BF16. Slot p % 2048 holds position p. A row waits as
// [layer 5][key-value head 8][K 128 | V 128], the same pieces in the same order.
#include "common.cuh"
#include "sample.cuh"
#include "stream.cuh"

namespace musedraft {

constexpr int HIDDEN = dgx_shape::HIDDEN, TAPS = 5, LAYERS = 5, NKV = 8, RING = 2048, BLOCK = 16, DRAFTS = BLOCK - 1, LANES = 8;
constexpr int VOCAB = 202048, MASK = 201818;
constexpr int PIECES = LAYERS * NKV, PIECE_U4 = 2 * dgx_shape::HEAD_DIM / 8;  // a head's key and value: 32 times 16 bytes
constexpr int ROUND_DRAFTS = 31, ROUND_RING = 32;                             // RND_MAX_DRAFT and RND_RING of ../round.cu
constexpr uint32_t CAP_DEPTH = 0xffu;                                         // RND_CAP_DEPTH
static_assert(HIDDEN == 6656 && PIECE_U4 == 32, "dgx_kernels::muse::draft mirrors them");

}  // namespace musedraft

// h [rows][6656] BF16; out: the place's first value in [rows][5 x 6656] BF16. Grid (rows), 416 threads.
extern "C" __global__ void muse_draft_taps(const uint16_t* h, uint16_t* out) {
    using namespace musedraft;
    pdl_wait();
    pdl_launch_dependents();
    const uint4* from = reinterpret_cast<const uint4*>(h + (size_t)blockIdx.x * HIDDEN);
    uint4* to = reinterpret_cast<uint4*>(out + (size_t)blockIdx.x * (TAPS * HIDDEN));
    for (int i = threadIdx.x; i < HIDDEN / 8; i += blockDim.x) to[i] = stream::ld_act_u4(from + i);
}

// x [rows][ldx] BF16, out [rows][ldo] FP32: the same numbers. Rows start at multiples of 16 bytes. Grid (rows), 416 threads.
extern "C" __global__ void muse_draft_wide(const uint16_t* x, int ldx, float* out, int ldo) {
    using namespace musedraft;
    pdl_wait();
    pdl_launch_dependents();
    const uint4* from = reinterpret_cast<const uint4*>(x + (size_t)blockIdx.x * ldx);
    uint4* to = reinterpret_cast<uint4*>(out + (size_t)blockIdx.x * ldo);
    for (int i = threadIdx.x; i < HIDDEN / 8; i += blockDim.x) {
        const uint4 v = stream::ld_act_u4(from + i);
        to[2 * i] = make_uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u);
        to[2 * i + 1] = make_uint4(v.z << 16, v.z & 0xffff0000u, v.w << 16, v.w & 0xffff0000u);
    }
}

// list [n] {first row, rows, position of the first row, lane}. take [n]: so many of a session's rows are kept, from the first one on; null: all.
// No two rows of a launch may share a slot. Grid (rows), 256 threads.
extern "C" __global__ void muse_draft_keep(const uint16_t* waiting, const int4* list, int n, const uint32_t* take, uint16_t* ring) {
    using namespace musedraft;
    pdl_wait();
    pdl_launch_dependents();
    const int row = blockIdx.x;
    int lane = -1, pos = 0;
    for (int i = 0; i < n; ++i) {
        const uint4 d = stream::ld_act_u4(list + i);
        const uint32_t rows = take ? min(d.y, stream::ld_act_u32(take + i)) : d.y;
        if (row >= (int)d.x && row < (int)(d.x + rows)) {
            lane = (int)d.w;
            pos = (int)d.z + row - (int)d.x;
        }
    }
    if (lane < 0) return;
    const uint4* from = reinterpret_cast<const uint4*>(waiting) + (size_t)row * (PIECES * PIECE_U4);
    uint4* to = reinterpret_cast<uint4*>(ring) + ((size_t)lane * PIECES * RING + pos % RING) * PIECE_U4;
    for (int i = threadIdx.x; i < PIECES * PIECE_U4; i += blockDim.x)
        to[(size_t)(i / PIECE_U4) * RING * PIECE_U4 + i % PIECE_U4] = stream::ld_act_u4(from + i);
}

// active, len, last_token: fields of the round's state, one value for each of n lanes. A block stands at the positions len .. len + 15, so a session
// that has no room for them in the context (limit) gets none.
// list [8] {lane, len, last token, 0}, the blocks in rising order of their lanes, {-1, 0, 0, 0} behind them; count: how many; tokens [8][16].
// branch: the SWITCH over the number of blocks; 0 outside a graph. Grid 1 x 32 threads.
extern "C" __global__ void muse_draft_blocks(const uint32_t* active, const uint32_t* len, const int32_t* last_token, int n, uint32_t limit,
                                             cudaGraphConditionalHandle branch, int4* list, uint32_t* count, int32_t* tokens) {
    using namespace musedraft;
    pdl_wait();
    if (threadIdx.x == 0) {
        int k = 0;
        for (int s = 0; s < n && k < LANES; ++s) {
            const uint32_t at = stream::ld_act_u32(len + s);
            if (!stream::ld_act_u32(active + s) || at + BLOCK > limit) continue;
            const int32_t last = (int32_t)stream::ld_act_u32(last_token + s);
            list[k] = make_int4(s, (int)at, last, 0);
            for (int i = 0; i < BLOCK; ++i) tokens[k * BLOCK + i] = i ? MASK : last;
            ++k;
        }
        *count = k;
        for (int i = k; i < LANES; ++i) {
            list[i] = make_int4(-1, 0, 0, 0);
            for (int j = 0; j < BLOCK; ++j) tokens[i * BLOCK + j] = MASK;
        }
        if (branch) cudaGraphSetConditional(branch, k);
    }
    pdl_launch_dependents();
}

// drafts [8][15]: the walk's choices for each block of the list. The other arguments are the round's: cap, emitted_total, active, n_drafts, draft_tok,
// draft_q_ids and draft_q_p are fields of its state, room and ring are host memory (tokens a session may still give, 0: no limit; the drafts as the host
// sees them). A draft is a single candidate with q = 1, the form of round_copy. The drafts end in front of a value that is no token.
// Behind this kernel no session is active, also none without a block: round_draft_continue would give it one draft, and an old one.
// Grid 1 x 512 threads.
extern "C" __global__ void muse_draft_store(const int4* list, const uint32_t* count, const int32_t* drafts, int n, const uint32_t* cap, const uint32_t* room,
                                            const uint32_t* emitted_total, uint32_t* active, uint32_t* n_drafts, int32_t* draft_tok, int32_t* draft_q_ids,
                                            float* draft_q_p, int32_t* ring) {
    using namespace musedraft;
    __shared__ int s_lane[LANES], s_n[LANES];
    pdl_wait();
    const int t = threadIdx.x, k = min((int)stream::ld_act_u32(count), LANES);
    if (t < LANES) {
        int lane = -1, d = 0;
        if (t < k) {
            lane = (int)stream::ld_act_u4(list + t).x;
            d = min(DRAFTS, (int)(stream::ld_act_u32(cap + lane) & CAP_DEPTH));
            const uint32_t budget = *(volatile const uint32_t*)(room + lane), done = stream::ld_act_u32(emitted_total + lane);
            // The model's own token of the next round takes one place of the room.
            if (budget) d = min(d, budget > done ? (int)min(budget - done - 1, (uint32_t)DRAFTS) : 0);
            for (int j = 0; j < d; ++j)
                if (stream::ld_act_u32(drafts + t * DRAFTS + j) >= (uint32_t)VOCAB) d = j;
        }
        s_lane[t] = lane;
        s_n[t] = d;
    }
    __syncthreads();
    if (t < n) active[t] = 0;
    for (int i = 0; i < k; ++i) {
        const int lane = s_lane[i], d = s_n[i];
        if (t == 0) n_drafts[lane] = d;
        if (t < d) {
            const int32_t tok = (int32_t)stream::ld_act_u32(drafts + i * DRAFTS + t);
            draft_tok[lane * ROUND_DRAFTS + t] = tok;
            ring[lane * ROUND_RING + t] = tok;
        }
        for (int c = t; c < d * samp::MAX_CAND; c += blockDim.x) {
            const bool first = c % samp::MAX_CAND == 0;
            const int at = lane * ROUND_DRAFTS * samp::MAX_CAND + c;
            draft_q_ids[at] = first ? (int32_t)stream::ld_act_u32(drafts + i * DRAFTS + c / samp::MAX_CAND) : -1;
            draft_q_p[at] = first ? 1.f : 0.f;
        }
    }
    __threadfence_system();
    pdl_launch_dependents();
}
