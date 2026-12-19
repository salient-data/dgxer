// The speculative round's glue kernels (family prefix `round_`); the round
// graph is built by crates/spec/src/round.rs:
//
//   round_stamp(0)
//   round_prep            this round's rows from the last round's results;
//                         both SWITCH values = the branch of R (rnd_tier;
//                         branch 0: no rows)
//   SWITCH_A(R): the forward's first part (layer 0)
//   join                  e.g. the PLE wait node (memops cannot sit inside a
//                         conditional body on driver 580)
//   SWITCH_B(R): the rest of the forward -> top-64 candidates; sample_prep
//   sample_accept         emitted tokens -> host ring (tag = round number)
//   round_commit          context lengths; draft loop entry
//   round_copy            (copy drafts on) each lane's history and copy
//                         index; a lane whose last tokens recur verifies the
//                         continuation and leaves the draft loop
//   round_stamp(1)
//   WHILE: draft step (MTP head or stub) -> mtp_draft_pick; round_draft_continue
//                         (MultiRound: the head over the running lanes' rows
//                         only, compacted by the round_*_rows kernels)
//   round_lanes           the host's lane ops (start / stop), for the next round
//   round_publish         the next round's rows, lanes and applied op -> host
//   round_stamp(2)
//
// Lanes: sequence s is lane s. A lane that is off has no verify rows,
// no catch-up rows and no MTP attention row (n_rows 0 in its descriptors), and
// sample_accept emits nothing for it (n_draft = SEQ_OFF). The host starts and
// stops lanes through a host-mapped mailbox (crates/sched lane.rs, mirrored
// below); round_lanes applies the posted ops at the end of a round, so the
// published NextRound already shows which lanes the next round runs.
//
// All per-round state lives in RoundState (device memory), so rounds run back
// to back as graph replays with no host work between them. Sequence s's
// draft j is kept in slot s * RND_MAX_DRAFT + j; round_prep lays the slots
// out as verify rows.
//
// Row tiers: a round verifies up to RND_MAX_ROWS rows over all
// its lanes, each lane at most 32 (RND_MAX_DRAFT + 1). The forward SWITCHes
// keep one exact body per row count R = 0 .. min(max_rows, 32), as before;
// when max_rows > 32 they add padded bodies for the tiers 48 and 64 below
// max_rows, and max_rows itself (rnd_tier). A round of 33 .. 64 rows runs the
// smallest tier T >= R: rows R .. T - 1 are padding rows, which belong to no
// sequence (like an off lane's rows): GDN and QSA skip them by the sequence
// descriptors, row-local kernels compute values nothing reads, sample_accept
// reads only each sequence's rows. round_prep gives them row 0's token and
// sequence, so every per-row read (embedding, PLE conv, sample_prep) is in
// range. With max_rows <= 32 the SWITCH value is R, as before the tiers.
// MoE runs all T rows of the body. The real rows stay exact (an expert row's
// result does not depend on the launch's row count), but a
// padding row routes on activations nothing else reads (its attention output is
// stale), so it can pull in experts no real row uses: a cost, not an error. Its
// token and PLE rows are row 0's, which only keeps its first layer close to row 0.
// A device row count for moe_route would remove that cost (not done: it changes
// the MoE kernels on the default path).
//
// round_stub_* is a toy target and draft model for tests of the round
// machinery: the next token depends only on (token, position).
#include <cuda_runtime.h>

#include "common.cuh"
#include "copy.cuh"
#include "sample.cuh"
#include "shapes.cuh"

#define RND_MAX_SEQ 64   // lanes a round takes (rc48-l64 test branch: 64 = 64 lanes x 1 row at depth 0)
// Copy statistics (RoundState::cstat, published in NextRound for DGX_SERVE_ROUND_TRACE): cumulative counts of
// copy lookups that found a span, unproven spans shadowed, shadow comparisons, shadow proofs and unproven spans dropped
// by the length gate (shadow_min_len), then four histograms over the match length L (Proposal.len, 0 .. COPY_MAX_MATCH
// = 32): shadowed spans, proving spans, and proposed copies that landed at least 2/3 of their drafts or did not; last,
// shadow spans that matched but did not prove because the lane emitted fewer than shadow_min_emit tokens that round.
// Counting only; no effect on drafts or tokens.
#define RND_CSTAT_BINS 33
#define RND_CSTAT_LOOKUP 0
#define RND_CSTAT_SHADOWED 1
#define RND_CSTAT_COMPARED 2
#define RND_CSTAT_PROVED 3
#define RND_CSTAT_GATED 4
#define RND_CSTAT_H_SHADOW 5
#define RND_CSTAT_H_PROOF (5 + RND_CSTAT_BINS)
#define RND_CSTAT_H_LAND (5 + 2 * RND_CSTAT_BINS)
#define RND_CSTAT_H_FAIL (5 + 3 * RND_CSTAT_BINS)
#define RND_CSTAT_SHORT (5 + 4 * RND_CSTAT_BINS)
#define RND_CSTAT_WORDS (6 + 4 * RND_CSTAT_BINS)
#define RND_MAX_DRAFT 31   // drafts per sequence per round (rows <= 32; MTP drafts at most 15, copies up to 31)
#define RND_RING 32        // draft_ring entries per sequence (RND_MAX_DRAFT + 1)
#define RND_MAX_ROWS 64      // verify rows of a round over all lanes (each lane <= 32)
#define RND_EXACT_ROWS 32    // row counts with an exact forward body; above: padded tiers
#define RND_DEFAULT_ROWS 32  // the row cap when RoundState::max_rows is 0
// A host depth cap word (RoundBufs::set_caps): the depth in the low byte; with
// RND_CAP_NO_CONF set, the lane drafts to its cap without the confidence stop;
// a nonzero byte at RND_CAP_CONF_SHIFT replaces the confidence stop's threshold
// (conf_stop) by that byte / 256 for the lane.
#define RND_CAP_DEPTH 0xffu
#define RND_CAP_NO_CONF 0x100u
#define RND_CAP_CONF_SHIFT 16
#define RND_SLOTS (RND_MAX_SEQ * RND_MAX_DRAFT)
#define RND_STOP_IDS 4     // device stop token ids per lane (-1 unused)

// Mirrored in crates/spec (round::RoundState); offsets checked by round_layout.
struct RoundState {
    uint32_t round;        // rounds started (this round's tag)
    uint32_t n_seqs;
    uint32_t rows;         // R of this round
    uint32_t step;         // draft step j of the loop
    uint32_t max_depth;    // drafts per sequence at most (<= RND_MAX_DRAFT)
    float stop;            // keep drafting while the cumulative q is at least this
    // Debug (padding identity, DGX_ROUND_PAD_MIN): a round of 1 .. pad_min - 1 rows runs
    // the exact body of pad_min rows (pad_min <= min(max_rows, 32)) with padding rows. 0: off.
    uint32_t pad_min;
    uint32_t pad;
    uint32_t len[RND_MAX_SEQ];        // committed tokens: last_token sits at position len
    int32_t last_token[RND_MAX_SEQ];  // written by sample_accept
    uint32_t n_emitted[RND_MAX_SEQ];  // written by sample_accept
    uint32_t n_drafts[RND_MAX_SEQ];   // drafts proposed for the next round
    uint32_t active[RND_MAX_SEQ];
    float cum_q[RND_MAX_SEQ];
    uint32_t cap[RND_MAX_SEQ];        // this round's cap word per sequence (depth | RND_CAP_NO_CONF)
    int32_t draft_in[RND_MAX_SEQ];    // the draft step's input token
    // Draft loop outputs, slot s * RND_MAX_DRAFT + j.
    int32_t draft_tok[RND_SLOTS];
    int32_t draft_q_ids[RND_SLOTS * samp::MAX_CAND];
    float draft_q_p[RND_SLOTS * samp::MAX_CAND];
    // This round's verify layout.
    SampleSeq seqs[RND_MAX_SEQ];        // sample_accept / sample_prep parameters
    SampleSeq draft_seqs[RND_MAX_SEQ];  // mtp_draft_pick: row_start = s * RND_MAX_DRAFT, pos0 = len + 1
    int32_t tokens[RND_MAX_ROWS];       // forward input per row
    int32_t row_seq[RND_MAX_ROWS];
    int32_t vq_tok[RND_MAX_ROWS];       // SampleDraft: draft verified at row r, then its q
    int32_t vq_ids[RND_MAX_ROWS * samp::MAX_CAND];
    float vq_p[RND_MAX_ROWS * samp::MAX_CAND];
    int4 qsa_seqs[RND_MAX_SEQ];         // {row_start, n_rows, pos0 of row 0, slot}
    // MTP catch-up over the accepted rows (round_catchup_*).
    uint32_t catch_n;                   // rows
    uint32_t pad2[3];
    int32_t catch_row[RND_MAX_ROWS];    // catch-up row i reads the target's X row catch_row[i]
    int32_t catch_last[RND_MAX_SEQ];    // sequence s's last catch-up row
    // Lanes (round_lanes).
    uint32_t applied;                   // the last mailbox op applied
    uint32_t pad3[3];
    uint32_t lane_on[RND_MAX_SEQ];
    uint32_t state_slot[RND_MAX_SEQ];   // GDN state / conv / pending-row slot
    uint32_t ple_slot[RND_MAX_SEQ];     // PLE history slot
    // Grammar-constrained lanes: no drafts; row 0 under the host's
    // mask, and a lane runs a round only if its mask is current.
    uint32_t constrained[RND_MAX_SEQ];
    uint32_t emitted_total[RND_MAX_SEQ];  // tokens the lane has emitted since its start
    uint32_t run[RND_MAX_SEQ];            // the lane runs this round (on, and its mask current)
    uint32_t replay[RND_MAX_SEQ];         // rows its last run round accepted (GDN deferred commit)
    // Draft confidence stop (round_draft_continue, threshold conf_stop): the draft
    // head's own softmax top-1 probability of the latest draft, per lane.
    float conf[RND_MAX_SEQ];
    float conf_stop;                      // threshold; 0: off
    uint32_t max_rows;                    // rows the graph's SWITCH covers (0: RND_DEFAULT_ROWS)
    uint32_t error;                       // sticky RND_ERR_* bits, published in NextRound
    uint32_t flags;                       // RND_FLAG_* runtime switches, written by the host's reset
    // Copy drafts (round_copy): the drafts a lane copied this round (0:
    // MTP drafts or none), and rounds its lookup stays silent after a short copy.
    uint32_t copy[RND_MAX_SEQ];
    uint32_t copy_silent[RND_MAX_SEQ];
    // Device stop (completion-state cache): 1 once round_commit has cut the
    // lane's emitted tokens at a stop token or its budget (the lane's state then
    // ends exactly at its committed length); round_lanes turns the lane off and
    // sets 2, which round_publish reports as held. START clears it.
    uint32_t dstop[RND_MAX_SEQ];
    // Copy probe (RND_FLAG_COPY_PROBE): 1 while the lane's previous round was a copy that landed at least
    // 2/3 of its copied drafts, or (RND_FLAG_COPY_SHADOW) its shadow span matched the tokens it emitted (set by
    // round_copy each round), else 0; a lane that starts or stops is unproven.
    uint32_t copy_proven[RND_MAX_SEQ];
    // Shadow probe (RND_FLAG_COPY_SHADOW): the end position and length of the copy an unproven lane did not
    // propose last round (0 length: none). round_copy compares that span with the tokens the lane then emitted.
    uint32_t shadow_pos[RND_MAX_SEQ];
    uint32_t shadow_n[RND_MAX_SEQ];
    // Copy statistics (RND_CSTAT_*): the match length of the lane's shadowed span and of the copy it proposed this
    // round, and the cumulative counters.
    uint32_t shadow_len[RND_MAX_SEQ];
    uint32_t copy_len[RND_MAX_SEQ];
    uint32_t cstat[RND_CSTAT_WORDS];
    // Shadow length gate (with RND_FLAG_COPY_SHADOW): an unproven copy whose match length (Proposal.len) is
    // under this is neither proposed nor shadowed, so it cannot prove; 0: off. Written by the host's reset
    // (DGX_COPY_SHADOW_MIN_LEN).
    uint32_t shadow_min_len;
    // Shadow emit gate (with RND_FLAG_COPY_SHADOW): a shadow span proves only if the lane emitted at least this
    // many tokens (accepted + 1) in the round it is compared with; 0: off. Written by the host's reset
    // (DGX_COPY_SHADOW_MIN_EMIT).
    uint32_t shadow_min_emit;
    // Sampled length gate: on a lane whose unproven copies are not probes (with RND_FLAG_PROBE_GREEDY, a sampled
    // lane), an unproven copy whose match length (Proposal.len) is under this is not proposed; 0: off. A lane is proven
    // when its previous round's copy landed at least 2/3 of its drafts (copy_proven; set only with RND_FLAG_COPY_PROBE,
    // so without that bit the gate applies to every copy). Counted in RND_CSTAT_GATED with the shadow length gate (the
    // two gates see disjoint lanes). Written by the host's reset (DGX_COPY_SAMPLED_MIN_LEN).
    uint32_t sampled_min_len;
    // Copy-draft settings, once literals here, written by the host's reset (crates/spec round.rs CopyTuning): probe drafts
    // (default 4), MTP reserve under RND_FLAG_COPY_FIRST (2), proven when den * landed >= num * copied (2/3),
    uint32_t copy_probe, copy_mtp_reserve, copy_proven_num, copy_proven_den;
    uint32_t copy_silent_rounds, min_tier_rows;  // rounds silent after a short copy (2); RND_FLAG_S2_MIN_TIER bound (40)
};

// RoundState::error bits: a round reached a SWITCH with a value outside the
// captured branches (it would run no forward or no catch-up), which the
// round_lanes trim makes impossible; the host fails on any bit.
#define RND_ERR_ROWS 1u
// RoundState::flags: runtime switches, each off by default, written by the host's reset.
// RND_FLAG_COPY_FIRST: copy rows before deep MTP rows (round_copy) and MTP drafts trimmed first (round_lanes).
#define RND_FLAG_COPY_FIRST 1u
// With RND_FLAG_COPY_FIRST: hand the water-fill's remainder rows out one at a time (an
// alternative remainder rule; see the round_copy comment on why it is off by default).
#define RND_FLAG_COPY_REMAINDER 2u
// RND_FLAG_S2_COPY_ROWS (with DGX_ROUND_ROWS > 32): rows above RND_EXACT_ROWS are for copied drafts only. round_lanes trims
// MTP drafts until the rows without copied drafts fit in RND_EXACT_ROWS, so MTP lanes draft as in a 32-row round while
// copy lanes may extend the round to its cap (measured: deep MTP drafts in 54-row rounds cost 4-9% of throughput with 6 lanes).
#define RND_FLAG_S2_COPY_ROWS 4u
// With rows above 32: a round of 33 .. RoundState::min_tier_rows rows trims its copied drafts back to 32 instead of paying a
// padded 48-row tier for a few extra rows (measured: 37-row rounds verified in 164 ms against 114 ms at 32 rows).
#define RND_FLAG_S2_MIN_TIER 8u
// RND_FLAG_COPY_PROBE (with RND_FLAG_COPY_FIRST and RND_FLAG_S2_COPY_ROWS): a copy is "proven" when the lane's previous round was
// a copy that landed at least 2/3 (copy_proven_num / copy_proven_den) of its copied drafts (copy_proven). An unproven copy is a probe: round_copy asks
// for at most RoundState::copy_probe drafts, and round_lanes counts its drafts inside the RND_EXACT_ROWS budget, so only
// proven copies use rows above 32. On greedy math prompts nearly every copy is a first copy that lands about 16% of its
// drafts; on copy-diverse text 70% of copies follow a landed copy. DGX_COPY_FIRST=31 sets all five bits.
#define RND_FLAG_COPY_PROBE 16u
// RND_FLAG_COPY_SHADOW (with RND_FLAG_COPY_PROBE; alone it does nothing): an unproven copy proposes no drafts, so the
// lane drafts MTP as usual, and round_copy keeps the copy's span. Next round it compares the span with the tokens the
// lane emitted: when at least 2 tokens were compared and the matching prefix is at least 2/3 of them, the copy is
// proven and gets its full window. Unproven copies then cost no rows (4-draft probes measured 0.3-0.6% throughput cost on math prompts).
// DGX_COPY_FIRST=63 sets all six bits.
#define RND_FLAG_COPY_SHADOW 32u
// RND_FLAG_SHADOW_GREEDY (with RND_FLAG_COPY_SHADOW): shadow only greedy lanes (temperature <= 0, as sample_accept decides greedy, read
// from the lane's SampleSeq in RoundState::seqs). A sampled lane's unproven copy is a copy_probe-draft probe, as
// without the shadow bit. The shadow probe helps greedy math prompts but withholds from sampled lanes the copy
// drafts that would land (measured relative throughput 0.907 on sampled edit prompts, 0.977 on sampled math). DGX_COPY_FIRST=127 sets all seven bits.
#define RND_FLAG_SHADOW_GREEDY 64u
// RND_FLAG_PROBE_GREEDY (with RND_FLAG_COPY_PROBE): probe only greedy lanes. A sampled lane's copies are never probes or shadows: it
// copies as without RND_FLAG_COPY_PROBE. Without this bit, sampled lanes' 4-draft probes cost sampled edit prompts
// about 6% (relative throughput 0.942, against 0.999 without probes). DGX_COPY_FIRST=247 sets every bit but RND_FLAG_S2_MIN_TIER.
#define RND_FLAG_PROBE_GREEDY 128u
#define RND_ERR_CATCHUP 2u

// Whether lane s's unproven copies are probes (RND_FLAG_COPY_PROBE; with RND_FLAG_PROBE_GREEDY only on a greedy lane,
// temperature <= 0 or NaN as sample_accept decides). Kept equal to dgx_spec::round::probe_lane.
__device__ __forceinline__ bool rnd_probe_lane(const RoundState* st, uint32_t s) {
    return (st->flags & RND_FLAG_COPY_PROBE) && (!(st->flags & RND_FLAG_PROBE_GREEDY) || !(st->seqs[s].temperature > 0.f));
}

// The row cap of a round: RoundState::max_rows, or RND_DEFAULT_ROWS when 0.
__device__ __forceinline__ uint32_t rnd_cap(const RoundState* st) { return st->max_rows ? st->max_rows : RND_DEFAULT_ROWS; }

// The forward SWITCH branch of a round of r rows, and the rows that branch runs
// (*rows: r, or the padded tier). Mirrored in crates/spec (round::RowTiers::pick).
// Branches 0 .. min(cap, 32) run exactly that many rows; with cap > 32, branch
// 33 + i runs tier i of {48 and 64 below cap, then cap}. r above the cap returns
// a value past every branch (no forward runs; round_prep sets RND_ERR_ROWS): r
// itself when cap <= 32, as before the tiers.
__device__ __forceinline__ uint32_t rnd_tier(uint32_t r, uint32_t cap, uint32_t pad_min, uint32_t* rows) {
    *rows = r;
    if (cap <= RND_EXACT_ROWS) {
        if (r >= 1 && r < pad_min && pad_min <= cap) *rows = pad_min;
        return *rows;
    }
    if (r > cap) return RND_EXACT_ROWS + 1 + 3;  // past every branch (at most 3 tiers)
    if (r >= 1 && r < pad_min && pad_min <= RND_EXACT_ROWS) *rows = pad_min;
    if (*rows <= RND_EXACT_ROWS) return *rows;
    uint32_t b = RND_EXACT_ROWS + 1;
    const uint32_t tiers[2] = {48u, 64u};
    for (int i = 0; i < 2; ++i) {
        if (tiers[i] >= cap) break;
        if (r <= tiers[i]) {
            *rows = tiers[i];
            return b;
        }
        ++b;
    }
    *rows = cap;
    return b;
}

// Mirrors of crates/sched lane.rs (LaneOp 64 bytes, Mailbox {posted, pad[3], ops[RND_MAILBOX_OPS]}).
// `gate` (the Rust struct's _pad): when nonzero, the op waits until the device
// word gate_words[lane] reaches the op's seq (written on the engine stream
// after the lane's prefill), so a start never overtakes the prefill it follows.
struct LaneOp {
    uint32_t seq, op, lane, state_slot, ple_slot, page_row, len;
    int32_t last_token;
    uint32_t cap;
    int32_t top_k;
    float temperature, top_p, min_p;
    uint32_t gate;
    uint64_t seed;
};
#define RND_MAILBOX_OPS 128  // crates/spec round.rs MAILBOX_OPS; at least 2 x RND_MAX_SEQ (RC47 item 1)
#define RND_OP_START 1
#define RND_OP_STOP 2
#define RND_OP_CONSTRAINED 0x100   // START flag: a grammar-constrained lane
struct Mailbox {
    uint32_t posted;
    // Soft row cap: when 32 or more and under the round's cap, round_lanes trims the next round to it, copied
    // drafts first (rows above 32 are copies under RND_FLAG_S2_COPY_ROWS). The host's driver (SoftCap) writes it from
    // the measured time of padded-body rounds; 0 (or under 32): off. Read volatile, any time.
    uint32_t soft_rows;
    uint32_t pad[2];
    LaneOp ops[RND_MAILBOX_OPS];
};
static_assert(sizeof(LaneOp) == 64, "LaneOp layout");

// round_layout(out): offsets the host mirrors.
extern "C" __global__ void round_layout(int* out) {
    out[0] = sizeof(RoundState);
    out[1] = offsetof(RoundState, draft_tok);
    out[2] = offsetof(RoundState, seqs);
    out[3] = offsetof(RoundState, tokens);
    out[4] = offsetof(RoundState, qsa_seqs);
    out[5] = sizeof(SampleSeq);
    out[6] = offsetof(RoundState, lane_on);
    out[7] = offsetof(RoundState, replay);
    out[8] = offsetof(RoundState, conf_stop);
    out[9] = offsetof(RoundState, copy);
    out[10] = offsetof(RoundState, dstop); out[11] = offsetof(RoundState, copy_probe); out[12] = offsetof(RoundState, min_tier_rows);
}

// The template params[s] carry each sequence's sampling parameters and seed.
// A padded round (rnd_tier) gives its padding rows R .. T - 1 row 0's token and
// sequence. Grid 1 x RND_MAX_SEQ threads.
extern "C" __global__ void round_prep(RoundState* st, const SampleSeq* __restrict__ params,
                                      cudaGraphConditionalHandle switch_a, cudaGraphConditionalHandle switch_b) {
    pdl_wait();
    __shared__ uint32_t start[RND_MAX_SEQ + 1];
    const int n = (int)st->n_seqs, s = threadIdx.x;
    if (s == 0) {
        uint32_t r = 0;
        int first = -1;
        for (int i = 0; i < n; ++i) {
            start[i] = r;
            if (st->run[i]) {
                if (first < 0) first = i;
                r += 1 + st->n_drafts[i];
            }
        }
        start[n] = r;
        // Unreachable: the previous round's round_lanes trimmed the running lanes' 1 + n_drafts to fit
        // rnd_cap, and MultiRound asserts lanes <= max_rows. The host treats this bit as a worker reset with a
        // debug_assert (crates/serving/src/worker.rs reset_worker). Keep round_lanes' trim and this count in step.
        if (r > rnd_cap(st)) st->error |= RND_ERR_ROWS;
        st->rows = r;
        st->round += 1;
        uint32_t t;
        const uint32_t branch = rnd_tier(r, rnd_cap(st), st->pad_min, &t);
        // Padding rows (none unless the round is padded; then r >= 1, so a lane runs):
        // row 0's token and sequence, the first running lane's.
        for (uint32_t i = r; i < t && i < RND_MAX_ROWS; ++i) {
            st->tokens[i] = st->last_token[first];
            st->row_seq[i] = first;
        }
        cudaGraphSetConditional(switch_a, branch);
        cudaGraphSetConditional(switch_b, branch);
    }
    __syncthreads();
    if (s < n && !st->run[s]) {
        SampleSeq q = params[s];
        q.row_start = start[s];
        q.n_draft = samp::SEQ_OFF;
        q.pos0 = st->len[s] + 1;
        st->seqs[s] = q;
        st->qsa_seqs[s] = make_int4(start[s], 0, st->len[s], s);
    } else if (s < n) {
        const uint32_t r0 = start[s], nd = st->n_drafts[s], len = st->len[s];
        SampleSeq q = params[s];
        q.row_start = r0;
        q.n_draft = nd;
        q.pos0 = len + 1;
        st->seqs[s] = q;
        st->qsa_seqs[s] = make_int4(r0, nd + 1, len, s);
        st->tokens[r0] = st->last_token[s];
        st->row_seq[r0] = s;
        for (uint32_t j = 0; j < nd; ++j) {
            const int slot = s * RND_MAX_DRAFT + j;
            st->tokens[r0 + 1 + j] = st->draft_tok[slot];
            st->row_seq[r0 + 1 + j] = s;
            st->vq_tok[r0 + j] = st->draft_tok[slot];
            for (int k = 0; k < samp::MAX_CAND; ++k) {
                st->vq_ids[(r0 + j) * samp::MAX_CAND + k] = st->draft_q_ids[slot * samp::MAX_CAND + k];
                st->vq_p[(r0 + j) * samp::MAX_CAND + k] = st->draft_q_p[slot * samp::MAX_CAND + k];
            }
        }
        st->vq_tok[r0 + nd] = -1;  // the bonus row verifies nothing
    }
    pdl_launch_dependents();
}

// After sample_accept: commits the emitted tokens and opens the draft loop.
// draft_ring (device-mapped, [n][RND_RING] then a header word at [n * RND_RING]): the
// entries are reset to -1 before the header is set to the round, so a host
// that sees the header reads only this round's drafts (mtp_draft_pick fills
// them as they are sampled). Grid 1 x RND_MAX_SEQ threads.
// Device stop: for a lane whose dstop_on word is set (host-mapped, written
// before its START), the emitted tokens are cut after the first one in its
// stop_ids ([RND_MAX_SEQ][RND_STOP_IDS], host-mapped, -1 unused) or when they
// reach its budget room[s] (tokens since the start; 0 none). Emitted token i is
// the draft verified at row i + 1 for i < n_emitted - 1, then last_token; a cut
// keeps the first `cut` of them, so the stop token becomes last_token (sampled,
// never fed) and replay covers exactly the rows before it. The host stops at the
// same token from the ring, which still holds the uncut list. The lane drafts
// nothing more and round_lanes turns it off at the end of this round.
extern "C" __global__ void round_commit(RoundState* st, cudaGraphConditionalHandle while_h, int32_t* draft_ring,
                                        const uint32_t* caps, const uint32_t* room, const int32_t* stop_ids,
                                        const uint32_t* dstop_on) {
    pdl_wait();
    const int n = (int)st->n_seqs, s = threadIdx.x;
    bool any = false;
    if (s < n)
        for (int j = 0; j < RND_RING; ++j) draft_ring[s * RND_RING + j] = -1;
    __threadfence_system();
    __syncthreads();
    if (s == 0) *(volatile int32_t*)(draft_ring + n * RND_RING) = (int32_t)st->round;
    bool stopped = false;
    if (s < n && st->run[s] && dstop_on && *(volatile const uint32_t*)(dstop_on + s) && st->n_emitted[s] > 0) {
        const uint32_t ne = st->n_emitted[s], r0 = st->seqs[s].row_start, done = st->emitted_total[s];
        const uint32_t budget = room ? *(volatile const uint32_t*)(room + s) : 0u;
        uint32_t cut = 0;
        if (budget > 0 && done + ne >= budget) cut = budget > done ? budget - done : 1u;
        for (uint32_t i = 0; i < ne && (cut == 0 || i < cut); ++i) {
            const int32_t tok = i + 1 < ne ? st->tokens[r0 + i + 1] : st->last_token[s];
            bool hit = false;
            for (int k = 0; k < RND_STOP_IDS; ++k) hit |= *(volatile const int32_t*)(stop_ids + s * RND_STOP_IDS + k) == tok;
            if (hit) {
                cut = i + 1;
                break;
            }
        }
        if (cut > 0) {
            if (cut < ne) {
                st->last_token[s] = st->tokens[r0 + cut];
                st->n_emitted[s] = cut;
            }
            st->dstop[s] = 1;
            stopped = true;
        }
    }
    if (s < n) {
        const uint32_t len = st->len[s] + st->n_emitted[s];
        st->len[s] = len;
        if (st->run[s]) {
            st->replay[s] = st->n_emitted[s];
            st->emitted_total[s] += st->n_emitted[s];
        }
        st->draft_in[s] = st->last_token[s];
        st->cum_q[s] = 1.f;
        st->n_drafts[s] = 0;
        // caps: device-mapped, written by the host's cost model at any time; read once per round.
        const uint32_t word = st->constrained[s] ? 0u : *(volatile const uint32_t*)(caps + s);
        const uint32_t cap = min(word & RND_CAP_DEPTH, st->max_depth);
        st->cap[s] = cap | (word & ~RND_CAP_DEPTH);
        const bool on = cap > 0 && st->n_emitted[s] > 0 && !stopped;
        st->active[s] = on;
        any = on;
        SampleSeq d = st->seqs[s];
        d.row_start = s * RND_MAX_DRAFT;
        d.pos0 = len + 1;  // the first draft is the token at position len + 1
        // The draft samples from its top-64 candidates (crates/spec mtp::draft_seqs).
        if (d.top_k < 1 || d.top_k > samp::MAX_CAND) d.top_k = samp::MAX_CAND;
        st->draft_seqs[s] = d;
    }
    any = __syncthreads_or(any);
    if (s == 0) {
        st->step = 0;
        cudaGraphSetConditional(while_h, any && st->max_depth > 0);
    }
    pdl_launch_dependents();
}

// Copy drafts (round_copy),
// after round_commit and before the draft loop. Per running lane s:
//  1. appends the round's emitted tokens (its accepted drafts, then
//     last_token) to the lane's history and copy index (kernels/copy.cuh), so
//     the history is the lane's tokens through last_token: len[s] + 1 of them;
//  2. if the lane would draft (active, so cap > 0 and not constrained), is not
//     silenced, and its history is current, looks up a continuation of its
//     last k tokens (copyix::lookup, at most `width` and `seq_max` tokens;
//     `wide` when the lane runs alone and its previous copy landed whole;
//     and no more than its budget room[s] leaves after the bonus token);
//  3. splits the rows the round has left (max_rows minus the rows of the lanes
//     that draft with MTP at their caps) evenly between the lanes with a
//     proposal; a share below c_min copies nothing;
//  4. a copying lane gets its continuation as point-mass drafts (q = 1 at the
//     token, the form mtp_draft_pick writes for greedy drafts, so sample_accept
//     accepts draft x with probability p(x): exact), leaves the draft loop
//     (active 0; mtp_draft_pick skips it through `copy`), and writes the drafts
//     to draft_ring at once for the host's PLE prefetch.
// A lane whose previous copy had fewer than c_min drafts accepted stays silent
// for copy_silent_rounds rounds (default 2). Recomputes the loop condition after.
// hist / table / hlen: dgx_engine::copy_index (lane s at s * ctx_max and
// s * (COPY_BUCKET_WORDS << nb_log2)). room: [RND_MAX_SEQ] host-mapped token
// budgets since the lane's start (0: none). Grid 1 x RND_MAX_SEQ.
extern "C" __global__ void round_copy(RoundState* st, cudaGraphConditionalHandle while_h, int32_t* draft_ring, uint32_t* hist,
                                      uint32_t* table, uint32_t* hlen, int ctx_max, int k, int nb_log2, uint32_t width,
                                      uint32_t wide, uint32_t c_min, uint32_t seq_max, const uint32_t* room) {
    pdl_wait();
    __shared__ uint32_t want[RND_MAX_SEQ];
    __shared__ uint32_t grant[RND_MAX_SEQ];
    const int n = (int)st->n_seqs, s = threadIdx.x;
    const bool lone = __syncthreads_count(s < n && st->run[s]) == 1;
    copyix::Proposal p = {0, 0, 0};
    uint32_t* h = hist + (size_t)s * ctx_max;
    if (s < n) {
        const uint32_t prev = st->copy[s];
        st->copy[s] = 0;
        st->copy_proven[s] = 0;
        // Kept equal to dgx_spec::round::probe_lane and shadow_lane.
        const bool probe = rnd_probe_lane(st, s);
        const bool shadow = (st->flags & RND_FLAG_COPY_SHADOW) && probe &&
                            (!(st->flags & RND_FLAG_SHADOW_GREEDY) || !(st->seqs[s].temperature > 0.f));
        const uint32_t sh_pos = st->shadow_pos[s], sh_n = st->shadow_n[s];
        st->shadow_n[s] = 0;
        if (st->run[s]) {
            const uint32_t ne = st->n_emitted[s];
            // The previous round's copy landed at least num/den (2/3) of its copied drafts (ne - 1 accepted).
            if ((st->flags & RND_FLAG_COPY_PROBE) && prev && ne >= 1 && st->copy_proven_den * (ne - 1u) >= st->copy_proven_num * prev) st->copy_proven[s] = 1;
            if (prev) {
                const uint32_t L = min(st->copy_len[s], (uint32_t)(RND_CSTAT_BINS - 1));
                atomicAdd(&st->cstat[(ne >= 1 && st->copy_proven_den * (ne - 1u) >= st->copy_proven_num * prev ? RND_CSTAT_H_LAND : RND_CSTAT_H_FAIL) + L], 1u);
            }
            if (prev && ne < c_min + 1) st->copy_silent[s] = st->copy_silent_rounds;
            uint32_t* t = table + ((size_t)s * COPY_BUCKET_WORDS << nb_log2);
            uint32_t m = hlen[s];
            const uint32_t m0 = m;
            const uint32_t r0 = st->seqs[s].row_start;
            for (uint32_t i = 0; i < ne && m < (uint32_t)ctx_max; ++i) {
                h[m++] = (uint32_t)(i + 1 < ne ? st->tokens[r0 + 1 + i] : st->last_token[s]);
                if (m >= (uint32_t)k) copyix::insert(h, t, m, k, nb_log2);
            }
            hlen[s] = m;
            if (shadow && sh_n) {
                // The span hist[sh_pos .. sh_pos + sh_n) against the emitted hist[m0 .. m); only source tokens that
                // were history before this round's tokens count.
                const uint32_t c = min(sh_n, m - m0);
                uint32_t j = 0;
                const uint32_t src = sh_pos < m0 ? m0 - sh_pos : 0u;  // source tokens that are history
                while (j < c && j < src && h[sh_pos + j] == h[m0 + j]) ++j;
                atomicAdd(&st->cstat[RND_CSTAT_COMPARED], 1u);
                if (c >= 2 && st->copy_proven_den * j >= st->copy_proven_num * c && ne < st->shadow_min_emit) {
                    atomicAdd(&st->cstat[RND_CSTAT_SHORT], 1u);
                } else if (c >= 2 && st->copy_proven_den * j >= st->copy_proven_num * c) {
                    st->copy_proven[s] = 1;
                    atomicAdd(&st->cstat[RND_CSTAT_PROVED], 1u);
                    atomicAdd(&st->cstat[RND_CSTAT_H_PROOF + min(st->shadow_len[s], (uint32_t)(RND_CSTAT_BINS - 1))], 1u);
                }
            }
            if (st->copy_silent[s]) {
                st->copy_silent[s] -= 1;
            } else if (st->active[s] && m == st->len[s] + 1) {
                uint32_t w = lone && prev && ne == prev + 1 ? wide : width;
                w = min(min(w, seq_max), (uint32_t)RND_MAX_DRAFT);
                if (probe && !shadow && !st->copy_proven[s]) w = min(w, st->copy_probe);
                const uint32_t budget = room ? *(volatile const uint32_t*)(room + s) : 0u;
                if (budget) {
                    const uint32_t left = budget > st->emitted_total[s] ? budget - st->emitted_total[s] : 0u;
                    w = min(w, left > 0 ? left - 1 : 0u);
                }
                if (w >= c_min) p = copyix::lookup(h, t, m, k, nb_log2, w, c_min);
                if (p.n) atomicAdd(&st->cstat[RND_CSTAT_LOOKUP], 1u);
                if (shadow && !st->copy_proven[s] && p.n && p.len < st->shadow_min_len) {
                    atomicAdd(&st->cstat[RND_CSTAT_GATED], 1u);
                    p.n = 0;
                }
                if (!probe && !st->copy_proven[s] && p.n && p.len < st->sampled_min_len) {
                    atomicAdd(&st->cstat[RND_CSTAT_GATED], 1u);
                    p.n = 0;
                }
                if (shadow && !st->copy_proven[s] && p.n) {
                    st->shadow_pos[s] = p.pos;
                    st->shadow_n[s] = p.n;
                    st->shadow_len[s] = p.len;
                    atomicAdd(&st->cstat[RND_CSTAT_SHADOWED], 1u);
                    atomicAdd(&st->cstat[RND_CSTAT_H_SHADOW + min(p.len, (uint32_t)(RND_CSTAT_BINS - 1))], 1u);
                    p.n = 0;
                }
            }
        }
        want[s] = p.n;
    }
    __syncthreads();
    if (s == 0 && !(st->flags & RND_FLAG_COPY_FIRST)) {
        // Default: each MTP lane reserves its bonus row and its whole cap; copying lanes share the
        // rest evenly.
        uint32_t other = 0, nc = 0;
        for (int i = 0; i < n; ++i) {
            if (!st->run[i]) continue;
            if (want[i]) ++nc;
            else other += 1 + (st->active[i] ? (st->cap[i] & RND_CAP_DEPTH) : 0u);
        }
        const uint32_t rows = rnd_cap(st);
        const uint32_t left = rows > other + nc ? rows - other - nc : 0u;
        uint32_t share = nc ? left / nc : 0u;
        if (share < c_min) share = 0;
        for (int i = 0; i < n; ++i) grant[i] = share;
    } else if (s == 0) {
        // RND_FLAG_COPY_FIRST: copy rows before deep MTP rows. A copied draft continues text the
        // lane has already produced elsewhere, so it usually lands, while MTP drafts past
        // position 3 land almost never at two or more lanes, so an MTP lane reserves only its
        // bonus row and its first copy_mtp_reserve drafts (default 2; not its whole cap). The copying lanes
        // then share the rest by water-filling: a lane that proposes fewer drafts than an even
        // share leaves its surplus to the others; rows that do not divide evenly stay unused.
        // round_lanes trims MTP drafts before copied ones if the MTP lanes draft past their
        // reserve. Verifying fewer drafts is always exact.
        uint32_t other = 0, nc = 0;
        for (int i = 0; i < n; ++i) {
            if (!st->run[i]) continue;
            if (want[i]) ++nc;
            else other += 1 + (st->active[i] ? min(st->cap[i] & RND_CAP_DEPTH, st->copy_mtp_reserve) : 0u);
        }
        const uint32_t rows = rnd_cap(st);
        uint32_t left = rows > other + nc ? rows - other - nc : 0u;
        for (int i = 0; i < n; ++i) grant[i] = 0;
        uint32_t open = nc;
        while (open > 0 && left > 0) {
            const uint32_t even = left / open;
            uint32_t given = 0, filled = 0;
            for (int i = 0; i < n; ++i) {
                if (!st->run[i] || want[i] == 0 || grant[i] >= want[i]) continue;
                const uint32_t need = want[i] - grant[i];
                if (need <= even) {
                    grant[i] = want[i];
                    given += need;
                    ++filled;
                }
            }
            if (filled == 0) {
                // No lane is satisfied by an even share: give each open lane the share and leave
                // the remainder unused (RND_FLAG_COPY_REMAINDER: one row at a time in lane order). Handing it out one row at a time made the first lanes
                // verify rows the others do not; lanes copying the same text in step then stop
                // sharing expert loads, and the round costs more than the extra rows return
                // (measured with 6 copying lanes: verify 69 ms against 62 ms, 4.6% lower throughput).
                uint32_t rem = (st->flags & RND_FLAG_COPY_REMAINDER) ? left - even * open : 0u;
                for (int i = 0; i < n; ++i) {
                    if (!st->run[i] || want[i] == 0 || grant[i] >= want[i]) continue;
                    const uint32_t extra = rem > 0 ? 1u : 0u;
                    rem -= extra;
                    grant[i] += min(even + extra, want[i] - grant[i]);
                }
                break;
            }
            left -= given;
            open -= filled;
        }
        for (int i = 0; i < n; ++i)
            if (grant[i] < c_min) grant[i] = 0;
    }
    __syncthreads();
    bool any = false;
    if (s < n) {
        const uint32_t d = min(p.n, grant[s]);
        if (d > 0) {
            for (uint32_t j = 0; j < d; ++j) {
                const int slot = s * RND_MAX_DRAFT + j;
                const int32_t tok = (int32_t)h[p.pos + j];
                st->draft_tok[slot] = tok;
                for (int c = 0; c < samp::MAX_CAND; ++c) {
                    st->draft_q_ids[slot * samp::MAX_CAND + c] = c == 0 ? tok : -1;
                    st->draft_q_p[slot * samp::MAX_CAND + c] = c == 0 ? 1.f : 0.f;
                }
                draft_ring[s * RND_RING + j] = tok;
            }
            st->n_drafts[s] = d;
            st->active[s] = 0;
            st->copy[s] = d;
            st->copy_len[s] = p.len;
            __threadfence_system();
        }
        any = st->active[s] != 0;
    }
    any = __syncthreads_or(any);
    if (s == 0) cudaGraphSetConditional(while_h, any && st->max_depth > 0);
    pdl_launch_dependents();
}

// After a draft step: sequence s keeps draft j while it is active; it stops
// at its cap or once its cumulative q drops below the threshold. The loop
// continues while any sequence is active. Grid 1 x RND_MAX_SEQ threads.
extern "C" __global__ void round_draft_continue(RoundState* st, cudaGraphConditionalHandle while_h) {
    pdl_wait();
    const int n = (int)st->n_seqs, s = threadIdx.x;
    const uint32_t j = st->step;
    bool any = false;
    if (s < n && st->active[s]) {
        // Confidence stop: draft 0 is always kept; a later draft whose top-1
        // probability is below the threshold is dropped and ends the lane's loop.
        const uint32_t cap = st->cap[s] & RND_CAP_DEPTH;
        const uint32_t own = (st->cap[s] >> RND_CAP_CONF_SHIFT) & 0xffu;
        const float thr = (st->cap[s] & RND_CAP_NO_CONF) ? 0.f : own ? own * (1.f / 256.f) : st->conf_stop;
        const bool confident = !(thr > 0.f) || st->conf[s] >= thr;
        const bool keep = j == 0 || confident;
        st->n_drafts[s] = keep ? j + 1 : j;
        const bool more = keep && confident && j + 1 < cap && st->cum_q[s] >= st->stop;
        st->active[s] = more;
        any = more;
    }
    any = __syncthreads_or(any);
    if (s == 0) {
        st->step = j + 1;
        cudaGraphSetConditional(while_h, any && j + 1 < st->max_depth);
    }
    pdl_launch_dependents();
}

// The next round's input rows, for the host (PLE rows): mirrored in crates/spec
// (round::NextRound). Written at the end of round t, tag last.
struct NextRound {
    uint32_t tag;
    uint32_t n_seqs;
    uint32_t len[RND_MAX_SEQ];           // last_token's position
    int32_t last_token[RND_MAX_SEQ];
    uint32_t n_drafts[RND_MAX_SEQ];
    int32_t drafts[RND_MAX_SEQ * RND_MAX_DRAFT];
    uint32_t applied;                    // the last mailbox op applied
    uint32_t lane_on[RND_MAX_SEQ];       // the lanes the next round runs
    uint32_t error;                      // RoundState::error (RND_ERR_*); nonzero: stop
    uint32_t copy[RND_MAX_SEQ];          // the next round's drafts are copied (round_copy), not MTP's
    // Device stop: held[s] once lane s stopped on the device; its state
    // then ends at len[s] with replay[s] rows still to fold (pending GDN rows).
    uint32_t held[RND_MAX_SEQ];
    uint32_t replay[RND_MAX_SEQ];
    uint32_t cstat[RND_CSTAT_WORDS];     // RoundState::cstat (copy statistics)
};

// Grid 1 x RND_MAX_SEQ threads.
extern "C" __global__ void round_publish(const RoundState* st, NextRound* out) {
    pdl_wait();
    const int n = (int)st->n_seqs, s = threadIdx.x;
    if (s < n) {
        out->len[s] = st->len[s];
        out->last_token[s] = st->last_token[s];
        out->n_drafts[s] = st->run[s] ? st->n_drafts[s] : 0;
        out->lane_on[s] = st->run[s];
        for (int j = 0; j < RND_MAX_DRAFT; ++j) out->drafts[s * RND_MAX_DRAFT + j] = st->draft_tok[s * RND_MAX_DRAFT + j];
        out->copy[s] = st->run[s] ? st->copy[s] : 0;
        out->held[s] = st->dstop[s] == 2;
        out->replay[s] = st->replay[s];
    }
    for (int i = s; i < RND_CSTAT_WORDS; i += blockDim.x) out->cstat[i] = st->cstat[i];
    __threadfence_system();
    __syncthreads();
    if (s == 0) {
        out->n_seqs = n;
        out->applied = st->applied;
        out->error = st->error;
        __threadfence_system();
        *(volatile uint32_t*)&out->tag = st->round;
    }
    pdl_launch_dependents();
}

// MTP draft step inputs (crates/spec draft::DraftHead): tokens[s] =
// draft_in[s], and its attention row {s, 1, len[s] - 1 + step, s}. MTP
// positions: the pair (target hidden of position p,
// token p + 1) runs at position p, and each draft step advances by one.
// Grid 1 x RND_MAX_SEQ.
extern "C" __global__ void round_draft_inputs(const RoundState* st, int32_t* tokens, int4* seqs) {
    pdl_wait();
    const int s = threadIdx.x;
    if (s < (int)st->n_seqs) {
        tokens[s] = st->draft_in[s];
        seqs[s] = make_int4(s, st->run[s] ? 1 : 0, (int)(st->len[s] + st->step) - 1, s);
    }
    pdl_launch_dependents();
}

// The draft loop's starting state: x_dst[s] = x_src[row], the target's
// pre-final-mixer state of sequence s's last accepted row (row_start +
// n_emitted - 1). Rows are 10240 BF16 wide. Grid (S, 40) x 256.
extern "C" __global__ void round_gather_x(const RoundState* st, const uint16_t* x_src, int ld_src, uint16_t* x_dst) {
    pdl_wait();
    const int s = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    const int row = st->seqs[s].row_start + max((int)st->n_emitted[s], 1) - 1;
    x_dst[(size_t)s * dgx_shape::XW + c] = *(volatile const uint16_t*)(x_src + (size_t)row * ld_src + c);
    pdl_launch_dependents();
}

// MTP catch-up: after the commit, sequence s's accepted tokens (its accepted
// drafts, then last_token) are the MTP's inputs, each paired with the target's
// X of the row that produced it, at that row's position old_len .. len - 1
// (input ids shifted by one, positions unchanged). One
// batched MTP step over these rows writes their MTP KV (as each draft step
// does) and its last row per sequence gives draft 0.
// Writes tokens[i], the per-sequence attention rows seqs[s], catch_row and
// catch_last, and sets the SWITCH (on the row count) to rows - 1.
// Grid 1 x RND_MAX_SEQ.
extern "C" __global__ void round_catchup_inputs(RoundState* st, int32_t* tokens, int4* seqs,
                                                cudaGraphConditionalHandle sw) {
    pdl_wait();
    __shared__ uint32_t start[RND_MAX_SEQ + 1];
    const int n = (int)st->n_seqs, s = threadIdx.x;
    if (s == 0) {
        uint32_t r = 0;
        for (int i = 0; i < n; ++i) {
            start[i] = r;
            if (st->run[i]) r += max(st->n_emitted[i], 1u);
        }
        start[n] = r;
        // Unreachable: over the same run[] as round_prep's count, sample_accept emits at most n_draft + 1
        // tokens per lane and round_commit's device stop only cuts, so max(n_emitted, 1) <= 1 + n_drafts and these rows
        // are at most round_prep's verified rows (<= rnd_cap). The catch-up SWITCH has a branch per row count up to
        // max_rows. The host treats this bit as a worker reset with a debug_assert (worker.rs reset_worker).
        if (r > rnd_cap(st)) st->error |= RND_ERR_CATCHUP;
        st->catch_n = r;
        cudaGraphSetConditional(sw, r);
    }
    __syncthreads();
    if (s < n && !st->run[s]) {
        st->catch_last[s] = 0;
        seqs[s] = make_int4(start[s], 0, st->len[s], s);
    } else if (s < n) {
        const uint32_t ne = max(st->n_emitted[s], 1u), r0 = st->seqs[s].row_start, i0 = start[s];
        const uint32_t old_len = st->len[s] - ne;
        for (uint32_t k = 0; k < ne; ++k) {
            tokens[i0 + k] = k + 1 < ne ? st->tokens[r0 + k + 1] : st->last_token[s];
            st->catch_row[i0 + k] = r0 + k;
        }
        st->catch_last[s] = i0 + ne - 1;
        seqs[s] = make_int4(i0, ne, old_len, s);
    }
    pdl_launch_dependents();
}

// x_dst[i] = x_src[catch_row[i]] for the catch-up rows. Grid (max(32, max_rows), 40) x 256.
extern "C" __global__ void round_catchup_x(const RoundState* st, const uint16_t* x_src, int ld_src, uint16_t* x_dst) {
    pdl_wait();
    const int i = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    if (i < (int)st->catch_n)
        x_dst[(size_t)i * dgx_shape::XW + c] = *(volatile const uint16_t*)(x_src + (size_t)st->catch_row[i] * ld_src + c);
    pdl_launch_dependents();
}

// After the catch-up step: sequence s's last row becomes the draft loop's
// state. dcand[s] = the head's top 64 of that row; x_tmp[s] = its X.
// Grid (S, 40) x 256; then round_catchup_x_back copies x_tmp to x.
extern "C" __global__ void round_catchup_out(const RoundState* st, const float* top_logit, const int32_t* top_id,
                                             float* dcand_l, int32_t* dcand_i, const uint16_t* x, uint16_t* x_tmp) {
    pdl_wait();
    const int s = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    const int i = st->catch_last[s];
    x_tmp[(size_t)s * dgx_shape::XW + c] = *(volatile const uint16_t*)(x + (size_t)i * dgx_shape::XW + c);
    if (blockIdx.y == 0 && threadIdx.x < 64) {
        dcand_l[s * 64 + threadIdx.x] = *(volatile const float*)(top_logit + i * 64 + threadIdx.x);
        dcand_i[s * 64 + threadIdx.x] = *(volatile const int32_t*)(top_id + i * 64 + threadIdx.x);
    }
    pdl_launch_dependents();
}

// x[s] = x_tmp[s]. Grid (S, 40) x 256.
extern "C" __global__ void round_catchup_x_back(const uint16_t* x_tmp, uint16_t* x) {
    pdl_wait();
    const size_t o = (size_t)blockIdx.x * dgx_shape::XW + blockIdx.y * 256 + threadIdx.x;
    x[o] = *(volatile const uint16_t*)(x_tmp + o);
    pdl_launch_dependents();
}

// The loop body's first pass reuses the catch-up's draft 0: set the IF that
// guards the draft model to step > 0. Grid 1 x RND_MAX_SEQ.
extern "C" __global__ void round_if_step(const RoundState* st, cudaGraphConditionalHandle h) {
    pdl_wait();
    if (threadIdx.x == 0) cudaGraphSetConditional(h, st->step > 0);
    pdl_launch_dependents();
}

// The engine forward's per-step inputs (crates/engine), written on the device
// each round instead of by the host, one descriptor per lane (lane s is
// sequence s; an off lane has n_rows 0): tokens[R]; gdn_seqs[s] {row_start,
// n_rows, state slot, n_replay = rows the lane's last round committed};
// qsa_seqs[s] {row_start, n_rows, len, ring slot s}; ple_seq [row_seq x R,
// seq_row_start x n, hist slot x n, commit_rows x n]. The buffers are the
// engine's device-mapped HostIn words. R is the rows the forward branch runs
// (rnd_tier): a padded round's padding rows included. Grid 1 x RND_MAX_SEQ.
extern "C" __global__ void round_engine_inputs(const RoundState* st, int32_t* tokens, int32_t* gdn_seqs,
                                               int32_t* qsa_seqs, uint32_t* ple_seq) {
    pdl_wait();
    uint32_t fwd_rows;
    rnd_tier(st->rows, rnd_cap(st), st->pad_min, &fwd_rows);
    const int r = (int)min(fwd_rows, (uint32_t)RND_MAX_ROWS), n = (int)st->n_seqs, t = threadIdx.x;
    for (int i = t; i < r; i += blockDim.x) {
        tokens[i] = st->tokens[i];
        ple_seq[i] = (uint32_t)st->row_seq[i];
    }
    if (t < n) {
        const int4 q = st->qsa_seqs[t];
        const bool on = st->run[t] != 0;
        gdn_seqs[4 * t + 0] = q.x;
        gdn_seqs[4 * t + 1] = q.y;
        gdn_seqs[4 * t + 2] = (int)st->state_slot[t];
        gdn_seqs[4 * t + 3] = on ? (int)st->replay[t] : 0;
        qsa_seqs[4 * t + 0] = q.x;
        qsa_seqs[4 * t + 1] = q.y;
        qsa_seqs[4 * t + 2] = q.z;
        qsa_seqs[4 * t + 3] = t;
        ple_seq[r + t] = (uint32_t)q.x;
        ple_seq[r + n + t] = st->ple_slot[t];
        ple_seq[r + 2 * n + t] = (uint32_t)q.y;
    }
    __threadfence_system();
    pdl_launch_dependents();
}

// Per emitted token: its log-probability under the target (logit - lse of the
// row that produced it) and that row's 20 most likely tokens with theirs.
// Mirrored in crates/spec (round::SampleLogprobs).
#define RND_TOP_LP 20
struct SampleLogprobs {
    uint32_t tag;
    uint32_t n;
    uint32_t pad[2];
    float logprob[samp::MAX_OUT];             // raw target log-probability: logit - lse (finite for a real token)
    int32_t top_id[samp::MAX_OUT][RND_TOP_LP];
    float top_lp[samp::MAX_OUT][RND_TOP_LP];
};

// After sample_accept: sequence s's emitted tokens are its accepted drafts
// (verify rows row_start + 1 ..) and last_token; emitted token i comes from
// row row_start + i. cand_* are the forward's top 64 per row (most likely
// first), lse its log-sum-exp per row, full the forward's logits [row][vocab] (FP32). A token's logprob is its
// logit minus the row's lse: read from the candidates when it is among them, else from `full` (a token outside the
// top 64 has a logprob like any other; it is never NaN). Writes ring[(tag % depth) * n + s], tag last. Grid n x 32.
extern "C" __global__ void round_logprobs(const RoundState* st, const float* cand_l, const int32_t* cand_i, const float* lse,
                                          const float* full, int32_t vocab, SampleLogprobs* ring, uint32_t depth) {
    pdl_wait();
    const int s = blockIdx.x, t = threadIdx.x, n_seq = (int)st->n_seqs;
    SampleLogprobs* o = ring + (size_t)(st->round % depth) * n_seq + s;
    const int n = st->run[s] ? min((int)st->n_emitted[s], samp::MAX_OUT) : 0;
    const int r0 = (int)st->seqs[s].row_start;
    for (int i = 0; i < n; ++i) {
        const int row = r0 + i;
        const int tok = i + 1 < n ? st->tokens[row + 1] : st->last_token[s];
        const float l = *(volatile const float*)(lse + row);
        if (t < RND_TOP_LP) {
            o->top_id[i][t] = *(volatile const int32_t*)(cand_i + row * 64 + t);
            o->top_lp[i][t] = *(volatile const float*)(cand_l + row * 64 + t) - l;
        }
        // The token's own logit: among the row's 64 candidates (two per thread).
        float found = __int_as_float(0x7fc00000);
        for (int k = t; k < 64; k += 32)
            if (*(volatile const int32_t*)(cand_i + row * 64 + k) == tok) found = *(volatile const float*)(cand_l + row * 64 + k) - l;
        for (int off = 16; off > 0; off >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, found, off);
            if (isnan(found)) found = other;
        }
        // Top-64 miss: the token's logit from the full row. sample_accept's token write is visible here (same stream,
        // PDL wait above); `full` is the row's logits as sample_accept read them.
        if (t == 0 && isnan(found) && full != nullptr && tok >= 0 && tok < vocab)
            found = *(volatile const float*)(full + (size_t)row * vocab + tok) - l;
        if (t == 0) o->logprob[i] = found;
    }
    __threadfence_system();
    __syncwarp();
    if (t == 0) {
        o->n = n;
        __threadfence_system();
        *(volatile uint32_t*)&o->tag = st->round;
    }
    pdl_launch_dependents();
}

// After sample_accept: ple_commit's per-lane arrays for the PLE history commit
// of the accepted rows: seq_row_start[s], hist slot[s], commit_rows[s]
// (n_emitted; 0 for an off lane). out is [3][n]. Grid 1 x RND_MAX_SEQ.
extern "C" __global__ void round_ple_commit_inputs(const RoundState* st, uint32_t* out) {
    pdl_wait();
    const int n = (int)st->n_seqs, s = threadIdx.x;
    if (s < n) {
        out[s] = st->seqs[s].row_start;
        out[n + s] = st->ple_slot[s];
        out[2 * n + s] = st->run[s] ? st->n_emitted[s] : 0u;
    }
    pdl_launch_dependents();
}

// The draft head's top-1 probability of one row of its full logits:
// exp(max - logsumexp) over l[0 .. ld). Every thread of a 256-thread block
// calls it; thread 0 gets the result.
__device__ __forceinline__ float round_top1_prob(const float* l, int ld) {
    __shared__ float sm[8], sz[8];
    const int t = threadIdx.x;
    float m = -INFINITY;
    for (int i = t; i < ld; i += 256) m = fmaxf(m, *(volatile const float*)(l + i));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((t & 31) == 0) sm[t >> 5] = m;
    __syncthreads();
    m = sm[0];
    for (int w = 1; w < 8; ++w) m = fmaxf(m, sm[w]);
    float z = 0.f;
    for (int i = t; i < ld; i += 256) z += expf(*(volatile const float*)(l + i) - m);
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if ((t & 31) == 0) sz[t >> 5] = z;
    __syncthreads();
    float zz = 0.f;
    for (int w = 0; w < 8; ++w) zz += sz[w];
    return 1.f / zz;
}

// The draft head's top-1 probability per lane (round_draft_continue's stop):
// conf[s] = exp(max - logsumexp) over the head's full draft logits of sequence
// s's row: the catch-up's last row of s (from_catchup) or row s (a loop step).
// Pad rows hold -inf. Grid n x 256.
extern "C" __global__ void round_draft_conf(RoundState* st, const float* logits, int ld, int from_catchup) {
    pdl_wait();
    const int s = blockIdx.x;
    // An off lane's conf is never read: round_draft_continue reads conf[s] only for an active
    // lane, round_commit makes a lane active only if it ran (n_emitted > 0), and run does not
    // change before round_lanes. Skip its pass over the head's full logits (rc48-l64a; as
    // round_draft_out_rows). Uniform per block (s = blockIdx.x), so no barrier is left waiting.
    if (!st->run[s]) return;
    const int row = from_catchup ? st->catch_last[s] : s;
    const float c = round_top1_prob(logits + (size_t)row * ld, ld);
    if (threadIdx.x == 0) st->conf[s] = c;
    pdl_launch_dependents();
}

// Compacted draft rows. In MultiRound's draft loop the MTP head runs
// only over the lanes that run this round: lane s's draft row is its rank
// among them (the number of running lanes below s), so K running lanes use
// rows 0 .. K - 1 whichever lanes they are. `run` does not change between
// the catch-up and the end of the loop (round_lanes runs after it), so the
// mapping holds for the whole round.
__device__ __forceinline__ int round_draft_row(const RoundState* st, int s) {
    int k = 0;
    for (int i = 0; i < s; ++i) k += st->run[i] != 0;
    return k;
}

// round_catchup_out for compacted draft rows: x_tmp[round_draft_row(s)] = the
// X of lane s's last catch-up row, for running lanes only; dcand[s] as
// round_catchup_out. Grid (S, 40) x 256; then round_catchup_x_back.
extern "C" __global__ void round_catchup_out_rows(const RoundState* st, const float* top_logit, const int32_t* top_id,
                                                  float* dcand_l, int32_t* dcand_i, const uint16_t* x, uint16_t* x_tmp) {
    pdl_wait();
    const int s = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    const int i = st->catch_last[s];
    if (st->run[s])
        x_tmp[(size_t)round_draft_row(st, s) * dgx_shape::XW + c] = *(volatile const uint16_t*)(x + (size_t)i * dgx_shape::XW + c);
    if (blockIdx.y == 0 && threadIdx.x < 64) {
        dcand_l[s * 64 + threadIdx.x] = *(volatile const float*)(top_logit + i * 64 + threadIdx.x);
        dcand_i[s * 64 + threadIdx.x] = *(volatile const int32_t*)(top_id + i * 64 + threadIdx.x);
    }
    pdl_launch_dependents();
}

// round_draft_inputs for compacted draft rows: tokens[k] = draft_in[s] for
// running lane s at row k = round_draft_row(s), its attention row {k, 1,
// len[s] - 1 + step, s} (an off lane: {k, 0, .., s}), and the SWITCH over the
// head's row count set to K, the number of running lanes (branch K runs the
// head over K rows). Grid 1 x RND_MAX_SEQ.
extern "C" __global__ void round_draft_inputs_rows(const RoundState* st, int32_t* tokens, int4* seqs,
                                                   cudaGraphConditionalHandle sw) {
    pdl_wait();
    const int n = (int)st->n_seqs, s = threadIdx.x;
    const bool on = s < n && st->run[s] != 0;
    // Up to RND_MAX_SEQ (64) lanes run in two warps: a block-wide count, not a 32-bit warp ballot, and each lane's
    // rank among the running lanes by round_draft_row's prefix count (the same k the ballot gave).
    const int K = __syncthreads_count(on);
    const int k = s < n ? round_draft_row(st, s) : 0;
    if (s < n) {
        if (on) tokens[k] = st->draft_in[s];
        seqs[s] = make_int4(k, on ? 1 : 0, (int)(st->len[s] + st->step) - 1, s);
    }
    if (s == 0) cudaGraphSetConditional(sw, (unsigned)K);
    pdl_launch_dependents();
}

// After a draft step over compacted rows: for running lane s at row k =
// round_draft_row(s), dcand[s] = the head's top 64 of row k and conf[s] its
// top-1 probability (as round_draft_conf). Off lanes are left alone. Grid n x 256.
extern "C" __global__ void round_draft_out_rows(RoundState* st, const float* logits, int ld, const float* top_logit,
                                                const int32_t* top_id, float* dcand_l, int32_t* dcand_i) {
    pdl_wait();
    const int s = blockIdx.x, t = threadIdx.x;
    if (!st->run[s]) return;
    const int k = round_draft_row(st, s);
    if (t < 64) {
        dcand_l[s * 64 + t] = *(volatile const float*)(top_logit + k * 64 + t);
        dcand_i[s * 64 + t] = *(volatile const int32_t*)(top_id + k * 64 + t);
    }
    const float c = round_top1_prob(logits + (size_t)k * ld, ld);
    if (t == 0) st->conf[s] = c;
    pdl_launch_dependents();
}

// The host's lane ops: applies every posted op in order (seq applied + 1 ..
// posted), stopping at a gated op whose prefill has not run yet. START: the
// lane runs from the next round, its last_token at position len with no
// drafts; its sampling parameters go to params[lane] (the host writes the
// lane's depth cap to caps itself). STOP: the lane runs no more rows. Runs
// after the draft loop, before round_publish. Grid 1 x RND_MAX_SEQ.
extern "C" __global__ void round_lanes(RoundState* st, const Mailbox* mb, SampleSeq* params, const uint32_t* gate_words,
                                       const uint32_t* mask_seq) {
    pdl_wait();
    if (threadIdx.x == 0) {
        const volatile Mailbox* m = mb;
        const uint32_t posted = m->posted;
        __threadfence_system();
        uint32_t a = st->applied;
        while (a < posted) {
            const volatile LaneOp* o = &m->ops[a % RND_MAILBOX_OPS];
            if (o->seq != a + 1) break;  // not yet rewritten for this seq
            const uint32_t lane = o->lane;
            if (lane >= st->n_seqs) {
                ++a;
                continue;
            }
            if (o->gate && *(volatile const uint32_t*)(gate_words + lane) < o->seq) break;
            if ((o->op & 0xff) == RND_OP_START) {
                st->lane_on[lane] = 1;
                st->len[lane] = o->len;
                st->last_token[lane] = o->last_token;
                st->n_emitted[lane] = 0;
                st->n_drafts[lane] = 0;
                st->state_slot[lane] = o->state_slot;
                st->ple_slot[lane] = o->ple_slot;
                st->constrained[lane] = (o->op & RND_OP_CONSTRAINED) != 0;
                st->emitted_total[lane] = 0;
                st->replay[lane] = 0;
                st->copy[lane] = 0;
                st->copy_silent[lane] = 0;
                st->copy_proven[lane] = 0;
                st->shadow_n[lane] = 0;
                st->dstop[lane] = 0;
                SampleSeq q{};
                q.temperature = o->temperature;
                q.top_k = o->top_k;
                q.top_p = o->top_p;
                q.min_p = o->min_p;
                q.seed = o->seed;
                params[lane] = q;
            } else if ((o->op & 0xff) == RND_OP_STOP) {
                st->lane_on[lane] = 0;
                st->n_emitted[lane] = 0;
                st->n_drafts[lane] = 0;
                st->copy[lane] = 0;
                st->copy_proven[lane] = 0;
                st->shadow_n[lane] = 0;
            }
            ++a;
        }
        st->applied = a;
        // Device stops (round_commit): the lane runs no more rows; its state stays
        // at its committed length for the host to fold and snapshot.
        for (uint32_t l = 0; l < st->n_seqs; ++l)
            if (st->dstop[l] == 1) {
                st->lane_on[l] = 0;
                st->n_emitted[l] = 0;
                st->n_drafts[l] = 0;
                st->copy[l] = 0;
                st->dstop[l] = 2;
            }
        // The lanes the next round runs: a constrained lane only once the host has
        // published the mask for its next token (mask_seq = tokens emitted + 1).
        for (uint32_t l = 0; l < st->n_seqs; ++l)
            st->run[l] = st->lane_on[l] &&
                         (!st->constrained[l] || (mask_seq && *(volatile const uint32_t*)(mask_seq + l) == st->emitted_total[l] + 1));
        // Never more rows than the graph has forward branches for: drop the last
        // drafts of the lanes with the most until the next round fits (verifying
        // fewer drafts is always valid). Before round_publish, so the host's PLE
        // rows match.
        const uint32_t cap_rows = rnd_cap(st);
        uint32_t r = 0;
        for (uint32_t l = 0; l < st->n_seqs; ++l)
            if (st->run[l]) r += 1 + st->n_drafts[l];
        // Soft cap (32 or more; below 32 it is off): copied drafts go first, from the lane with the most; MTP
        // drafts only once no copy is left (the cap_rows loop below then handles the rest). At 32 every round runs an
        // exact body.
        const uint32_t soft = *(volatile const uint32_t*)&mb->soft_rows;
        if (soft >= RND_EXACT_ROWS && soft < cap_rows) {
            while (r > soft) {
                int w = -1;
                for (int l = 0; l < (int)st->n_seqs; ++l)
                    if (st->run[l] && st->copy[l] && st->n_drafts[l] > 0 && (w < 0 || st->n_drafts[l] > st->n_drafts[w])) w = l;
                if (w < 0) break;
                st->n_drafts[w] -= 1;
                st->copy[w] = st->n_drafts[w];
                r -= 1;
            }
        }
        const uint32_t cap_eff = soft >= RND_EXACT_ROWS && soft < cap_rows ? soft : cap_rows;
        if (st->flags & RND_FLAG_S2_COPY_ROWS) {
            // Rows without copied drafts: every running lane's bonus row plus MTP lanes' drafts. With
            // RND_FLAG_COPY_PROBE an unproven copy (a probe) counts here too, so it never runs above 32 rows; with
            // RND_FLAG_PROBE_GREEDY only a greedy lane's copy is a probe.
            uint32_t m = 0;
            for (uint32_t l = 0; l < st->n_seqs; ++l)
                if (st->run[l]) m += 1 + (st->copy[l] && !(rnd_probe_lane(st, l) && !st->copy_proven[l]) ? 0u : st->n_drafts[l]);
            while (m > RND_EXACT_ROWS) {
                int w = -1;
                for (int l = 0; l < (int)st->n_seqs; ++l) {
                    const bool in32 = !st->copy[l] || (rnd_probe_lane(st, l) && !st->copy_proven[l]);
                    if (st->run[l] && in32 && st->n_drafts[l] > 0 && (w < 0 || st->n_drafts[l] > st->n_drafts[w])) w = l;
                }
                if (w < 0) break;
                st->n_drafts[w] -= 1;
                if (st->copy[w]) st->copy[w] = st->n_drafts[w];
                m -= 1;
                r -= 1;
            }
        }
        if ((st->flags & RND_FLAG_S2_MIN_TIER) && r > RND_EXACT_ROWS && r <= st->min_tier_rows) {
            while (r > RND_EXACT_ROWS) {
                int w = -1;
                for (int l = 0; l < (int)st->n_seqs; ++l)
                    if (st->run[l] && st->copy[l] && st->n_drafts[l] > 0 && (w < 0 || st->n_drafts[l] > st->n_drafts[w])) w = l;
                if (w < 0) break;
                st->n_drafts[w] -= 1;
                st->copy[w] = st->n_drafts[w];
                r -= 1;
            }
        }
        // This loop is what keeps round_prep's RND_ERR_ROWS and round_catchup_inputs' RND_ERR_CATCHUP unreachable
        // because it ends with r <= cap_eff <= cap_rows, or with no drafts left (r = running lanes <= lanes <= max_rows,
        // asserted by MultiRound). Every other n_drafts write of the next round comes before this kernel.
        while (r > cap_eff) {
            // Default: the lane with the most drafts loses one. RND_FLAG_COPY_FIRST:
            // MTP lanes' drafts go first (the deepest MTP draft lands least often), copied drafts
            // (copy[l] > 0) only once no MTP lane has a draft left.
            const bool copy_first = st->flags & RND_FLAG_COPY_FIRST;
            int w = -1;
            for (int pass = copy_first ? 0 : 1; pass < 2 && w < 0; ++pass)
                for (int l = 0; l < (int)st->n_seqs; ++l) {
                    if (!st->run[l] || st->n_drafts[l] == 0) continue;
                    if (copy_first && (st->copy[l] != 0) != (pass == 1)) continue;
                    if (w < 0 || st->n_drafts[l] > st->n_drafts[w]) w = l;
                }
            if (w < 0) break;
            st->n_drafts[w] -= 1;
            if (copy_first && st->copy[w]) st->copy[w] = st->n_drafts[w];
            r -= 1;
        }
    }
    pdl_launch_dependents();
}

// The forward rows' token masks for sample_prep / sample_accept ([R][words],
// bit set = allowed): row 0 of a constrained lane that runs takes the lane's
// mask (host-mapped lane_masks [n][words]); every other row allows all. Rows a
// previous round masked are reset (mask_dirty). Grid (R_max) x 256.
extern "C" __global__ void round_mask_rows(RoundState* st, const uint32_t* lane_masks, uint32_t* mask_rows, uint32_t* mask_dirty,
                                           int words) {
    pdl_wait();
    const int r = blockIdx.x, n = (int)st->n_seqs;
    int lane = -1;
    if (r < (int)st->rows)
        for (int s = 0; s < n; ++s)
            if (st->run[s] && st->constrained[s] && (int)st->seqs[s].row_start == r) lane = s;
    uint32_t* m = mask_rows + (size_t)r * words;
    if (lane >= 0) {
        for (int w = threadIdx.x; w < words; w += blockDim.x) m[w] = *(volatile const uint32_t*)(lane_masks + (size_t)lane * words + w);
    } else if (mask_dirty[r]) {
        for (int w = threadIdx.x; w < words; w += blockDim.x) m[w] = 0xffffffffu;
    }
    __syncthreads();
    if (threadIdx.x == 0) mask_dirty[r] = lane >= 0;
    pdl_launch_dependents();
}

// log[(t % depth) * 4 + idx] = %globaltimer (ns) for round t; stamp 0 runs
// before round_prep advances the counter, so it uses round + 1. Grid 1 x RND_MAX_SEQ.
extern "C" __global__ void round_stamp(const RoundState* st, unsigned long long* log, uint32_t idx, uint32_t depth) {
    pdl_wait();
    if (threadIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
        log[(size_t)((st->round + (idx == 0)) % depth) * 4 + idx] = t;
        __threadfence_system();
    }
    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Toy models for tests.

namespace round_stub {
__device__ __forceinline__ uint32_t mix(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    return h;
}
// Candidate k of the toy target after token t at position p: distinct ids,
// logits descending with hash jitter. `flip` swaps the two best (a draft
// that disagrees with the target).
__device__ __forceinline__ void cand(int t, uint32_t p, int k, bool flip, int vocab, int& id, float& logit) {
    const int kk = flip && k < 2 ? 1 - k : k;
    id = (int)((mix(t, p, 0) + (uint32_t)kk * 7919u) % (uint32_t)vocab);
    logit = 8.f - 0.25f * k - 0.2f * (float)(mix(t, p, kk + 1) & 0xff) / 255.f;
}
}  // namespace round_stub

// Target stub over R rows: row r's token at position qsa_seqs[seq].z + (r - row_start).
// Grid R x 64.
extern "C" __global__ void round_stub_target(const RoundState* st, float* cand_logit, int32_t* cand_id, int vocab) {
    pdl_wait();
    const int r = blockIdx.x, k = threadIdx.x;
    const int s = st->row_seq[r];
    const int4 q = st->qsa_seqs[s];
    const uint32_t p = q.z + (r - q.x);
    int id;
    float l;
    round_stub::cand(st->tokens[r], p, k, false, vocab, id, l);
    cand_logit[r * 64 + k] = l;
    cand_id[r * 64 + k] = id;
    pdl_launch_dependents();
}

// Target stub whose greedy text repeats (copy-draft tests): for the
// first `n_periodic` sequences the best candidate after position p is
// base + (p + 1) % period, so the token at position q is base + q % period
// whatever came before; the other candidates and the other sequences are
// round_stub_target's. Grid R x 64.
extern "C" __global__ void round_stub_target_periodic(const RoundState* st, float* cand_logit, int32_t* cand_id, int vocab,
                                                      int n_periodic, int period, int base) {
    pdl_wait();
    const int r = blockIdx.x, k = threadIdx.x;
    const int s = st->row_seq[r];
    const int4 q = st->qsa_seqs[s];
    const uint32_t p = q.z + (r - q.x);
    int id;
    float l;
    round_stub::cand(st->tokens[r], p, k, false, vocab, id, l);
    if (s < n_periodic) {
        const int want = base + (int)((p + 1) % (uint32_t)period);
        // Keep the 64 ids distinct: candidates 1.. are hash ids 7919 apart.
        if (k == 0) id = want;
        else if (id == want) id = (int)(((uint32_t)id + 64u * 7919u) % (uint32_t)vocab);
    }
    cand_logit[r * 64 + k] = l;
    cand_id[r * 64 + k] = id;
    pdl_launch_dependents();
}

// Draft stub for all sequences: draft step j's input draft_in[s] at position
// len[s] + j. The draft disagrees with the target where mix(t, p, 99) % 100 < wrong_pct.
// It first spins for spin_ns nanoseconds (to stand in for the MTP head's time).
// Grid S x 64.
// round_stub_draft for round_stub_target_periodic (shadow probe tests): on the first `n_periodic` sequences
// the best draft candidate is the periodic target's own next token, so MTP drafts land; the others as round_stub_draft
// with wrong_pct 0.
extern "C" __global__ void round_stub_draft_periodic(const RoundState* st, float* cand_logit, int32_t* cand_id, int vocab,
                                                     int n_periodic, int period, int base) {
    pdl_wait();
    const int s = blockIdx.x, k = threadIdx.x;
    const int t = st->draft_in[s];
    const uint32_t p = st->len[s] + st->step;
    int id;
    float l;
    round_stub::cand(t, p, k, false, vocab, id, l);
    if (s < n_periodic) {
        const int want = base + (int)((p + 1) % (uint32_t)period);
        if (k == 0) id = want;
        else if (id == want) id = (int)(((uint32_t)id + 64u * 7919u) % (uint32_t)vocab);
    }
    cand_logit[s * 64 + k] = l;
    cand_id[s * 64 + k] = id;
    pdl_launch_dependents();
}

extern "C" __global__ void round_stub_draft(const RoundState* st, float* cand_logit, int32_t* cand_id, int vocab,
                                            int wrong_pct, unsigned long long spin_ns) {
    pdl_wait();
    if (spin_ns) {
        unsigned long long t0, t;
        asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
        do {
            asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
        } while (t - t0 < spin_ns);
    }
    const int s = blockIdx.x, k = threadIdx.x;
    const int t = st->draft_in[s];
    const uint32_t p = st->len[s] + st->step;
    const bool flip = (int)(round_stub::mix(t, p, 99) % 100u) < wrong_pct;
    int id;
    float l;
    round_stub::cand(t, p, k, flip, vocab, id, l);
    cand_logit[s * 64 + k] = l;
    cand_id[s * 64 + k] = id;
    pdl_launch_dependents();
}

/*
 * NVIDIA CUDA Toolkit notice. This file includes the CUDA Toolkit 13.0 headers <cuda_runtime.h>.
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
