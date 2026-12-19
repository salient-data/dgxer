// Speculative acceptance and sampling for one round, as two kernels:
//
//   sample_prep    per target row: the row's sampling distribution p after
//                  grammar mask, temperature, min_p, top_k and top_p
//   sample_accept  per sequence: walk the drafts; greedy rows accept on argmax
//                  match, sampled rows accept with probability min(1, p/q) and
//                  otherwise draw from norm(max(0, p - q)); after the last
//                  accepted draft, draw the bonus token from p. Results go to
//                  device arrays and to a device-mapped host ring.
//
// Rows. Sequence s owns target rows row_start .. row_start + n_draft. Row i
// verifies draft token i (the token fed to row i + 1); row n_draft only yields
// the bonus token. Row i produces sequence position pos0 + i.
//
// Target logits come in one of two forms per row:
//   - candidates: the lm_head's top NC (<= 64) logits and ids per row, before
//     any grammar mask. They are enough for greedy rows, and for sampled rows
//     with 1 <= top_k <= the number of candidates the mask allows: every
//     non-candidate ranks below every candidate, so after top_k it has
//     probability exactly 0, and min_p and top_p only remove tokens.
//   - full logits [R][V] FP32: needed for sampled rows with top_k off or
//     above NC, and for rows whose grammar mask rejects too many candidates.
//     When both are given, the candidate logits must equal the full logits
//     bit for bit.
// On the full path sample_prep still returns a candidate list whenever the
// kept set provably lies inside the candidates (its threshold is above the
// smallest candidate), which is the usual outcome of top_p or min_p; only
// wide distributions stay MODE_FULL and cost a pass over the vocabulary in
// sample_accept. If the full logits are needed but absent the row reports
// STATUS_NEED_FULL and its sequence emits nothing.
//
// Randomness is keyed, never stateful: Philox4x32-10 with key = seed and
// counter = (position, token / 4, stream, 0); token x uses output word x % 4.
// The acceptance test at position t uses u(seed, t, token 0, stream 0); a draw
// at position t is the exponential race argmax_x r(x) / E(seed, t, x),
// E = -log u(seed, t, x, stream 1), which picks x with probability
// r(x) / sum r (Gumbel-max). Results therefore depend only on
// (seed, position, logits, drafts), never on batch layout or launch order.
//
// Filter semantics: logits / T; min_p keeps tokens with
// p >= min_p * p_max; top_k keeps the k largest; top_p keeps, in descending
// order, each token whose preceding probability mass (renormalised after the
// earlier filters) is below top_p. On the candidate path ties are ranked by
// token id. On the full path top_k and top_p become logit thresholds found by
// radix select, so tokens tied at the boundary are all kept, and top_p's mass
// is summed in 2^-24 fixed point so the selection is exact and order-free.
#include "common.cuh"
#include "sample.cuh"

namespace samp {

// p(x) of a MODE_FULL row, given x's logit.
__device__ __forceinline__ float full_prob(const SampleRow& d, float logit, const uint32_t* mask, int words, int row,
                                           int x) {
    if (!allowed(mask, words, row, x)) return 0.f;
    const float l = logit / d.temp;
    return fkey(l) >= d.thr_key ? expf(l - d.m) * d.inv_z : 0.f;
}

// p(x) for row descriptor d; `full` is the row's logits (MODE_FULL only).
__device__ __forceinline__ float row_prob(const SampleRow& d, const float* full, const uint32_t* mask, int words,
                                          int row, int x) {
    if (d.mode == MODE_LIST) {
        for (int j = 0; j < d.n; ++j)
            if (d.ids[j] == x) return d.p[j];
        return 0.f;
    }
    if (d.mode == MODE_FULL) return full_prob(d, full[x], mask, words, row, x);
    return x == d.argmax ? 1.f : 0.f;
}

__device__ __forceinline__ float draft_prob(const SampleDraft& q, int row, int x) {
    if (q.q_mode == 1) {
        for (int j = 0; j < q.q_k; ++j)
            if (q.q_ids[(size_t)row * q.q_k + j] == x) return q.q_p[(size_t)row * q.q_k + j];
        return 0.f;
    }
    if (q.q_mode == 2) {
        const int d = q.t2d[x];
        return d < 0 ? 0.f : q.q_dense[(size_t)row * q.q_vocab + d];
    }
    return x == q.tokens[row] ? 1.f : 0.f;
}

// Calls f(x, logit) for every x < vocab owned by this thread, in a fixed
// order. Each thread keeps four 16-byte loads in flight: one block streams a
// 1 MB row, and with one load per thread it would be latency-bound.
template <int NT, typename F>
__device__ __forceinline__ void for_each_logit(const float* lg, int vocab, F f) {
    constexpr int U = 4;
    const float4* v4 = reinterpret_cast<const float4*>(lg);
    const int n4 = vocab / 4;
    int i = threadIdx.x;
    for (; i + (U - 1) * NT < n4; i += U * NT) {
        float4 a[U];
#pragma unroll
        for (int u = 0; u < U; ++u) a[u] = v4[i + u * NT];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int x = 4 * (i + u * NT);
            f(x, a[u].x);
            f(x + 1, a[u].y);
            f(x + 2, a[u].z);
            f(x + 3, a[u].w);
        }
    }
    for (; i < n4; i += NT) {
        const float4 a = v4[i];
        f(4 * i, a.x);
        f(4 * i + 1, a.y);
        f(4 * i + 2, a.z);
        f(4 * i + 3, a.w);
    }
    for (int x = 4 * n4 + threadIdx.x; x < vocab; x += NT) f(x, lg[x]);
}

// 2^-24 fixed point for top_p masses: e in [0, 1] -> [0, 2^24], as fine as
// an FP32 significand.
__device__ __forceinline__ uint32_t fx(float e) { return (uint32_t)(e * 16777216.0f); }

// Radix select over the order keys of l = logit / T for allowed tokens with
// key >= floor_key. With MASS false it returns the key of the target-th
// largest token (floor_key if fewer qualify); with MASS true, the largest key
// k with fx-mass(key >= k) >= target. Four passes of 256-bin histograms;
// integer atomics keep the result independent of scheduling. Shared-memory
// atomics are native only for 32 bits (64-bit ones loop on CAS and serialise
// badly here), so a mass is split into 12 high and 12 low bits, each summed
// in its own u32 histogram without overflow for V < 2^20.
template <int NT, bool MASS>
__device__ uint32_t radix_select(const float* lg, float temp, const uint32_t* mask, int words, int row, int vocab,
                                 uint32_t floor_key, float m, unsigned long long target, uint32_t* hist_hi,
                                 uint32_t* hist_lo) {
    uint32_t prefix = 0;
    unsigned long long above = 0;
    for (int byte = 3; byte >= 0; --byte) {
        const int shift = 8 * byte;
        for (int i = threadIdx.x; i < 256; i += NT) hist_hi[i] = hist_lo[i] = 0;
        __syncthreads();
        for_each_logit<NT>(lg, vocab, [&](int x, float logit) {
            if (!allowed(mask, words, row, x)) return;
            const float l = logit / temp;
            const uint32_t k = fkey(l);
            if (k < floor_key || (byte < 3 && (k >> (shift + 8)) != (prefix >> (shift + 8)))) return;
            const uint32_t bin = (k >> shift) & 255;
            if (MASS) {
                const uint32_t v = fx(expf(l - m));
                atomicAdd(&hist_hi[bin], v >> 12);
                atomicAdd(&hist_lo[bin], v & 0xfffu);
            } else {
                atomicAdd(&hist_hi[bin], 1u);
            }
        });
        __syncthreads();
        unsigned long long cum = above;
        int v = 255;
        for (; v >= 0; --v) {
            const unsigned long long h = MASS ? ((unsigned long long)hist_hi[v] << 12) + hist_lo[v] : hist_hi[v];
            if (cum + h >= target) break;
            cum += h;
        }
        __syncthreads();
        if (v < 0) return floor_key;  // fewer than target qualify: keep them all
        prefix |= (uint32_t)v << shift;
        above = cum;
    }
    return prefix;
}

}  // namespace samp

// Builds each row's sampling distribution. Grid R blocks of 512 threads.
//   row_seq[R]: sequence of each row; cand_logit/cand_id [R][nc] (nc <= 64,
//   the row's top nc before masking, any order; may be null with nc = 0);
//   full [R][vocab] or null (vocab a multiple of 4, rows 16-byte aligned);
//   mask [R][ceil(vocab/32)] u32 with bit set =
//   allowed, or null.
extern "C" __global__ void __launch_bounds__(samp::PREP_THREADS)
sample_prep(const SampleSeq* __restrict__ seqs, const uint32_t* __restrict__ row_seq,
            const float* __restrict__ cand_logit, const int32_t* __restrict__ cand_id, int32_t nc,
            const float* __restrict__ full_logits, int32_t vocab, const uint32_t* __restrict__ mask,
            SampleRow* __restrict__ out) {
    using namespace samp;
    constexpr int NT = PREP_THREADS;
    if (blockDim.x != NT || (vocab & 3)) __trap();  // strides and reductions assume NT threads; float4 rows
    __shared__ Best sm_best[NT / 32];
    __shared__ float sm_f[NT / 32];
    __shared__ unsigned long long sm_u[NT / 32];
    __shared__ uint32_t hist_hi[256], hist_lo[256];
    __shared__ float cl_s[MAX_CAND], l_s[MAX_CAND];
    __shared__ int32_t cid_s[MAX_CAND], id_s[MAX_CAND];
    __shared__ int32_t list_n;
    __shared__ uint32_t key_s;

    pdl_wait();
    nc = min(nc, MAX_CAND);
    const int row = blockIdx.x;
    const SampleSeq sq = seqs[row_seq[row]];
    const int words = (vocab + 31) / 32;
    const bool greedy = !(sq.temperature > 0.f);
    const float temp = greedy ? 1.f : sq.temperature;
    SampleRow& d = out[row];

    // Candidates: logits / T; the allowed ones ranked descending (ties: smaller id).
    const int j = threadIdx.x;
    bool ok = false;
    if (j < nc) {
        const int id = cand_id[(size_t)row * nc + j];
        ok = id >= 0 && allowed(mask, words, row, id);
        cid_s[j] = ok ? id : -1;
        cl_s[j] = cand_logit[(size_t)row * nc + j] / temp;
    }
    // Non-finite containment: a NaN or +Inf logit among the row's candidates means the row's hidden state is
    // not finite (a NaN anywhere in it reaches every logit through lm_head, and lm_head's top-k ranks every NaN, of
    // either sign, above +Inf, so it is among the candidates). -Inf is a legitimate padding value for some candidates,
    // but a row whose candidates are all -Inf (or NaN) has no finite logit at all and is flagged too: a server run
    // saw a NaN-poisoned Qwen4 lane emit token 0 on every step with no NaN among its candidates. The row
    // reports STATUS_NONFINITE: sample_accept emits nothing for the sequence and puts the status in its ring entry,
    // where the host fails that request alone. argmax 0 keeps the draft pick (mtp_draft_pick reads argmax, not status)
    // on a valid token id.
    const float cv = j < nc ? cand_logit[(size_t)row * nc + j] : -INFINITY;
    const bool nonfinite = j < nc && (isnan(cv) || cv == INFINITY);
    const bool any_nonfinite = __syncthreads_or(nonfinite);
    const bool any_live = __syncthreads_or(cv > -INFINITY);  // false for NaN
    if (any_nonfinite || (nc > 0 && !any_live)) {
        if (threadIdx.x == 0) {
            d.mode = MODE_GREEDY;
            d.status = STATUS_NONFINITE;
            d.argmax = 0;
            d.n = 0;
            d.temp = temp;
        }
        pdl_launch_dependents();
        return;
    }
    const int n_allowed = __syncthreads_count(ok);
    if (ok) {
        const float l = cl_s[j];
        const int id = cid_s[j];
        int rank = 0;
        for (int i = 0; i < nc; ++i) {
            const float li = cl_s[i];
            rank += cid_s[i] >= 0 && (li > l || (li == l && cid_s[i] < id));
        }
        l_s[rank] = l;
        id_s[rank] = id;
    }
    // Key of the smallest candidate, masked or not: every non-candidate is at or below it.
    uint32_t cmin_key = 0xffffffffu;
    for (int i = 0; i < nc; ++i) cmin_key = min(cmin_key, fkey(cl_s[i]));
    __syncthreads();
    const float m_list = n_allowed > 0 ? l_s[0] : 0.f;

    // Writes MODE_LIST from the first n sorted allowed candidates.
    auto write_list = [&](int n, float m) {
        if (threadIdx.x != 0) return;
        float z = 0.f;
        for (int i = 0; i < n; ++i) {
            const float e = expf(l_s[i] - m);
            d.p[i] = e;
            z += e;
        }
        for (int i = 0; i < n; ++i) {
            d.ids[i] = id_s[i];
            d.p[i] = d.p[i] / z;
        }
        d.mode = MODE_LIST;
        d.status = STATUS_OK;
        d.argmax = id_s[0];
        d.n = n;
        d.temp = temp;
    };

    if (n_allowed > 0 && greedy) {
        if (threadIdx.x == 0) {
            d.mode = MODE_GREEDY;
            d.status = STATUS_OK;
            d.argmax = id_s[0];
            d.n = 0;
            d.temp = temp;
        }
        pdl_launch_dependents();
        return;
    }
    if (n_allowed > 0 && sq.top_k >= 1 && sq.top_k <= n_allowed) {
        if (threadIdx.x == 0) {
            int k = sq.top_k;
            const float m = m_list;
            if (sq.min_p > 0.f) {
                const float floor_l = m + logf(sq.min_p);
                int i = 1;
                while (i < k && l_s[i] >= floor_l) ++i;
                k = i;
            }
            if (sq.top_p < 1.f) {
                float z = 0.f;
                for (int i = 0; i < k; ++i) z += expf(l_s[i] - m);
                const float limit = sq.top_p * z;
                float cum = 0.f;
                int i = 0;
                while (i < k && cum < limit) cum += expf(l_s[i++] - m);
                k = i;
            }
            list_n = k;
        }
        __syncthreads();
        write_list(list_n, m_list);
        pdl_launch_dependents();
        return;
    }

    if (full_logits == nullptr) {
        if (threadIdx.x == 0) {
            d.mode = MODE_GREEDY;
            d.status = STATUS_NEED_FULL;
            d.argmax = -1;
            d.n = 0;
        }
        pdl_launch_dependents();
        return;
    }

    // Full path. l(x) = logit / T over allowed tokens; disallowed are absent.
    const float* lg = full_logits + (size_t)row * vocab;
    Best b{-INFINITY, -1};
    bool nf = false, live = false;
    for_each_logit<NT>(lg, vocab, [&](int x, float logit) {
        nf |= isnan(logit) || logit == INFINITY;
        live |= logit > -INFINITY;
        if (allowed(mask, words, row, x)) b = better(b, Best{logit / temp, x});
    });
    // Non-finite containment on the full path too (no candidates given): as above, including a row with no logit
    // above -Inf.
    const bool any_nf = __syncthreads_or(nf);
    const bool any_live_full = __syncthreads_or(live);
    if (any_nf || !any_live_full) {
        if (threadIdx.x == 0) {
            d.mode = MODE_GREEDY;
            d.status = STATUS_NONFINITE;
            d.argmax = 0;
            d.n = 0;
            d.temp = temp;
        }
        pdl_launch_dependents();
        return;
    }
    b = block_best<NT>(b, sm_best);
    if (b.id < 0 || greedy) {
        if (threadIdx.x == 0) {
            d.mode = MODE_GREEDY;
            d.status = b.id < 0 ? STATUS_NO_TOKEN : STATUS_OK;
            d.argmax = b.id;
            d.n = 0;
            d.temp = temp;
        }
        pdl_launch_dependents();
        return;
    }
    const float m = b.v;
    uint32_t thr = sq.min_p > 0.f ? fkey(m + logf(sq.min_p)) : 0u;
    const bool topk_on = sq.top_k > 0 && sq.top_k < vocab;
    if (topk_on)
        thr = max(thr, radix_select<NT, false>(lg, temp, mask, words, row, vocab, thr, m, sq.top_k, hist_hi, hist_lo));
    if (sq.top_p < 1.f) {
        unsigned long long z = 0;
        for_each_logit<NT>(lg, vocab, [&](int x, float logit) {
            const float l = logit / temp;
            if (allowed(mask, words, row, x) && fkey(l) >= thr) z += fx(expf(l - m));
        });
        const unsigned long long limit = (unsigned long long)((double)sq.top_p * (double)block_sum<NT>(z, sm_u));
        // Try the candidates first: if the mass reaches the limit at a key
        // above every non-candidate, that key is the answer.
        if (threadIdx.x == 0) {
            uint32_t kstar = 0;
            unsigned long long cum = 0;
            for (int i = 0; i < n_allowed; ++i) {
                const uint32_t k = fkey(l_s[i]);
                if (k < thr) break;
                cum += fx(expf(l_s[i] - m));
                if (cum >= limit) {
                    kstar = k;
                    break;
                }
            }
            key_s = kstar > cmin_key ? kstar : 0u;
        }
        __syncthreads();
        const uint32_t kstar = key_s;
        thr = max(thr, kstar ? kstar : radix_select<NT, true>(lg, temp, mask, words, row, vocab, thr, m, limit, hist_hi, hist_lo));
    }

    // The kept set lies inside the candidates: return it as a list.
    if (thr > cmin_key) {
        if (threadIdx.x == 0) {
            int n = 0;
            while (n < n_allowed && fkey(l_s[n]) >= thr) ++n;
            list_n = n;
        }
        __syncthreads();
        write_list(list_n, m);
        pdl_launch_dependents();
        return;
    }

    float z = 0.f;
    for_each_logit<NT>(lg, vocab, [&](int x, float logit) {
        const float l = logit / temp;
        if (allowed(mask, words, row, x) && fkey(l) >= thr) z += expf(l - m);
    });
    z = block_sum<NT>(z, sm_f);
    if (threadIdx.x == 0) {
        d.mode = MODE_FULL;
        d.status = STATUS_OK;
        d.argmax = b.id;
        d.n = 0;
        d.temp = temp;
        d.m = m;
        d.thr_key = thr;
        d.inv_z = 1.f / z;
    }
    pdl_launch_dependents();
}

// Verifies each sequence's drafts and emits its tokens. Grid S blocks of 512
// threads. Writes n_emitted[s] (accepted drafts + 1, the rows to commit) and
// last_token[s] to device memory and one SampleOut per sequence to the
// device-mapped host ring: round t = *tag (a device word, so graph replays
// tag each round) goes to entries ring[(t % ring_depth) * S + s], with `tag`
// written last.
extern "C" __global__ void __launch_bounds__(samp::ACC_THREADS)
sample_accept(const SampleSeq* __restrict__ seqs, const SampleRow* __restrict__ rows, SampleDraft q,
              const float* __restrict__ full_logits, int32_t vocab, const uint32_t* __restrict__ mask,
              uint32_t* __restrict__ n_emitted, int32_t* __restrict__ last_token, SampleOut* ring, const uint32_t* tag_ptr,
              uint32_t ring_depth) {
    using namespace samp;
    constexpr int NT = ACC_THREADS;
    if (blockDim.x != NT) __trap();
    __shared__ Best sm_best[NT / 32];
    __shared__ int32_t tokens_s[MAX_OUT];
    pdl_wait();

    const int s = blockIdx.x;
    const SampleSeq sq = seqs[s];
    if (sq.n_draft == SEQ_OFF) {
        pdl_launch_dependents();
        if (threadIdx.x != 0) return;
        n_emitted[s] = 0;
        const uint32_t tag = *(volatile const uint32_t*)tag_ptr;
        SampleOut* o = ring + (size_t)(tag % ring_depth) * gridDim.x + s;
        o->n_tokens = 0;
        o->status = STATUS_LANE_OFF;
        o->n_accepted = 0;
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(&o->tag) = tag;
        return;
    }
    const int words = (vocab + 31) / 32;
    const int n_draft = min((int)sq.n_draft, MAX_OUT - 1);
    int n_out = 0, status = STATUS_OK, n_acc = 0;

    for (int i = 0; i <= n_draft; ++i) {
        const int row = sq.row_start + i;
        const SampleRow& d = rows[row];
        if (d.status != STATUS_OK) {
            status = d.status;
            n_out = 0;
            break;
        }
        const uint32_t pos = sq.pos0 + i;
        const bool bonus = i == n_draft;
        const float* lg = full_logits ? full_logits + (size_t)row * vocab : nullptr;

        if (!bonus) {
            const int x = q.tokens[row];
            bool accept;
            if (d.mode == MODE_GREEDY) {
                accept = x == d.argmax;
            } else {
                const float pq = draft_prob(q, row, x);
                accept = pq > 0.f && row_prob(d, lg, mask, words, row, x) / pq >= uniform(sq.seed, pos, 0, 0);
            }
            if (accept) {
                if (threadIdx.x == 0) tokens_s[n_out] = x;
                ++n_out;
                ++n_acc;
                continue;
            }
        }

        // Draw position pos from r = p (bonus) or max(0, p - q) (after a rejection).
        int tok;
        if (d.mode == MODE_GREEDY) {
            tok = d.argmax;
        } else {
            Best b{-1.f, -1};
            if (d.mode == MODE_LIST) {
                for (int j = threadIdx.x; j < d.n; j += NT) {
                    const int x = d.ids[j];
                    const float r = bonus ? d.p[j] : fmaxf(d.p[j] - draft_prob(q, row, x), 0.f);
                    if (r > 0.f) b = better(b, Best{r / -logf(uniform(sq.seed, pos, x, 1)), x});
                }
            } else {
                // One Philox call serves four consecutive tokens, read as one float4.
                const float4* lg4 = reinterpret_cast<const float4*>(lg);
                for (int g = threadIdx.x; g < vocab / 4; g += NT) {
                    const uint4 u = philox_at(sq.seed, pos, g, 1);
                    const float4 l4 = lg4[g];
                    const float lv[4] = {l4.x, l4.y, l4.z, l4.w};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const int x = 4 * g + w;
                        const float p = full_prob(d, lv[w], mask, words, row, x);
                        const float r = bonus ? p : fmaxf(p - draft_prob(q, row, x), 0.f);
                        if (r > 0.f) b = better(b, Best{r / -logf(unit(word(u, w))), x});
                    }
                }
            }
            b = block_best<NT>(b, sm_best);
            // r == 0 everywhere only if p == q exactly, where a rejection has
            // probability 0; fall back to the argmax rather than emit nothing.
            tok = b.id >= 0 ? b.id : d.argmax;
        }
        if (threadIdx.x == 0) tokens_s[n_out] = tok;
        ++n_out;
        break;
    }
    __syncthreads();
    pdl_launch_dependents();
    if (threadIdx.x != 0) return;

    n_emitted[s] = n_out;
    // A non-finite row leaves last_token as it was (a valid id): the round's draft step embeds it before the host
    // stops the lane, and -1 would index outside the embedding table.
    if (status != STATUS_NONFINITE) last_token[s] = n_out > 0 ? tokens_s[n_out - 1] : -1;
    const uint32_t tag = *(volatile const uint32_t*)tag_ptr;
    SampleOut* o = ring + (size_t)(tag % ring_depth) * gridDim.x + s;
    for (int j = 0; j < n_out; ++j) o->tokens[j] = tokens_s[j];
    o->n_tokens = n_out;
    o->status = status;
    o->n_accepted = status == STATUS_OK ? n_acc : 0;
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(&o->tag) = tag;
}
