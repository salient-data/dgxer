// AttendSmem and attend() of qsa.cu with 16-bit block ids, for builds whose MAX_CTX is at most 262144 (qsa.cu,
// DGX_QSA_U16_IDS, says why both exist). Included by qsa.cu inside namespace qsa, once. Everything below this comment is
// v1.6's code, copied without a change: the union's bitmap has its own words after the u16 selections.
static_assert(dgx_shape::MAX_CTX / CR <= 65536, "selected blocks are u16 ids");
constexpr int MAP_WORDS = dgx_shape::MAX_CTX / CR / 32;  // block bitmap: MAX_CTX (262144) tokens of context

template <typename KV> struct AttendSmem {
    static constexpr int BATCH = sizeof(KV) == 1 ? 192 : 96;  // union blocks staged per batch
    static constexpr int ROWB = 2 * HD * (int)sizeof(KV) + 16;  // K | V of one token, padded
    static constexpr int STAGES = sizeof(KV) == 1 ? 3 : 2;
    static constexpr int STAGE = CHUNK * ROWB;
    static constexpr int RING = 0;
    static constexpr int P = RING + STAGES * STAGE;            // 16-bit [LMT * 16][P_STRIDE]
    static constexpr int ALPHA = P + LMT * 16 * P_STRIDE * 2;   // f32 [LMT * 16]
    static constexpr int SEL = ALPHA + LMT * 16 * 4;            // u16 [ATT_ROWS][TOPK] selections (blocks < 65536)
    static constexpr int MAP = SEL + ATT_ROWS * TOPK * 2;       // u32 [MAP_WORDS] union bitmap
    static constexpr int UBLK = MAP + MAP_WORDS * 4;            // i32 [BATCH] union blocks of this batch
    static constexpr int OFF = UBLK + BATCH * 4;                // i64 [BATCH * CR] token offsets
    static constexpr int TMASK = OFF + BATCH * CR * 8;          // u16 [BATCH * CR] row masks, chunk order
    static constexpr int TM = TMASK + BATCH * CR * 2;           // u16 [BATCH * CR] row masks, block order
    static constexpr int KEY = TM + BATCH * CR * 2;             // u32 [BATCH] sort keys (row mask, block)
    static constexpr int ORDER = KEY + BATCH * 4;               // i32 [BATCH] block of each sorted position
    static constexpr int CMASK = ORDER + BATCH * 4;             // u32 [BATCH * CR / CHUNK] rows present per chunk
    static constexpr int PAGE_ = CMASK + BATCH * CR / CHUNK * 4; // i32 [BATCH] physical page of each block
    static constexpr int ROWS = PAGE_ + BATCH * 4;             // i32 [3][ATT_ROWS] per-row constants
    static constexpr int WARP = ROWS + 3 * ATT_ROWS * 4;        // i32 [33] scan scratch
    static constexpr int BYTES = WARP + 33 * 4 + 12;
    static_assert(QROWS * HD * 2 <= ALPHA, "Q staging aliases the ring and P");
};

// PIECES: descriptors per sequence (1, or 2 or 4 after fwd_qsa_pieces).
// GS (the *_gs entry points): grid (NSPLIT, 2, G) with any 1 <= G <= nz, and nz (= MG x descriptors)
// passed: CTA z runs z, z + G, ... < nz in turn (grid-stride), so the speculative round's few-row forwards stop
// launching 48 CTAs per configured lane. Without GS: z = blockIdx.z once, as before.
template <typename KV, int PIECES, bool GS = false>
__device__ void attend(const __nv_bfloat16* q, const __nv_bfloat16* proj, int stride, const int4* seqs,
                       const int* table, int table_width, const KV* kv, const int* sel, const int* n_sel,
                       float k_scale, float v_scale, float* part, __nv_bfloat16* out, int nz = 0) {
    using L = AttendSmem<KV>;
    using M = Mma<KV>;
    constexpr int STAGES = L::STAGES;
    constexpr int VEC_PER_TOK = 2 * HD * (int)sizeof(KV) / 16;
    constexpr int VPT = CHUNK * VEC_PER_TOK / HD;  // 16-byte copies per thread per stage (blockDim = 256)
    extern __shared__ __align__(16) unsigned char smem[];
    uint16_t* s_p = reinterpret_cast<uint16_t*>(smem + L::P);
    float* s_alpha = reinterpret_cast<float*>(smem + L::ALPHA);
    uint16_t* s_sel = reinterpret_cast<uint16_t*>(smem + L::SEL);
    unsigned* s_map = reinterpret_cast<unsigned*>(smem + L::MAP);
    int* s_ublk = reinterpret_cast<int*>(smem + L::UBLK);
    long long* s_off = reinterpret_cast<long long*>(smem + L::OFF);
    uint16_t* s_tmask = reinterpret_cast<uint16_t*>(smem + L::TMASK);
    uint16_t* s_tm = reinterpret_cast<uint16_t*>(smem + L::TM);
    unsigned* s_key = reinterpret_cast<unsigned*>(smem + L::KEY);
    int* s_order = reinterpret_cast<int*>(smem + L::ORDER);
    unsigned* s_cmask = reinterpret_cast<unsigned*>(smem + L::CMASK);
    int* s_warp = reinterpret_cast<int*>(smem + L::WARP);
    int* s_rows = reinterpret_cast<int*>(smem + L::ROWS);
    int* s_page = reinterpret_cast<int*>(smem + L::PAGE_);

    const int split = blockIdx.x, kvh = blockIdx.y, z0 = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c2 = (lane & 3) * 2;  // mma fragment row and column pair
    QSA_STAMP(0);
    // Everything a kernel of the same graph may write is read after the PDL wait:
    // the descriptors (the speculative round writes them on the device), q
    // (qsa_prep) and sel / n_sel (qsa_select_topk).
    pdl_wait();
    pdl_launch_dependents();
    auto one = [&](const int zz) {
    const int piece = zz / MG, seq = piece / PIECES, mg = zz % MG;
    const int4 sd = ld_desc(seqs + piece);
    const int R = min(sd.y, ATT_ROWS), pos0 = sd.z, row0 = sd.x;
    const int QR = R * GROUP, mtiles = (QR + 15) / 16;
    const int lmt = mtiles > mg ? (mtiles - mg + MG - 1) / MG : 0;  // this CTA's m-tiles: mg + MG * j, j < lmt
    if (lmt == 0) return;
    const float scale = 0.0625f * k_scale * 1.4426950408889634f;  // 256^-0.5, K dequant, log2(e)
    // Stage this kv head's Q rows (12 consecutive heads per row) in the idle ring, coalesced.
    __nv_bfloat16* s_qst = reinterpret_cast<__nv_bfloat16*>(smem + L::RING);  // [QR][HD]
    for (int i = tid; i < QR * (HD / 8); i += blockDim.x) {
        const int qr = i / (HD / 8), c = i % (HD / 8);
        const size_t src = ((size_t)(row0 + qr / GROUP) * NQ + kvh * GROUP + qr % GROUP) * HD;
        cp_async16(s_qst + qr * HD + c * 8, reinterpret_cast<const uint4*>(q + src) + c, true);
    }
    cp_async_commit();

    // Per-row constants: selection count, open-group block and its token count.
    int* nsel_r = s_rows;
    int* tail_b = s_rows + ATT_ROWS;
    int* tail_n = s_rows + 2 * ATT_ROWS;
    if (tid < ATT_ROWS) {
        const int pos = pos0 + tid;
        nsel_r[tid] = tid < R ? n_sel[row0 + tid] : 0;
        tail_b[tid] = tid < R ? (pos + 1) / CR : -1;
        tail_n[tid] = tid < R ? (pos + 1) % CR : 0;
    }
    // Selections, 16 bytes per load, all of a thread's loads in flight together.
    {
        constexpr int PER = (ATT_ROWS * TOPK / 4 + 255) / 256;  // <= 5 loads per thread
        int4 v[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = tid + k * 256;
            if (i < R * (TOPK / 4)) v[k] = *reinterpret_cast<const int4*>(sel + (size_t)(row0 + i / (TOPK / 4)) * TOPK + (i % (TOPK / 4)) * 4);
        }
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = tid + k * 256;
            if (i < R * (TOPK / 4)) {
                uint16_t* d = s_sel + (i / (TOPK / 4)) * TOPK + (i % (TOPK / 4)) * 4;
                d[0] = (uint16_t)v[k].x;
                d[1] = (uint16_t)v[k].y;
                d[2] = (uint16_t)v[k].z;
                d[3] = (uint16_t)v[k].w;
            }
        }
    }
    const int last_block = (pos0 + R - 1) / CR;  // highest block any row touches
    const int words = last_block / 32 + 1;
    for (int i = tid; i < words; i += blockDim.x) s_map[i] = 0u;
    cp_async_wait<0>();
    __syncthreads();

    // Q fragments: warp w < lmt owns query rows 16 mt .. 16 mt + 15 of m-tile mt = mg + MG w
    // (row = qr / 12, head = qr % 12).
    const int my_mt = mg + MG * warp;
    uint32_t qa[16][4];
#pragma unroll
    for (int ks = 0; ks < 16; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int qr = my_mt * 16 + g + (r & 1) * 8;
            float2 f = make_float2(0.f, 0.f);
            if (warp < lmt && qr < QR)
                f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_qst + qr * HD + ks * 16 + c2 + (r >> 1) * 8));
            qa[ks][r] = M::pair(f.x, f.y);
        }

    QSA_STAMP(1);
    // Union of the rows' selections and open-group tail blocks, as a bitmap.
    for (int i = tid; i < R * TOPK; i += blockDim.x) {
        const int r = i / TOPK, j = i % TOPK;
        if (j < nsel_r[r]) {
            const int b = s_sel[i];
            atomicOr(&s_map[b >> 5], 1u << (b & 31));
        }
    }
    if (tid < R && tail_n[tid] > 0) atomicOr(&s_map[tail_b[tid] >> 5], 1u << (tail_b[tid] & 31));
    __syncthreads();
    // Thread tid owns words [w0, w1); ranks follow block order.
    const int wpt = (words + blockDim.x - 1) / blockDim.x;
    const int w0 = min(tid * wpt, words), w1 = min(w0 + wpt, words);
    int cnt = 0;
    for (int w = w0; w < w1; ++w) cnt += __popc(s_map[w]);
    int U;
    const int rank0 = cta_scan(cnt, s_warp, &U);
    const int u0 = split * U / NSPLIT, u1 = (split + 1) * U / NSPLIT;
    QSA_STAMP(2);

    // Online softmax state of rows g and g + 8 of this warp's m-tile, and the P V accumulators.
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};
    float acc[LMT][4][4];
#pragma unroll
    for (int mt = 0; mt < LMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.f;

    for (int ub = u0; ub < u1; ub += L::BATCH) {
        const int nu = min(L::BATCH, u1 - ub), n_tok = nu * CR;
        __syncthreads();  // the previous batch is done with the staging arrays and the ring
        {
            int r = rank0;
            for (int w = w0; w < w1; ++w) {
                unsigned bitsw = s_map[w];
                while (bitsw) {
                    const int bit = __ffs(bitsw) - 1;
                    bitsw &= bitsw - 1;
                    if (r >= ub && r < ub + nu) s_ublk[r - ub] = w * 32 + bit;
                    ++r;
                }
            }
        }
        __syncthreads();
        const int* tbl = table + (size_t)seq * table_width;
        // Row masks per token, then blocks sorted by (row mask, block), so a chunk
        // mostly holds blocks of the same rows and the other rows' tiles skip it.
        // (A) page of each block; (B) one thread per (block, row) pair tests the
        // row's selection; (C) token masks add the rows' open-group tails;
        // (D) rank sort, two threads per key; (E) token offsets in sorted order.
        for (int i = tid; i < nu; i += blockDim.x) {
            s_page[i] = tbl[s_ublk[i] / CK_PER_PAGE];
            s_key[i] = 0u;
        }
        __syncthreads();
        for (int p = tid; p < nu * R; p += blockDim.x) {
            const int i = p / R, r = p % R, b = s_ublk[i];
            if (b < tail_b[r]) {  // binary search the row's ascending selection
                const uint16_t* sr = s_sel + r * TOPK;
                int lo = 0, hi = nsel_r[r];
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (sr[mid] < b) lo = mid + 1; else hi = mid;
                }
                if (lo < nsel_r[r] && sr[lo] == b) atomicOr(&s_key[i], 1u << r);
            }
        }
        __syncthreads();
        for (int i = tid; i < nu; i += blockDim.x) {
            const int b = s_ublk[i];
            const unsigned sm = s_key[i];
            unsigned bm = 0;
#pragma unroll
            for (int o = 0; o < CR; ++o) {
                unsigned tm = sm;
                for (int r = 0; r < R; ++r) tm |= (unsigned)(b == tail_b[r] && o < tail_n[r]) << r;
                s_tm[i * CR + o] = (uint16_t)tm;
                bm |= tm;
            }
            s_key[i] = (bm << 16) | (unsigned)i;  // s_ublk is ascending, so i orders like the block
        }
        __syncthreads();
        for (int i0 = 0; i0 < nu; i0 += blockDim.x / 2) {  // uniform trip count: the shuffle needs every lane
            const int i = i0 + (tid >> 1), h = tid & 1;
            const unsigned key = i < nu ? s_key[i] : 0u;
            int rank = 0;
            if (i < nu)
                for (int j = h; j < nu; j += 2) rank += s_key[j] < key;
            rank += __shfl_xor_sync(0xffffffffu, rank, 1);
            if (i < nu && h == 0) s_order[rank] = i;
        }
        __syncthreads();
        for (int i = tid; i < n_tok; i += blockDim.x) {
            const int bi = s_order[i / CR], o = i % CR, tok = s_ublk[bi] * CR + o;
            s_tmask[i] = s_tm[bi * CR + o];
            s_off[i] = (((long long)s_page[bi] * NKV + kvh) * PAGE + tok % PAGE) * (2 * HD);
        }
        __syncthreads();
        for (int c = tid; c * CHUNK < n_tok; c += blockDim.x) {
            unsigned cm = 0;
            for (int t = c * CHUNK; t < min(n_tok, (c + 1) * CHUNK); ++t) cm |= s_tmask[t];
            s_cmask[c] = cm;
        }
        __syncthreads();

        auto issue = [&](int chunk) {
            if (chunk * CHUNK < n_tok) {
                unsigned char* st = smem + L::RING + (chunk % STAGES) * L::STAGE;
#pragma unroll
                for (int j = 0; j < VPT; ++j) {
                    const int v = tid + j * HD, t = v / VEC_PER_TOK, cv = v % VEC_PER_TOK;
                    const int slot = chunk * CHUNK + t;
                    // A token no row uses (s_tmask 0: the open block's slots past every row's tail) is zero-filled,
                    // not loaded. Its P is 0, but P x V is an mma, and 0 x a stale NaN/Inf in a reused page is NaN
                    // (the stale-tail case).
                    const bool ok = slot < n_tok && s_tmask[slot] != 0;
                    cp_async16(st + t * L::ROWB + cv * 16, reinterpret_cast<const uint4*>(kv + (ok ? s_off[slot] : 0)) + cv, ok);
                }
            }
            cp_async_commit();
        };
        const int n_chunks = (n_tok + CHUNK - 1) / CHUNK;
        QSA_STAMP(3);
#pragma unroll
        for (int c = 0; c < STAGES - 1; ++c) issue(c);

        for (int c = 0; c < n_chunks; ++c) {
            QSA_CLK(tw0);
            cp_async_wait<STAGES - 2>();
            QSA_ACC(6, tw0);
            __syncthreads();  // chunk c landed; every warp is done with chunk c - 1
            QSA_ACC(7, tw0);
            issue(c + STAGES - 1);
            QSA_CLK(tq0);
            const unsigned char* st = smem + L::RING + (c % STAGES) * L::STAGE;
            const unsigned cmask = s_cmask[c];
            // Rows of local m-tile j: query rows 16 (mg + MG j) .. + 15 cover rows qr / 12.
            auto active = [&](int j) {
                const int q0 = (mg + MG * j) * 16, r_lo = q0 / GROUP, r_hi = (q0 + 15) / GROUP;
                return (cmask >> r_lo) & ((2u << (r_hi - r_lo)) - 1u);
            };
            if (warp < lmt && active(warp)) {
                // S = Q K^T for this warp's 16 query rows and the chunk's 32 tokens.
                float sc[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
                // k-step outer, token tile inner: four independent accumulator chains in flight.
                const unsigned char* kr = st + g * L::ROWB;
#pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    const int dim = ks * 16 + c2;
                    uint32_t b0[4], b1[4];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        b0[nt] = M::load2(kr + nt * 8 * L::ROWB + dim * sizeof(KV));
                        b1[nt] = M::load2(kr + nt * 8 * L::ROWB + (dim + 8) * sizeof(KV));
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) M::mma(sc[nt], qa[ks], b0[nt], b1[nt]);
                }
                // Masked online softmax over rows g (h2 = 0) and g + 8 (h2 = 1).
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const int lr = warp * 16 + g + h2 * 8;  // local row in s_p / s_alpha
                    const int qr = my_mt * 16 + g + h2 * 8;
                    const int r = qr / GROUP;
                    float v[8];
                    float mx = -INFINITY;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int slot = c * CHUNK + nt * 8 + c2 + e;
                            const bool ok = qr < QR && slot < n_tok && ((s_tmask[slot] >> r) & 1);
                            v[nt * 2 + e] = ok ? sc[nt][h2 * 2 + e] * scale : -INFINITY;
                            mx = fmaxf(mx, v[nt * 2 + e]);
                        }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const float m_new = fmaxf(m_run[h2], mx);
                    const float alpha = m_new == -INFINITY ? 1.f : exp2f(m_run[h2] - m_new);
                    float sum = 0.f;
                    uint16_t* pr = s_p + lr * P_STRIDE;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float p0 = v[nt * 2] == -INFINITY ? 0.f : exp2f(v[nt * 2] - m_new);
                        const float p1 = v[nt * 2 + 1] == -INFINITY ? 0.f : exp2f(v[nt * 2 + 1] - m_new);
                        sum += p0 + p1;
                        *reinterpret_cast<uint32_t*>(pr + nt * 8 + c2) = M::pair(p0, p1);
                    }
                    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                    m_run[h2] = m_new;
                    l_run[h2] = l_run[h2] * alpha + sum;
                    if ((lane & 3) == 0) s_alpha[lr] = alpha;
                }
            }
            QSA_ACC(8, tq0);
            __syncthreads();
            QSA_ACC(9, tq0);
            QSA_CLK(tp0);
            // O = alpha O + P V: warp w owns head dims 32w .. 32w + 31 for every query row.
#pragma unroll
            for (int mt = 0; mt < LMT; ++mt) {
                if (mt < lmt && active(mt)) {
                    const float a_lo = s_alpha[mt * 16 + g], a_hi = s_alpha[mt * 16 + g + 8];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        acc[mt][nt][0] *= a_lo;
                        acc[mt][nt][1] *= a_lo;
                        acc[mt][nt][2] *= a_hi;
                        acc[mt][nt][3] *= a_hi;
                    }
                }
            }
#pragma unroll
            for (int kt = 0; kt < CHUNK / 16; ++kt) {
                const int t = kt * 16 + c2;
                uint32_t vb[4][2];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dim = HD + warp * 32 + nt * 8 + g;
                    const unsigned char* v0 = st + t * L::ROWB + dim * sizeof(KV);
                    vb[nt][0] = M::gather2(v0, v0 + L::ROWB);
                    vb[nt][1] = M::gather2(v0 + 8 * L::ROWB, v0 + 9 * L::ROWB);
                }
#pragma unroll
                for (int mt = 0; mt < LMT; ++mt) {
                    if (mt < lmt && active(mt)) {
                        const uint16_t* p0 = s_p + (mt * 16 + g) * P_STRIDE + t;
                        const uint16_t* p8 = p0 + 8 * P_STRIDE;
                        const uint32_t pa[4] = {*reinterpret_cast<const uint32_t*>(p0), *reinterpret_cast<const uint32_t*>(p8),
                                                *reinterpret_cast<const uint32_t*>(p0 + 8), *reinterpret_cast<const uint32_t*>(p8 + 8)};
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) M::mma(acc[mt][nt], pa, vb[nt][0], vb[nt][1]);
                    }
                }
            }
            QSA_ACC(10, tp0);
        }
        cp_async_wait<0>();
    }
    QSA_STAMP(4);

    // Partial results: part[piece][kvh][split][qr] = {O / l as 256 f16, m, l}.
    float* s_lrow = s_alpha;  // l of each local query row, from the QK warps
    __syncthreads();
    if (warp < lmt && (lane & 3) == 0) {
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) s_lrow[warp * 16 + g + h2 * 8] = l_run[h2];
    }
    __syncthreads();
    float* pp = part + (((size_t)piece * NKV + kvh) * NSPLIT + split) * QROWS * PART_ROW;
#pragma unroll
    for (int mt = 0; mt < LMT; ++mt) {
        if (mt < lmt) {
            const float l_lo = s_lrow[mt * 16 + g], l_hi = s_lrow[mt * 16 + g + 8];
            const float i_lo = l_lo > 0.f ? 1.f / l_lo : 0.f, i_hi = l_hi > 0.f ? 1.f / l_hi : 0.f;
            const int r_lo = (mg + MG * mt) * 16 + g, r_hi = r_lo + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dim = warp * 32 + nt * 8 + c2;
                if (r_lo < QR)
                    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(pp + r_lo * PART_ROW) + dim) =
                        __floats2half2_rn(acc[mt][nt][0] * i_lo, acc[mt][nt][1] * i_lo);
                if (r_hi < QR)
                    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(pp + r_hi * PART_ROW) + dim) =
                        __floats2half2_rn(acc[mt][nt][2] * i_hi, acc[mt][nt][3] * i_hi);
            }
        }
    }
    if (warp < lmt && (lane & 3) == 0) {
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
            const int qr = my_mt * 16 + g + h2 * 8;
            if (qr < QR) {
                pp[qr * PART_ROW + HD / 2] = m_run[h2];
                pp[qr * PART_ROW + HD / 2 + 1] = l_run[h2];
            }
        }
    }
    QSA_STAMP(5);
    };
    if constexpr (GS && sizeof(KV) == 2) {
        // The BF16 KV path strides over all nz descriptors without gs_live's list (one() returns at once for an
        // idle one). gs_live's static shared arrays on top of AttendSmem<bf16>::BYTES exceed the per-block opt-in
        // limit on Qwen3.8. BF16 KV is not a serving path; the FP8 instantiation below is unchanged.
        for (int k = z0; k < nz; k += gridDim.z) {
            one(k);
            __syncthreads();
        }
    } else if constexpr (GS) {
        // Only the live descriptors (lmt > 0 in one()), listed in parallel; above GS_CAP live, all nz.
        int n_live;
        const int* list = gs_live(nz, [&](const int zz) {
            const int4 sd = ld_desc(seqs + zz / MG);
            const int QR = min(sd.y, ATT_ROWS) * GROUP;
            return (QR + 15) / 16 > zz % MG;
        }, n_live);
        const bool listed = n_live <= GS_CAP;
        const int n_iter = listed ? n_live : nz;
        for (int k = z0; k < n_iter; k += gridDim.z) {
            one(listed ? list[k] : k);
            // The next descriptor's staging overwrites shared memory this one may still be reading.
            __syncthreads();
        }
    } else {
        one(z0);
    }
}
