#!/usr/bin/env python3
"""Reference results of the sampling kernels (kernels/sample.cu) for the Rust tests.

A NumPy model of ``sample_prep`` + ``sample_accept``: the sampling filters
(logits / temperature, then min_p, top_k and top_p, in that order) and the
speculative rejection sampler (accept a draft x
when ``p(x) / q(x) >= u``, otherwise draw from ``max(0, p - q)``), with the
kernels' keyed Philox4x32-10 noise so that results match token for token.

Batches cover greedy and sampled rows, the candidate and full-logits paths,
grammar masks (including one that rejects every candidate), the three draft
distribution forms, and a batch without full logits that must report
STATUS_NEED_FULL.

Usage: python sample_ref.py <out_fixture.bin>
"""

import struct
import sys

import numpy as np

F32 = np.float32
U64 = np.uint64
V = 4096          # test vocabulary
NC = 64           # lm_head candidates per row
MAX_OUT = 16
MODE_GREEDY, MODE_LIST, MODE_FULL = 0, 1, 2
OK, NEED_FULL, NO_TOKEN = 0, 1, 2


# --- keyed noise ----------------------------------------------------------------


def philox(c0, c1, c2, c3, k0, k1):
    """Philox4x32-10 (Random123), vectorised over the counter arrays."""
    m32 = U64(0xFFFFFFFF)
    c = [np.asarray(v, dtype=U64) & m32 for v in (c0, c1, c2, c3)]
    k0, k1 = U64(k0), U64(k1)
    for _ in range(10):
        p0 = U64(0xD2511F53) * c[0]
        p1 = U64(0xCD9E8D57) * c[2]
        hi0, lo0 = p0 >> U64(32), p0 & m32
        hi1, lo1 = p1 >> U64(32), p1 & m32
        c = [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0]
        k0 = (k0 + U64(0x9E3779B9)) & m32
        k1 = (k1 + U64(0xBB67AE85)) & m32
    return c


def uniform(seed, pos, token, stream):
    """Token x uses word x % 4 of the Philox block at counter (pos, x / 4, stream, 0)."""
    token = np.asarray(token, dtype=np.int64)
    r = philox(pos, token >> 2, stream, 0, seed & 0xFFFFFFFF, seed >> 32)
    w = np.choose(token & 3, [np.broadcast_to(x, token.shape) for x in r])
    return ((w >> U64(8)).astype(F32) + F32(0.5)) * F32(1.0 / 16777216.0)


def exp_noise(seed, pos, tokens):
    return -np.log(uniform(seed, pos, np.asarray(tokens, dtype=np.int64), 1))


def fkey(f):
    b = np.asarray(f, dtype=F32).view(np.uint32).astype(np.uint64)
    return np.where(b & 0x80000000, (~b) & 0xFFFFFFFF, b | 0x80000000)


# --- sample_prep ----------------------------------------------------------------


def prep_row(seq, cand_l, cand_id, full, allowed):
    """Returns a dict describing p, as SampleRow."""
    greedy = not (seq["temperature"] > 0)
    temp = F32(1.0) if greedy else F32(seq["temperature"])
    ok = (cand_id >= 0) & allowed[np.maximum(cand_id, 0)]
    ids = cand_id[ok]
    ls = (cand_l[ok] / temp).astype(F32)
    order = np.lexsort((ids, -ls))  # descending l, then ascending id
    ids, ls = ids[order], ls[order]
    n_allowed = ids.size
    top_k, top_p, min_p = seq["top_k"], F32(seq["top_p"]), F32(seq["min_p"])
    if n_allowed > 0 and (greedy or 1 <= top_k <= n_allowed):
        if greedy:
            return dict(mode=MODE_GREEDY, status=OK, argmax=int(ids[0]))
        k = min(n_allowed, top_k)
        m = ls[0]
        if min_p > 0:
            floor_l = F32(m + np.log(min_p))
            j = 1
            while j < k and ls[j] >= floor_l:
                j += 1
            k = j
        e = np.exp((ls[:k] - m).astype(F32)).astype(F32)
        z = F32(0)
        for v in e:
            z = F32(z + v)
        if top_p < 1:
            limit = F32(top_p * z)
            cum, j = F32(0), 0
            while j < k and cum < limit:
                cum = F32(cum + e[j])
                j += 1
            k = j
            z = F32(0)
            for v in e[:k]:
                z = F32(z + v)
        return dict(mode=MODE_LIST, status=OK, argmax=int(ids[0]), ids=ids[:k], p=(e[:k] / z).astype(F32))

    if full is None:
        return dict(mode=MODE_GREEDY, status=NEED_FULL, argmax=-1)
    if not allowed.any():
        return dict(mode=MODE_GREEDY, status=NO_TOKEN, argmax=-1)
    l = (full / temp).astype(F32)
    la = np.where(allowed, l, -np.inf).astype(F32)
    argmax = int(np.argmax(la))  # first index of the max = smallest id
    if greedy:
        return dict(mode=MODE_GREEDY, status=OK, argmax=argmax)
    m = la[argmax]
    keys = np.where(allowed, fkey(l), 0).astype(np.int64)
    cmin_key = int(fkey((cand_l / temp).astype(F32)).min()) if cand_l.size else 0xFFFFFFFF
    thr = 0
    if min_p > 0:
        thr = int(fkey(F32(m + np.log(min_p))))
    if 0 < top_k < V:
        live = np.sort(keys[allowed & (keys >= thr)])[::-1]
        if live.size >= top_k:  # radix select: key of the top_k-th largest
            thr = max(thr, int(live[top_k - 1]))
    if top_p < 1:
        e = np.exp((l - m).astype(F32)).astype(F32)
        fxm = np.floor(e.astype(np.float64) * 2.0**24).astype(np.uint64)  # e * 2^24 is exact in f32
        live = allowed & (keys >= thr)
        limit = int(np.float64(top_p) * np.float64(int(fxm[live].sum())))
        kstar = 0
        cum = 0
        for i in range(n_allowed):  # the candidates first
            k = int(fkey(ls[i]))
            if k < thr:
                break
            cum += int(np.floor(np.float64(np.exp(F32(ls[i] - m))) * 2.0**24))
            if cum >= limit:
                kstar = k
                break
        if kstar > cmin_key:
            thr = max(thr, kstar)
        else:  # radix select: the largest key k with mass(key >= k) >= limit
            uk = np.unique(keys[live])[::-1]
            mass = np.array([int(fxm[live & (keys == k)].sum()) for k in uk], dtype=object)
            c = np.cumsum(mass)
            hit = [i for i in range(len(uk)) if c[i] >= limit]
            if hit:
                thr = max(thr, int(uk[hit[0]]))
    if thr > cmin_key:  # the kept set lies inside the candidates
        n = int(np.sum(fkey(ls) >= thr))
        e = np.exp((ls[:n] - m).astype(F32)).astype(F32)
        z = F32(0)
        for v in e:
            z = F32(z + v)
        return dict(mode=MODE_LIST, status=OK, argmax=int(ids[0]), ids=ids[:n], p=(e / z).astype(F32))
    kept = allowed & (keys >= thr)
    z = F32(np.exp((l[kept] - m).astype(F32)).astype(np.float64).sum())
    return dict(mode=MODE_FULL, status=OK, argmax=argmax, temp=temp, m=m, thr=thr, inv_z=F32(F32(1) / z),
                l=l, kept=kept)


def row_prob(d, x):
    if d["mode"] == MODE_LIST:
        hit = np.nonzero(d["ids"] == x)[0]
        return d["p"][hit[0]] if hit.size else F32(0)
    if d["mode"] == MODE_FULL:
        return F32(np.exp(F32(d["l"][x] - d["m"])) * d["inv_z"]) if d["kept"][x] else F32(0)
    return F32(1) if x == d["argmax"] else F32(0)


def row_probs_full(d):
    p = np.exp((d["l"] - d["m"]).astype(F32)).astype(F32) * d["inv_z"]
    return np.where(d["kept"], p, 0).astype(F32)


# --- sample_accept --------------------------------------------------------------


def accept_seq(seq, rows, draft_tok, qprob):
    """qprob(row, x) -> q; qvec(row) -> q over the vocabulary."""
    out, n_acc = [], 0
    for i in range(seq["n_draft"] + 1):
        row = seq["row_start"] + i
        d = rows[row]
        if d["status"] != OK:
            return [], d["status"], 0
        pos = seq["pos0"] + i
        bonus = i == seq["n_draft"]
        if not bonus:
            x = int(draft_tok[row])
            if d["mode"] == MODE_GREEDY:
                acc = x == d["argmax"]
            else:
                pq = qprob(row, x)
                acc = pq > 0 and F32(row_prob(d, x) / pq) >= uniform(seq["seed"], pos, 0, 0)
            if acc:
                out.append(x)
                n_acc += 1
                continue
        if d["mode"] == MODE_GREEDY:
            out.append(d["argmax"])
            break
        if d["mode"] == MODE_LIST:
            ids, p = d["ids"], d["p"]
        else:
            ids = np.arange(V)
            p = row_probs_full(d)
        q = np.zeros_like(p) if bonus else np.array([qprob(row, int(x)) for x in ids], dtype=F32)
        r = np.maximum((p - q).astype(F32), F32(0)) if not bonus else p
        live = r > 0
        if not live.any():
            out.append(d["argmax"])
            break
        score = (r[live] / exp_noise(seq["seed"], pos, ids[live])).astype(F32)
        ids_live = ids[live]
        best = np.lexsort((ids_live, -score))[0]
        out.append(int(ids_live[best]))
        break
    return out, OK, n_acc


# --- test batches -----------------------------------------------------------------


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def make_batch(rng, name, n_seqs, q_mode, use_mask, with_full, params):
    seqs, row_start = [], 0
    for s in range(n_seqs):
        t, k, p, mp = params[s % len(params)]
        nd = int(rng.integers(0, 8))
        seqs.append(dict(row_start=row_start, n_draft=nd, pos0=int(rng.integers(0, 1 << 20)), temperature=t,
                         top_k=k, top_p=p, min_p=mp, seed=int(rng.integers(0, 1 << 63)) | (s << 40)))
        row_start += nd + 1
    R = row_start
    row_seq = np.concatenate([[s] * (q["n_draft"] + 1) for s, q in enumerate(seqs)]).astype(np.uint32)

    # Peaked logits: a few strong tokens over a heavy tail.
    full = (rng.standard_normal((R, V)) * 2.0).astype(F32)
    full[np.arange(R)[:, None], rng.integers(0, V, (R, 2))] += F32(9.0)
    cand_id = np.argsort(-full, axis=1, kind="stable")[:, :NC].astype(np.int32)
    for r in range(R):  # the lm_head's candidates come unsorted
        rng.shuffle(cand_id[r])
    cand_l = np.take_along_axis(full, cand_id, axis=1).astype(F32)

    words = (V + 31) // 32
    mask_bits = np.ones((R, V), bool)
    if use_mask:
        for r in range(R):
            mode = r % 4
            if mode == 1:
                mask_bits[r] = rng.random(V) < 0.5
            elif mode == 2:  # rejects every candidate: needs the full path
                mask_bits[r, cand_id[r]] = False
            elif mode == 3:
                mask_bits[r] = False
                mask_bits[r, rng.integers(0, V, 40)] = True
    weights = np.uint64(1) << np.arange(32, dtype=np.uint64)
    mask = (mask_bits.reshape(R, words, 32).astype(np.uint64) * weights).sum(axis=-1).astype(np.uint32)

    # Draft distributions: the target logits plus noise, then the draft token.
    draft_logits = (full + rng.standard_normal((R, V)).astype(F32) * 0.4).astype(F32)
    draft_tok = np.zeros(R, np.int32)
    q_k = 32
    q_ids = np.full((R, q_k), -1, np.int32)
    q_p = np.zeros((R, q_k), F32)
    d_vocab = np.sort(rng.choice(V, 3000, replace=False)).astype(np.int32)
    t2d = np.full(V, -1, np.int32)
    t2d[d_vocab] = np.arange(d_vocab.size)
    q_dense = np.zeros((R, d_vocab.size), F32)
    for r in range(R):
        if q_mode == 1:
            top = np.argsort(-draft_logits[r], kind="stable")[:q_k - 4]
            pr = softmax(draft_logits[r, top].astype(np.float64)).astype(F32)
            q_ids[r, : top.size], q_p[r, : top.size] = top, pr
            draft_tok[r] = rng.choice(top, p=pr / pr.sum())
        elif q_mode == 2:
            pr = softmax(draft_logits[r, d_vocab].astype(np.float64)).astype(F32)
            q_dense[r] = pr
            draft_tok[r] = d_vocab[rng.choice(d_vocab.size, p=pr / pr.sum())]
        else:
            draft_tok[r] = int(np.argmax(draft_logits[r])) if rng.random() < 0.8 else int(rng.integers(0, V))

    def qprob(row, x):
        if q_mode == 1:
            hit = np.nonzero(q_ids[row] == x)[0]
            return q_p[row, hit[0]] if hit.size else F32(0)
        if q_mode == 2:
            return q_dense[row, t2d[x]] if t2d[x] >= 0 else F32(0)
        return F32(1) if x == draft_tok[row] else F32(0)

    rows = [
        prep_row(seqs[row_seq[r]], cand_l[r], cand_id[r], full[r] if with_full else None, mask_bits[r])
        for r in range(R)
    ]
    n_emitted = np.zeros(n_seqs, np.uint32)
    tokens = np.full((n_seqs, MAX_OUT), -1, np.int32)
    status = np.zeros(n_seqs, np.int32)
    n_accepted = np.zeros(n_seqs, np.uint32)
    for s, sq in enumerate(seqs):
        out, st, na = accept_seq(sq, rows, draft_tok, qprob)
        n_emitted[s], status[s], n_accepted[s] = len(out), st, na
        tokens[s, : len(out)] = out
    modes = np.bincount([d["mode"] for d in rows], minlength=3)
    print(f"{name}: {n_seqs} seqs, {R} rows; row modes greedy/list/full {modes.tolist()}; "
          f"mean accepted {n_accepted.mean():.2f} of {np.mean([q['n_draft'] for q in seqs]):.2f}; "
          f"status counts {np.bincount(status, minlength=3).tolist()}")

    arrays = {
        "row_start": np.array([q["row_start"] for q in seqs], np.uint32),
        "n_draft": np.array([q["n_draft"] for q in seqs], np.uint32),
        "pos0": np.array([q["pos0"] for q in seqs], np.uint32),
        "temperature": np.array([q["temperature"] for q in seqs], F32),
        "top_k": np.array([q["top_k"] for q in seqs], np.int32),
        "top_p": np.array([q["top_p"] for q in seqs], F32),
        "min_p": np.array([q["min_p"] for q in seqs], F32),
        "seed": np.array([q["seed"] for q in seqs], np.uint64),
        "row_seq": row_seq,
        "cand_logit": cand_l,
        "cand_id": cand_id,
        "full": full if with_full else np.zeros(0, F32),
        "draft_tok": draft_tok,
        "q_ids": q_ids,
        "q_p": q_p,
        "q_dense": q_dense if q_mode == 2 else np.zeros(0, F32),
        "t2d": t2d,
        "want_n_emitted": n_emitted,
        "want_tokens": tokens,
        "want_status": status,
        "want_n_accepted": n_accepted,
        "row_mode": np.array([d["mode"] for d in rows], np.int32),
        "row_argmax": np.array([d["argmax"] for d in rows], np.int32),
    }
    if use_mask:
        arrays["mask"] = mask
    meta = dict(q_mode=q_mode, q_k=q_k, with_full=int(with_full), use_mask=int(use_mask), q_vocab=int(d_vocab.size))
    return name, meta, arrays


def main():
    out = sys.argv[1]
    rng = np.random.default_rng(20261017)
    # (temperature, top_k, top_p, min_p)
    mixed = [
        (0.0, 0, 1.0, 0.0),        # greedy
        (0.6, 20, 0.95, 0.0),      # Qwen's recommended sampling: candidate path
        (1.0, 64, 1.0, 0.0),       # top_k = NC: candidate path
        (0.8, 50, 0.9, 0.05),      # all three filters on candidates
        (0.7, 0, 0.8, 0.0),        # top_p only: full path
        (1.0, 0, 1.0, 0.0),        # plain temperature: full path
        (1.2, 200, 0.95, 0.02),    # top_k above NC: full path
    ]
    batches = [
        make_batch(rng, "sparse_q", 48, 1, False, True, mixed),
        make_batch(rng, "onehot_q_masked", 48, 0, True, True, mixed),
        make_batch(rng, "dense_q", 32, 2, False, True, mixed),
        make_batch(rng, "no_full", 24, 1, True, False, mixed),
    ]
    codes = {np.dtype(np.uint8): 0, np.dtype(np.uint32): 2, np.dtype(np.int32): 5, np.dtype(F32): 4,
             np.dtype(np.uint64): 6}
    with open(out, "wb") as f:
        f.write(b"SMPREF01")
        f.write(struct.pack("<I", len(batches)))
        for name, meta, arrays in batches:
            nb = name.encode()
            f.write(struct.pack("<H", len(nb)) + nb)
            f.write(struct.pack("<iiiii", meta["q_mode"], meta["q_k"], meta["with_full"], meta["use_mask"],
                                meta["q_vocab"]))
            f.write(struct.pack("<I", len(arrays)))
            for n, a in arrays.items():
                a = np.ascontiguousarray(a)
                nb = n.encode()
                f.write(struct.pack("<H", len(nb)) + nb)
                f.write(struct.pack("<BB", codes[a.dtype], a.ndim) + struct.pack(f"<{a.ndim}I", *a.shape))
                f.write(a.tobytes())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
