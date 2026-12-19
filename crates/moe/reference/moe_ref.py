#!/usr/bin/env python3
"""Reference MoE routing and expert outputs for the Rust tests.

Computes, in NumPy and float64, the outputs of one sparse MoE block of the
target model (router, routed experts and gated shared expert) from the
checkpoint's weights and config:

- router: ``gate`` (BF16 [NEXP, HID]) logits; softmax over NEXP experts
  (``scoring_func="softmax"``), top-TOPK, renormalised (``norm_topk_prob``);
  NEXP, TOPK, HID, INTER come from the checkpoint's config.json (reference_common/shapes.py);
- routed expert e: ``down(silu(gate(x)) * up(x))`` with NVFP4 weights
  dequantised as E2M1 code x E4M3 block scale (16 inputs) x weight_scale_2
  (low nibble = even element); activations stay BF16
  (W4A16), so ``input_scale`` is not used. A Qwen4 checkpoint (compressed-tensors) is read
  through reference_common/ckpt.py in the same ModelOpt convention (scale2 = 1 / weight_global_scale);
- shared expert: the same MLP on BF16 weights quantised to FP8 E4M3 with one
  FP32 scale per 128x128 block (scale = amax / 448, round to nearest even),
  the engine's format, times ``sigmoid(shared_expert_gate(x))``. Qwen4's shared expert is
  FP8 per output channel in the checkpoint: it is used as stored, FP8 value x row scale,
  not requantised (QWEN4-PENDING: matches PACK-PLAN 2b);

The SwiGLU output is rounded to BF16 before the down projection, as in the
kernel. Everything else is float64.

Cases per layer: "real" routes random hidden states through the real router;
"forced" uses top-k ids whose distinct-expert count per layer matches
FORCED_DISTINCT below (measured means, k=4 decode rounds), with random weights.

Usage: python moe_ref.py <checkpoint_dir> <out_fixture.bin>
Needs numpy and ml_dtypes.
"""

import struct
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reference_common"))
import ckpt as rc  # noqa: E402
import shapes as rs  # noqa: E402

# The shape-dependent values below are set by configure(S) from the checkpoint's config.json.
LAYERS = None  # layers sampled: first, a middle one that exists in both models, last
ROWS = [1, 2, 5, 10, 20, 32]
# Distinct routed experts per layer for the forced plans: rows 1..20 follow the
# measured means (N=1 k=0..4, N=2 k=4, N=4 k=4); 32 rows extrapolates.
FORCED_DISTINCT_BY_MODEL = {
    "qwen38": {1: 10, 2: 16, 5: 31, 10: 57, 20: 98, 32: 140},
    # QWEN4-ESTIMATE: no measured plans exist for Qwen4 (8 of 256 experts a token). Each value is
    # Qwen3.8's fraction of the most distinct experts possible (rows x TOPK: 1.0, 0.8, 0.62, 0.57,
    # 0.49, 0.44) applied to Qwen4's rows x 8, rounded. Each stays within [TOPK, min(NEXP, rows x TOPK)].
    "qwen4": {1: 8, 2: 13, 5: 25, 10: 46, 20: 78, 32: 112},
}
FORCED_DISTINCT = None
HID = INTER = NEXP = TOPK = None
SEED = 20261017
MAGIC = 0x31454F4D  # "MOE1"

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float64)

Ckpt = rc.Checkpoint  # the siblings (moe_prefill_ref, moe_row_ref) take their checkpoint reader from here


def configure(S):
    """Set the module's shape-dependent values from a reference_common.shapes.Shapes."""
    global LAYERS, FORCED_DISTINCT, HID, INTER, NEXP, TOPK
    HID, INTER, NEXP, TOPK = S.hidden, S.inter, S.nexp, S.topk
    # 0, 23 and the last layer (47 at Qwen3.8: unchanged there; 39 at Qwen4, which has no layer 47).
    LAYERS = [0, 23, S.layers - 1]
    FORCED_DISTINCT = FORCED_DISTINCT_BY_MODEL[S.model]
    for rows, d in FORCED_DISTINCT.items():
        assert TOPK <= d <= min(NEXP, rows * TOPK), (rows, d)


def bf16_round(a):
    return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16).astype(np.float64)


def dequant_nvfp4(ck, name):
    w, s, s2, _ = ck.nvfp4(name)  # w [N, K/2] u8; s [N, K/16] E4M3; s2 in ModelOpt convention
    s = s.astype(np.float64)  # [N, K/16]
    s2 = float(s2)
    codes = np.stack([w & 0x0F, w >> 4], axis=-1).reshape(w.shape[0], -1)  # low nibble first
    vals = E2M1[codes]
    return vals * np.repeat(s, 16, axis=1) * s2


def shared_weight(ck, name):
    """The shared expert's weight as float64: BF16 weights go through the engine's FP8 128x128
    block quantisation; Qwen4's FP8 per-channel weights are used as stored."""
    d = ck.dense(name)
    if d.is_bf16:
        return quant_fp8_block(d.w)  # d.w holds the BF16 values exactly, as the bf16 tensor did
    return d.dequant_f64()  # QWEN4-PENDING: matches PACK-PLAN 2b


def quant_fp8_block(w):
    """BF16 [N, K] -> float64 dequantised FP8 E4M3 with 128x128 FP32 scales."""
    w = np.asarray(w, np.float32)
    n, k = w.shape
    blocks = w.reshape(n // 128, 128, k // 128, 128)
    amax = np.abs(blocks).max(axis=(1, 3)).astype(np.float32)
    scale = np.where(amax > 0, amax / np.float32(448.0), np.float32(1.0)).astype(np.float32)
    q = np.clip(blocks / scale[:, None, :, None], -448.0, 448.0).astype(np.float32)
    q = q.astype(ml_dtypes.float8_e4m3fn).astype(np.float64)
    return (q * scale.astype(np.float64)[:, None, :, None]).reshape(n, k)


def silu(v):
    return v / (1.0 + np.exp(-v))


def mlp(wg, wu, wd, x):
    """x [R, HID] float64 -> [R, HID]; SwiGLU output rounded to BF16."""
    h = bf16_round(silu(x @ wg.T) * (x @ wu.T))
    return h @ wd.T


def route(wr, wsg, x):
    logits = x @ wr.T  # [R, NEXP]
    m = logits.max(axis=1, keepdims=True)
    p = np.exp(logits - m)
    p /= p.sum(axis=1, keepdims=True)
    # descending probability, ties to the lower id
    order = np.lexsort((np.arange(NEXP)[None, :].repeat(len(x), 0), -p), axis=1)[:, :TOPK]
    pk = np.take_along_axis(p, order, axis=1)
    w = pk / pk.sum(axis=1, keepdims=True)
    sw = 1.0 / (1.0 + np.exp(-(x @ wsg)))
    return logits, order.astype(np.int32), w, sw


def forced_ids(rng, rows, distinct):
    pool = rng.choice(NEXP, size=distinct, replace=False)
    ids = np.zeros((rows, TOPK), np.int32)
    # Spread the pool over the rows so every pool expert is used, then fill.
    order = rng.permutation(distinct)
    for r in range(rows):
        chosen = list(dict.fromkeys(pool[order[(r * TOPK + np.arange(TOPK)) % distinct]]))
        rest = [e for e in rng.permutation(pool) if e not in chosen]
        chosen += rest[: TOPK - len(chosen)]
        ids[r] = chosen
    assert len(np.unique(ids)) == distinct, (rows, distinct, len(np.unique(ids)))
    return ids


def main():
    configure(rs.init(sys.argv[1]))
    ck = Ckpt(sys.argv[1])
    out_path = Path(sys.argv[2])
    rng = np.random.default_rng(SEED)
    cases = []
    for layer in LAYERS:
        pre = f"model.language_model.layers.{layer}.mlp."
        wr = ck.tensor(pre + "gate.weight").astype(np.float64)
        wsg = ck.tensor(pre + "shared_expert_gate.weight").astype(np.float64)[0]
        layer_cases = []
        for kind in ("real", "forced"):
            for rows in ROWS:
                x = bf16_round(rng.standard_normal((rows, HID)))
                logits, ids, w, sw = route(wr, wsg, x)
                if kind == "forced":
                    ids = forced_ids(rng, rows, FORCED_DISTINCT[rows])
                    w = rng.uniform(0.02, 1.0, (rows, TOPK))
                    w = -np.sort(-w, axis=1)
                    w = (w / w.sum(axis=1, keepdims=True)).astype(np.float32).astype(np.float64)
                    sw = rng.uniform(0.05, 0.95, rows).astype(np.float32).astype(np.float64)
                layer_cases.append(dict(layer=layer, kind=kind, rows=rows, x=x, ids=ids, w=w, sw=sw,
                                        logits=np.concatenate([logits, (x @ wsg)[:, None]], axis=1),
                                        out=np.zeros((rows, HID))))
        # Routed experts, each dequantised once.
        need = sorted({int(e) for c in layer_cases for e in c["ids"].ravel()})
        for e in need:
            ep = f"{pre}experts.{e}."
            wg, wu, wd = (dequant_nvfp4(ck, ep + p) for p in ("gate_proj", "up_proj", "down_proj"))
            for c in layer_cases:
                rr, kk = np.nonzero(c["ids"] == e)
                if len(rr):
                    y = mlp(wg, wu, wd, c["x"][rr])
                    # Accumulate in rank order per row, like the kernel's final sum.
                    for i, (r, k) in enumerate(zip(rr, kk)):
                        c.setdefault("parts", {})[(r, k)] = y[i]
        sg, su, sd = (shared_weight(ck, f"{pre}shared_expert.{p}.weight") for p in ("gate_proj", "up_proj", "down_proj"))
        for c in layer_cases:
            ys = mlp(sg, su, sd, c["x"])
            for r in range(c["rows"]):
                acc = np.zeros(HID)
                for k in range(TOPK):
                    acc += c["w"][r, k] * c["parts"][(r, k)]
                c["out"][r] = acc + c["sw"][r] * ys[r]
            del c["parts"]
        cases += layer_cases
        print(f"layer {layer}: {len(need)} experts", file=sys.stderr)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", MAGIC, len(cases)))
        for c in cases:
            rows = c["rows"]
            f.write(struct.pack("<III", c["layer"], 0 if c["kind"] == "real" else 1, rows))
            f.write(c["x"].astype(np.float32).astype(ml_dtypes.bfloat16).view(np.uint16).tobytes())
            f.write(c["ids"].astype("<i4").tobytes())
            f.write(c["w"].astype("<f4").tobytes())
            f.write(c["sw"].astype("<f4").tobytes())
            f.write(c["logits"].astype("<f4").tobytes())
            f.write(c["out"].astype("<f4").tobytes())
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes, {len(cases)} cases)", file=sys.stderr)


if __name__ == "__main__":
    main()
