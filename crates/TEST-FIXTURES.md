# Test fixtures

The reference tests compare dgxer's kernels with independent NumPy references. Most references read real
checkpoint weights. The fixture files (`crates/*/tests/data/*.bin`) are therefore **not distributed** with dgxer;
you generate them yourself, from your own copy of the checkpoint.

- **Checkpoint.** `nvidia/Qwen3.8-Flash-Next-NVFP4`, revision `fc694b54fb0174e0913e6adf86691ef85a4ead47`. Obtain it
  separately and use it under its own terms (the NVIDIA Open Model License and the Qwen base-model license).
- **Without fixtures.** A clean checkout compiles. A default (CPU) test whose fixture is missing prints `skipping: …`
  and returns. Set `DGX_REQUIRE_FIXTURES=1` to make it fail instead.
- **GPU tests.** Tests that launch CUDA are `#[ignore]`. Run them with `cargo test -- --ignored`. The MoE tests skip a
  missing fixture as above. The other GPU tests fail with a message that points to this file.

## Generators in this release

Run each command from the repository root. `CKPT` is the checkpoint directory. The scripts need Python 3, NumPy and
`ml_dtypes`.

| Fixture | Command | Checkpoint |
|---|---|---|
| `crates/moe/tests/data/moe_ref.bin` | `python3 crates/moe/reference/moe_ref.py $CKPT crates/moe/tests/data/moe_ref.bin` | yes |
| `crates/spec/tests/data/sample_ref.bin` | `python3 crates/spec/reference/sample_ref.py crates/spec/tests/data/sample_ref.bin` | no (synthetic inputs) |

## Generators that come later

A later release adds the generators for the other fixtures. Until then, the tests that read these fixtures skip or
fail as described above:

- `crates/kernels/tests/data/`: `dense_ref.bin`, `gdn_ref.bin`, `gdn_chunk_ref.bin`, `prefill_ref.bin`,
  `qsa_ref.bin`, `qsa_prefill_ref.bin`;
- `crates/moe/tests/data/`: `moe_prefill_512.bin`, `moe_prefill_fp8_512e192.bin`, and the larger MoE prefill
  fixtures that some tests read from the directory named by `DGX_MOE_PREFILL_REF`;
- `crates/ple/tests/data/`: `ple_ref.bin`, `ple_kernel_ref.bin`, and the PLE table fixtures below;
- `crates/spec/tests/data/`: `mtp_ref.bin`.

## Qwen4 fixtures

The engine is built per model (`DGX_MODEL=qwen38|qwen4`). Qwen3.8 fixtures stay where they are; Qwen4 fixtures live
in a `qwen4/` subdirectory of each `tests/data/` (`dgx_shapes::FIXTURE_SUBDIR` is `""` or `"qwen4/"`, and the tests
open `tests/data/{FIXTURE_SUBDIR}{name}`). `sample_ref.bin` is synthetic and shared.

- **Checkpoint.** `RedHatAI/Qwen4-35B-A3B-NVFP4`, revision `151b6076f903ebae4044c9298e599ad7f8345619` (compressed-tensors).
  The same generators read both checkpoint formats through `crates/reference_common/ckpt.py` and take every shape from
  the checkpoint's `config.json` through `crates/reference_common/shapes.py`; a config that disagrees with the engine's
  shape table (`kernels/shapes.def`) fails an assert.
- **Generating.** `crates/reference_common/run_fixtures.sh` runs every generator for one model (`MODEL`, `CKPT`, `OUT`).
  It does not start a container: run it with `bash` inside a CPU-only, network-less, memory-capped container (the
  header of the script has the command). It writes to `OUT` only; copy the results to `crates/*/tests/data/qwen4/`.
  For `MODEL=qwen38` with `REF` set it compares each output with the committed fixture.
- **Not final until the engine's Qwen4 pack format is confirmed.** These parts follow PACK-PLAN and are marked
  `QWEN4-PENDING` in the generators; the fixtures they produce are provisional:
  - the dense FP8 weights' per-row scale (the strip layout stores one scale per 8-row strip and 128-K block);
  - `moe_prefill_ref` uses a per-expert down-projection input scale at Qwen4;
  - `moe_ref`'s forced distinct-expert counts at Qwen4 are an estimate (`QWEN4-ESTIMATE`);
  - the PLE key/value tile source (FP8 x per-channel BF16 scale, rounded once to BF16);
  - the MTP experts (FP8 with a per-channel scale rather than 128 x 128 blocks).
- **Not ported.** `qsa_layer_ref.py` and the QSA tests assume BF16 attention weights and stop at Qwen4. Several
  Qwen3.8 literals remain in the Rust tests.

## The prompt format of Muse Glimmer

`crates/server/tests/data/encoder_muse_cases.json` holds 151 requests with the prompts that the checkpoint's own
`chat_template.jinja` gives for them. It is not distributed, because each prompt repeats the template's text. Without it,
the tests in `crates/server/src/encoder_muse.rs` that compare with it skip, and those that need the checkpoint too fail
with a message. `own_requests_give_the_described_prompt` always runs: six requests with the expected conversation, and
the SHA-256 of the template's whole prompt for each.

## PLE table fixtures (shipped checkpoints)

`crates/ple/tests/rows_ref.rs` and `hash_ref.rs` check the PLE n-gram table on the checkpoints the server ships for,
one per build. Point `DGX_CHECKPOINT` at the snapshot:

| Build | Checkpoint | Fixtures |
|---|---|---|
| `DGX_MODEL=qwen38` | `nvidia/Qwen3.8-Flash-Next-FP4-Local` `b9ce18a6887e18c089fdea8509a33e63429a3300`, CSF-decoded (`tools/prepare-weights.sh`); the rows come from the repacked row file, at `DGX_PLE_ROWS` or `~/.cache/dgxer/ple-b9ce18a6-nvfp4.rows` | `ple_rows_ref.bin`, `ple_hash_ref.bin` |
| `DGX_MODEL=qwen4` | `nvidia/Qwen4-35B-NVFP4` `8e5a3e908c39c939720386f56dccabdcc4da79d1` | `qwen4/ple_rows_ref.bin`, `qwen4/ple_hash_ref.bin` |

- `ple_rows_ref.bin`: 2,256 table rows (each shard's first and last row, then pseudo-random rows), each with its
  stored bytes and its BF16 values. The test reads the same rows through the engine's direct and buffered paths
  and compares both, and the engine's dequantisation, with the fixture. The Qwen3.8 rows are NVFP4 (E2M1 values,
  an E4M3 scale per 16 values, a global FP32 scale); the Qwen4 rows are FP8 E4M3 with one table scale.
- `ple_hash_ref.bin`: token batches (single-token and short requests, mixed requests, end-of-sequence contexts, a
  4,096-token prompt, edge cases) with each position's 16 n-gram row ids. The test checks the hash parameters the
  engine reads from the checkpoint and every row id.

The generators are written from the formats' public specifications and are not distributed with this release.

**Prefill top-512 selector regression.** `qsa_pf_topk_exact_dxs_regression` replays attention-score rows that the
engine dumped from a real prompt. Those rows are not distributed, and the test fails without them. Write your own
rows with the engine's `DGX_PF_SCORE_DUMP`, and read them with `DGX_PF_SCORE_DUMP_FILE` (see
`crates/kernels/tests/qsa_pf_topk.rs`). Its own file, `qsa_pf_topk_dxs_rows.bin`, holds the same rows for
both models: it belongs into `crates/kernels/tests/data/` for Qwen3.8 and into its `qwen4/` folder for Qwen4.
