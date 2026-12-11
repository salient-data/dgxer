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
- `crates/ple/tests/data/`: `ple_ref.bin`, `ple_kernel_ref.bin`;
- `crates/spec/tests/data/`: `mtp_ref.bin`.

**Prefill top-512 selector regression.** `qsa_pf_topk_exact_dxs_regression` replays attention-score rows that the
engine dumped from a real prompt. Those rows are not distributed, and the test fails without them. Write your own
rows with the engine's `DGX_PF_SCORE_DUMP`, and read them with `DGX_PF_SCORE_DUMP_FILE` (see
`crates/kernels/tests/qsa_pf_topk.rs`).
