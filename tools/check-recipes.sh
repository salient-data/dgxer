#!/usr/bin/env bash
# Checks the built-in recipes (recipes/*.toml) against the README quickstarts and tools/serve-engine.sh. CPU only:
# the serve binaries run with CUDA hidden and only print their configuration.
#
#   tools/check-recipes.sh
#
# It runs the dgx-cli tests, including the serve parity test, which needs one serve binary per model family.
# DGXER_SERVE_BIN_QWEN4, DGXER_SERVE_BIN_QWEN38 and DGXER_SERVE_BIN_MUSE name them; when one is unset the script builds it
# (DGX_MODEL=<family>, target dir target-<family>, JOBS parallel jobs, default 8). Exit 0 when every test passes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
JOBS="${JOBS:-8}"
for family in qwen4 qwen38 muse; do
  var="DGXER_SERVE_BIN_${family^^}"
  if [[ -z "${!var:-}" ]]; then
    echo "check-recipes: building the $family serve binary (target-$family)"
    DGX_MODEL=$family CARGO_TARGET_DIR="$ROOT/target-$family" CUDA_VISIBLE_DEVICES= \
      cargo build --release -j"$JOBS" -p dgx-serving --bin dgx-serve-cuda
    export "$var=$ROOT/target-$family/release/dgx-serve-cuda"
  fi
  [[ -x "${!var}" ]] || { echo "check-recipes: $var=${!var} is not an executable" >&2; exit 2; }
done
# A case that this machine does not fit skips itself and counts as passed: name each one.
DGXER_TEST_SKIPS="$(mktemp)"
export DGXER_TEST_SKIPS
trap 'rm -f "$DGXER_TEST_SKIPS"' EXIT
CUDA_VISIBLE_DEVICES= cargo test -j"$JOBS" -p dgx-cli -- --include-ignored
if [[ -s "$DGXER_TEST_SKIPS" ]]; then
  echo "check-recipes: these cases tested nothing:"
  sort -u "$DGXER_TEST_SKIPS" | sed 's/^/  /'
fi
echo "check-recipes: OK"
