#!/usr/bin/env bash
# tools/build-image.sh's docker build flags, without building anything (BUILD_FLAGS_ONLY=1): a release build passes
# --no-cache, so its apt step re-proves the snapshot; a development build does not.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
pass=0; fail=0
check() { # name, expected line, env...
  local name=$1 want=$2; shift 2
  local got; got=$(env -u CARGO_TARGET_DIR -u RELEASE -u DGXER_VERSION -u TAG BUILD_FLAGS_ONLY=1 "$@" bash "$ROOT/tools/build-image.sh" 2>&1)
  if [[ $got == "$want" ]]; then pass=$((pass + 1)); echo "ok   $name"; else fail=$((fail + 1)); echo "FAIL $name: got '$got', want '$want'"; fi
}
check release        "tag dgxer:v1.5 release v1.5 flags --progress=plain --no-cache" RELEASE=v1.5
check release-tag    "tag dgxer:v1.5-cand-x release v1.5 flags --progress=plain --no-cache" RELEASE=v1.5 TAG=dgxer:v1.5-cand-x
check dgxer-version  "tag dgxer:v1.5.1 release v1.5.1 flags --progress=plain --no-cache" DGXER_VERSION=v1.5.1
check development    "tag dgxer:dev release none flags --progress=plain " DGXER_VERSION=not-a-release
echo "$pass passed, $fail failed"
(( fail == 0 ))
