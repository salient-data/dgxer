#!/usr/bin/env bash
# tools/build-image.sh's tag, base and docker build flags, without building anything (BUILD_FLAGS_ONLY=1): a release
# build passes --no-cache, a development build does not. And what it, tools/build-python.sh and tools/fetch-inputs.sh
# refuse. No network, no Docker.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
pass=0; fail=0
ok() { pass=$((pass + 1)); echo "ok   $1"; }
no() { fail=$((fail + 1)); echo "FAIL $1: got '$2', want '$3'"; }
check() { # name, expected line, env...
  local name=$1 want=$2; shift 2
  local got; got=$(env -u CARGO_TARGET_DIR -u RELEASE -u DGXER_VERSION -u TAG -u SOURCES_IMAGE BUILD_FLAGS_ONLY=1 "$@" bash "$ROOT/tools/build-image.sh" 2>&1)
  if [[ $got == "$want" ]]; then ok "$name"; else no "$name" "$got" "$want"; fi
}
refuses() { # name, text of the message, command...
  local name=$1 want=$2; shift 2
  local got rc; got=$("$@" 2>&1); rc=$?
  if (( rc != 0 )) && [[ $got == *"$want"* ]]; then ok "$name"; else no "$name" "rc $rc $got" "$want"; fi
}
B="base nvidia/cuda:13.0.3-base-ubuntu24.04 flags --progress=plain"
check release        "tag dgxer:v1.5 release v1.5 $B --no-cache" RELEASE=v1.5
check release-tag    "tag dgxer:v1.5-cand-x release v1.5 $B --no-cache" RELEASE=v1.5 TAG=dgxer:v1.5-cand-x
check dgxer-version  "tag dgxer:v1.5.1 release v1.5.1 $B --no-cache" DGXER_VERSION=v1.5.1
check development    "tag dgxer:dev release none $B " DGXER_VERSION=not-a-release
check sources        "tag dgxer:v1.5 release v1.5 $B --no-cache" RELEASE=v1.5 SOURCES_IMAGE="ghcr.io/x/dgxer:v1.5-sources@sha256:$(printf '0%.0s' {1..64})"
refuses sources-without-digest "must name a digest" env SOURCES_IMAGE=ghcr.io/x/dgxer:v1.5-sources BUILD_FLAGS_ONLY=1 bash "$ROOT/tools/build-image.sh"
refuses target-dir "CARGO_TARGET_DIR is set" env CARGO_TARGET_DIR=/x bash "$ROOT/tools/build-image.sh"
refuses python-existing-dir "exists; name a new directory" bash "$ROOT/tools/build-python.sh" "$T" "$T/lic"

# fetch-inputs.sh: a cached file with the pinned hash passes; a changed one, a missing one and an unknown role do not.
mkdir "$T/cache"; printf abc > "$T/cache/a.txt"; H=$(printf abc | sha256sum | cut -c1-64)
printf '# role\tname\tversion\tfile\tbytes\tsha256\turl\nr1\ta\t1\ta.txt\t3\t%s\tfile:///nowhere/a.txt\nr2\tb\t1\tb.txt\t3\t%s\tfile:///nowhere/b.txt\n' "$H" "$H" > "$T/list.tsv"
got=$(bash "$ROOT/tools/fetch-inputs.sh" "$T/list.tsv" "$T/cache" r1 2>&1) && [[ $got == *"1 files"* ]] && ok fetch-cached || no fetch-cached "$got" "1 files"
refuses fetch-missing "no download of file:///nowhere/b.txt" bash "$ROOT/tools/fetch-inputs.sh" "$T/list.tsv" "$T/cache"
refuses fetch-role "names no file" bash "$ROOT/tools/fetch-inputs.sh" "$T/list.tsv" "$T/cache" r3
printf abd > "$T/cache/a.txt"
refuses fetch-changed "is not the pinned file" bash "$ROOT/tools/fetch-inputs.sh" "$T/list.tsv" "$T/cache" r1

# Every pinned file has one row with a size, a sha256 and an https URL.
for l in docker/python/inputs.tsv docker/ubuntu-sources.tsv; do
  bad=$(grep -vE $'^(#|source\tversion\t)' "$ROOT/$l" | awk -F'\t' '{ n = NF } $(n) !~ /^https:\/\// || $(n-1) !~ /^[0-9a-f]+$/ || length($(n-1)) != 64 || $(n-2) !~ /^[0-9]+$/ || seen[$(n-3)]++ { print $(n-3) }')
  [[ -z $bad ]] && ok "rows of $l" || no "rows of $l" "$bad" "none"
done
echo "$pass passed, $fail failed"
(( fail == 0 ))
