#!/usr/bin/env bash
# Builds the dgxer release image dgxer:<release> (docker/dgxer.Dockerfile): one image for every model, holding
# /opt/dgxer/<model>/{dgx-serve-cuda, dgx-weights, dgx-serve}, the CLI /opt/dgxer/bin/dgxer and the preparation tools.
#
#   SNAPSHOT=20261222T000000Z RELEASE=<release> tools/build-image.sh  # tag dgxer:<release>
#   SNAPSHOT=20261222T000000Z tools/build-image.sh                    # tag dgxer:dev
#   SNAPSHOT=... STAGE_ONLY=/path/ctx tools/build-image.sh            # build the binaries and stage the context in
#                                                                     # /path/ctx (must not exist); no docker build
#
# Every binary comes from `dgxer build --image-binaries` (crates/cli native.rs build_cmds), so all of them carry the
# same path maps and match a reproduced build of the same commit. Steps:
#   1. a bootstrap CLI (plain cargo build of dgx-cli; it only drives step 2 and is not shipped);
#   2. per model: dgxer build --recipe <model> --image-binaries, into target-<model>;
#   3. the context: the binaries; the CLI from the first model's target, after checking that every model's CLI is
#      byte-identical (it depends on no model); pins.tsv (sha256 of every binary); USAGE; build-info.json; the licence
#      files; the seccomp profile; the preparation tools; and, outside opt/ (so in no layer), docker/apt-snapshot.sh,
#      which the image's apt step runs from a bind mount;
#   4. docker build with the OCI labels and dgxer's own (dgxer.model.families, dgxer.recipe.<model>.build_fp,
#      dgxer.<model>.<binary>.sha256), the CA bundle APT_CA as the BuildKit secret apt-ca (the apt step verifies
#      snapshot.ubuntu.com's certificate with it), and the full build output (--progress=plain); a release build
#      (RELEASE set) passes --no-cache, so its apt step runs and re-proves the snapshot;
#   5. checks on the image without starting it: every binary copied out of a created (never started) container equals
#      the staged file, and the image's pins.tsv equals the staged one; no layer holds the CA bundle or the apt script
#      (tools/check-image-layers.py over `docker save`). Then it prints the tag, image id, size and package count.
#
# Environment: SNAPSHOT (the snapshot.ubuntu.com moment apt installs from, YYYYMMDDTHHMMSSZ; default: the committed
# docker/SNAPSHOT, so `dgxer build --backend container` needs no setting), RELEASE (the
# release name; default: DGXER_VERSION or the release tag at HEAD, else none: tag dgxer:dev), TAG (default dgxer:${RELEASE:-dev}), MODELS (default "qwen4 qwen38"),
# APT_CA (the CA bundle the apt step trusts for TLS; default /etc/ssl/certs/ca-certificates.crt; never copied into the
# image).
# CARGO_TARGET_DIR must be unset: each model builds into its own target-<model>.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SNAPSHOT="${SNAPSHOT:-$(cat docker/SNAPSHOT 2>/dev/null || true)}"
# The release: RELEASE, else DGXER_VERSION (install.sh), else the release tag at HEAD (v1.5, v1.5.1). The CLI's default
# image (crates/cli plan.rs default_image) follows the same rule, so a build at a release tag tags the image the
# release's dgxer runs by default, and any other build tags dgxer:dev.
if [[ -z "${RELEASE:-}" ]]; then
  RELEASE="${DGXER_VERSION:-$(git describe --tags --exact-match HEAD 2>/dev/null || true)}"
  [[ "$RELEASE" =~ ^v[0-9]+\.[0-9]+(\.[0-9]+)?$ ]] || RELEASE=""
fi
TAG="${TAG:-dgxer:${RELEASE:-dev}}"
read -r -a MODELS <<< "${MODELS:-qwen4 qwen38}"
STAGE_ONLY="${STAGE_ONLY:-}"
APT_CA="${APT_CA:-/etc/ssl/certs/ca-certificates.crt}"
die() { echo "build-image: $*" >&2; exit 1; }
[[ "$SNAPSHOT" =~ ^[0-9]{8}T[0-9]{6}Z$ ]] || die "SNAPSHOT must be YYYYMMDDTHHMMSSZ (the snapshot.ubuntu.com moment apt installs from; default docker/SNAPSHOT); got '${SNAPSHOT}'"
[[ -z "${CARGO_TARGET_DIR:-}" ]] || die "CARGO_TARGET_DIR is set: unset it; each model builds into its own target-<model>"
(( ${#MODELS[@]} > 0 )) || die "MODELS is empty"
if [[ -n "$STAGE_ONLY" ]]; then
  [[ ! -e "$STAGE_ONLY" ]] || die "STAGE_ONLY=$STAGE_ONLY exists; name a new directory"
else
  [[ -s "$APT_CA" ]] || die "APT_CA=$APT_CA is missing or empty: the image's apt step needs a CA bundle to reach snapshot.ubuntu.com"
fi
# A release image builds every layer anew (--no-cache), so its apt step re-proves the snapshot (host gate, .deb
# shas) instead of reusing a cached layer: the secret is no part of BuildKit's cache key, so a build with a
# changed secret reuses the old apt layer. A development build may reuse the cache.
CACHE=(); [[ -z "$RELEASE" ]] || CACHE=(--no-cache)
# BUILD_FLAGS_ONLY=1: print the docker build flags this run would use, and build nothing (tools/tests/test_build_image.sh).
if [[ -n "${BUILD_FLAGS_ONLY:-}" ]]; then echo "tag $TAG release ${RELEASE:-none} flags --progress=plain ${CACHE[*]}"; exit 0; fi

# 1. The bootstrap CLI.
cargo build --release --locked -p dgx-cli --bin dgxer
BOOT="$ROOT/target/release/dgxer"

# 2. The binaries, per model, with one flag source.
for m in "${MODELS[@]}"; do
  "$BOOT" build --repo "$ROOT" --recipe "$m" --image-binaries
done

# 3. The context.
if [[ -n "$STAGE_ONLY" ]]; then CTX="$STAGE_ONLY"; mkdir -p "$CTX"
else CTX="$(mktemp -d)"; trap 'rm -rf "$CTX"' EXIT; fi
O="$CTX/opt"
mkdir -p "$O/bin" "$O/tools/tests" "$O/tools/weights"
for m in "${MODELS[@]}"; do
  T="$ROOT/target-$m/release"
  mkdir -p "$O/$m"
  cp "$T/dgx-serve-cuda" "$T/dgx-serve" "$O/$m/"
  cp "$T/examples/weights" "$O/$m/dgx-weights"
  cmp -s "$T/dgxer" "$ROOT/target-${MODELS[0]}/release/dgxer" \
    || die "the dgxer CLI differs between target-${MODELS[0]} and target-$m: it depends on no model, so the two builds must be byte-identical"
done
cp "$ROOT/target-${MODELS[0]}/release/dgxer" "$O/bin/dgxer"
BINS=(bin/dgxer)
for m in "${MODELS[@]}"; do BINS+=("$m/dgx-serve-cuda" "$m/dgx-weights" "$m/dgx-serve"); done
for f in "${BINS[@]}"; do printf '%s  /opt/dgxer/%s\n' "$(sha256sum "$O/$f" | cut -c1-64)" "$f"; done > "$O/pins.tsv"
cp tools/csf_decode.py tools/ple_repack_nvfp4.py tools/qwen4_tokenizer.py "$O/tools/"
cp tools/tests/test_csf_decode.py "$O/tools/tests/"
cp tools/weights/*.manifest "$O/tools/weights/"
python3 -I tools/collect-licenses.py "$O/licenses" >/dev/null
cp LICENSE NOTICE THIRD_PARTY_NOTICES.md docker/seccomp-io-uring.json "$O/"
cp docker/apt-snapshot.sh "$CTX/apt-snapshot.sh"
COMMIT="$(git rev-parse HEAD 2>/dev/null || echo uncommitted)"
if git diff --quiet HEAD 2>/dev/null; then TREE="$(git rev-parse --short HEAD)"
else TREE="$(git rev-parse --short HEAD 2>/dev/null || echo uncommitted)+dirty-$(git diff HEAD | sha256sum | cut -c1-12)"; fi
BUILT="$(date -u +%FT%TZ)"
cat > "$O/USAGE" <<EOF
dgxer image ${TAG}: this image has no default command.

Run a model with the dgxer CLI on the host:
    dgxer prepare --backend container --image ${TAG} --recipe qwen4
    dgxer start   --backend container --image ${TAG} --recipe qwen4

The CLI is also in the image, at /opt/dgxer/bin/dgxer. The servers are /opt/dgxer/<model>/dgx-serve-cuda for the
models in /opt/dgxer (${MODELS[*]}). /opt/dgxer/pins.tsv lists the sha256 of every binary, and
/opt/dgxer/THIRD_PARTY_NOTICES.md the licences.
EOF
printf '{"release": "%s", "commit": "%s", "tree": "%s", "built_utc": "%s", "snapshot": "%s", "models": "%s"}\n' \
  "$RELEASE" "$COMMIT" "$TREE" "$BUILT" "$SNAPSHOT" "${MODELS[*]}" > "$O/build-info.json"

# 4. Labels and the docker build.
LABELS=(
  "org.opencontainers.image.title=dgxer"
  "org.opencontainers.image.revision=$COMMIT"
  "org.opencontainers.image.version=${RELEASE:-unreleased}"
  "org.opencontainers.image.created=$BUILT"
  "org.opencontainers.image.vendor=Salient Data"
  # No org.opencontainers.image.licenses label: OCI reads it as the whole image's license expression, and the image
  # holds software under many licenses. The description is scoped to dgxer.
  "org.opencontainers.image.description=Salient Data's own dgxer code is Apache-2.0. Every other component in the image keeps its own license: see /opt/dgxer/THIRD_PARTY_NOTICES.md."
  "dgxer.tree=$TREE"
  "dgxer.notices=/opt/dgxer/THIRD_PARTY_NOTICES.md"
  "dgxer.snapshot=$SNAPSHOT"
  "dgxer.model.families=$(IFS=,; echo "${MODELS[*]}")"
)
for m in "${MODELS[@]}"; do
  # The recipe's build fingerprint (crates/cli lock.rs), without a source commit: the commit is the revision label.
  # dgxer start --backend container recomputes it from the recipe and refuses an image whose value differs.
  L="$CTX/$m.lock.toml"
  "$BOOT" recipe lock "$m" --out "$L" >/dev/null
  FP="$(awk '/^\[fingerprints\]/ { f = 1; next } /^\[/ { f = 0 } f && $1 == "build" { gsub(/"/, "", $3); print $3 }' "$L")"
  [[ "$FP" =~ ^[0-9a-f]{64}$ ]] || die "no build fingerprint in $L"
  rm -f "$L"
  LABELS+=("dgxer.recipe.$m.build_fp=$FP")
  for b in dgx-serve-cuda dgx-weights dgx-serve; do
    LABELS+=("dgxer.$m.$b.sha256=$(sha256sum "$O/$m/$b" | cut -c1-64)")
  done
done
LABELS+=("dgxer.bin.dgxer.sha256=$(sha256sum "$O/bin/dgxer" | cut -c1-64)")
if [[ -n "$STAGE_ONLY" ]]; then
  printf '%s\n' "${LABELS[@]}" > "$CTX/labels.txt"
  echo "staged   $CTX (labels in $CTX/labels.txt); no docker build (STAGE_ONLY)"
  exit 0
fi
LARGS=()
for l in "${LABELS[@]}"; do LARGS+=(--label "$l"); done
echo "apt CA bundle $APT_CA sha256 $(sha256sum "$APT_CA" | cut -c1-64) (a build secret, in no layer)"
docker build --progress=plain "${CACHE[@]}" -f docker/dgxer.Dockerfile --build-arg "SNAPSHOT=$SNAPSHOT" --secret "id=apt-ca,src=$APT_CA" \
  "${LARGS[@]}" -t "$TAG" "$CTX" 2>&1

# 5. Checks on the image, without starting it (runc, GPU hidden: nothing runs, but no runtime hook is involved either).
C="$(docker create --runtime runc -e NVIDIA_VISIBLE_DEVICES=void "$TAG")"
OUT="$CTX/from-image"
mkdir -p "$OUT"
rc=0
while read -r sha path; do
  rel="${path#/opt/dgxer/}"
  mkdir -p "$OUT/$(dirname "$rel")"
  docker cp -q "$C:$path" "$OUT/$rel"
  if ! cmp -s "$OUT/$rel" "$O/$rel"; then echo "build-image: FAIL $path in the image differs from the staged file" >&2; rc=1; fi
done < "$O/pins.tsv"
docker cp -q "$C:/opt/dgxer/pins.tsv" "$OUT/pins.tsv"
docker cp -q "$C:/opt/dgxer/packages.tsv" "$OUT/packages.tsv"
cmp -s "$OUT/pins.tsv" "$O/pins.tsv" || { echo "build-image: FAIL the image's pins.tsv differs from the staged one" >&2; rc=1; }
docker rm -f "$C" >/dev/null
docker save "$TAG" | python3 -I tools/check-image-layers.py "$APT_CA" docker/apt-snapshot.sh || rc=1
(( rc == 0 )) || die "image checks failed; the image $TAG is left for inspection"
echo "image    $TAG"
echo "image_id $(docker image inspect -f '{{.Id}}' "$TAG")"
echo "size     $(docker image inspect -f '{{.Size}}' "$TAG") bytes"
echo "packages $(( $(grep -c . "$OUT/packages.tsv") - 1 )) ($(head -1 "$OUT/packages.tsv"))"
echo "pins:"
sed 's/^/  /' "$O/pins.tsv"
