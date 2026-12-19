#!/usr/bin/env bash
# Builds the engine server image dgxer-engine:<date>-<binaries sha256 prefix> (or $TAG)
# from the release dgx-serve and dgx-serve-cuda binaries, and prints its tag and image id. With
# PREP=1 it also builds the weight-preparation image (docker/prep.Dockerfile: dgx-weights, the
# decode and repack scripts, python3 and NumPy) from the same tree, for tools/prepare-weights.sh.
#
#   PREP=1 TAG=dgxer-engine:local tools/build-engine-image.sh
#       # both images: dgxer-engine:local and dgxer-prep:local. PREP_TAG defaults to TAG with
#       # dgxer-engine replaced by dgxer-prep
#   tools/build-engine-image.sh                        # the server image only, tag from date and sha
#   RELEASE=1.0 PREP=1 TAG=dgxer-engine:1.0 tools/build-engine-image.sh
#       # both images, labelled with the release name
#
# Both images carry /opt/dgxer/{LICENSE,NOTICE,THIRD_PARTY_NOTICES.md,licenses/,build-info.json,
# seccomp-io-uring.json} and OCI labels (org.opencontainers.image.revision = the full commit,
# .version = RELEASE, dgxer.tree = the tree id below).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PREP="${PREP:-0}"
RELEASE="${RELEASE:-}"
cargo build --release -p dgx-server --bin dgx-serve
cargo build --release -p dgx-serving --bin dgx-serve-cuda
if [[ "$PREP" == 1 ]]; then cargo build --release -p dgx-loader --example weights; fi
# The source tree: HEAD's short sha, plus "+dirty-<sha256 of git diff HEAD>" when
# tracked files differ from HEAD (untracked files are not covered).
tree_id() {
  local h; h="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null)" || { echo uncommitted; return; }
  if git -C "$ROOT" diff --quiet HEAD; then echo "$h"; else echo "$h+dirty-$(git -C "$ROOT" diff HEAD | sha256sum | cut -c1-12)"; fi
}
TREE="$(tree_id)"
COMMIT="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo uncommitted)"
CTX="$(mktemp -d)"
PCTX="$(mktemp -d)"
trap 'rm -rf "$CTX" "$PCTX"' EXIT
# License files and the seccomp profile, shared by both contexts.
python3 -I tools/collect-licenses.py "$CTX/licenses" >/dev/null
cp LICENSE NOTICE THIRD_PARTY_NOTICES.md docker/seccomp-io-uring.json "$CTX/"
cp target/release/dgx-serve target/release/dgx-serve-cuda "$CTX/"
SHA="$(cat "$CTX/dgx-serve" "$CTX/dgx-serve-cuda" | sha256sum | cut -c1-12)"
TAG="${TAG:-dgxer-engine:$(date -u +%Y%m%d)-$SHA}"
BUILT="$(date -u +%FT%TZ)"
info() {  # info BINARY_SHA12 IMAGE_KIND
  printf '{"binary_sha256_12": "%s", "built_utc": "%s", "tree": "%s", "commit": "%s", "release": "%s", "image": "%s"}\n' \
    "$1" "$BUILT" "$TREE" "$COMMIT" "$RELEASE" "$2"
}
labels() {  # labels BINARY_SHA12 TITLE
  printf -- '--label\0%s\0' \
    "org.opencontainers.image.title=$2" \
    "org.opencontainers.image.revision=$COMMIT" \
    "org.opencontainers.image.version=${RELEASE:-unreleased}" \
    "org.opencontainers.image.created=$BUILT" \
    "org.opencontainers.image.vendor=Salient Data" \
    "org.opencontainers.image.licenses=Apache-2.0 AND LicenseRef-NVIDIA-CUDA-Toolkit" \
    "org.opencontainers.image.description=dgxer's own code is Apache-2.0; the binaries also hold NVIDIA CUDA Toolkit material, and the image holds Ubuntu packages under their own licenses. See /opt/dgxer/THIRD_PARTY_NOTICES.md." \
    "dgxer.tree=$TREE" \
    "dgxer.binary_sha256_12=$1" \
    "dgxer.notices=/opt/dgxer/THIRD_PARTY_NOTICES.md"
}
info "$SHA" server > "$CTX/build-info.json"
mapfile -d '' L < <(labels "$SHA" dgxer-engine)
docker build -q -f docker/engine.Dockerfile "${L[@]}" -t "$TAG" "$CTX" >/dev/null
echo "image    $TAG"
echo "image_id $(docker image inspect -f '{{.Id}}' "$TAG")"
if [[ "$PREP" == 1 ]]; then
  cp -r "$CTX/licenses" "$CTX/LICENSE" "$CTX/NOTICE" "$CTX/THIRD_PARTY_NOTICES.md" "$CTX/seccomp-io-uring.json" "$PCTX/"
  cp target/release/examples/weights "$PCTX/dgx-weights"
  mkdir -p "$PCTX/tools/tests" "$PCTX/tools/weights"
  cp tools/csf_decode.py tools/ple_repack_nvfp4.py tools/qwen4_tokenizer.py "$PCTX/tools/"
  cp tools/tests/test_csf_decode.py "$PCTX/tools/tests/"
  cp tools/weights/fp4local-b9ce18a6.manifest "$PCTX/tools/weights/"
  PSHA="$(sha256sum "$PCTX/dgx-weights" | cut -c1-12)"
  PREP_TAG="${PREP_TAG:-${TAG/dgxer-engine:/dgxer-prep:}}"
  [[ "$PREP_TAG" != "$TAG" ]] || PREP_TAG="dgxer-prep:$(date -u +%Y%m%d)-$PSHA"
  info "$PSHA" prep > "$PCTX/build-info.json"
  mapfile -d '' L < <(labels "$PSHA" dgxer-prep)
  docker build -q -f docker/prep.Dockerfile "${L[@]}" -t "$PREP_TAG" "$PCTX" >/dev/null
  echo "prep_image    $PREP_TAG"
  echo "prep_image_id $(docker image inspect -f '{{.Id}}' "$PREP_TAG")"
fi
