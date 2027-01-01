#!/usr/bin/env bash
# Builds the dgxer release image dgxer:<release> (docker/dgxer.Dockerfile): one image for every model, holding
# /opt/dgxer/<model>/{dgx-serve-cuda, dgx-weights, dgx-serve}, the CLI /opt/dgxer/bin/dgxer, the preparation tools and
# the Python they run on, on NVIDIA's CUDA base image, which is kept whole.
#
#   RELEASE=<release> tools/build-image.sh        # tag dgxer:<release>
#   tools/build-image.sh                          # tag dgxer:dev
#   STAGE_ONLY=/path/ctx tools/build-image.sh     # build the binaries and stage the context in /path/ctx (must not
#                                                 # exist); no docker build
#
# Every binary comes from `dgxer build --image-binaries` (crates/cli native.rs build_cmds), so all of them carry the
# same path maps and match a reproduced build of the same commit. Steps:
#   1. a bootstrap CLI (plain cargo build of dgx-cli; it only drives step 2 and is not shipped);
#   2. per model: dgxer build --recipe <the model's> --image-binaries, into target-<model>;
#   3. the context: the binaries; the CLI from the first model's target, after checking that every model's CLI is
#      byte-identical (it depends on no model); pins.tsv (sha256 of every binary); USAGE; SOURCES; build-info.json; the
#      licence files; the seccomp profile; the preparation tools; their Python (tools/build-python.sh, which downloads
#      its inputs once and checks their hashes); host/, the files the host needs, as links;
#   4. docker build with the OCI labels and dgxer's own (dgxer.model.families, dgxer.recipe.<model>.build_fp,
#      dgxer.<model>.<binary>.sha256) and the full build output (--progress=plain), without network in any step; a
#      release build (RELEASE set) passes --no-cache;
#   5. checks on the image without starting it: every binary copied out of a created (never started) container equals
#      the staged file, and so do pins.tsv and the base's licence file; every layer of the base is there, and every added
#      file is under /opt/dgxer and is none that must not ship (tools/check-image-layers.py over `docker save`). Then it
#      prints the tag, image id, size and package count.
#
# Environment: RELEASE (the release name; default: DGXER_VERSION or the release tag at HEAD, else none: tag dgxer:dev),
# TAG (default dgxer:${RELEASE:-dev}; a tag that starts like a release's, dgxer:v1.5..., asks for a clean folder as RELEASE
# does), MODELS (default "qwen4 qwen38 muse"), CACHE (where downloaded inputs are kept, tools/build-python.sh),
# SOURCES_IMAGE (the reference of the matching sources image, with its digest, which SOURCES and a label then name).
# CARGO_TARGET_DIR must be unset: each model builds into its own target-<model>.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
die() { echo "build-image: $*" >&2; exit 1; }
# The files of this folder that are not as the commit has them: changed files, and files that git does not track. Only what
# the .gitignore at the top names, the build output, is left out: a file that another ignore list hides counts, be it a
# list of this machine or a .gitignore further down, which may itself be no part of the commit.
not_in_commit() {
  git rev-parse --verify --quiet 'HEAD^{commit}' > /dev/null 2>&1 || { echo "(this folder is not a git commit)"; return; }
  git diff --name-only HEAD -- && git ls-files --others --exclude-from=.gitignore || echo "(git cannot list the files of this folder)"
}
# The release: RELEASE, else DGXER_VERSION (install.sh), else the release tag at HEAD (v1.5, v1.5.1). The CLI's default
# image (crates/cli plan.rs default_image) follows the same rule, so a build at a release tag tags the image the
# release's dgxer runs by default, and any other build tags dgxer:dev.
if [[ -z "${RELEASE:-}" ]]; then
  RELEASE="${DGXER_VERSION:-$(git describe --tags --exact-match HEAD 2>/dev/null || true)}"
  [[ "$RELEASE" =~ ^v[0-9]+\.[0-9]+(\.[0-9]+)?$ ]] || RELEASE=""
  if [[ -n "$RELEASE" && -z "${DGXER_VERSION:-}" && -n "$(not_in_commit)" ]]; then
    echo "build-image: this folder has files that $RELEASE does not have, so this is a development build (tag ${TAG:-dgxer:dev})" >&2
    RELEASE=""
  fi
fi
TAG="${TAG:-dgxer:${RELEASE:-dev}}"
# What this build is called, if that is a release: RELEASE, or a tag that starts like a release's.
NAMED="$RELEASE"; [[ -n "$NAMED" || ! "$TAG" =~ :v[0-9]+\.[0-9][^/]*$ ]] || NAMED="$TAG"
read -r -a MODELS <<< "${MODELS:-qwen4 qwen38 muse}"
STAGE_ONLY="${STAGE_ONLY:-}"
SOURCES_IMAGE="${SOURCES_IMAGE:-}"
[[ -z "${CARGO_TARGET_DIR:-}" ]] || die "CARGO_TARGET_DIR is set: unset it; each model builds into its own target-<model>"
(( ${#MODELS[@]} > 0 )) || die "MODELS is empty"
[[ -z "$STAGE_ONLY" || ! -e "$STAGE_ONLY" ]] || die "STAGE_ONLY=$STAGE_ONLY exists; name a new directory"
[[ -z "$SOURCES_IMAGE" || "$SOURCES_IMAGE" =~ ^[a-z0-9./:_-]+@sha256:[0-9a-f]{64}$ ]] || die "SOURCES_IMAGE must name a digest (name:tag@sha256:...); got '$SOURCES_IMAGE'"
BASE="$(sed -nE 's/^FROM ([^ ]+@sha256:[0-9a-f]{64}) AS image$/\1/p' docker/dgxer.Dockerfile)"
[[ -n "$BASE" ]] || die "docker/dgxer.Dockerfile names no base image by digest"
# A release image builds every layer anew (--no-cache). A development build may reuse the cache.
CACHE_FLAGS=(); [[ -z "$NAMED" ]] || CACHE_FLAGS=(--no-cache)
# BUILD_FLAGS_ONLY=1: print the docker build flags this run would use, and build nothing (tools/tests/test_build_image.sh).
if [[ -n "${BUILD_FLAGS_ONLY:-}" ]]; then echo "tag $TAG release ${RELEASE:-none} base ${BASE%%@*} flags --progress=plain ${CACHE_FLAGS[*]}"; exit 0; fi

# A release image holds what its commit holds. Asked before the build, behind it, which takes minutes, and once more when
# the files of the folder are copied.
HEAD_AT_START="$(git rev-parse HEAD 2>/dev/null || true)"
release_is_the_commit() {
  [[ -n "$NAMED" ]] || return 0
  local x; mapfile -t x < <(not_in_commit)
  (( ${#x[@]} == 0 )) || die "the image of $NAMED needs a folder that is exactly its commit; not in the commit, ${#x[@]} in all: ${x[*]:0:5}. A build of a changed folder takes another tag, for example TAG=dgxer:dev"
  [[ "$(git rev-parse HEAD)" == "$HEAD_AT_START" ]] || die "the commit changed during the build"
}
release_is_the_commit

# The recipe that builds a model's programs.
recipe_of() { case "$1" in muse) echo muse-nvfp4 ;; *) echo "$1" ;; esac; }

# 1. The bootstrap CLI.
cargo build --release --locked -p dgx-cli --bin dgxer
BOOT="$ROOT/target/release/dgxer"

# 2. The binaries, per model, with one flag source.
for m in "${MODELS[@]}"; do
  "$BOOT" build --repo "$ROOT" --recipe "$(recipe_of "$m")" --image-binaries
done
release_is_the_commit

# 3. The context.
if [[ -n "$STAGE_ONLY" ]]; then CTX="$STAGE_ONLY"; mkdir -p "$CTX"; CTX="$(cd "$CTX" && pwd)"
else CTX="$(mktemp -d)"; trap 'rm -rf "$CTX"' EXIT; fi
O="$CTX/opt"
mkdir -p "$O/bin" "$O/tools/tests" "$O/tools/weights" "$O/host/bin" "$O/host/tools" "$O/host/docker"
for m in "${MODELS[@]}"; do
  T="$ROOT/target-$m/release"
  mkdir -p "$O/$m"
  cp "$T/dgx-serve-cuda" "$T/dgx-serve" "$O/$m/"
  P=examples/weights; [[ "$m" != muse ]] || P=muse_pack
  cp "$T/$P" "$O/$m/dgx-weights"
  cmp -s "$T/dgxer" "$ROOT/target-${MODELS[0]}/release/dgxer" \
    || die "the dgxer CLI differs between target-${MODELS[0]} and target-$m: it depends on no model, so the two builds must be byte-identical"
done
cp "$ROOT/target-${MODELS[0]}/release/dgxer" "$O/bin/dgxer"
BINS=(bin/dgxer)
for m in "${MODELS[@]}"; do BINS+=("$m/dgx-serve-cuda" "$m/dgx-weights" "$m/dgx-serve"); done
for f in "${BINS[@]}"; do printf '%s  /opt/dgxer/%s\n' "$(sha256sum "$O/$f" | cut -c1-64)" "$f"; done > "$O/pins.tsv"
cp tools/prepare-weights.sh tools/csf_decode.py tools/ple_repack_nvfp4.py tools/qwen4_tokenizer.py "$O/tools/"
cp tools/tests/test_csf_decode.py "$O/tools/tests/"
cp tools/weights/*.manifest tools/weights/packs.tsv "$O/tools/weights/"
bash tools/build-python.sh "$O/python" "$CTX/python-licenses"
python3 -I tools/collect-licenses.py "$O/licenses" >/dev/null
tail -n +1 "$CTX/python-licenses/INDEX.tsv" >> "$O/licenses/INDEX.tsv"; rm "$CTX/python-licenses/INDEX.tsv"
cp -r "$CTX/python-licenses/." "$O/licenses/"; rm -rf "$CTX/python-licenses"
cp LICENSE NOTICE THIRD_PARTY_NOTICES.md docker/seccomp-io-uring.json "$O/"
# packages.tsv: name, version, architecture, and the sha256 of the file it came from; the image build adds the base's.
{ echo "# $BASE"
  awk -F'\t' '$1 == "python" || $1 == "numpy" { print $2 "\t" $3 "\taarch64\t" $6 }' docker/python/inputs.tsv; } > "$O/packages.tsv"
# host/: links to the files above, laid out like a source tree, so that `tar -ch` copies out the files themselves.
ln -s ../../bin/dgxer "$O/host/bin/dgxer"
ln -s ../../tools/prepare-weights.sh "$O/host/tools/prepare-weights.sh"
ln -s ../../tools/weights "$O/host/tools/weights"
ln -s ../../seccomp-io-uring.json "$O/host/docker/seccomp-io-uring.json"
for f in LICENSE NOTICE THIRD_PARTY_NOTICES.md; do ln -s "../$f" "$O/host/$f"; done
# What a container install keeps beside the command: the recipes (dgxer update compares two releases'), the installer
# (dgxer update --rollback runs the installed copy) and the texts it points people to.
# Of recipes/ only the files that git tracks: one that .gitignore hides there is in no commit.
RECIPES=(); while IFS= read -r -d '' f; do [[ ! -e "$f" ]] || RECIPES+=("$f"); done < <(git ls-files -z -- recipes)
(( ${#RECIPES[@]} > 0 )) || die "git tracks no file in recipes/"
cp --parents -t "$O/host" -- "${RECIPES[@]}"
cp install.sh README.md SETTINGS.md "$O/host/"
echo "The files of $TAG that the host needs: the dgxer command, the weight preparation script, the recipes and the installer. There is no source here." > "$O/host/HOST_FILES"
COMMIT="$(git rev-parse HEAD 2>/dev/null || echo uncommitted)"
if git diff --quiet HEAD 2>/dev/null; then TREE="$(git rev-parse --short HEAD)"
else TREE="$(git rev-parse --short HEAD 2>/dev/null || echo uncommitted)+dirty-$(git diff HEAD | sha256sum | cut -c1-12)"; fi
BUILT="$(date -u +%FT%TZ)"
cat > "$O/USAGE" <<EOF
dgxer image ${TAG}: this image has no default command.

Copy the dgxer command to the host, then run a model with it (IMAGE is this image's name):
    mkdir dgxer && docker run --rm --entrypoint tar IMAGE -C /opt/dgxer/host -ch . | tar x -C dgxer && cd dgxer
    bin/dgxer prepare --backend container --image IMAGE --recipe qwen4-nvfp4
    bin/dgxer start   --backend container --image IMAGE --recipe qwen4-nvfp4

The servers are /opt/dgxer/<model>/dgx-serve-cuda for the models in /opt/dgxer (${MODELS[*]}). /opt/dgxer/pins.tsv lists
the sha256 of every binary, /opt/dgxer/THIRD_PARTY_NOTICES.md the licences, and /opt/dgxer/SOURCES the source code.
EOF
{ cat <<EOF
The source code of what is in this image
========================================

dgxer: https://github.com/salient-data/dgxer, commit $COMMIT${RELEASE:+, release $RELEASE}.

EOF
  if [[ -n "$SOURCES_IMAGE" ]]; then cat <<EOF
Every file named below, dgxer's own source and its Rust crates are also in one image:
    $SOURCES_IMAGE
It holds files only. To copy them to the directory dgxer-sources:
    docker create --name dgxer-src $SOURCES_IMAGE none
    docker cp dgxer-src:/ dgxer-sources && docker rm dgxer-src

EOF
  fi
  cat <<EOF
Python and NumPy (/opt/dgxer/python), built by tools/build-python.sh in dgxer's source; the CPython build comes from
python-build-standalone. "source" rows are linked into it. Columns: role, name, version, file, bytes, sha256, URL.

EOF
  grep -vE '^#' docker/python/inputs.tsv
  cat <<EOF

The Ubuntu packages of the base image $BASE.
Columns: source package, version, file, bytes, sha256, URL.

EOF
  tail -n +2 docker/ubuntu-sources.tsv
  cat <<EOF

NVIDIA's packages in the base image have no public source: cuda-compat-13-0, cuda-cudart-13-0, cuda-keyring,
cuda-toolkit-13-0-config-common, cuda-toolkit-13-config-common and cuda-toolkit-config-common. Their terms are in
/NGC-DL-CONTAINER-LICENSE and in THIRD_PARTY_NOTICES.md.
EOF
} > "$O/SOURCES"
printf '{"release": "%s", "commit": "%s", "tree": "%s", "built_utc": "%s", "base": "%s", "models": "%s"}\n' \
  "$RELEASE" "$COMMIT" "$TREE" "$BUILT" "$BASE" "${MODELS[*]}" > "$O/build-info.json"

release_is_the_commit

# 4. Labels and the docker build.
LABELS=(
  "org.opencontainers.image.title=dgxer"
  "org.opencontainers.image.source=https://github.com/salient-data/dgxer"
  "org.opencontainers.image.revision=$COMMIT"
  "org.opencontainers.image.version=${RELEASE:-unreleased}"
  "org.opencontainers.image.created=$BUILT"
  "org.opencontainers.image.vendor=Salient Data"
  "maintainer=Salient Data"   # the base image sets this label to its own maintainer
  "org.opencontainers.image.base.name=docker.io/${BASE%%@*}"
  "org.opencontainers.image.base.digest=${BASE##*@}"
  # No org.opencontainers.image.licenses label: OCI reads it as the whole image's license expression, and the image
  # holds software under many licenses. The description is scoped to dgxer.
  "org.opencontainers.image.description=Salient Data licenses its DGXER contributions under Apache-2.0. By using the NVIDIA components, you agree to the NVIDIA container license and applicable CUDA terms. Run NVIDIA proprietary software only on systems with NVIDIA GPUs. Other components retain their own licenses. See /opt/dgxer/THIRD_PARTY_NOTICES.md and /opt/dgxer/SOURCES for details."
  "dgxer.tree=$TREE"
  "dgxer.notices=/opt/dgxer/THIRD_PARTY_NOTICES.md"
  "dgxer.sources=${SOURCES_IMAGE:-/opt/dgxer/SOURCES}"
  "dgxer.model.families=$(IFS=,; echo "${MODELS[*]}")"
)
for m in "${MODELS[@]}"; do
  # The recipe's build fingerprint (crates/cli lock.rs), without a source commit: the commit is the revision label.
  # dgxer start --backend container recomputes it from the recipe and refuses an image whose value differs.
  L="$CTX/$m.lock.toml"
  "$BOOT" recipe lock "$(recipe_of "$m")" --out "$L" >/dev/null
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
chmod -R u=rwX,go=rX "$O"   # not the umask of whoever builds
LARGS=()
for l in "${LABELS[@]}"; do LARGS+=(--label "$l"); done
# The layer check below asks Docker for the base image by name. A build alone does not leave it there.
docker image inspect "$BASE" >/dev/null 2>&1 || docker pull "$BASE"
docker build --progress=plain "${CACHE_FLAGS[@]}" --target image -f docker/dgxer.Dockerfile "${LARGS[@]}" -t "$TAG" "$CTX" 2>&1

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
docker cp -q "$C:/NGC-DL-CONTAINER-LICENSE" "$OUT/NGC-DL-CONTAINER-LICENSE"
cmp -s "$OUT/pins.tsv" "$O/pins.tsv" || { echo "build-image: FAIL the image's pins.tsv differs from the staged one" >&2; rc=1; }
[[ "$(sha256sum "$OUT/NGC-DL-CONTAINER-LICENSE" | cut -c1-64)" == e4196076c5496c4bb5509be61e3d1cddf36b92a449a10ece1779afce3c65e684 ]] \
  || { echo "build-image: FAIL /NGC-DL-CONTAINER-LICENSE is not the base image's" >&2; rc=1; }
docker rm -f "$C" >/dev/null
docker image inspect -f '{{json .RootFS.Layers}}' "$BASE" > "$CTX/base-layers.json"
docker save "$TAG" | python3 -I tools/check-image-layers.py "$CTX/base-layers.json" || rc=1
# The decoder's round-trip tests, on the image's own Python and NumPy.
docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void --network none --read-only --tmpfs /tmp --user 65534:65534 \
  --entrypoint python3 "$TAG" -I -B /opt/dgxer/tools/tests/test_csf_decode.py 2>&1 | tail -3 || { echo "build-image: FAIL the decoder's tests" >&2; rc=1; }
(( rc == 0 )) || die "image checks failed; the image $TAG is left for inspection"
echo "image    $TAG"
echo "image_id $(docker image inspect -f '{{.Id}}' "$TAG")"
echo "size     $(docker image inspect -f '{{.Size}}' "$TAG") bytes"
echo "packages $(( $(grep -c . "$OUT/packages.tsv") - 1 )) ($(head -1 "$OUT/packages.tsv"))"
echo "pins:"
sed 's/^/  /' "$O/pins.tsv"
