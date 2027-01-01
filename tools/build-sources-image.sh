#!/usr/bin/env bash
# Builds the sources image dgxer:<release>-sources (docker/dgxer.Dockerfile, target sources): the source code of what
# the release image holds. It has files only; nothing in it runs.
#
#   RELEASE=<release> tools/build-sources-image.sh     # tag dgxer:<release>-sources
#   STAGE_ONLY=/path/ctx tools/build-sources-image.sh  # collect the files in /path/ctx (must not exist); no docker build
#   Without RELEASE the tag is dgxer:dev-sources, and the tree may hold other files than dgxer's public source. A TAG that
#   starts like a release's (dgxer:v1.5...) asks for the public source as RELEASE does.
#
#   dgxer/      dgxer's source at HEAD, as a git archive: also the kernels, the Dockerfile and every build script
#   crates/     the Rust crates of Cargo.lock that the executables are built from, as published
#   python/     CPython, the libraries linked into it, the builder's recipes and patches, NumPy and its build tools
#   ubuntu/     the source packages of the base image's Ubuntu packages
#   README, SHA256SUMS
#
# Everything is pinned by sha256: docker/python/inputs.tsv, docker/ubuntu-sources.tsv and Cargo.lock. The files are
# downloaded once into CACHE (default ~/.cache/dgxer/image-inputs; about 420 MB), the crates come from Cargo's registry
# cache (cargo fetch). The tree must be clean, because the archive is the commit's.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
die() { echo "build-sources-image: $*" >&2; exit 1; }
RELEASE="${RELEASE:-dev}"
TAG="${TAG:-dgxer:$RELEASE-sources}"
CACHE="${CACHE:-$HOME/.cache/dgxer/image-inputs}"
STAGE_ONLY="${STAGE_ONLY:-}"
[[ -z "$STAGE_ONLY" || ! -e "$STAGE_ONLY" ]] || die "STAGE_ONLY=$STAGE_ONLY exists; name a new directory"
# One commit for the whole run: the archive holds it, README and the label name it, and the files beside it are its files.
COMMIT="$(git rev-parse HEAD)"
git diff --quiet "$COMMIT" || die "the tree has changes that are not committed"
# The image publishes the whole commit. So a release is built only from a tree that holds dgxer's public source and nothing
# else, neither in the commit nor beside it. PUBLIC_FILES has every path of the public source, one pattern a line: a new
# public file that no line fits is refused until it is added here. A file that the .gitignore at the top names is build
# output or local test data: beside the commit it is left alone, in the commit it is refused.
PUBLIC_FILES='^(\.gitignore|CHANGELOG\.md|Cargo\.lock|Cargo\.toml|LICENSE|NOTICE|README\.md|SETTINGS\.md|THIRD_PARTY_NOTICES\.md|install\.sh|rust-toolchain\.toml)$
^crates/[^/]+/(Cargo\.toml|build\.rs)$
^crates/[^/]+/(examples|src|tests)/.+\.rs$
^crates/(engine/src/media_positions\.txt|server/src/vision_muse_sizes\.json)$
^crates/(TEST-FIXTURES\.md|moe/reference/moe_ref\.py|server/docs/vision-image-resize\.md|spec/reference/sample_ref\.py)$
^docker/(dgxer\.Dockerfile|python/inputs\.tsv|seccomp-io-uring\.json|ubuntu-sources\.tsv)$
^kernels/.+\.(cu|cuh|def)$
^recipes/[^/]+\.toml$
^tools/(build-engine-image|build-image|build-python|build-sources-image|check-recipes|fetch-inputs|prepare-weights|serve-engine)\.sh$
^tools/(check-image-layers|collect-licenses|csf_decode|ple_repack_nvfp4|qwen4_tokenizer)\.py$
^tools/install-bins(-muse)?\.txt$
^tools/weights/([^/]+\.manifest|packs\.tsv)$
^tools/tests/(install-container/(Dockerfile|check-sass\.sh|run\.sh)|install-golden/[^/]+\.out|install-v1\.9\.sh)$
^tools/tests/test_(build_image|collect_licenses|install|prepare_weights|readme_tool_calls)\.sh$
^tools/tests/test_(check_image_layers|csf_decode|cuda_notices)\.py$'
if [[ "$RELEASE" != dev || "$TAG" =~ :v[0-9]+\.[0-9][^/]*$ ]]; then
  TRACKED="$(git ls-tree -r --name-only "$COMMIT")" && IGNORED="$(git ls-files --cached --ignored --exclude-from=.gitignore)" \
    && BESIDE="$(git ls-files --others --exclude-from=.gitignore)" || die "git cannot list the files of this folder"
  UNKNOWN="$(grep -vE "$PUBLIC_FILES" <<< "$TRACKED")" || (( $? == 1 )) || die "the check against PUBLIC_FILES failed"
  mapfile -t OTHER < <(printf '%s\n' "$UNKNOWN" "$IGNORED" "$BESIDE" | sed '/^$/d' | LC_ALL=C sort -u)
  (( ${#OTHER[@]} == 0 )) || die "the image $TAG is built from a clean clone of https://github.com/salient-data/dgxer; not part of it, ${#OTHER[@]} in all: ${OTHER[*]:0:5}. A new public file needs a line in PUBLIC_FILES (tools/build-sources-image.sh)"
fi
bash tools/fetch-inputs.sh docker/python/inputs.tsv "$CACHE"
bash tools/fetch-inputs.sh docker/ubuntu-sources.tsv "$CACHE/ubuntu"
if [[ -n "$STAGE_ONLY" ]]; then CTX="$STAGE_ONLY"; mkdir -p "$CTX"
else CTX="$(mktemp -d)"; trap 'rm -rf "$CTX"' EXIT; fi
mkdir "$CTX"/{dgxer,crates,python,ubuntu}
git archive --format=tar.gz --prefix="dgxer-$RELEASE/" -o "$CTX/dgxer/dgxer-$RELEASE.tar.gz" "$COMMIT"
while IFS= read -r f; do cp "$CACHE/$f" "$CTX/python/"; done < <(awk -F'\t' '!/^#/ { print $4 }' docker/python/inputs.tsv)
while IFS= read -r f; do cp "$CACHE/ubuntu/$f" "$CTX/ubuntu/"; done < <(tail -n +2 docker/ubuntu-sources.tsv | cut -f3 | sort -u)
python3 -I - "$CTX/crates" <<'EOF'
import glob, hashlib, os, shutil, subprocess, sys, tomllib
out = sys.argv[1]
subprocess.run(["cargo", "fetch", "--locked", "--target", "aarch64-unknown-linux-gnu"], check=True)
home = os.environ.get("CARGO_HOME", os.path.expanduser("~/.cargo"))
n = 0
for p in tomllib.load(open("Cargo.lock", "rb"))["package"]:
    if not p.get("source", "").startswith("registry+"):
        continue
    f = f"{p['name']}-{p['version']}.crate"
    c = next(iter(glob.glob(os.path.join(home, "registry", "cache", "*", f))), None)
    if c is None:
        print(f"  not built for this target, so not in Cargo's cache: {f}")
        continue
    if hashlib.sha256(open(c, "rb").read()).hexdigest() != p["checksum"]:
        sys.exit(f"build-sources-image: {c} is not the crate Cargo.lock names")
    shutil.copy(c, out)
    n += 1
print(f"crates   {n} of Cargo.lock's, checksums checked")
EOF
cat > "$CTX/README" <<EOF
The source code of what is in the image dgxer:$RELEASE
$(printf '=%.0s' $(seq 1 60))

dgxer/      dgxer's own source, commit $COMMIT (https://github.com/salient-data/dgxer).
            docker/dgxer.Dockerfile and tools/build-image.sh build the image; tools/build-python.sh builds its Python.
crates/     the Rust crates the programs are built from, as crates.io publishes them.
python/     docker/python/inputs.tsv in dgxer's source names each file: CPython, OpenSSL, libffi and zlib; the recipes and
            patches of python-build-standalone, which built CPython; NumPy; and the tools that build NumPy.
ubuntu/     the source packages of the Ubuntu packages in the base image, as snapshot.ubuntu.com serves them.
            "dpkg-source -x NAME.dsc" unpacks one. docker/ubuntu-sources.tsv names each file.

Each part keeps its own license; the license files are inside the archives.
NVIDIA's packages in the base image have no public source: cuda-compat-13-0, cuda-cudart-13-0, cuda-keyring,
cuda-toolkit-13-0-config-common, cuda-toolkit-13-config-common and cuda-toolkit-config-common.
SHA256SUMS lists every file.
EOF
(cd "$CTX" && find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS)
find "$CTX" -exec touch -h -d "@$(git log -1 --format=%ct "$COMMIT")" {} +
chmod -R u=rwX,go=rX "$CTX"
# The lists of files, the crates and the Dockerfile come from the folder and not from the archive.
[[ "$(git rev-parse HEAD)" == "$COMMIT" ]] && git diff --quiet "$COMMIT" || die "the commit or its files changed during the build"
echo "files    $(wc -l < "$CTX/SHA256SUMS") files, $(du -sm "$CTX" | cut -f1) MB"
if [[ -n "$STAGE_ONLY" ]]; then echo "staged   $CTX; no docker build (STAGE_ONLY)"; exit 0; fi
docker build --progress=plain --no-cache --target sources -f docker/dgxer.Dockerfile \
  --label "org.opencontainers.image.title=dgxer-sources" \
  --label "org.opencontainers.image.source=https://github.com/salient-data/dgxer" \
  --label "org.opencontainers.image.revision=$COMMIT" \
  --label "org.opencontainers.image.version=$RELEASE" \
  --label "org.opencontainers.image.vendor=Salient Data" \
  --label "org.opencontainers.image.description=The source code of what is in the dgxer image of the same release. Each part keeps its own license." \
  -t "$TAG" "$CTX" 2>&1
C="$(docker create --runtime runc -e NVIDIA_VISIBLE_DEVICES=void "$TAG" none)"
V="$(mktemp -d)"; rc=0
docker cp -q "$C:/" - | tar x -C "$V"; docker rm -f "$C" >/dev/null
(cd "$V" && sha256sum --quiet -c SHA256SUMS) && cmp -s "$V/SHA256SUMS" "$CTX/SHA256SUMS" || rc=1
rm -rf "$V"
(( rc == 0 )) || die "the image's files differ from the staged ones"
echo "image    $TAG $(docker image inspect -f '{{.Id}} {{.Size}} bytes' "$TAG"), every file equals the staged one"
