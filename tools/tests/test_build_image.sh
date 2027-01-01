#!/usr/bin/env bash
# tools/build-image.sh's tag, base and docker build flags, without building anything (BUILD_FLAGS_ONLY=1): a release
# build passes --no-cache, a development build does not. What it stages of recipes/, with stand-ins for every build. And
# what it, tools/build-sources-image.sh, tools/build-python.sh and tools/fetch-inputs.sh refuse. And one whole run with
# stand-ins. No network, no Docker.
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
check tag-alone      "tag dgxer:v1.5 release none $B --no-cache" DGXER_VERSION=none TAG=dgxer:v1.5
check tag-other      "tag localhost:5000/v1.5/dgxer:mine release none $B " DGXER_VERSION=none TAG=localhost:5000/v1.5/dgxer:mine
check development    "tag dgxer:dev release none $B " DGXER_VERSION=not-a-release
check sources        "tag dgxer:v1.5 release v1.5 $B --no-cache" RELEASE=v1.5 SOURCES_IMAGE="ghcr.io/x/dgxer:v1.5-sources@sha256:$(printf '0%.0s' {1..64})"
refuses sources-without-digest "must name a digest" env SOURCES_IMAGE=ghcr.io/x/dgxer:v1.5-sources BUILD_FLAGS_ONLY=1 bash "$ROOT/tools/build-image.sh"
refuses target-dir "CARGO_TARGET_DIR is set" env CARGO_TARGET_DIR=/x bash "$ROOT/tools/build-image.sh"
refuses python-existing-dir "exists; name a new directory" bash "$ROOT/tools/build-python.sh" "$T" "$T/lic"

# A release is built from its commit alone, and the sources image only from the public tree. A small repository with both
# scripts, and stand-ins that say that the build went on: `cargo` for the image, fetch-inputs.sh for the sources.
R="$T/repo"; mkdir -p "$R"/{tools/tests,tools/weights,docker/python,recipes,crates/server/src} "$T/bin"
cp "$ROOT/tools/build-image.sh" "$ROOT/tools/build-sources-image.sh" "$R/tools/"; cp "$ROOT/docker/dgxer.Dockerfile" "$R/docker/"
printf '#!/bin/sh\necho "the build goes on"; exit 3\n' | tee "$T/bin/cargo" > "$R/tools/fetch-inputs.sh"; chmod +x "$T/bin/cargo"
cp "$ROOT/.gitignore" "$R/"; echo one > "$R/README.md"; echo '# one' > "$R/recipes/one.toml"; echo '// one' > "$R/crates/server/src/lib.rs"
G=(git -C "$R" -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false -c tag.gpgsign=false)
git init -q "$R"; "${G[@]}" add -A; "${G[@]}" commit -qm one; "${G[@]}" tag v9.9
image() { env -u CARGO_TARGET_DIR -u RELEASE -u DGXER_VERSION -u TAG -u SOURCES_IMAGE -u BUILD_FLAGS_ONLY PATH="$T/bin:$PATH" "$@" bash "$R/tools/build-image.sh"; }
sources() { env -u TAG -u RELEASE -u STAGE_ONLY CACHE="$T/none" "$@" bash "$R/tools/build-sources-image.sh"; }
goes_on() { refuses "$1" "the build goes on" "${@:2}"; }   # the stand-in ends with 3, so a build that goes on "fails" with its text
both() { # case, goes_on or the text of the refusal for the image, the same for the sources
  local w; for w in image sources; do
    local want=$2; [[ $w == image ]] || want=$3
    # Asked for by RELEASE, and by nothing but a tag that looks like a release's.
    local how tag=dgxer:v9.9; [[ $w == image ]] || tag=ghcr.io/x/dgxer:v9.9-sources
    for how in RELEASE=v9.9 TAG=$tag; do
      if [[ $want == goes_on ]]; then goes_on "$w-$1 ${how%%=*}" $w $how; else refuses "$w-$1 ${how%%=*}" "$want" $w $how; fi
    done
  done
}
both clean goes_on goes_on
mkdir "$R/target"; echo x > "$R/target/out"
both build-output goes_on goes_on
echo x > "$R/crate.rs"
both untracked-file "in all: crate.rs" "in all: crate.rs"
goes_on image-development image DGXER_VERSION=none
goes_on sources-development sources
goes_on image-other-tag image TAG=dgxer:mine DGXER_VERSION=none
goes_on sources-other-tag sources TAG=dgxer:mine
rm "$R/crate.rs"; mkdir "$R/papers"; echo x > "$R/papers/a.txt"; echo /papers/ >> "$R/.git/info/exclude"
[[ -z $("${G[@]}" status --porcelain) ]] && ok hidden-from-status || no hidden-from-status "named" "git status does not name it"
both hidden-file "in all: papers/a.txt" "in all: papers/a.txt"
rm -r "$R/papers"
mkdir "$R/recipes/local"; echo '*' > "$R/recipes/local/.gitignore"; echo x > "$R/recipes/local/extra.toml"
both hidden-by-its-own-folder "in all: recipes/local/.gitignore recipes/local/extra.toml" "in all: recipes/local/.gitignore recipes/local/extra.toml"
rm -r "$R/recipes/local"
both clean-again goes_on goes_on
echo two > "$R/README.md"
both changed-file "in all: README.md" "changes that are not committed"
got=$(image BUILD_FLAGS_ONLY=1 2>/dev/null); [[ $got == "tag dgxer:dev release none "* ]] && ok tag-with-changes || no tag-with-changes "$got" "a development build"
"${G[@]}" checkout -q README.md
got=$(image BUILD_FLAGS_ONLY=1 2>/dev/null); [[ $got == "tag dgxer:v9.9 release v9.9 "* ]] && ok tag-clean || no tag-clean "$got" "the release v9.9"
mkdir "$R/notes"; echo x > "$R/notes/a.txt"; "${G[@]}" add notes; "${G[@]}" commit -qm two
both other-folder goes_on "in all: notes/a.txt"
"${G[@]}" reset -q --hard v9.9
# One file that is no public source, committed in a folder that is: the whole list of the commit is asked, not its top.
for f in crates/server/tests/data/cases.json crates/server/notes.txt docker/other.Dockerfile kernels/notes.txt recipes/more/own.toml tools/new-tool.sh tools/tests/test_new.sh; do
  mkdir -p "$R/${f%/*}"; echo x > "$R/$f"; "${G[@]}" add -f "$f"; "${G[@]}" commit -qm "$f"
  both "file-in-a-public-folder $f" goes_on "in all: $f. A new public file needs a line in PUBLIC_FILES"
  "${G[@]}" reset -q --hard v9.9
done
mkdir -p "$R/crates/server/tests/data"; echo x > "$R/crates/server/tests/data/cases.json"
both local-test-data goes_on goes_on
rm -r "$R/crates/server/tests"
"${G[@]}" rm -q .gitignore; "${G[@]}" commit -qm "no list"; rm -rf "$R/target"
both no-ignore-list "git cannot list" "git cannot list"
"${G[@]}" reset -q --hard v9.9

# Every file of this tree has a line in PUBLIC_FILES, so that a new one is found here and not on the day of a release. A
# tree with a folder docs/ is not the public one, and is not asked.
PUBLIC_FILES=; eval "$(sed -n "/^PUBLIC_FILES='/,/'\$/p" "$ROOT/tools/build-sources-image.sh")"
mine=$(git -C "$ROOT" ls-files 2>/dev/null); [[ -n $mine ]] || mine=$(cd "$ROOT" && find . -type f -not -path './target*' -not -path '*/__pycache__/*' -not -path './.git/*' -printf '%P\n')
odd=$(grep -vE "$PUBLIC_FILES" <<< "$mine")
if grep -q '^docs/' <<< "$odd"; then echo "note this tree holds more than dgxer's public source: PUBLIC_FILES is not compared with it"
elif [[ -n $PUBLIC_FILES && -z $odd ]]; then ok "PUBLIC_FILES has every file"; else no "PUBLIC_FILES has every file" "${odd:-no list}" "none left over"; fi

# The staged recipes are the tracked ones. The whole staging runs, with stand-ins for the compilers and the downloads.
mkdir -p "$R"/{tools/tests,tools/weights,docker/python}
cp "$ROOT"/tools/{prepare-weights.sh,csf_decode.py,ple_repack_nvfp4.py,qwen4_tokenizer.py} "$R/tools/"; cp "$ROOT/tools/tests/test_csf_decode.py" "$R/tools/tests/"
cp "$ROOT/tools/weights/packs.tsv" "$R/tools/weights/"; echo x > "$R/tools/weights/a.manifest"
cp "$ROOT"/{LICENSE,NOTICE,THIRD_PARTY_NOTICES.md,SETTINGS.md,install.sh} "$R/"; cp "$ROOT"/docker/{seccomp-io-uring.json,ubuntu-sources.tsv} "$R/docker/"; cp "$ROOT/docker/python/inputs.tsv" "$R/docker/python/"
printf '#!/bin/sh\nmkdir -p "$1" "$2"; echo x > "$2/INDEX.tsv"\n' > "$R/tools/build-python.sh"
printf 'import os, sys\nos.makedirs(sys.argv[1]); open(sys.argv[1] + "/INDEX.tsv", "w").write("x\\n")\n' > "$R/tools/collect-licenses.py"
"${G[@]}" add -A; "${G[@]}" commit -qm whole; "${G[@]}" tag v9.10
cat > "$T/dgxer" <<'EOF'
#!/bin/sh
case $1 in
  build) d="$3/target-qwen4/release"; mkdir -p "$d/examples"; cp "$0" "$d/dgxer"; for f in dgx-serve-cuda dgx-serve examples/weights; do echo "$f" > "$d/$f"; done ;;
  recipe) printf '[fingerprints]\nbuild = "%064d"\n' 0 > "$5" ;;
esac
EOF
printf '#!/bin/sh\nmkdir -p target/release && cp "%s" target/release/dgxer && chmod +x target/release/dgxer\n' "$T/dgxer" > "$T/bin/cargo"
staged() { # name, wanted files, env...
  local name=$1 want=$2 got; shift 2; rm -rf "$T/ctx"
  if got=$(image MODELS=qwen4 STAGE_ONLY="$T/ctx" "$@" 2>&1); then got=$(cd "$T/ctx/opt/host" && find recipes -type f | LC_ALL=C sort | tr '\n' ' '); fi
  if [[ $got == "$want" ]]; then ok "$name"; else no "$name" "$got" "$want"; fi
}
staged staged-clean "recipes/one.toml " RELEASE=v9.10
mkdir "$R/recipes/target"; echo x > "$R/recipes/target/extra.toml"
staged staged-without-an-ignored-file "recipes/one.toml " RELEASE=v9.10
staged staged-by-tag "recipes/one.toml " TAG=dgxer:v9.10 DGXER_VERSION=none
# The commit or a file changes while the files are copied: here the Python build does it. A release stops, and a development
# build goes on.
printf '#!/bin/sh\nmkdir -p "$1" "$2"; echo x > "$2/INDEX.tsv"\ncase "$MOVE" in commit) git -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -q --allow-empty -m moved ;; file) echo moved >> README.md ;; esac\n' > "$R/tools/build-python.sh"
"${G[@]}" add tools/build-python.sh; "${G[@]}" commit -qm moves; "${G[@]}" tag v9.11
refuses staged-commit-moves "the commit changed during the build" image MODELS=qwen4 STAGE_ONLY="$T/ctx3" RELEASE=v9.11 MOVE=commit
"${G[@]}" reset -q --hard v9.11
refuses staged-file-changes "in all: README.md" image MODELS=qwen4 STAGE_ONLY="$T/ctx4" RELEASE=v9.11 MOVE=file
"${G[@]}" reset -q --hard v9.11
staged staged-development-file-changes "recipes/one.toml " MOVE=file DGXER_VERSION=none
"${G[@]}" reset -q --hard v9.11
# The sources image: one commit from the first line to the last. The stand-in for the downloads moves the folder on.
S="$T/sources"; mkdir -p "$S/tools" "$S/docker/python"; cp "$ROOT/tools/build-sources-image.sh" "$S/tools/"
echo '# none' > "$S/docker/python/inputs.tsv"; echo head > "$S/docker/ubuntu-sources.tsv"; echo first > "$S/README.md"
printf '[[package]]\nname = "own"\nversion = "1.0.0"\n' > "$S/Cargo.lock"
printf '#!/bin/sh\ncase "$MOVE" in commit) echo moved > README.md; git add README.md; git -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -q --allow-empty -m moved ;; file) echo moved > README.md ;; esac\n' > "$S/tools/fetch-inputs.sh"
GS=(git -C "$S" -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false -c tag.gpgsign=false)
git init -q "$S"; "${GS[@]}" add -A; "${GS[@]}" commit -qm one; "${GS[@]}" tag one
own_sources() { rm -rf "$T/ctx5"; env -u TAG -u RELEASE CACHE="$T/none" STAGE_ONLY="$T/ctx5" PATH="$T/bin:$PATH" "$@" bash "$S/tools/build-sources-image.sh"; }
got=$(own_sources MOVE= 2>&1) && [[ $(tar xzOf "$T/ctx5/dgxer/dgxer-dev.tar.gz" dgxer-dev/README.md) == first ]] && grep -q "commit $("${GS[@]}" rev-parse one)" "$T/ctx5/README" \
  && ok sources-one-commit || no sources-one-commit "$got" "the archive and README of one commit"
for m in commit file; do
  refuses "sources-$m-changes" "the commit or its files changed during the build" own_sources MOVE=$m
  "${GS[@]}" reset -q --hard one
done
echo x > "$R/recipes/two.toml"; echo '# changed' > "$R/recipes/one.toml"
staged staged-development "recipes/one.toml " DGXER_VERSION=none
cmp -s "$R/recipes/one.toml" "$T/ctx/opt/host/recipes/one.toml" && ok staged-as-changed || no staged-as-changed "other content" "the changed file"
"${G[@]}" rm -q --cached recipes/one.toml
refuses staged-no-tracked-recipe "git tracks no file in recipes/" image MODELS=qwen4 STAGE_ONLY="$T/ctx2" DGXER_VERSION=none

# The whole script with stand-ins for cargo, the Python build, the licence list, the layer check and Docker. This Docker
# knows the base image only after a pull, as on a machine that never pulled it: a build does not leave it under its name.
I="$T/whole"; D="$T/docker-state"; mkdir -p "$I/tools/tests" "$I/docker/python" "$D" "$T/whole-bin"
cp "$ROOT/tools/build-image.sh" "$I/tools/"; cp -r "$ROOT/recipes" "$ROOT/tools/weights" "$T/"; mv "$T/recipes" "$I/"; mv "$T/weights" "$I/tools/"
cp "$ROOT/docker/dgxer.Dockerfile" "$ROOT/docker/seccomp-io-uring.json" "$ROOT/docker/ubuntu-sources.tsv" "$I/docker/"
cp "$ROOT/docker/python/inputs.tsv" "$I/docker/python/"
for f in LICENSE NOTICE THIRD_PARTY_NOTICES.md README.md SETTINGS.md install.sh tools/prepare-weights.sh tools/csf_decode.py tools/ple_repack_nvfp4.py tools/qwen4_tokenizer.py tools/tests/test_csf_decode.py; do echo "$f" > "$I/$f"; done
echo "the licence of the base image" > "$D/licence"
sed -i "s/e4196076c5496c4bb5509be61e3d1cddf36b92a449a10ece1779afce3c65e684/$(sha256sum "$D/licence" | cut -c1-64)/" "$I/tools/build-image.sh"
printf '#!/bin/sh\nmkdir -p "$1" "$2"; : > "$2/INDEX.tsv"\n' > "$I/tools/build-python.sh"
printf 'import os, sys\nos.makedirs(sys.argv[1]); open(sys.argv[1] + "/INDEX.tsv", "w").close()\n' > "$I/tools/collect-licenses.py"
printf 'import sys\nsys.stdin.read()\nprint("layers of", open(sys.argv[1]).read().strip())\n' > "$I/tools/check-image-layers.py"
git init -q "$I"; git -C "$I" add -A; git -C "$I" -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -qm whole      # the script stages the recipes that git tracks
cat > "$T/whole-bin/cargo" <<'STUB'
#!/usr/bin/env bash
# "Builds" the command, whose `build` in turn makes a model's programs.
mkdir -p target/release
cat > target/release/dgxer <<'CLI'
#!/usr/bin/env bash
case "$1" in
  build) m="${5%%-*}"; mkdir -p "target-$m/release/examples"; for f in dgxer dgx-serve dgx-serve-cuda examples/weights muse_pack; do echo "$f" > "target-$m/release/$f"; done ;;
  recipe) printf '[fingerprints]\nbuild = "%064d"\n' 1 > "$5" ;;
esac
CLI
chmod +x target/release/dgxer
STUB
cat > "$T/whole-bin/docker" <<'STUB'
#!/usr/bin/env bash
D="$DOCKER_STATE"; echo "$1 $2" >> "$D/calls"
case "$1" in
  pull) [[ ! -e "$D/offline" ]] || { echo "no network" >&2; exit 1; }; echo "$2" > "$D/base" ;;
  build) echo "${!#}" > "$D/context" ;;
  create) echo c0 ;;
  cp) f="${3#c0:}"; if [[ "$f" == /NGC* ]]; then cp "$D/licence" "$4"; else cp "$(cat "$D/context")/opt/${f#/opt/dgxer/}" "$4"; fi ;;
  save) echo layers ;;
  image) for x; do :; done
    if [[ "$x" == *@sha256:* ]]; then [[ "$(cat "$D/base" 2>/dev/null)" == "$x" ]] || { echo "Error response from daemon: No such image: $x" >&2; exit 1; }; fi
    echo '["sha256:0"]' ;;
esac
STUB
chmod +x "$T/whole-bin/cargo" "$T/whole-bin/docker"
whole() { (cd "$I" && env -u CARGO_TARGET_DIR -u RELEASE -u TAG -u SOURCES_IMAGE -u STAGE_ONLY -u BUILD_FLAGS_ONLY DGXER_VERSION=none DOCKER_STATE="$D" PATH="$T/whole-bin:$PATH" bash tools/build-image.sh 2>&1); }
asked() { # name, whether the last run must have pulled the base image, and end with the image
  local pulls want=$2; pulls=$(grep -c '^pull ' "$D/calls")
  if (( rc == 0 && pulls == want )) && [[ $got == *"layers of [\"sha256:0\"]"*"image    dgxer:dev"* ]]; then ok "$1"; else no "$1" "rc $rc, $pulls pulls: $(tail -4 <<<"$got")" "the image, $want pulls"; fi
}
got=$(whole); rc=$?; asked base-image-never-pulled 1
: > "$D/calls"; got=$(whole); rc=$?; asked base-image-there 0
rm "$D/base"; : > "$D/calls"; touch "$D/offline"
refuses base-image-no-network "no network" whole
grep -q '^build ' "$D/calls" && no base-image-before-the-build "a docker build" "the pull first" || ok base-image-before-the-build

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
