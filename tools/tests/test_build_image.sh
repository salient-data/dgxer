#!/usr/bin/env bash
# tools/build-image.sh's tag, base and docker build flags, without building anything (BUILD_FLAGS_ONLY=1): a release
# build passes --no-cache, a development build does not. What it stages of recipes/, with stand-ins for every build. And
# what it, tools/build-sources-image.sh, tools/build-python.sh and tools/fetch-inputs.sh refuse. No network, no Docker.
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
echo x > "$R/recipes/two.toml"; echo '# changed' > "$R/recipes/one.toml"
staged staged-development "recipes/one.toml " DGXER_VERSION=none
cmp -s "$R/recipes/one.toml" "$T/ctx/opt/host/recipes/one.toml" && ok staged-as-changed || no staged-as-changed "other content" "the changed file"
"${G[@]}" rm -q --cached recipes/one.toml
refuses staged-no-tracked-recipe "git tracks no file in recipes/" image MODELS=qwen4 STAGE_ONLY="$T/ctx2" DGXER_VERSION=none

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
