#!/usr/bin/env bash
# Tests for `--checkpoint qwen4` in tools/prepare-weights.sh and Qwen4 serving in
# tools/serve-engine.sh (nvidia/Qwen4-35B-NVFP4 at revision 8e5a3e908c39c939720386f56dccabdcc4da79d1).
#
# What they check:
#   T1  prepare-weights.sh --checkpoint qwen4 --dry-run exits 0 and shows the steps hub-verify, tokenizer, pack, in
#       that order (the dry run prints "== step NAME: ..." lines; a skipped step prints "== step NAME: skipped ...").
#   T2  the same dry run prints the weights.env it would write. IMPLEMENTATION CONTRACT: today a dry run prints only
#       "== would write OUT/weights.env". For every checkpoint's dry run, right after that line, print one line per
#       weights.env entry, in the form "weights.env: KEY=VALUE" (VALUE is exactly what the file would hold). For
#       qwen4 these lines are required (each exactly once):
#           weights.env: MODEL_HOST=<Hub cache repository directory>
#           weights.env: MODEL_REV=8e5a3e908c39c939720386f56dccabdcc4da79d1
#           weights.env: PACKED=OUT/packed/<name>.dgxw
#           weights.env: DGX_PLE_ROWS=                       (empty, nothing after the equals sign)
#           weights.env: TOKENIZER=OUT/tokenizer/tokenizer.json   (the converted tokenizer; host path)
#           weights.env: CHAT_TEMPLATE=<...>/chat_template.jinja  (the chat template; host path)
#       OUT is the --out directory (as realpath -m prints it).
#   T3  tools/serve-engine.sh with DRY_RUN=1 ENGINE=cuda and the TOKENIZER and CHAT_TEMPLATE variables prints a docker
#       command that mounts each file read-only (-v FILE:TARGET:ro) and passes the mount target to the server as
#       --tokenizer and --chat-template (the argument names of the README's manual Qwen4 steps), and names the model
#       qwen4-35b-nvidia (--model, as the README's manual steps do).
#   T4  tools/weights/qwen4-nvfp4-8e5a3e90.manifest exists, its header names the revision, and its `hub` rows list
#       exactly the Hub snapshot's files with their sizes (stat -Lc %s; no hashing).
#   T5  an unknown --checkpoint value still exits 64, and the message lists qwen4 among the accepted values.
#
# Run: bash tools/tests/test_prepare_weights.sh
# CPU only. A stub `docker` first on PATH (exit 1) means no test reaches Docker, and none starts a container. Files
# go only to a mktemp -d directory that the script removes on exit. The real Hub snapshot is read, never written;
# tests that need it print "SKIP Tn: no snapshot" when it is missing (override the path with Q4_SNAP).
set -u

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REV=8e5a3e908c39c939720386f56dccabdcc4da79d1
Q4_SNAP=${Q4_SNAP:-$HOME/.cache/huggingface/hub/models--nvidia--Qwen4-35B-NVFP4/snapshots/$REV}
PREP="$ROOT/tools/prepare-weights.sh"
SERVE="$ROOT/tools/serve-engine.sh"
MANIFEST="$ROOT/tools/weights/qwen4-nvfp4-8e5a3e90.manifest"

TMP="$(realpath "$(mktemp -d)")"
trap '[[ -n "$TMP" && -d "$TMP" ]] && rm -rf "$TMP"' EXIT
mkdir -p "$TMP/bin"
printf '#!/usr/bin/env bash\nexit 1\n' > "$TMP/bin/docker"
chmod +x "$TMP/bin/docker"

FAILED=0
pass() { echo "PASS $1: $2"; }
fail() { echo "FAIL $1: $2"; FAILED=1; }
# A skipped test proves nothing: the last line counts them, and REQUIRE_ALL=1 (a release's test run) fails on one.
SKIPPED=0
skip() { echo "SKIP $1: $2"; SKIPPED=$((SKIPPED + 1)); [[ "${REQUIRE_ALL:-0}" != 1 ]] || fail "$1" "skipped with REQUIRE_ALL=1"; }

# One dry run, shared by T1 and T2.
DRY_OUT="" DRY_RC=-1
if [[ -d "$Q4_SNAP" ]]; then
  DRY_OUT="$(PATH="$TMP/bin:$PATH" bash "$PREP" --checkpoint qwen4 --out "$TMP/out" --hub "$Q4_SNAP" \
    --image dgxer-prep:test --skip-hub-verify --dry-run 2>&1)"
  DRY_RC=$?
fi

# --- T1 ----------------------------------------------------------------------------------------------------------
if [[ ! -d "$Q4_SNAP" ]]; then skip T1 "no snapshot"
else
  steps="$(sed -n 's/^== step \([a-z-]*\):.*/\1/p' <<<"$DRY_OUT" | grep -xE 'hub-verify|tokenizer|pack' | uniq | tr '\n' ' ')"
  if (( DRY_RC != 0 )); then
    fail T1 "dry run exited $DRY_RC, want 0: $(tail -1 <<<"$DRY_OUT")"
  elif [[ "$steps" != "hub-verify tokenizer pack " ]]; then
    fail T1 "steps shown: '${steps% }', want 'hub-verify tokenizer pack'"
  else pass T1 "qwen4 dry run exits 0 and shows hub-verify, tokenizer, pack in order"; fi
fi

# --- T2 ----------------------------------------------------------------------------------------------------------
if [[ ! -d "$Q4_SNAP" ]]; then skip T2 "no snapshot"
else
  bad=""
  wl() { grep -c "^weights.env: $1=" <<<"$DRY_OUT"; }          # lines for one key
  wv() { sed -n "s/^weights.env: $1=//p" <<<"$DRY_OUT" | head -1; }   # its value
  for k in MODEL_HOST MODEL_REV PACKED DGX_PLE_ROWS TOKENIZER CHAT_TEMPLATE; do
    [[ "$(wl "$k")" == 1 ]] || bad="$bad $k(lines=$(wl "$k"))"
  done
  [[ "$(wv MODEL_REV)" == "$REV" ]] || bad="$bad MODEL_REV='$(wv MODEL_REV)'"
  [[ -z "$(wv DGX_PLE_ROWS)" ]] || bad="$bad DGX_PLE_ROWS='$(wv DGX_PLE_ROWS)'(want empty)"
  [[ "$(wv TOKENIZER)" == "$TMP/out/"*tokenizer.json ]] || bad="$bad TOKENIZER='$(wv TOKENIZER)'"
  [[ "$(wv CHAT_TEMPLATE)" == /*chat_template.jinja ]] || bad="$bad CHAT_TEMPLATE='$(wv CHAT_TEMPLATE)'"
  [[ "$(wv PACKED)" == "$TMP/out/packed/"*.dgxw ]] || bad="$bad PACKED='$(wv PACKED)'"
  if [[ -z "$bad" ]]; then pass T2 "dry run prints the qwen4 weights.env entries"
  else fail T2 "weights.env lines wrong:$bad"; fi
fi

# --- T3 ----------------------------------------------------------------------------------------------------------
# Fixture: a fake Hub repository directory, a fake packed file, tokenizer and template files outside it.
FX="$TMP/fx"
mkdir -p "$FX/hub/snapshots/$REV" "$FX/packed" "$FX/tok" "$FX/tpl"
: > "$FX/hub/snapshots/$REV/config.json"
: > "$FX/packed/q4.dgxw"
: > "$FX/tok/tokenizer.json"
: > "$FX/tpl/chat_template.jinja"
T3_OUT="$(PATH="$TMP/bin:$PATH" DRY_RUN=1 ENGINE=cuda IMAGE=dgxer-engine:test \
  MODEL_HOST="$FX/hub" MODEL_REV="$REV" PACKED="$FX/packed/q4.dgxw" DGX_PLE_ROWS= \
  TOKENIZER="$FX/tok/tokenizer.json" CHAT_TEMPLATE="$FX/tpl/chat_template.jinja" \
  bash "$SERVE" 2>&1)"
T3_RC=$?
read -ra W <<<"$(tail -1 <<<"$T3_OUT")"
# mount_target FILE: the container path of the read-only bind mount "-v FILE:TARGET:ro", or empty.
mount_target() {
  local i v
  for ((i = 0; i < ${#W[@]}; i++)); do
    if [[ "${W[i]}" == -v && "${W[i+1]:-}" == "$1":*:ro ]]; then v="${W[i+1]#"$1":}"; echo "${v%:ro}"; return; fi
  done
}
# has_arg NAME VALUE: the words NAME VALUE follow each other in the command.
has_arg() {
  local i
  for ((i = 0; i < ${#W[@]}; i++)); do [[ "${W[i]}" == "$1" && "${W[i+1]:-}" == "$2" ]] && return 0; done
  return 1
}
tok_t="$(mount_target "$FX/tok/tokenizer.json")"
tpl_t="$(mount_target "$FX/tpl/chat_template.jinja")"
bad=""
(( T3_RC == 0 )) || bad="$bad exit=$T3_RC"
[[ "$tok_t" == /* ]] || bad="$bad no-ro-mount-of-TOKENIZER"
[[ "$tpl_t" == /* ]] || bad="$bad no-ro-mount-of-CHAT_TEMPLATE"
[[ "$tok_t" == /* ]] && { has_arg --tokenizer "$tok_t" || bad="$bad no---tokenizer-$tok_t"; }
[[ "$tpl_t" == /* ]] && { has_arg --chat-template "$tpl_t" || bad="$bad no---chat-template-$tpl_t"; }
has_arg --model qwen4-35b-nvidia || bad="$bad no---model-qwen4-35b-nvidia"
has_arg --restart no && [[ " ${W[*]} " == *" --restart no --init --network host "* ]] || bad="$bad no---init"
if [[ -z "$bad" ]]; then pass T3 "serve-engine.sh mounts TOKENIZER and CHAT_TEMPLATE read-only and passes them; docker's init is PID 1 (--init)"
else fail T3 "serve-engine.sh dry run:$bad"; fi

# --- T4 ----------------------------------------------------------------------------------------------------------
if [[ ! -f "$MANIFEST" ]]; then fail T4 "no manifest at tools/weights/qwen4-nvfp4-8e5a3e90.manifest"
elif ! grep -E '^#' "$MANIFEST" | grep -q "$REV"; then fail T4 "manifest header does not name revision $REV"
elif [[ ! -d "$Q4_SNAP" ]]; then skip T4 "no snapshot (the header is fine; rows not compared)"
else
  want="$(cd "$Q4_SNAP" && find . \( -type f -o -type l \) | sed 's|^\./||' | LC_ALL=C sort |
    while IFS= read -r p; do printf '%s\t%s\n' "$p" "$(stat -Lc %s "$Q4_SNAP/$p")"; done)"
  have="$(awk -F'\t' '!/^#/ && $1 == "hub" {print $2 "\t" $3}' "$MANIFEST" | LC_ALL=C sort)"
  if [[ "$want" == "$have" ]]; then pass T4 "manifest hub rows equal the snapshot's files and sizes"
  else fail T4 "hub rows differ from the snapshot: $(diff <(echo "$want") <(echo "$have") | head -4 | tr '\n' '|')"; fi
fi

# --- T5 ----------------------------------------------------------------------------------------------------------
T5_OUT="$(PATH="$TMP/bin:$PATH" bash "$PREP" --checkpoint bogus --out "$TMP/x" --dry-run 2>&1)"
T5_RC=$?
if (( T5_RC != 64 )); then fail T5 "exit $T5_RC, want 64"
elif ! grep -q qwen4 <<<"$T5_OUT"; then fail T5 "exit 64, but the message does not list qwen4: $T5_OUT"
else pass T5 "bogus checkpoint exits 64 and the message lists qwen4"; fi

# --- T6: --dense bf16 (v1.2 experimental BF16 opt-in) -------------------------------------------------------------
# The qwen4 dry run with --dense bf16 packs with --dense-bf16-native into the -bf16.dgxw file and writes
# DENSE_PRECISION=bf16; the default qwen4 dry run writes DENSE_PRECISION= (empty) and has no --dense-bf16-native;
# --dense bf16 with another checkpoint, and a bogus --dense value, exit 64.
if [[ ! -d "$Q4_SNAP" ]]; then skip T6 "no snapshot"
else
  B_OUT="$(PATH="$TMP/bin:$PATH" bash "$PREP" --checkpoint qwen4 --dense bf16 --out "$TMP/outb" --hub "$Q4_SNAP" \
    --image dgxer-prep:test --skip-hub-verify --dry-run 2>&1)"; B_RC=$?
  N_OUT="$(PATH="$TMP/bin:$PATH" bash "$PREP" --checkpoint nvfp4 --dense bf16 --out "$TMP/outn" --dry-run 2>&1)"; N_RC=$?
  X_OUT="$(PATH="$TMP/bin:$PATH" bash "$PREP" --checkpoint qwen4 --dense int8 --out "$TMP/outx" --dry-run 2>&1)"; X_RC=$?
  if (( B_RC != 0 )); then fail T6 "bf16 dry run exited $B_RC: $(tail -1 <<<"$B_OUT")"
  elif ! grep -q -- 'cold --dense-bf16-native /out/packed/qwen4-35b-nvidia-8e5a3e90-bf16\.dgxw\.partial' <<<"$B_OUT"; then
    fail T6 "bf16 dry run's pack command lacks --dense-bf16-native or the -bf16.dgxw file"
  elif [[ "$(grep -c '^weights.env: DENSE_PRECISION=bf16$' <<<"$B_OUT")" != 1 ]] \
       || ! grep -q '^weights.env: PACKED=.*/packed/qwen4-35b-nvidia-8e5a3e90-bf16\.dgxw$' <<<"$B_OUT"; then
    fail T6 "bf16 weights.env lacks DENSE_PRECISION=bf16 or the -bf16.dgxw PACKED"
  elif grep -q -- '--dense-bf16-native' <<<"$DRY_OUT" || [[ "$(grep -c '^weights.env: DENSE_PRECISION=$' <<<"$DRY_OUT")" != 1 ]]; then
    fail T6 "the default qwen4 dry run carries --dense-bf16-native or lacks DENSE_PRECISION= (empty)"
  elif (( N_RC != 64 || X_RC != 64 )); then fail T6 "--dense bf16 with nvfp4 exited $N_RC, --dense int8 exited $X_RC (want 64, 64)"
  else pass T6 "--dense bf16 packs native BF16 into its own file and writes DENSE_PRECISION=bf16; FP8 stays the default"; fi
fi

# --- T7: serve-engine.sh DENSE_PRECISION ---------------------------------------------------------------------------
serve_dry() { PATH="$TMP/bin:$PATH" DRY_RUN=1 ENGINE=cuda IMAGE=dgxer-engine:test MODEL_HOST="$FX/hub" \
  PACKED="$FX/packed/q4.dgxw" "$@" bash "$SERVE" 2>&1; }
mkdir -p "$FX/hub/snapshots/b9ce18a6887e18c089fdea8509a33e63429a3300"
: > "$FX/hub/snapshots/b9ce18a6887e18c089fdea8509a33e63429a3300/config.json"
S_B="$(serve_dry env MODEL_REV="$REV" DENSE_PRECISION=bf16)"; S_B_RC=$?
S_F="$(serve_dry env MODEL_REV="$REV" DENSE_PRECISION=)"; S_F_RC=$?
S_Q="$(serve_dry env MODEL_REV=b9ce18a6887e18c089fdea8509a33e63429a3300 DENSE_PRECISION=bf16)"; S_Q_RC=$?
S_X="$(serve_dry env MODEL_REV="$REV" DENSE_PRECISION=int8)"; S_X_RC=$?
if (( S_B_RC != 0 )) || ! grep -q -- '--qwen4-dense-precision bf16' <<<"$(tail -1 <<<"$S_B")"; then
  fail T7 "DENSE_PRECISION=bf16 (rc $S_B_RC) does not pass --qwen4-dense-precision bf16"
elif (( S_F_RC != 0 )) || grep -q -- '--qwen4-dense-precision' <<<"$S_F"; then
  fail T7 "empty DENSE_PRECISION (rc $S_F_RC) passes a dense precision flag"
elif (( S_Q_RC != 3 || S_X_RC != 3 )); then fail T7 "bf16 on Qwen3.8 exited $S_Q_RC, int8 exited $S_X_RC (want 3, 3)"
else pass T7 "DENSE_PRECISION=bf16 passes --qwen4-dense-precision bf16 on Qwen4 only; empty means fp8"; fi

# --- T8: --native dry run --------------------------------------------------------------------------------------------
# A fake dgx-weights (never run: a dry run only hashes it). The native steps run on the host's paths: no docker, no
# /hub or /out, the tokenizer script under tools/ with python3 -I -B, the pack with the given binary; weights.env and
# the step order equal the container dry run's.
printf '#!/usr/bin/env bash\nexit 1\n' > "$TMP/bin/fake-weights"; chmod +x "$TMP/bin/fake-weights"
if [[ ! -d "$Q4_SNAP" ]]; then skip T8 "no snapshot"
else
  N8="$(PATH="$TMP/bin:$PATH" bash "$PREP" --native --weights-bin "$TMP/bin/fake-weights" --checkpoint qwen4 \
    --out "$TMP/out" --hub "$Q4_SNAP" --dry-run 2>&1)"; N8_RC=$?
  steps="$(sed -n 's/^== step \([a-z-]*\):.*/\1/p' <<<"$N8" | grep -xE 'hub-verify|tokenizer|pack' | uniq | tr '\n' ' ')"
  wsha="$(sha256sum "$TMP/bin/fake-weights" | cut -c1-64)"
  if (( N8_RC != 0 )); then fail T8 "native dry run exited $N8_RC: $(tail -1 <<<"$N8")"
  elif [[ "$steps" != "hub-verify tokenizer pack " ]]; then fail T8 "native steps shown: '${steps% }'"
  elif grep -qE '(^| )docker |[ =](/hub/|/out/|/opt/dgxer/)' <<<"$N8"; then fail T8 "native dry run names docker or a container path"
  elif ! grep -qF -- "python3 -I -B $ROOT/tools/qwen4_tokenizer.py $Q4_SNAP $TMP/out/tokenizer" <<<"$N8"; then
    fail T8 "native tokenizer command missing"
  elif ! grep -qF -- "DGX_CHECKPOINT=$Q4_SNAP $TMP/bin/fake-weights cold $TMP/out/packed/qwen4-35b-nvidia-8e5a3e90.dgxw.partial" <<<"$N8"; then
    fail T8 "native pack command missing"
  # Since v1.5 a native pack names its packer as the container's does ("dgx-weights sha256:<sha>", no "native "
  # prefix), so the two backends' markers agree for the same binary.
  elif ! grep -qF "dgx-weights sha256:$wsha" <<<"$N8" || grep -qF "native dgx-weights sha256:" <<<"$N8"; then fail T8 "the log does not name the dgx-weights sha256 in the v1.5 form"
  elif [[ "$(grep '^weights.env: ' <<<"$N8")" != "$(grep '^weights.env: ' <<<"$DRY_OUT")" ]]; then
    fail T8 "native weights.env differs from the container dry run's"
  else pass T8 "--native runs the same steps on host paths, the pack with --weights-bin; weights.env unchanged"; fi
fi

# --- T9: --native refusals ------------------------------------------------------------------------------------------
# A real (not dry) native run without a dgx-weights binary stops at the preflight (exit 3) before it writes anything
# but the --out directory; --weights-bin without --native is a usage error (64).
if [[ ! -d "$Q4_SNAP" ]]; then skip T9 "no snapshot"
else
  N9="$(PATH="$TMP/bin:/usr/bin:/bin" bash "$PREP" --native --checkpoint qwen4 --out "$TMP/out9" --hub "$Q4_SNAP" 2>&1)"; N9_RC=$?
  U9="$(PATH="$TMP/bin:$PATH" bash "$PREP" --weights-bin "$TMP/bin/fake-weights" --checkpoint qwen4 --out "$TMP/out9u" \
    --image dgxer-prep:test --dry-run 2>&1)"; U9_RC=$?
  if (( N9_RC != 3 )) || ! grep -q 'needs a dgx-weights binary' <<<"$N9"; then fail T9 "no dgx-weights: rc $N9_RC: $(tail -1 <<<"$N9")"
  elif [[ -e "$TMP/out9/prepare" ]]; then fail T9 "the refused run wrote $TMP/out9/prepare"
  elif (( U9_RC != 64 )); then fail T9 "--weights-bin without --native exited $U9_RC, want 64"
  else pass T9 "--native without dgx-weights stops at the preflight; --weights-bin needs --native"; fi
fi

# --- T10: the pack step's refusal while a dgxer server is live (--check-servers) ----------------------------------------
# Each kind of live server alone makes --check-servers exit 2 and name it; none (and a stale run record) exits 0. A
# stub docker answers `docker ps` per case; the native servers are copies of sleep; the run records live in a scratch
# XDG_STATE_HOME. Needs no snapshot. A real dgx-serve-cuda running on this host fails the "none" case (it is live).
# The check sees every process of the machine, so two runs of this test take turns here: each would meet the other's copy.
exec 9>"/tmp/dgxer-test-t10-$(id -u).lock"; flock -w 120 9 || echo "T10: another run of this test has held its lock for 120 s" >&2
mkdir -p "$TMP/b10" "$TMP/state/dgxer/run"
cat > "$TMP/b10/docker" <<'STUB'
#!/usr/bin/env bash
[[ "$1" == ps ]] || exit 1
if [[ "$*" == *"label=dgxer.run"* ]]; then [[ "${T10_MODE:-}" == label ]] && echo dgxer-qwen4; exit 0; fi
[[ "${T10_MODE:-}" == legacy ]] && echo dgxer-engine
[[ "${T10_MODE:-}" == label ]] && echo dgxer-qwen4
exit 0
STUB
chmod +x "$TMP/b10/docker"
check10() { # name, mode, want rc, want text
  local out rc
  out="$(T10_MODE="$2" XDG_STATE_HOME="$TMP/state" PATH="$TMP/b10:/usr/bin:/bin" bash "$PREP" --check-servers 2>&1)"; rc=$?
  if (( rc != $3 )) || ! grep -qF -- "$4" <<<"$out"; then fail T10 "$1: rc $rc (want $3): $out"; return 1; fi
  return 0
}
cp /bin/sleep "$TMP/b10/my-server"; cp /bin/sleep "$TMP/b10/dgx-serve-cuda-t10"
runs10() { # pid, name: wait until the process runs that program; until then it is still a copy of this shell
  local i; for i in {1..500}; do [[ "$(readlink "/proc/$1/exe" 2>/dev/null)" == "$TMP/b10/$2" ]] && return 0; sleep 0.02; done
  fail T10 "$2 did not start within 10 s"; return 1
}
"$TMP/b10/my-server" 300 9>&- & P_REC=$!
ok10=1
runs10 "$P_REC" my-server || ok10=0
check10 none "" 0 "no dgxer server is live" || ok10=0
check10 label label 2 "a dgxer server container is running (dgxer-qwen4)" || ok10=0
check10 legacy legacy 2 "container dgxer-engine is running" || ok10=0
printf '{"recipe":"qwen4","pid":%s,"exe":"/nonexistent/dgx-serve-cuda","host":"127.0.0.1","port":8100}\n' "$P_REC" > "$TMP/state/dgxer/run/qwen4.json"
check10 stale-record "" 0 "no dgxer server is live" || ok10=0
printf '{\n  "recipe": "qwen4",\n  "pid": %s,\n  "exe": "%s",\n  "host": "127.0.0.1"\n}\n' "$P_REC" "$(readlink -f "$TMP/b10/my-server")" > "$TMP/state/dgxer/run/qwen4.json"
check10 record "" 2 "names a live server (pid $P_REC" || ok10=0
rm -f "$TMP/state/dgxer/run/qwen4.json"
"$TMP/b10/dgx-serve-cuda-t10" 300 9>&- & P_NAT=$!
runs10 "$P_NAT" dgx-serve-cuda-t10 || ok10=0
check10 native "" 2 "a dgxer server process is running (pid $P_NAT" || ok10=0
kill "$P_REC" "$P_NAT" 2>/dev/null; wait "$P_REC" "$P_NAT" 2>/dev/null
check10 none-after "" 0 "no dgxer server is live" || ok10=0
exec 9>&-
(( ok10 )) && pass T10 "--check-servers refuses a labelled container, the legacy name, a live run record and a native dgx-serve-cuda; passes none and a stale record"

# --- T11: the image packages line runs grep in the image (--entrypoint grep; the default entrypoint prints usage) ------
# A stub docker answers the packer label, prints the two packages.tsv rows only when run with --entrypoint grep, and
# fails every other run, so the prepare stops at hub-verify (exit 5) after logging the line.
if [[ ! -d "$Q4_SNAP" ]]; then skip T11 "no snapshot"
else
  mkdir -p "$TMP/b11"
  cat > "$TMP/b11/docker" <<'STUB'
#!/usr/bin/env bash
echo "docker $*" >> "$(dirname "$0")/calls.log"
case "$1" in
  image) printf '%064d\n' 7; exit 0 ;;
  run) if [[ " $* " == *" --entrypoint grep "* ]]; then
         printf 'python3\t3.12.3-0ubuntu2.1\tarm64\tea79\npython3-numpy\t1:1.26.4+ds-6ubuntu1\tarm64\t3c2a\n'; exit 0; fi
       exit 1 ;;
esac
exit 1
STUB
  chmod +x "$TMP/b11/docker"
  N11="$(PATH="$TMP/b11:/usr/bin:/bin" HF_HUB_CACHE="$(dirname "$(dirname "$(dirname "$Q4_SNAP")")")" bash "$PREP" --checkpoint qwen4 --image dgxer:test --out "$TMP/o11" 2>&1)"
  if ! grep -qF '== image packages: python3 3.12.3-0ubuntu2.1 arm64 ea79;python3-numpy 1:1.26.4+ds-6ubuntu1 arm64 3c2a;' <<<"$N11"; then
    fail T11 "no image packages line with both rows: $(grep -m1 'image packages' <<<"$N11")"
  elif ! grep -q -- '--network none --entrypoint grep dgxer:test -E' "$TMP/b11/calls.log"; then fail T11 "the packages run does not pass --entrypoint grep"
  else pass T11 "the image packages line runs grep in the image with --entrypoint grep and logs both rows"; fi
fi

# --- T12: the Hub cache and the host's python3 --------------------------------------------------------------------
# With only XDG_CACHE_HOME set, serve-engine.sh looks for the default checkpoint where `hf download` puts it. The
# directory is empty, so the refusal names the path. No snapshot is needed.
N12="$(env -u HF_HUB_CACHE -u HF_HOME -u MODEL_HOST -u MODEL_REV XDG_CACHE_HOME="$TMP/xdg" PATH="$TMP/bin:$PATH" IMAGE=t12:none DRY_RUN=1 ENGINE=mock bash "$SERVE" 2>&1)"
if grep -qF "no checkpoint at $TMP/xdg/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/" <<<"$N12"; then
  pass T12a "serve-engine.sh's default checkpoint follows XDG_CACHE_HOME"
else fail T12a "the default checkpoint is not under XDG_CACHE_HOME: $(tail -1 <<<"$N12")"; fi
if grep -qF '$XDG_CACHE_HOME/huggingface/hub' < <(sed -n '/--hub DIR/,/--image IMAGE/p' "$PREP"); then
  pass T12b "prepare-weights.sh's help names XDG_CACHE_HOME"
else fail T12b "prepare-weights.sh's --hub help does not name XDG_CACHE_HOME"; fi
# Every native python3 step passes -B, so that no __pycache__ appears in the installed tools directory.
nopyc="$(grep -nE 'run env CUDA_VISIBLE_DEVICES= python3 ' "$PREP" | grep -vE 'python3 (-I )?-B ')"
if [[ -z "$nopyc" ]]; then pass T12c "the native python3 steps write no __pycache__"
else fail T12c "a native python3 step has no -B: $nopyc"; fi

# --- T13: which revision a run uses ----------------------------------------------------------------------------------
# Scratch Hub caches with empty snapshot directories: each run stops at the size check (exit 4) after its first line,
# which names the revision and the reason. No real snapshot is needed.
NEW4=00b1f612ea8c24739c2fc38d010d92ce54349e22 FP4=fffdb878884da620f04712f9f7c787ef8c5cd546
H13="$TMP/hub13"; OLD4_DIR="$H13/models--nvidia--Qwen4-35B-NVFP4/snapshots/$REV" NEW4_DIR="$H13/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/$NEW4"
prep13() { PATH="$TMP/bin:$PATH" HF_HUB_CACHE="$H13" bash "$PREP" --image dgxer-prep:test --dry-run "$@" 2>&1; }
ok13=1
want13() { # name, want rc, want text, arguments
  local out rc n="$1" w="$2" t="$3"; shift 3
  out="$(prep13 "$@")"; rc=$?
  if (( rc != w )) || ! grep -qF -- "$t" <<<"$out"; then fail T13 "$n: rc $rc (want $w), no '$t': $(head -2 <<<"$out" | tr '\n' '|')"; ok13=0; fi
}
want13 "no snapshot names the newest" 3 "(hf download nvidia/Qwen4-35B-A3B-NVFP4 --revision $NEW4)" --checkpoint qwen4 --out "$TMP/o13"
mkdir -p "$OLD4_DIR"
want13 "only the older snapshot" 4 "nvidia/Qwen4-35B-NVFP4 @ $REV (the newest one in the Hub cache)" --checkpoint qwen4 --out "$TMP/o13"
mkdir -p "$NEW4_DIR"
want13 "both snapshots" 4 "nvidia/Qwen4-35B-A3B-NVFP4 @ $NEW4 (the newest one in the Hub cache)" --checkpoint qwen4 --out "$TMP/o13"
want13 "--hub names the older" 4 "@ $REV (--hub names it)" --checkpoint qwen4 --out "$TMP/o13" --hub "$OLD4_DIR"
want13 "--revision names the older" 4 "@ $REV (--revision names it)" --checkpoint qwen4 --out "$TMP/o13" --revision "$REV"
want13 "--revision of another checkpoint" 64 "is not an accepted revision of qwen4" --checkpoint qwen4 --out "$TMP/o13" --revision "$FP4"
mkdir -p "$TMP/p13"; printf 'MODEL_HOST=/x\nMODEL_REV=%s\n' "$REV" > "$TMP/p13/weights.env"
want13 "a prepared directory keeps its revision" 4 "@ $REV ($TMP/p13 was prepared from it)" --checkpoint qwen4 --out "$TMP/p13"
want13 "--revision against a prepared directory" 64 "use another --out" --checkpoint qwen4 --out "$TMP/p13" --revision "$NEW4"
want13 "--hub against a prepared directory" 3 "use another --out for another revision" --checkpoint qwen4 --out "$TMP/p13" --hub "$NEW4_DIR"
want13 "fp4-local at Qwen4" 3 "(hf download nvidia/Qwen4-35B-A3B-FP4-Local --revision $FP4)" --checkpoint qwen4-fp4local --out "$TMP/o13"
want13 "bf16 of fp4-local" 64 "--dense bf16 is for --checkpoint qwen4 only" --checkpoint qwen4-fp4local --dense bf16 --out "$TMP/o13"
(( ok13 )) && pass T13 "a prepared directory keeps its revision; else --revision, --hub, or the newest snapshot present decides"

# --- T14: --checkpoint qwen4-fp4local's plan ---------------------------------------------------------------------------
# Needs the snapshot (Q4F_SNAP). The steps are hub-verify, ple, tokenizer, pack, the row table and the pack read the Hub
# snapshot, and weights.env names the row table, the tokenizer and the template.
Q4F_SNAP=${Q4F_SNAP:-$HOME/.cache/huggingface/hub/models--nvidia--Qwen4-35B-A3B-FP4-Local/snapshots/$FP4}
if [[ ! -d "$Q4F_SNAP" ]]; then skip T14 "no snapshot"
else
  F_OUT="$(PATH="$TMP/bin:$PATH" bash "$PREP" --checkpoint qwen4-fp4local --out "$TMP/out14" --hub "$Q4F_SNAP" \
    --image dgxer-prep:test --skip-hub-verify --dry-run 2>&1)"; F_RC=$?
  steps="$(sed -n 's/^== step \([a-z-]*\):.*/\1/p' <<<"$F_OUT" | grep -xE 'hub-verify|tokenizer|ple|pack' | uniq | tr '\n' ' ')"
  bad=""
  (( F_RC == 0 )) || bad="$bad exit=$F_RC($(tail -1 <<<"$F_OUT"))"
  [[ "$steps" == "hub-verify ple tokenizer pack " ]] || bad="$bad steps='${steps% }'"
  for l in "ple_repack_nvfp4.py /hub/snapshots/$FP4 /out/packed/ple-fffdb878-nvfp4.rows" \
           "DGX_CHECKPOINT=/hub/snapshots/$FP4 --entrypoint /opt/dgxer/qwen4/dgx-weights" \
           "weights.env: PACKED=$TMP/out14/packed/qwen4-35b-fp4local-fffdb878.dgxw" "weights.env: MODEL_REV=$FP4" \
           "weights.env: DGX_PLE_ROWS=/packed/ple-fffdb878-nvfp4.rows" "weights.env: TOKENIZER=$TMP/out14/tokenizer/tokenizer.json" \
           "weights.env: CHAT_TEMPLATE=$Q4F_SNAP/tokenizer-compat/chat_template.jinja"; do
    grep -qF -- "$l" <<<"$F_OUT" || bad="$bad no'$l'"
  done
  if [[ -z "$bad" ]]; then pass T14 "qwen4-fp4local repacks the PLE rows from the Hub snapshot and packs for Qwen4"; else fail T14 "$bad"; fi
fi

# --- T15: serve-engine.sh serves every Qwen4 revision with the Qwen4 server --------------------------------------------
bad=""
for r in "$NEW4" "$REV" "$FP4"; do
  mkdir -p "$FX/hub/snapshots/$r"; : > "$FX/hub/snapshots/$r/config.json"
  S15="$(serve_dry env MODEL_REV="$r" | tail -1)"
  [[ "$S15" == *" --entrypoint /opt/dgxer/qwen4/dgx-serve-cuda "* && "$S15" == *" --model qwen4-35b-nvidia "* ]] || bad="$bad ${r:0:8}"
done
serve_dry env MODEL_REV="$FP4" DENSE_PRECISION=bf16 >/dev/null; (( $? == 3 )) || bad="$bad bf16-of-fp4-local-accepted"
if [[ -z "$bad" ]]; then pass T15 "all three Qwen4 revisions start the Qwen4 server"; else fail T15 "wrong server or model name:$bad"; fi

# --- T15b: a container that already has the name ------------------------------------------------------------------------
# A stub docker holds one stopped container: dgxer's own goes by its id, one without the label stays and stops the start.
B15="$TMP/b15"; mkdir -p "$B15"; bad=""
cat > "$B15/docker" <<'STUB'
#!/usr/bin/env bash
B="$(dirname "$0")"; echo "docker $*" >> "$B/calls.log"
case "$1 $2" in
  "ps -a") case "$(cat "$B/mode")" in own) echo "0123abcd qwen4" ;; foreign) echo "4567cdef " ;; esac ;;
  "ps --format") [[ "$3" != "{{.Names}}" ]] || { cat "$B/runs" 2>/dev/null; exit 0; }
    [[ -e "$B/others" ]] && { cat "$B/others"; exit 0; }      # the new container has ended; these run
    [[ -e "$B/started" ]] && echo "$(cat "$B/started") Up 1 second" ;;
  "run -d") for ((i = 1; i < $#; i++)); do [[ "${!i}" == --name ]] && { j=$((i + 1)); echo "${!j}" > "$B/started"; }; done ;;
esac
exit 0
STUB
chmod +x "$B15/docker"
for m in own foreign none; do
  rm -f "$B15/calls.log" "$B15/started"; echo "$m" > "$B15/mode"
  o15="$(PATH="$B15:/usr/bin:/bin" MODEL_HOST="$FX/hub" MODEL_REV="$NEW4" IMAGE=dgxer-engine:test ENGINE=mock PORT="$((20000 + RANDOM % 9000))" bash "$SERVE" 2>&1)"; rc=$?
  c15="$(cat "$B15/calls.log")"
  case "$m" in
    own) (( rc == 0 )) && grep -qx 'docker rm 0123abcd' <<<"$c15" && grep -q '^docker run -d' <<<"$c15" ;;
    foreign) (( rc == 2 )) && [[ "$o15" == *"is not dgxer's"* ]] && ! grep -q '^docker r' <<<"$c15" ;;
    none) (( rc == 0 )) && ! grep -q '^docker rm' <<<"$c15" ;;
  esac || bad="$bad $m (rc $rc: $o15)"
done
# A dot in NAME is a dot: docker is asked for that name alone, and a running container with another letter there is no
# hindrance; one with this name is. A NAME that docker would refuse stops the start before docker is asked.
start15() { rm -f "$B15/calls.log" "$B15/started"; PATH="$B15:/usr/bin:/bin" NAME="$1" MODEL_HOST="$FX/hub" MODEL_REV="$NEW4" IMAGE=dgxer-engine:test ENGINE=mock PORT="$((20000 + RANDOM % 9000))" bash "$SERVE" 2>&1; }
echo none > "$B15/mode"; echo a-b > "$B15/runs"; o15="$(start15 a.b)"; rc=$?
(( rc == 0 )) && grep -qF -- '--filter name=^/a\.b$ ' "$B15/calls.log" || bad="$bad dot-is-a-pattern (rc $rc: $o15)"
echo a.b > "$B15/runs"; o15="$(start15 a.b)"; rc=$?
(( rc == 2 )) && [[ "$o15" == *"a.b is already running"* ]] || bad="$bad starts-beside-its-own-name (rc $rc: $o15)"
rm "$B15/runs"; echo "a-b Up 5 minutes" > "$B15/others"; o15="$(start15 a.b)"; rc=$?
(( rc == 1 )) && [[ "$o15" != *"started; ready when"* ]] && grep -qx 'docker logs a.b' "$B15/calls.log" || bad="$bad ended-beside-a-similar-name (rc $rc: $o15)"
rm "$B15/others"; o15="$(start15 'a|b')"; rc=$?
(( rc == 2 )) && [[ "$o15" == *"is no name for a container"* && ! -e "$B15/calls.log" ]] || bad="$bad bad-name (rc $rc: $o15)"
if [[ -z "$bad" ]]; then pass T15b "a stopped container of the same name is removed only when it is dgxer's"; else fail T15b "$bad"; fi

# --- T15c: the server for tests never starts by default, and never under the model's name ------------------------------
bad=""
o15="$(env -u ENGINE PATH="$TMP/bin:$PATH" DRY_RUN=1 IMAGE=dgxer-engine:test MODEL_HOST="$FX/hub" MODEL_REV="$NEW4" bash "$SERVE" 2>&1)" && bad="$bad started-without-ENGINE"
[[ "$o15" == *"ENGINE is required"* ]] || bad="$bad no-reason: $o15"
o15="$(serve_dry env ENGINE=mock MODEL_REV="$NEW4" | tail -1)"
[[ "$o15" == *" --engine mock "* && "$o15" == *" --model mock-echo "* ]] || bad="$bad mock: $o15"
o15="$(serve_dry env ENGINE=mock MODEL_NAME=mine MODEL_REV="$NEW4" | tail -1)"
[[ "$o15" == *" --model mine "* ]] || bad="$bad own-name: $o15"
if [[ -z "$bad" ]]; then pass T15c "ENGINE has no default, and the mock names itself"; else fail T15c "$bad"; fi

# --- T16: a step that fails or is stopped ----------------------------------------------------------------------------
# A small copy of the tools with a manifest of tiny files, and a docker that plays the image: B16 holds its files.
A16="$TMP/t16"; B16="$TMP/b16"; H16="$TMP/h16/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/$NEW4"; O16="$TMP/o16"; P16="$O16/packed/qwen4-35b-nvidia-${NEW4:0:8}.dgxw"
mkdir -p "$A16/tools/weights" "$B16" "$H16/tokenizer-compat"
cp "$PREP" "$A16/tools/"; cp "$ROOT/tools/weights/packs.tsv" "$A16/tools/weights/"; cp -r "$ROOT/docker" "$A16/" 2>/dev/null
echo config > "$H16/config.json"; echo template > "$H16/tokenizer-compat/chat_template.jinja"
echo tok > "$B16/tokenizer.json"
{ printf 'DGXW0001\0\0\0\0\0\0\0\0%s' "$NEW4"; head -c 200 /dev/zero; } > "$B16/good"
{ printf 'DGXW0001\0\0\0\0\0\0\0\0%s' "$NEW4"; head -c 200 /dev/zero | tr '\0' x; } > "$B16/bad"
row16() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$(stat -c %s "$3")" "$(sha256sum "$3" | cut -d' ' -f1)"; }
{ row16 hub config.json "$H16/config.json"; row16 hub tokenizer-compat/chat_template.jinja "$H16/tokenizer-compat/chat_template.jinja"
  row16 tokenizer tokenizer.json "$B16/tokenizer.json"; row16 packed "${P16##*/}" "$B16/good"; } > "$A16/tools/weights/qwen4-nvfp4-${NEW4:0:8}.manifest"
cat > "$B16/docker" <<'STUB'
#!/usr/bin/env bash
B="$(dirname "$0")"; echo "docker $*" >> "$B/calls.log"
case "$1" in
  image) printf '%064d\n' 7; exit 0 ;;
  rm) touch "$B/removed-${!#}"; exit 0 ;;
  run) ;;
  *) exit 0 ;;
esac
a=("$@"); for ((i = 0; i < $#; i++)); do
  case "${a[i]}" in --cidfile) [[ ! -e "${a[i+1]}" ]] || { echo "docker: container ID file found" >&2; exit 125; }; echo c16 > "${a[i+1]}" ;;
    -v) [[ "${a[i+1]}" != *:/out ]] || out="${a[i+1]%:/out}" ;; esac
done
case " $* " in
  *" --entrypoint grep "*) exit 0 ;;
  *csf_decode.py*) exit "$(cat "$B/verify" 2>/dev/null || echo 0)" ;;
  *qwen4_tokenizer.py*) cp "$B/tokenizer.json" "$out/tokenizer/" ;;
  *ple_repack_nvfp4.py*) cp "$B/rows" "$out/packed/${!###*/}" ;;
  *" cold "*)
    [[ ! -e "$B/slow" ]] || { head -c 50 "$B/good" > "$out/packed/${!###*/}"; trap '' INT TERM; touch "$B/started"
      for ((i = 0; i < 200; i++)); do [[ ! -e "$B/removed-c16" ]] || exit 137; sleep 0.1; done; exit 0; }
    cp "$B/$(cat "$B/pack" 2>/dev/null || echo good)" "$out/packed/${!###*/}" ;;
esac
STUB
printf '#!/usr/bin/env bash\necho Avail; cat "%s/avail"\n' "$B16" > "$B16/df"
chmod +x "$B16/docker" "$B16/df"; echo 100000000000 > "$B16/avail"
prep16() { PATH="$B16:/usr/bin:/bin" HF_HUB_CACHE="$TMP/h16" XDG_STATE_HOME="$TMP/s16" MIN_MEM_GIB=0 bash "$A16/tools/prepare-weights.sh" --checkpoint qwen4 --image dgxer:test --out "$O16" "$@" 2>&1; }
# want16 RC: the last run ended with it.
want16() { (( N16_RC == $1 )) || bad="$bad [$2: exit $N16_RC, want $1: $(tail -2 <<<"$N16" | tr '\n' '|')]"; }
if ! live="$(PATH="$B16:/usr/bin:/bin" bash "$PREP" --check-servers 2>&1)"; then skip T16 "a dgxer server runs here: $live"
else
  bad=""
  N16="$(prep16)"; N16_RC=$?; want16 0 first; cmp -s "$P16" "$B16/good" || bad="$bad no-pack"
  N16="$(prep16)"; N16_RC=$?; want16 0 again; grep -q 'step pack: done earlier, skipped' <<<"$N16" || bad="$bad not-skipped"
  # A pack with a wrong hash: the earlier pack stays, and the next run packs again.
  echo bad > "$B16/pack"; N16="$(prep16 --redo pack)"; N16_RC=$?; want16 5 bad-pack
  cmp -s "$P16" "$B16/good" || bad="$bad bad-pack-replaced-the-good-one"
  [[ ! -e "$O16/prepare/pack.done" ]] || bad="$bad pack-marker-stays"
  rm "$B16/pack"; N16="$(prep16)"; N16_RC=$?; want16 0 repack; grep -q 'step pack: done in' <<<"$N16" || bad="$bad not-packed-again"
  # A failed check of the download is made again, and only a wrong file asks for a new download.
  echo 1 > "$B16/verify"; N16="$(prep16 --redo hub-verify)"; N16_RC=$?; want16 5 bad-hub; grep -q 'download it again' <<<"$N16" || bad="$bad no-download-again"
  N16="$(prep16)"; N16_RC=$?; want16 5 bad-hub-again
  echo 125 > "$B16/verify"; N16="$(prep16)"; N16_RC=$?; want16 5 docker-failed
  if grep -q 'download it again' <<<"$N16" || ! grep -q 'could not run (exit code 125' <<<"$N16"; then bad="$bad docker-error-blames-the-download"; fi
  rm "$B16/verify"; N16="$(prep16)"; N16_RC=$?; want16 0 hub-ok
  if [[ -z "$bad" ]]; then pass T16 "a failed step leaves no marker and no bad pack, and names the right reason"; else fail T16 "$bad"; fi

  # --- T16b: a finished pack and another packer, on a disk with too little room for a second pack ----------------------
  # After an update the packer is another one. A released pack counts as written: it is hashed before the disk is looked
  # at. Every other pack still has to be written, so the disk check stops the run and the pack stays as it is.
  bad=""; other() { sed -i 's/^image .*/image dgx-weights sha256:another/' "$O16/prepare/pack.done"; }
  release16() { printf 'qwen4\t%s\t%s\t%s\ttest\n' "${P16##*/}" "$(sha256sum < "$1" | cut -c1-64)" "$(stat -c %s "$1")" > "$A16/tools/weights/packs.tsv"; }
  has16() { grep -qF -- "$1" <<<"$N16" || bad="$bad [$2: no '$1']"; }
  cp "$A16/tools/weights/packs.tsv" "$TMP/packs16"; echo 1000000 > "$B16/avail"; release16 "$B16/good"
  other; was="$(stat -c '%i %Y %s' "$P16")"; : > "$B16/calls.log"
  N16="$(prep16 --dry-run)"; N16_RC=$?; want16 0 dry-other-packer; has16 'a real run hashes' dry-other-packer
  grep -q sha256:another "$O16/prepare/pack.done" || bad="$bad dry-run-changed-the-marker"
  N16="$(prep16)"; N16_RC=$?; want16 0 released; has16 'is the released pack' released; has16 'disk: 0.0 GiB still to write' released
  has16 'step pack: done earlier, skipped' released; [[ "$(stat -c '%i %Y %s' "$P16")" == "$was" ]] || bad="$bad released:touched"
  ! grep -q ' cold ' "$B16/calls.log" || bad="$bad released:packed"
  # A listed pack that is damaged: the size is right, the content is not.
  other; cp "$B16/bad" "$P16"; N16="$(prep16)"; N16_RC=$?; want16 4 damaged; has16 'not enough free disk' damaged
  (( $(grep -c 'hashing the pack' <<<"$N16") == 1 )) || bad="$bad damaged:hashed-not-once"
  echo 100000000000 > "$B16/avail"; N16="$(prep16)"; N16_RC=$?; want16 0 damaged-with-room; cmp -s "$P16" "$B16/good" || bad="$bad damaged:not-packed-again"
  (( $(grep -c 'hashing the pack' <<<"$N16") == 1 )) || bad="$bad damaged-with-room:hashed-not-once"
  # A listed pack of the wrong size, and a pack that no list names.
  echo 1000000 > "$B16/avail"; other; head -c 100 "$B16/good" > "$P16"; N16="$(prep16)"; N16_RC=$?; want16 4 wrong-size; has16 'not enough free disk' wrong-size
  cp "$B16/good" "$P16"; other; : > "$A16/tools/weights/packs.tsv"; N16="$(prep16)"; N16_RC=$?; want16 4 not-listed; has16 'not enough free disk' not-listed
  release16 "$B16/good"; N16="$(prep16 --redo pack)"; N16_RC=$?; want16 4 redo; has16 'not enough free disk' redo
  # A first preparation stops on too little disk, in a dry run too.
  mv "$O16" "$O16.kept"; for x in --dry-run ""; do N16="$(prep16 $x)"; N16_RC=$?; want16 4 "first${x}"; has16 'not enough free disk' "first${x}"; done
  rm -r "${O16:?}"; mv "$O16.kept" "$O16"; cp "$TMP/packs16" "$A16/tools/weights/packs.tsv"; echo 100000000000 > "$B16/avail"
  N16="$(prep16 --redo pack)"; N16_RC=$?; want16 0 back
  if [[ -z "$bad" ]]; then pass T16b "another packer: a released pack needs no disk; a damaged, short, unlisted or missing one does"; else fail T16b "$bad"; fi

  # --- T17: stopped during the pack, for each signal; then the leftover does not count against the disk ----------------
  bad=""
  for sig in INT TERM HUP; do
    rm -f "$B16"/removed-* "$B16/started"; touch "$B16/slow"; : > "$B16/calls.log"
    ( trap - INT TERM HUP; exec env --default-signal=INT,TERM,HUP PATH="$B16:/usr/bin:/bin" HF_HUB_CACHE="$TMP/h16" XDG_STATE_HOME="$TMP/s16" MIN_MEM_GIB=0 \
        bash "$A16/tools/prepare-weights.sh" --checkpoint qwen4 --image dgxer:test --out "$O16" --redo pack ) > "$TMP/n17" 2>&1 &
    pid=$!
    for ((i = 0; i < 100; i++)); do [[ ! -e "$B16/started" ]] || break; sleep 0.1; done
    t0=$SECONDS; kill -"$sig" "$pid"; wait "$pid"; rc=$?
    case "$sig" in INT) w=130 ;; TERM) w=143 ;; HUP) w=129 ;; esac
    (( rc == w && SECONDS - t0 < 10 )) || bad="$bad $sig:exit=$rc,$((SECONDS - t0))s"
    grep -qx 'docker rm -f c16' "$B16/calls.log" || bad="$bad $sig:container-stays"
    flock -n "$O16/prepare/lock" true || bad="$bad $sig:lock-held"
    [[ -f "$P16.partial" ]] || bad="$bad $sig:no-leftover-to-test"
  done
  # The run needs 4 GiB and a little more. A leftover of 1 GiB on that disk is removed first.
  rm -f "$B16/slow" "$B16/df"
  printf '#!/usr/bin/env bash\necho Avail; if [[ -e "%s" ]]; then echo 4000000000; else echo 5000000000; fi\n' "$P16.partial" > "$B16/df"; chmod +x "$B16/df"
  truncate -s 1000000000 "$P16.partial"
  N16="$(prep16 --dry-run)"; N16_RC=$?; want16 0 dry; [[ -f "$P16.partial" ]] || bad="$bad dry-run-removed-it"
  N16="$(prep16)"; N16_RC=$?; want16 0 after-stop; cmp -s "$P16" "$B16/good" || bad="$bad no-pack-after-stop"
  if [[ -z "$bad" ]]; then pass T17 "a stopped preparation removes its container, frees the lock, and the next run makes room and goes on"; else fail T17 "$bad"; fi

  # --- T17b: the PLE rows of an FP4-Local checkpoint -------------------------------------------------------------------
  # Their size is as pinned and their content is damaged: the rows alone are written again. Another packer changes nothing
  # for them.
  bad=""; H17="$TMP/h16/models--nvidia--Qwen4-35B-A3B-FP4-Local/snapshots/$FP4" O16="$TMP/o17b" R17="$TMP/o17b/packed/ple-${FP4:0:8}-nvfp4.rows"
  mkdir -p "$H17/tokenizer-compat"; echo config > "$H17/config.json"; echo template > "$H17/tokenizer-compat/chat_template.jinja"
  printf '#!/usr/bin/env bash\necho Avail; cat "%s/avail"\n' "$B16" > "$B16/df"
  head -c 300 /dev/zero | tr '\0' r > "$B16/rows"
  { printf 'DGXW0001\0\0\0\0\0\0\0\0%s' "$FP4"; head -c 200 /dev/zero; } > "$B16/goodf"; echo goodf > "$B16/pack"
  { row16 hub config.json "$H17/config.json"; row16 hub tokenizer-compat/chat_template.jinja "$H17/tokenizer-compat/chat_template.jinja"
    row16 tokenizer tokenizer.json "$B16/tokenizer.json"; printf 'packed\t%s\t300\t-\npacked\tqwen4-35b-fp4local-%s.dgxw\t-\t-\n' "${R17##*/}" "${FP4:0:8}"; } > "$A16/tools/weights/qwen4-fp4local-${FP4:0:8}.manifest"
  rows17() { : > "$B16/calls.log"; N16="$(prep16 --checkpoint qwen4-fp4local)"; N16_RC=$?; want16 0 "$1"; cmp -s "$R17" "$B16/rows" || bad="$bad $1:wrong-rows"
    (( $(grep -c ple_repack_nvfp4.py "$B16/calls.log") == $2 && $(grep -c ' cold ' "$B16/calls.log") == $3 )) || bad="$bad $1:$(grep -cE 'ple_repack|cold' "$B16/calls.log")-files-written"; }
  rows17 rows-first 1 1
  rows17 rows-again 0 0; (( $(grep -c 'hashing the packed file' <<<"$N16") == 2 )) || bad="$bad rows:not-each-hashed-once"
  printf x | dd of="$R17" bs=1 seek=50 conv=notrunc status=none; rows17 rows-damaged 1 0
  sed -i 's/^image .*/image dgx-weights sha256:another/' "$O16/prepare/ple.done" "$O16/prepare/pack.done"; rows17 rows-other-packer 0 1
  rm "$B16/pack"
  if [[ -z "$bad" ]]; then pass T17b "damaged PLE rows are written again, and sound ones stay"; else fail T17b "$bad"; fi
fi

# --- T18: --checkpoint muse, native: two packs from two repositories --------------------------------------------------
# A scratch tree with small manifests, and a stand-in for Muse's packer. It writes FILE.part and renames it, prints the
# packer's line, and fails as $A18/fault says: at the checkpoint's or the drafter's pack, or without its line.
A18="$TMP/a18" O18="$TMP/o18" H18="$TMP/h18"
MR=10be8b0abc62ea899ac715f7d9ad29517b203604 DR=29586efd3008f8df8f0c6fd573ec283e3cd85e43
MS="$H18/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4/snapshots/$MR" DS="$H18/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant/snapshots/$DR"
MP="$O18/packed/muse-glimmer-1.5-30b-10be8b0a.dgxw" DP="$O18/packed/muse-glimmer-1.5-30b-drafter-29586efd.dgxw"
mkdir -p "$A18/tools/weights" "$MS" "$DS"
cp "$PREP" "$ROOT/tools/csf_decode.py" "$A18/tools/"; cp "$ROOT/tools/weights/packs.tsv" "$A18/tools/weights/"
echo model > "$MS/config.json"; echo draft > "$DS/config.json"
row18() { printf 'hub\tconfig.json\t%s\t%s\npacked\t%s\t-\t-\n' "$(stat -c %s "$1/config.json")" "$(sha256sum < "$1/config.json" | cut -c1-64)" "$2"; }
row18 "$MS" "${MP##*/}" > "$A18/tools/weights/muse-10be8b0a.manifest"
row18 "$DS" "${DP##*/}" > "$A18/tools/weights/muse-drafter-29586efd.manifest"
cat > "$A18/packer" <<'STUB'
#!/usr/bin/env bash
A="$(dirname "$0")"; echo "$*" >> "$A/calls.log"; fault="$(cat "$A/fault" 2>/dev/null)"
[[ "$1" == write ]] || exit 64
kind=model; [[ "${4:-}" != --drafter ]] || kind=drafter
rev="${2##*/}"; [[ "$fault" != "$kind-revision" ]] || rev="${rev//8/9}"
{ printf 'DGXW0001\3\0\0\0\1\0\0\0%s' "$rev"; head -c 40 /dev/zero; echo "$kind"; } > "$3.part"
[[ "$fault" != "$kind" ]] || { echo "MUSE PACK write: FAILED: stand-in" >&2; exit 1; }
mv "$3.part" "$3"
[[ "$fault" == "$kind-silent" ]] || echo "MUSE PACK write: OK: 1 tensors, 1 entries, 9 bytes in 0.1 s, revision ${2##*/}"
STUB
chmod +x "$A18/packer"
prep18() { PATH="$TMP/bin:$PATH" HF_HUB_CACHE="$H18" XDG_STATE_HOME="$TMP/s18" bash "$A18/tools/prepare-weights.sh" --checkpoint muse --native --weights-bin "$A18/packer" --out "$O18" "$@" 2>&1; }
# want18 RC NAME: the last run ended with it.
want18() { (( N18_RC == $1 )) || bad="$bad [$2: exit $N18_RC, want $1: $(tail -2 <<<"$N18" | tr '\n' '|')]"; }
bad=""
N18="$(prep18 --dry-run)"; N18_RC=$?; want18 0 dry; [[ ! -e "$O18" ]] || bad="$bad dry-run-wrote"
# The drafter's pack fails: no weights.env, although the model's pack is there. The next run packs the drafter only.
echo drafter > "$A18/fault"; N18="$(prep18)"; N18_RC=$?; want18 5 drafter-fails
[[ -f "$MP" && ! -e "$DP" && ! -e "$O18/weights.env" ]] || bad="$bad half-a-preparation-counts"
[[ -f "$DP.partial.part" ]] || bad="$bad no-leftover-to-test"
rm "$A18/fault"; : > "$A18/calls.log"; N18="$(prep18)"; N18_RC=$?; want18 0 goes-on
[[ "$(cat "$A18/calls.log")" == "write $DS $DP.partial --drafter" ]] || bad="$bad packed-again:$(tr '\n' '|' < "$A18/calls.log")"
[[ -f "$DP" && ! -e "$DP.partial.part" ]] || bad="$bad leftover-stays"
for l in "MODEL_HOST=${MS%/snapshots/*}" "MODEL_REV=$MR" "PACKED=$MP" "DRAFTER_HOST=${DS%/snapshots/*}" "DRAFTER_REV=$DR" "DRAFTER_PACKED=$DP" TOKENIZER= CHAT_TEMPLATE= DGX_PLE_ROWS= DENSE_PRECISION=; do
  grep -qxF -- "$l" "$O18/weights.env" || bad="$bad no'$l'"
done
grep -qx "revision $DR" "$O18/prepare/drafter-pack.done" && grep -qx "revision $MR" "$O18/prepare/pack.done" || bad="$bad markers"
: > "$A18/calls.log"; N18="$(prep18)"; N18_RC=$?; want18 0 again; [[ ! -s "$A18/calls.log" ]] || bad="$bad packed-a-third-time"
# A damaged pack of the same packer, with its size and header as they were: that pack alone is written again. A dry run
# only says that a real run looks.
for p in "$MP" "$DP"; do
  cp "$p" "$TMP/good18"; printf x | dd of="$p" bs=1 seek=70 conv=notrunc status=none
  [[ "$(stat -c %s "$p")" == "$(stat -c %s "$TMP/good18")" ]] && ! cmp -s "$p" "$TMP/good18" || bad="$bad damage-not-as-planned"
  N18="$(prep18 --dry-run)"; N18_RC=$?; want18 0 "damaged-dry"; grep -q 'a real run hashes the pack' <<<"$N18" || bad="$bad dry-run-silent-on-the-hash"
  : > "$A18/calls.log"; N18="$(prep18)"; N18_RC=$?; want18 0 "damaged-${p##*/}"
  cmp -s "$p" "$TMP/good18" || bad="$bad damaged-pack-used:${p##*/}"
  [[ "$(wc -l < "$A18/calls.log")" == 1 ]] || bad="$bad damaged:$(wc -l < "$A18/calls.log")-packs-written"
  (( $(grep -c 'hashing the pack' <<<"$N18") == 2 )) || bad="$bad damaged:not-each-hashed-once"
done
: > "$A18/calls.log"
# A lost drafter pack is written again; the model's stays.
rm "$DP"; N18="$(prep18)"; N18_RC=$?; want18 0 lost; [[ -f "$DP" && "$(wc -l < "$A18/calls.log")" == 1 ]] || bad="$bad lost-drafter"
# Another packer: packs that the list names stay, each hashed under its own name; the released list names both real ones.
for x in "pack.done $MP" "drafter-pack.done $DP"; do sed -i 's/^image .*/image dgx-weights sha256:another/' "$O18/prepare/${x%% *}"
  printf 'muse\t%s\t%s\t-\ttest\n' "${x##*/}" "$(sha256sum < "${x#* }" | cut -c1-64)"; done > "$A18/tools/weights/packs.tsv"
: > "$A18/calls.log"; N18="$(prep18)"; N18_RC=$?; want18 0 listed; [[ ! -s "$A18/calls.log" ]] || bad="$bad listed-packed-again"
(( $(grep -c 'is the released pack' <<<"$N18") == 2 )) || bad="$bad listed-not-both"
for x in "$MP" "$DP"; do awk -F'\t' -v f="${x##*/}" '$1 == "muse" && $2 == f && $3 ~ /^[0-9a-f]+$/ && length($3) == 64 {n++} END {exit n != 1}' "$ROOT/tools/weights/packs.tsv" || bad="$bad no-row-for-${x##*/}"; done
# A packer that does not say OK, or writes another revision, does not replace the good pack.
for f in model-silent drafter-silent model-revision drafter-revision; do
  s=pack p="$MP"; [[ "$f" == model* ]] || s=drafter-pack p="$DP"
  was="$(stat -c %i "$p")"; echo "$f" > "$A18/fault"; N18="$(prep18 --redo "$s")"; N18_RC=$?; want18 5 "$f"
  [[ "$(stat -c %i "$p")" == "$was" ]] || bad="$bad $f:replaced"
  rm "$A18/fault"; N18="$(prep18)"; N18_RC=$?; want18 0 "after-$f"
done
if [[ -z "$bad" ]]; then pass T18 "muse packs the model and its drafter, goes on after a stop, and names both only when both are whole"; else fail T18 "$bad"; fi

# --- T19: muse without its drafter, with a wrong one, and in the container ---------------------------------------------
bad=""
echo wrong > "$DS/config.json"; N18="$(prep18 --redo drafter-verify)"; N18_RC=$?; want18 5 wrong-content; grep -q 'download it again' <<<"$N18" || bad="$bad no-download-again"
echo "too long" > "$DS/config.json"; N18="$(prep18)"; N18_RC=$?; want18 4 wrong-size; grep -q "the drafter's config.json" <<<"$N18" || bad="$bad does-not-name-the-drafter"
echo draft > "$DS/config.json"
# MIN_MEM_GIB is a plain number of GiB: anything else is refused by name before a step runs.
for x in 1+2 90GiB 090 -1 'a[$(touch "$TMP/ran")]'; do
  : > "$A18/calls.log"; N18="$(MIN_MEM_GIB="$x" prep18 --redo pack)"; N18_RC=$?; want18 64 "MIN_MEM_GIB=$x"
  grep -q 'MIN_MEM_GIB takes a whole number of GiB' <<<"$N18" && [[ ! -s "$A18/calls.log" ]] || bad="$bad MIN_MEM_GIB=$x-taken"
done
[[ ! -e "$TMP/ran" ]] || bad="$bad MIN_MEM_GIB-ran-a-command"
# A variable MF in the user's shell does not take the place of the manifest: the short file is still found.
echo "too long" > "$MS/config.json"; N18="$(MF=/dev/null prep18)"; N18_RC=$?; want18 4 foreign-MF; grep -q 'differs from the pinned sizes' <<<"$N18" || bad="$bad foreign-MF-hides-a-wrong-file"
echo model > "$MS/config.json"; mv "$DS" "$DS.away"; N18="$(prep18)"; N18_RC=$?; want18 3 no-drafter
grep -qF "(hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --revision $DR)" <<<"$N18" || bad="$bad no-download-hint"
mv "$DS.away" "$DS"
N18="$(prep18 --drafter-hub "$MS")"; N18_RC=$?; want18 3 model-as-drafter
N18="$(prep18 --drafter-revision "$MR")"; N18_RC=$?; want18 64 another-revision
N18="$(prep18 --drafter-revision "$DR")"; N18_RC=$?; want18 0 its-revision
N18="$(PATH="$TMP/bin:$PATH" HF_HUB_CACHE="$H18" bash "$A18/tools/prepare-weights.sh" --checkpoint muse --image dgxer:test --out "$TMP/o19" --dry-run 2>&1)"; N18_RC=$?; want18 0 container-dry
for l in "/drafter:ro" "--runtime runc -e NVIDIA_VISIBLE_DEVICES=void --network none --entrypoint /opt/dgxer/muse/dgx-weights dgxer:test write /hub/snapshots/$MR /out/packed/${MP##*/}.partial" \
         "write /drafter/snapshots/$DR /out/packed/${DP##*/}.partial --drafter"; do
  grep -qF -- "$l" <<<"$N18" || bad="$bad no'$l'"
done
! grep -q -- '--gpus' <<<"$N18" || bad="$bad takes-the-GPU"
mkdir -p "$FX/hub/snapshots/$MR"; : > "$FX/hub/snapshots/$MR/config.json"
S19="$(serve_dry env MODEL_REV="$MR")"; (( $? == 3 )) && grep -q 'dgxer start --recipe muse-nvfp4' <<<"$S19" || bad="$bad serve-engine-takes-muse"
if [[ -z "$bad" ]]; then pass T19 "muse names a missing or wrong drafter, packs without the GPU, and serve-engine.sh refuses it"; else fail T19 "$bad"; fi

(( SKIPPED == 0 )) || echo "$SKIPPED tests skipped, see above; most need the Qwen4 snapshot (Q4_SNAP)"
exit "$FAILED"
