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
skip() { echo "SKIP $1: $2"; }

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
if [[ -z "$bad" ]]; then pass T3 "serve-engine.sh mounts TOKENIZER and CHAT_TEMPLATE read-only and passes them"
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
  elif ! grep -qF "native dgx-weights sha256:$wsha" <<<"$N8"; then fail T8 "the log does not name the dgx-weights sha256"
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

exit "$FAILED"
