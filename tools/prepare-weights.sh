#!/usr/bin/env bash
# Turns a Hub snapshot of one of five checkpoints into the files dgx-serve-cuda reads, in one command.
#
# Revisions. Each checkpoint has a list of accepted revisions, the newest first (checkpoint_revs below). A run uses the
# one --revision names, or without it:
#   1. the revision OUT was prepared from (MODEL_REV in OUT/weights.env, or the decoded snapshot of an unfinished
#      fp4local run), so an update of dgxer downloads nothing and packs nothing again;
#   2. else the one --hub names;
#   3. else the newest one whose snapshot is in the Hub cache; with none there, the run stops and names the newest.
# One --out directory holds one revision. To move to a newer one, prepare it into another --out directory.
#
# --checkpoint fp4local (the default): nvidia/Qwen3.8-Flash-Next-FP4-Local at revision
# 3c1a551a78413644741ed0057952b51e4d9df940 (or b9ce18a6887e18c089fdea8509a33e63429a3300, the same weights), in three
# steps:
#   1. the CSF-decoded snapshot  (tools/csf_decode.py)          OUT/models--nvidia--Qwen3.8-Flash-Next-FP4-Local-csfdecoded/
#   2. the PLE row table         (tools/ple_repack_nvfp4.py)    OUT/packed/ple-<revision>-nvfp4.rows
#   3. the packed weight file    (dgx-weights cold, on the GPU) OUT/packed/qwen38-flash-next-fp4local.dgxw
# and writes OUT/weights.env, the MODEL_HOST, MODEL_REV, PACKED and DGX_PLE_ROWS settings for tools/serve-engine.sh
# (and TOKENIZER and CHAT_TEMPLATE empty: see --checkpoint qwen4). <revision> is its first eight characters.
#
# --checkpoint nvfp4: nvidia/Qwen3.8-Flash-Next-NVFP4 at revision fc694b54fb0174e0913e6adf86691ef85a4ead47. Nothing
# is decoded or repacked, so there is one step:
#   1. the packed weight file    (dgx-weights cold, on the GPU) OUT/packed/qwen38-flash-next-nvfp4.dgxw
# and writes OUT/weights.env with MODEL_HOST (the Hub cache's repository directory), MODEL_REV, PACKED and an empty
# DGX_PLE_ROWS. The server reads the PLE rows from the checkpoint's own shards, so keep the Hub snapshot. The empty
# DGX_PLE_ROWS= clears a value left in the shell by an fp4local weights.env; the server treats empty as unset. The
# snapshot must be a Hub-cache snapshot (from `hf download`), not a --local-dir copy, because the server opens it by
# revision.
#
# --checkpoint qwen4: nvidia/Qwen4-35B-A3B-NVFP4 at revision 00b1f612ea8c24739c2fc38d010d92ce54349e22 (or, under its
# earlier name nvidia/Qwen4-35B-NVFP4, 8e5a3e908c39c939720386f56dccabdcc4da79d1), in two steps:
#   1. the tokenizer             (tools/qwen4_tokenizer.py)     OUT/tokenizer/tokenizer.json, tokenizer-data.json
#   2. the packed weight file    (dgx-weights cold, on the GPU) OUT/packed/qwen4-35b-nvidia-<revision>.dgxw
# and writes OUT/weights.env as for nvfp4 (keep the Hub-cache snapshot: the server reads its PLE rows), plus
# TOKENIZER (the converted tokenizer) and CHAT_TEMPLATE (the snapshot's tokenizer-compat/chat_template.jinja). The
# prep image must be built for Qwen4 (DGX_MODEL=qwen4), so that its dgx-weights packs this model.
#
# --checkpoint qwen4 --dense bf16 (EXPERIMENTAL; FP8 stays the default): the same steps, but the pack keeps Qwen4's
# dense weights and MTP experts in native BF16 (dgx-weights cold --dense-bf16-native) instead of FP8 128x128 blocks:
#   2. the packed weight file    (dgx-weights cold, on the GPU) OUT/packed/qwen4-35b-nvidia-<revision>-bf16.dgxw
# about 25.8 GB instead of 22.6 GB. weights.env adds DENSE_PRECISION=bf16, which tools/serve-engine.sh turns into
# the server's --qwen4-dense-precision bf16 (the server refuses a BF16 pack served as FP8, and the reverse).
#
# --checkpoint qwen4-fp4local: nvidia/Qwen4-35B-A3B-FP4-Local at revision fffdb878884da620f04712f9f7c787ef8c5cd546, in
# three steps:
#   1. the PLE row table         (tools/ple_repack_nvfp4.py)    OUT/packed/ple-fffdb878-nvfp4.rows
#   2. the tokenizer             (tools/qwen4_tokenizer.py)     OUT/tokenizer/tokenizer.json, tokenizer-data.json
#   3. the packed weight file    (dgx-weights cold, on the GPU) OUT/packed/qwen4-35b-fp4local-fffdb878.dgxw
# and writes OUT/weights.env as for qwen4, with DGX_PLE_ROWS naming the row table. Keep the Hub-cache snapshot: the
# server reads the checkpoint's configuration and tensor list from it. The prep image must be built for Qwen4.
#
# --checkpoint muse: meta-models/Muse-Glimmer-1.5-30B-NVFP4 at revision 10be8b0abc62ea899ac715f7d9ad29517b203604 and its
# drafter, meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant at revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43, in two
# steps, both without the GPU:
#   1. the packed weight file    (dgx-weights write)            OUT/packed/muse-glimmer-1.5-30b-<revision>.dgxw
#   2. the drafter's             (dgx-weights write --drafter)  OUT/packed/muse-glimmer-1.5-30b-drafter-<revision>.dgxw
# and writes OUT/weights.env, only after both, with MODEL_HOST, MODEL_REV and PACKED as above, and DRAFTER_HOST,
# DRAFTER_REV and DRAFTER_PACKED. `dgxer start` reads it; tools/serve-engine.sh does not serve this model. Keep both
# Hub-cache snapshots: the server reads the configurations and the tokenizer from them.
#
# One --out directory holds one checkpoint's preparation; the script refuses a directory prepared for another. A
# --dense bf16 preparation counts as its own checkpoint (qwen4-bf16): give it its own --out.
#
# Every step runs inside the dgxer release image dgxer:<release> (docker/dgxer.Dockerfile: its own python3 and NumPy, the
# decode and repack scripts under /opt/dgxer/tools, and each model's dgx-weights at /opt/dgxer/<model>/dgx-weights),
# so the host needs only bash, coreutils, Docker and the NVIDIA Container Toolkit. With --native the same steps run
# on the host instead (what `dgxer prepare --backend native` uses): the scripts under tools/ with the host's python3
# (NumPy too for the ple step), and the pack with a dgx-weights binary built for the checkpoint's model
# (--weights-bin; install.sh installs it as dgx-weights-<model>). The checks, the step markers and weights.env are the
# same either way.
#
# The pack marker names the packer: "dgx-weights sha256:<sha>", the binary's own sha256 (native), or the one the image
# labels dgxer.<model>.dgx-weights.sha256 (container), so a native and a container pack by the same binary agree and a
# new image with the same packer does not repack. Every run hashes a finished pack once (about a minute per 20 GB) before it
# keeps it, and so it does with the PLE rows: size and header do not show damaged weights. A pack stays when its content is a released one
# (tools/weights/packs.tsv lists the sha256 of each released pack per preparation: fp4local, nvfp4, qwen4, qwen4-bf16,
# qwen4-fp4local, muse), or when the same packer made it and its sha256 is the one that the marker recorded then. Anything
# else is packed again. Packs are deterministic across packer builds (checked for v1.4: native packs equal the
# earlier container packs).
#
#   tools/prepare-weights.sh --out DIR [--checkpoint fp4local|nvfp4|qwen4|qwen4-fp4local|muse] [--hub SNAPSHOT_DIR]
#                            [--image IMAGE] [options]
#
#   --out DIR          where the outputs go (created if absent)
#   --checkpoint NAME  fp4local (the default), nvfp4, qwen4, qwen4-fp4local or muse; any other value is refused
#   --revision REV     one of the checkpoint's accepted revisions, in full (default: see "Revisions")
#   --dense fp8|bf16   qwen4 only: the dense weights' precision in the pack (default fp8; bf16 is experimental)
#   --hub DIR          the Hub snapshot directory (default: the checkpoint's snapshot in the Hub cache,
#                      which is $HF_HUB_CACHE, else $HF_HOME/hub, else $XDG_CACHE_HOME/huggingface/hub, else
#                      ~/.cache/huggingface/hub: .../models--<owner>--<name>/snapshots/<revision>, see "Revisions")
#   --drafter-hub DIR  muse only: the drafter's snapshot directory (default: its snapshot in the Hub cache)
#   --drafter-revision REV  muse only: the drafter's revision that the recipe names; another than the one above is refused
#   --image IMAGE      the release image, dgxer:<release> (default $PREP_IMAGE; required one way or the other, unless
#                      --native)
#   --native           run every step on the host, without Docker (see above)
#   --weights-bin PATH --native only: the dgx-weights binary for the checkpoint's model (default: dgx-weights on PATH)
#   --skip-hub-verify  do not hash the Hub snapshot (95 GiB read; 124 GiB for nvfp4, 44 GiB for qwen4, 32 GiB for
#                      qwen4-fp4local, 18 GiB for muse); sizes are still checked
#   --redo STEP        run STEP again even if it is marked done (fp4local: hub-verify, decode, ple, pack; nvfp4:
#                      hub-verify, pack; qwen4: hub-verify, tokenizer, pack; qwen4-fp4local: hub-verify, ple,
#                      tokenizer, pack; muse: hub-verify, drafter-verify, pack, drafter-pack). For decode this re-hashes the decoded shards already there and decodes
#                      only missing ones; delete OUT/models--*-csfdecoded to decode from scratch
#   --jobs N           files hashed at once (default 4)
#   --dry-run          print the plan, the disk budget and the docker commands; write nothing
#   --check-servers    only check that no dgxer server is live (the pack step's refusal): exit 0, or 2 naming each
#
# Resumable: each step leaves OUT/prepare/<step>.done when it has finished and its checks have passed, and is
# skipped on the next run while that marker exists and its outputs still have their pinned sizes. Within the
# decode step, finished shards are kept and only the missing ones are decoded. A step that fails leaves no
# marker, so rerunning the same command continues from it.
#
# Checks (pinned sizes and sha256 in the manifest of the checkpoint and revision, tools/weights/*.manifest):
#   - before anything runs: the Hub snapshot has every pinned file at its pinned size, and the output file system
#     has room for every output still to be written plus a margin (2% + 4 GiB);
#   - hub-verify: the sha256 of every Hub file;
#   - decode (fp4local): each decoded shard's sha256, computed while it is written, and the sha256 of the other
#     decoded files, against the manifest's `decoded` rows (the hashes of a reference decode of this revision);
#   - tokenizer (Qwen4): each output's size and sha256, against the manifest's `tokenizer` rows;
#   - ple (the FP4-Local checkpoints) and pack: the output's size (when the manifest does not pin it yet, that the file is not
#     empty); its sha256 is recorded in OUT/packed/SHA256SUMS and compared with the manifest when the manifest pins
#     one;
#   - pack: the packed file's magic and checkpoint revision. dgx-serve-cuda checks its header hash at every boot.
# The pack loads the whole model onto the GPU (about 75 GB plus an 8 GB reserve): it refuses to start with less
# than 90 GiB MemAvailable (MIN_MEM_GIB) or while the dgxer-engine container runs, and warns when other processes
# already use the GPU. Muse's packs need no GPU and little memory (4 GiB MemAvailable), and may be written while a server
# runs.
#
# Step times go to OUT/prepare/steps.tsv (step, status, start, end, seconds) and everything to
# OUT/prepare/prepare-weights.log.
set -euo pipefail

# The accepted revisions of a checkpoint as "revision repository" lines, the newest first.
checkpoint_revs() {
  case "$1" in
    fp4local)
      echo "3c1a551a78413644741ed0057952b51e4d9df940 nvidia/Qwen3.8-Flash-Next-FP4-Local"
      echo "b9ce18a6887e18c089fdea8509a33e63429a3300 nvidia/Qwen3.8-Flash-Next-FP4-Local" ;;
    nvfp4) echo "fc694b54fb0174e0913e6adf86691ef85a4ead47 nvidia/Qwen3.8-Flash-Next-NVFP4" ;;
    qwen4)
      echo "00b1f612ea8c24739c2fc38d010d92ce54349e22 nvidia/Qwen4-35B-A3B-NVFP4"
      echo "8e5a3e908c39c939720386f56dccabdcc4da79d1 nvidia/Qwen4-35B-NVFP4" ;;
    qwen4-fp4local) echo "fffdb878884da620f04712f9f7c787ef8c5cd546 nvidia/Qwen4-35B-A3B-FP4-Local" ;;
    muse) echo "10be8b0abc62ea899ac715f7d9ad29517b203604 meta-models/Muse-Glimmer-1.5-30B-NVFP4" ;;
  esac
}
DEC_REPO_NAME=models--nvidia--Qwen3.8-Flash-Next-FP4-Local-csfdecoded
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SECCOMP="$ROOT/docker/seccomp-io-uring.json"
SERVER_NAME="${SERVER_NAME:-dgxer-engine}"   # the v1.2 server container name, still refused (see live_servers)
PACKS="$ROOT/tools/weights/packs.tsv"   # released pack sha256 per preparation (see above)

OUT="" HUB="" DHUB="" WANT_DREV="" IMAGE="${PREP_IMAGE:-}" SKIP_HUB_VERIFY=0 REDO="" JOBS=4 DRY=0 CHECKPOINT=fp4local WANT_REV="" DENSE=fp8 NATIVE=0 WEIGHTS_BIN=""
MF=""   # another manifest for the helpers below (drafter_mf); never one from the environment
COLD_ARGS=()   # extra dgx-weights cold arguments (--dense bf16: --dense-bf16-native)
MIN_MEM_GIB="${MIN_MEM_GIB:-}"   # the pack step's MemAvailable floor (default: 90, and 4 for muse)
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit "${1:-0}"; }
while (( $# )); do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="${2:-}"; shift $(( $# > 1 ? 2 : 1 )) ;;
    --revision) WANT_REV="${2:?--revision needs a value}"; shift 2 ;;
    --dense) DENSE="${2:-}"; shift $(( $# > 1 ? 2 : 1 )) ;;
    --hub) HUB="$2"; shift 2 ;;
    --drafter-hub) DHUB="$2"; shift 2 ;;
    --drafter-revision) WANT_DREV="${2:?--drafter-revision needs a value}"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --skip-hub-verify) SKIP_HUB_VERIFY=1; shift ;;
    --redo) REDO="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --native) NATIVE=1; shift ;;
    --weights-bin) WEIGHTS_BIN="${2:-}"; shift $(( $# > 1 ? 2 : 1 )) ;;
    --check-servers) CHECK_SERVERS=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "prepare-weights: unknown argument $1" >&2; usage 64 >&2 ;;
  esac
done
# The pack and a server do not fit in memory together, so the pack step refuses while any dgxer server is live. Prints
# one line per live server found; returns 1 if there is any. A server is live when:
#   - a running container carries the label dgxer.run (dgxer start --backend container, tools/serve-engine.sh);
#   - a running container has the v1.2 name SERVER_NAME (default dgxer-engine);
#   - a dgxer run record (${XDG_STATE_HOME:-~/.local/state}/dgxer/run/*.json) names a pid that is alive and still runs
#     the recorded executable (a native server from dgxer start, whatever its file name);
#   - a process's executable is named dgx-serve-cuda or dgx-serve-cuda-* (a server started some other way; the process of
#     a container's server is seen here too).
# --check-servers runs only this check: exit 0 with none live, 2 otherwise (tools/tests/test_prepare_weights.sh T9).
live_servers() {
  local found=0 running e x p rec rpid rexe
  if command -v docker >/dev/null; then
    if running="$(docker ps --filter label=dgxer.run --format '{{.Names}}' 2>/dev/null)" && [[ -n "$running" ]]; then
      echo "a dgxer server container is running ($(tr '\n' ' ' <<<"$running" | sed 's/ $//')); stop it first (dgxer stop, or docker rm -f NAME)"; found=1
    fi
    if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$SERVER_NAME"; then
      echo "container $SERVER_NAME is running; stop it first (docker rm -f $SERVER_NAME)"; found=1
    fi
  fi
  for rec in "${XDG_STATE_HOME:-${HOME:-/nonexistent}/.local/state}"/dgxer/run/*.json; do
    [[ -f "$rec" ]] || continue
    rpid="$(grep -oE '"pid"[[:space:]]*:[[:space:]]*[0-9]+' "$rec" | grep -oE '[0-9]+$' | head -1 || true)"
    rexe="$(grep -oE '"exe"[[:space:]]*:[[:space:]]*"[^"]*"' "$rec" | sed -E 's/.*:[[:space:]]*"(.*)"$/\1/' | head -1 || true)"
    [[ -n "$rpid" && -n "$rexe" ]] || continue
    x="$(readlink "/proc/$rpid/exe" 2>/dev/null)" || continue
    if [[ "$x" == "$rexe" ]]; then echo "dgxer's run record $rec names a live server (pid $rpid, $x); stop it first (dgxer stop)"; found=1; fi
  done
  for e in /proc/[0-9]*/exe; do
    x="$(readlink "$e" 2>/dev/null)" || continue
    case "${x##*/}" in dgx-serve-cuda|dgx-serve-cuda-*)
      p="${e#/proc/}"; echo "a dgxer server process is running (pid ${p%/exe}, $x); stop it first (dgxer stop)"; found=1 ;;
    esac
  done
  return "$found"
}
if [[ -n "${CHECK_SERVERS:-}" ]]; then
  if out="$(live_servers)"; then echo "prepare-weights: no dgxer server is live"; exit 0; fi
  printf 'prepare-weights: %s\n' "$out" >&2; exit 2
fi
# The checkpoint's steps. MODEL is the model whose binaries the image holds at /opt/dgxer/<model>/. DGXW_EST budgets the
# disk while the manifest does not pin the packed file's size: the size of an earlier pack (qwen4-fp4local: qwen4's).
MODEL=qwen38 DGXW_EST=0
case "$CHECKPOINT" in
  fp4local) STEPS=(hub-verify decode ple pack) MANIFEST_NAME=fp4local ;;
  nvfp4) STEPS=(hub-verify pack) MANIFEST_NAME=nvfp4 DGXW_EST=76620234752 ;;
  qwen4) STEPS=(hub-verify tokenizer pack) MANIFEST_NAME=qwen4-nvfp4 DGXW_EST=22582132736 MODEL=qwen4 ;;
  qwen4-fp4local) STEPS=(hub-verify ple tokenizer pack) MANIFEST_NAME=qwen4-fp4local DGXW_EST=22582132736 MODEL=qwen4 ;;
  muse) STEPS=(hub-verify drafter-verify pack drafter-pack) MANIFEST_NAME=muse DGXW_EST=15673511936 MODEL=muse
    MIN_MEM_GIB="${MIN_MEM_GIB:-4}" ;;
  *) echo "prepare-weights: --checkpoint takes fp4local, nvfp4, qwen4, qwen4-fp4local or muse, not '$CHECKPOINT'" >&2; exit 64 ;;
esac
MIN_MEM_GIB="${MIN_MEM_GIB:-90}"
[[ "$MIN_MEM_GIB" =~ ^(0|[1-9][0-9]{0,5})$ ]] || { echo "prepare-weights: MIN_MEM_GIB takes a whole number of GiB, not '$MIN_MEM_GIB'" >&2; exit 64; }
has_step() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }
[[ -z "$DHUB$WANT_DREV" ]] || has_step drafter-pack || { echo "prepare-weights: --drafter-hub and --drafter-revision are for --checkpoint muse only" >&2; exit 64; }
# PREP_KEY names the preparation in OUT/prepare/checkpoint: the checkpoint, or qwen4-bf16 for a BF16 dense pack.
PREP_KEY="$CHECKPOINT"
case "$DENSE" in
  fp8) ;;
  bf16)
    [[ "$CHECKPOINT" == qwen4 ]] || { echo "prepare-weights: --dense bf16 is for --checkpoint qwen4 only" >&2; exit 64; }
    DGXW_EST=25786580992
    COLD_ARGS=(--dense-bf16-native)
    PREP_KEY=qwen4-bf16 ;;
  *) echo "prepare-weights: --dense takes fp8 or bf16, not '$DENSE'" >&2; exit 64 ;;
esac
[[ -n "$OUT" ]] || { echo "prepare-weights: --out DIR is required" >&2; exit 64; }
(( NATIVE )) || [[ -n "$IMAGE" ]] || { echo "prepare-weights: --image IMAGE (or PREP_IMAGE) is required (or --native)" >&2; exit 64; }
(( NATIVE )) || [[ -z "$WEIGHTS_BIN" ]] || { echo "prepare-weights: --weights-bin is for --native only" >&2; exit 64; }
[[ -z "$REDO" || " ${STEPS[*]} " == *" $REDO "* ]] || { echo "prepare-weights: --redo takes one of: ${STEPS[*]}" >&2; exit 64; }
# The Hub cache in Hugging Face's order (`hf download` writes there): HF_HUB_CACHE, HF_HOME/hub, XDG_CACHE_HOME, ~/.cache.
HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}"
# The revision, as "Revisions" above says. rev_repo REV: its repository; fails for a revision that is not accepted.
rev_repo() { checkpoint_revs "$CHECKPOINT" | awk -v r="$1" '$1 == r {print $2; f = 1} END {exit !f}'; }
snapshot_of() { echo "$HUB_CACHE/models--${2//\//--}/snapshots/$1"; }   # snapshot_of REV REPO
REV="" REV_WHY=""
[[ -z "$WANT_REV" ]] || rev_repo "$WANT_REV" >/dev/null || {
  echo "prepare-weights: --revision $WANT_REV is not an accepted revision of $CHECKPOINT ($(checkpoint_revs "$CHECKPOINT" | cut -d' ' -f1 | paste -sd' '))" >&2; exit 64; }
prepared="$(sed -n 's/^MODEL_REV=//p' "$OUT/weights.env" 2>/dev/null | tail -1 || true)"
if [[ -n "$prepared" ]] && rev_repo "$prepared" >/dev/null; then REV="$prepared" REV_WHY="$OUT was prepared from it"; fi
if [[ -z "$REV" ]] && has_step decode; then
  while read -r r _; do
    if [[ -d "$OUT/$DEC_REPO_NAME/snapshots/$r" ]]; then REV="$r" REV_WHY="$OUT holds its decoded snapshot"; break; fi
  done < <(checkpoint_revs "$CHECKPOINT")
fi
if [[ -n "$WANT_REV" ]]; then
  [[ -z "$REV" || "$REV" == "$WANT_REV" ]] || { echo "prepare-weights: --revision $WANT_REV, but $REV_WHY ($REV): use another --out" >&2; exit 64; }
  REV="$WANT_REV" REV_WHY="--revision names it"
fi
if [[ -z "$REV" && -n "$HUB" ]]; then
  REV="$(basename "$(realpath -ms "$HUB")")" REV_WHY="--hub names it"
  rev_repo "$REV" >/dev/null || { echo "prepare-weights: $HUB is not a snapshot of an accepted revision of $CHECKPOINT ($(checkpoint_revs "$CHECKPOINT" | cut -d' ' -f1 | paste -sd' '))" >&2; exit 3; }
fi
if [[ -z "$REV" ]]; then
  while read -r r p; do
    if [[ -d "$(snapshot_of "$r" "$p")" ]]; then REV="$r" REV_WHY="the newest one in the Hub cache"; break; fi
  done < <(checkpoint_revs "$CHECKPOINT")
fi
[[ -n "$REV" ]] || REV="$(checkpoint_revs "$CHECKPOINT" | head -1 | cut -d' ' -f1)"
REPO="$(rev_repo "$REV")"
MANIFEST="$ROOT/tools/weights/$MANIFEST_NAME-${REV:0:8}.manifest"
[[ -f "$MANIFEST" ]] || { echo "prepare-weights: no manifest at $MANIFEST" >&2; exit 3; }
ROWS="ple-${REV:0:8}-nvfp4.rows"
case "$PREP_KEY" in
  fp4local) DGXW=qwen38-flash-next-fp4local.dgxw ;;
  nvfp4) DGXW=qwen38-flash-next-nvfp4.dgxw ;;
  qwen4) DGXW="qwen4-35b-nvidia-${REV:0:8}.dgxw" ;;
  qwen4-bf16) DGXW="qwen4-35b-nvidia-${REV:0:8}-bf16.dgxw" ;;
  qwen4-fp4local) DGXW="qwen4-35b-fp4local-${REV:0:8}.dgxw" ;;
  muse) DGXW="muse-glimmer-1.5-30b-${REV:0:8}.dgxw" ;;
esac
# The drafter of a checkpoint that has one: its revision, repository, manifest, packed file and that file's estimate.
DREV="" DREPO="" DMANIFEST="" DDGXW="" DDGXW_EST=0
if has_step drafter-pack; then
  DREV=29586efd3008f8df8f0c6fd573ec283e3cd85e43 DREPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant DDGXW_EST=1872306176
  DMANIFEST="$ROOT/tools/weights/muse-drafter-${DREV:0:8}.manifest" DDGXW="muse-glimmer-1.5-30b-drafter-${DREV:0:8}.dgxw"
  [[ -z "$WANT_DREV" || "$WANT_DREV" == "$DREV" ]] || { echo "prepare-weights: --drafter-revision $WANT_DREV is not the accepted revision of $DREPO ($DREV)" >&2; exit 64; }
  [[ -f "$DMANIFEST" ]] || { echo "prepare-weights: no manifest at $DMANIFEST" >&2; exit 3; }
fi
HUB="${HUB:-$(snapshot_of "$REV" "$REPO")}"
[[ -d "$HUB" ]] || { echo "prepare-weights: no Hub snapshot at $HUB (hf download $REPO --revision $REV)" >&2; exit 3; }
HUB="$(cd "$HUB" && pwd)"
[[ "$(basename "$HUB")" == "$REV" ]] || { echo "prepare-weights: $HUB is not a snapshot of revision $REV${REV_WHY:+ ($REV_WHY; use another --out for another revision)}" >&2; exit 3; }
has_step decode || [[ "$(basename "$(dirname "$HUB")")" == snapshots ]] || {
  echo "prepare-weights: --checkpoint $CHECKPOINT needs a Hub-cache snapshot (models--${REPO//\//--}/snapshots/$REV, from hf download): the server reads the PLE rows from it" >&2; exit 3; }
if has_step drafter-pack; then
  DHUB="${DHUB:-$(snapshot_of "$DREV" "$DREPO")}"
  [[ -d "$DHUB" ]] || { echo "prepare-weights: no Hub snapshot of the drafter at $DHUB (hf download $DREPO --revision $DREV)" >&2; exit 3; }
  DHUB="$(cd "$DHUB" && pwd)"
  [[ "$(basename "$DHUB")" == "$DREV" && "$(basename "$(dirname "$DHUB")")" == snapshots ]] || {
    echo "prepare-weights: $DHUB is not a Hub-cache snapshot of the drafter's revision $DREV" >&2; exit 3; }
fi
(( DRY )) || mkdir -p "$OUT" || { echo "prepare-weights: cannot create $OUT" >&2; exit 3; }
OUT="$(realpath -m "$OUT")"
DEC_REPO="$OUT/$DEC_REPO_NAME"; DEC="$DEC_REPO/snapshots/$REV"; PK="$OUT/packed"; ST="$OUT/prepare"; TK="$OUT/tokenizer"

# The container sees the Hub snapshot at /hub/snapshots/$REV. An HF-cache snapshot holds relative symlinks into
# ../../blobs, so the whole repository directory is mounted; a plain directory (hf download --local-dir) is mounted
# as the snapshot itself.
if [[ "$(basename "$(dirname "$HUB")")" == snapshots ]]; then HUB_MOUNT=(-v "$(dirname "$(dirname "$HUB")"):/hub:ro")
else HUB_MOUNT=(-v "$HUB:/hub/snapshots/$REV:ro"); fi
[[ -z "$DREV" ]] || HUB_MOUNT+=(-v "$(dirname "$(dirname "$DHUB")"):/drafter:ro")
# The paths a step sees: the container's mount points, or (--native) the host's own paths.
if (( NATIVE )); then P_HUB="$HUB" P_DHUB="$DHUB" P_OUT="$OUT" P_TOOLS="$ROOT/tools"
else P_HUB="/hub/snapshots/$REV" P_DHUB="/drafter/snapshots/$DREV" P_OUT=/out P_TOOLS=/opt/dgxer/tools; fi
C_DEC="$P_OUT/$DEC_REPO_NAME/snapshots/$REV"
# What the ple and pack steps read: the decoded snapshot (fp4local), or the Hub snapshot itself (the others).
C_CKPT="$C_DEC"; has_step decode || C_CKPT="$P_HUB"
# One step at a time (the lock below), so one container name: `docker rm -f dgxer-prep` stops a step. --init: docker's
# init is PID 1 and forwards a signal; the kernel drops an unhandled one for a PID 1. CID names the container that this
# run started, so that an interrupted run removes that one and no other run's.
CID="$ST/container"
RUN=(docker run --rm --init --name dgxer-prep --cidfile "$CID" --user "$(id -u):$(id -g)" -e HOME=/tmp "${HUB_MOUNT[@]}" -v "$OUT:/out")
# step_py SCRIPT ARGS: a prep script, in the prep image or (--native) with the host's python3. No GPU either way.
# -B: no __pycache__ in the installed tools directory. Not -I: the host's NumPy may be in the user's site-packages.
step_py() {
  if (( NATIVE )); then run env CUDA_VISIBLE_DEVICES= python3 -B "$P_TOOLS/$1" "${@:2}"
  else run "${RUN[@]}" --entrypoint python3 "$IMAGE" "$P_TOOLS/$1" "${@:2}"; fi
}

# --- manifest helpers --------------------------------------------------------------------------------------------
mf() { awk -F'\t' -v k="$1" '!/^#/ && $1 == k' "${MF:-$MANIFEST}"; }       # rows of one kind (MF: of another manifest)
msize() { mf "$1" | awk -F'\t' -v p="$2" '$2 == p {print $3}'; }
msha() { mf "$1" | awk -F'\t' -v p="$2" '$2 == p {print $4}'; }
sum_sizes() { awk '{s += $1} END {printf "%d\n", s}'; }
gib() { awk -v b="$1" 'BEGIN {printf "%.1f GiB", b / 2^30}'; }
fsize() { stat -Lc %s "$1" 2>/dev/null || echo -1; }
# size_ok PATH NAME: PATH has the packed file NAME's pinned size or, while the manifest pins none ("-"), is not empty.
size_ok() { local w; w=$(msize packed "$2"); if [[ "$w" == - ]]; then (( $(fsize "$1") > 0 )); else [[ "$(fsize "$1")" == "$w" ]]; fi; }
# dgxw_bytes: the packed file's pinned size, or DGXW_EST while it is not pinned (for the disk budget).
dgxw_bytes() { local w; w=$(msize packed "$DGXW"); [[ "$w" == - ]] && w=$DGXW_EST; echo "$w"; }

# drafter_mf COMMAND...: COMMAND with the drafter's manifest in place of the checkpoint's.
drafter_mf() { local MF="$DMANIFEST"; "$@"; }
ddgxw_bytes() { local w; w=$(drafter_mf msize packed "$DDGXW"); [[ "$w" == - ]] && w=$DDGXW_EST; echo "$w"; }
# What belongs to a pack step: its file and the revision of the snapshot that it reads.
pack_file() { case "$1" in drafter-pack) echo "$DDGXW" ;; ple) echo "$ROWS" ;; *) echo "$DGXW" ;; esac; }
step_rev() { if [[ "$1" == drafter-* ]]; then echo "$DREV"; else echo "$REV"; fi; }

# --- logging and step bookkeeping --------------------------------------------------------------------------------
log() { local m="== $* $(date -Iseconds)"; echo "$m"; (( DRY )) || echo "$m" >> "$ST/prepare-weights.log"; }
show() { printf '   '; printf '%q ' "$@"; echo; }
STEP_PID=
run() {
  local rc=0
  show "$@"; (( DRY )) && return 0
  if [[ "$1" != docker ]]; then "$@" 2>&1 | tee -a "$ST/prepare-weights.log"; return "${PIPESTATUS[0]}"; fi
  rm -f "$CID"
  # In the background: bash runs a trap at once only while it waits for a job.
  { "$@" 2>&1 | tee -a "$ST/prepare-weights.log"; exit "${PIPESTATUS[0]}"; } &
  STEP_PID=$!
  wait "$STEP_PID" || rc=$?
  STEP_PID=
  return "$rc"
}
# stop_step CODE: a signal ended this run, so the container of its step goes too.
stop_step() {
  trap '' INT TERM HUP
  local n
  if [[ -n "$STEP_PID" ]]; then
    for (( n = 0; n < 60; n++ )); do
      [[ ! -s "$CID" ]] || docker rm -f "$(cat "$CID")" >/dev/null 2>&1 || true
      kill -0 "$STEP_PID" 2>/dev/null || break
      sleep 0.5
    done
  fi
  log "stopped; run the same command again to go on" || true
  exit "$1"
}
T0=0
begin() {  # A step that runs again has no result until it ends well.
  T0=$(date +%s); log "step $1: start"
  (( DRY )) || rm -f "$ST/$1.done"
}
finish() {  # finish STEP STATUS [detail]
  local t1; t1=$(date +%s)
  log "step $1: $2 in $((t1 - T0)) s${3:+ ($3)}"
  (( DRY )) || printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$(date -d "@$T0" -Iseconds)" "$(date -d "@$t1" -Iseconds)" "$((t1 - T0))" >> "$ST/steps.tsv"
}
mark() { (( DRY )) || printf 'done %s\nimage %s\nrevision %s\n%s\n' "$(date -Iseconds)" "$IMAGE_ID" "$(step_rev "$1")" "${2:-}" > "$ST/$1.done"; }

# outputs_ok STEP: the step's outputs exist at their pinned sizes (cheap; no hashing).
outputs_ok() {
  case "$1" in
    hub-verify|drafter-verify) return 0 ;;
    decode) mf decoded | while IFS=$'\t' read -r _ p s _; do [[ "$(fsize "$DEC/$p")" == "$s" ]] || { echo "$DEC/$p"; exit 1; }; done >/dev/null ;;
    ple) [[ "$(fsize "$PK/$ROWS")" == "$(msize packed "$ROWS")" ]] ;;
    tokenizer) mf tokenizer | while IFS=$'\t' read -r _ p s _; do [[ "$(fsize "$TK/$p")" == "$s" ]] || exit 1; done ;;
    pack) size_ok "$PK/$DGXW" "$DGXW" ;;
    drafter-pack) drafter_mf size_ok "$PK/$DDGXW" "$DDGXW" ;;
  esac
}
# pack_released FILE SHA: packs.tsv lists SHA for this pack of this preparation (PREP_KEY).
pack_released() { awk -F'\t' -v k="$PREP_KEY" -v f="$1" -v s="$2" '$1 == k && $2 == f && $3 == s {n = 1} END {exit !n}' "$PACKS" 2>/dev/null; }
# is_done STEP [quiet]: marked done, outputs present, and (a pack or the PLE rows) a content that is_done has hashed and
# knows. 2, with quiet: only the hash can tell. Each of these files is hashed once in a run, and never in a dry run.
PACK_KEPT="" PACK_REFUSED=""
is_done() {
  local say=log sha; [[ "${2:-}" == quiet ]] && say=:
  [[ "$REDO" != "$1" && -f "$ST/$1.done" ]] || return 1
  # The revision the step ran for. A marker from before v1.8 has no revision line: only the oldest revision existed.
  local mrev; mrev="$(sed -n 's/^revision //p' "$ST/$1.done")"
  [[ -n "$mrev" ]] || mrev="$(checkpoint_revs "$CHECKPOINT" | tail -1 | cut -d' ' -f1)"
  if [[ "$mrev" != "$(step_rev "$1")" ]]; then $say "step $1: done for revision $mrev, not $(step_rev "$1"); redoing it"; return 1; fi
  if ! outputs_ok "$1"; then $say "step $1: marked done but an output is missing or the wrong size; redoing it"; return 1; fi
  if [[ "$1" == pack || "$1" == drafter-pack || "$1" == ple ]]; then
    [[ " $PACK_KEPT " != *" $1 "* ]] || return 0
    [[ " $PACK_REFUSED " != *" $1 "* ]] || return 1
    [[ "${2:-}" == quiet ]] && return 2   # the plan (quiet) does not hash
    local had file made="" size; had="$(sed -n 's/^image //p' "$ST/$1.done")" file="$(pack_file "$1")"
    # The same packer: v1.4 native markers wrote "native dgx-weights sha256:<sha>" for the same binary. The rows come from a
    # script and not from the packer.
    if [[ "$1" == ple || "$had" == "$IMAGE_ID" || "native $IMAGE_ID" == "$had" ]]; then made="$(sed -n 's/^sha256 //p' "$ST/$1.done")"
    else log "step $1: the marker names another packer ($had; this run's: $IMAGE_ID)"; fi
    if (( DRY )); then log "step $1: a real run hashes the packed file $file and keeps it if its content is known"; return 0; fi
    size="$(fsize "$PK/$file")"
    log "step $1: hashing the packed file $file before it is used again: $(gib "$size"), about $(( size / 20000000000 + 1 )) min"
    sha="$(sha256sum < "$PK/$file" | cut -c1-64)" || sha=unreadable
    if pack_released "$file" "$sha"; then
      log "step $1: $file is the released pack ($sha, listed in packs.tsv for $PREP_KEY): kept"
    elif [[ "$sha" == "$made" || ( "$1" == ple && "$sha" == "$(msha packed "$file")" ) ]]; then
      log "step $1: $file is as it was written ($sha): kept"
    else
      PACK_REFUSED+=" $1"
      log "step $1: $file has the sha256 $sha, which is not a released one${made:+ and not the $made that was written}; redoing it"; return 1
    fi
    PACK_KEPT+=" $1"
    [[ "$sha" == "$made" ]] || mark "$1" "sha256 $sha"   # it now names this packer
    return 0
  fi
}

# --- preflight ---------------------------------------------------------------------------------------------------
if (( NATIVE )); then
  # IMAGE_ID names what made a pack (the pack marker's "image" line): here the dgx-weights binary, by sha256.
  command -v python3 >/dev/null || { echo "prepare-weights: --native runs the prep scripts with the host's python3, which is not installed" >&2; exit 3; }
  if has_step ple && ! python3 -c 'import numpy' 2>/dev/null; then
    echo "prepare-weights: --native --checkpoint $CHECKPOINT needs NumPy for the ple step (python3-numpy)" >&2; exit 3; fi
  [[ -n "$WEIGHTS_BIN" ]] || WEIGHTS_BIN="$(command -v dgx-weights || true)"
  if [[ -n "$WEIGHTS_BIN" && -x "$WEIGHTS_BIN" && -f "$WEIGHTS_BIN" ]]; then
    WEIGHTS_BIN="$(realpath "$WEIGHTS_BIN")"; IMAGE_ID="dgx-weights sha256:$(sha256sum "$WEIGHTS_BIN" | cut -c1-64)"
  else
    (( DRY )) || { echo "prepare-weights: --native needs a dgx-weights binary built for $CHECKPOINT's model: --weights-bin PATH (${WEIGHTS_BIN:-none on PATH})" >&2; exit 3; }
    WEIGHTS_BIN="${WEIGHTS_BIN:-dgx-weights}"; IMAGE_ID="(dgx-weights not found)"
  fi
else
  command -v docker >/dev/null || { echo "prepare-weights: docker is not installed (or use --native)" >&2; exit 3; }
  # IMAGE_ID names the packer: the image's label for this model's dgx-weights (tools/build-image.sh writes it).
  if WSHA="$(docker image inspect -f "{{index .Config.Labels \"dgxer.$MODEL.dgx-weights.sha256\"}}" "$IMAGE" 2>/dev/null)"; then
    [[ "$WSHA" =~ ^[0-9a-f]{64}$ ]] || { echo "prepare-weights: image $IMAGE has no dgxer.$MODEL.dgx-weights.sha256 label: it is not a dgxer release image holding $MODEL (dgxer update installs the newest one)" >&2; exit 3; }
    IMAGE_ID="dgx-weights sha256:$WSHA"
  else
    (( DRY )) || { echo "prepare-weights: image $IMAGE is not on this host (docker pull $IMAGE, or build your own: dgxer build --backend container)" >&2; exit 3; }
    IMAGE_ID="(not present)"
  fi
fi
(( DRY )) || { mkdir -p "$ST" "$PK"; exec 9>"$ST/lock"; flock -n 9 || { echo "prepare-weights: another run holds $ST/lock" >&2; exit 2; }; }
if (( ! DRY && ! NATIVE )); then
  rm -f "$CID"
  trap 'stop_step 130' INT; trap 'stop_step 143' TERM; trap 'stop_step 129' HUP
fi
log "prepare-weights: checkpoint $CHECKPOINT: $REPO @ $REV${REV_WHY:+ ($REV_WHY)}"
if (( NATIVE )); then
  log "hub snapshot $HUB; out $OUT; native: dgx-weights $WEIGHTS_BIN ($IMAGE_ID)"
  # The host's python3 and NumPy are not pinned either: log their versions.
  (( DRY )) || log "host packages: $(python3 -c 'import sys; print("python3", sys.version.split()[0])' 2>&1)$(has_step ple && python3 -c 'import numpy; print("; numpy", numpy.__version__)' 2>&1 | tr -d '\n')"
else
  log "hub snapshot $HUB; out $OUT; image $IMAGE ($IMAGE_ID)"
  # Log the image's versions of the two packages the outputs depend on (/opt/dgxer/packages.tsv, written by the image
  # build). --entrypoint: the image's default entrypoint prints usage and exits 64.
  (( DRY )) || log "image packages: $("${RUN[@]}" --network none --entrypoint grep "$IMAGE" -E '^python3(-numpy)?	' /opt/dgxer/packages.tsv 2>/dev/null | tr '\t\n' ' ;' || true)"
fi
# One checkpoint per --out directory. An fp4local preparation leaves its decode and ple markers or its decoded
# snapshot, and no prepare/checkpoint; every other one leaves its name there.
PREV_CKPT="$(cat "$ST/checkpoint" 2>/dev/null || true)"
if [[ "$CHECKPOINT" != fp4local ]]; then
  if [[ -e "$ST/decode.done" || -d "$DEC_REPO" || ( -e "$ST/ple.done" && -z "$PREV_CKPT" ) ]]; then
    log "$OUT holds an fp4local preparation; use another --out for $PREP_KEY"; exit 3; fi
  if [[ -n "$PREV_CKPT" && "$PREV_CKPT" != "$PREP_KEY" ]]; then
    log "$OUT holds a $PREV_CKPT preparation; use another --out for $PREP_KEY"; exit 3; fi
  (( DRY )) || echo "$PREP_KEY" > "$ST/checkpoint"
elif [[ -n "$PREV_CKPT" ]]; then
  log "$OUT holds a $PREV_CKPT preparation; use another --out for fp4local"; exit 3
fi

missing=$(mf hub | while IFS=$'\t' read -r _ p s _; do [[ "$(fsize "$HUB/$p")" == "$s" ]] || echo "$p ($(fsize "$HUB/$p") bytes, want $s)"; done)
if [[ -z "$missing" && -n "$DREV" ]]; then
  missing=$(drafter_mf mf hub | while IFS=$'\t' read -r _ p s _; do [[ "$(fsize "$DHUB/$p")" == "$s" ]] || echo "the drafter's $p ($(fsize "$DHUB/$p") bytes, want $s)"; done)
fi
[[ -z "$missing" ]] || { log "the Hub snapshot is incomplete or differs from the pinned sizes:"; echo "$missing" | sed 's/^/   /'; exit 4; }
log "hub snapshot: $(mf hub | wc -l) files at their pinned sizes, $(gib "$(mf hub | cut -f3 | sum_sizes)")"
[[ -z "$DREV" ]] || log "drafter $DREPO @ $DREV: $(drafter_mf mf hub | wc -l) files at their pinned sizes, $(gib "$(drafter_mf mf hub | cut -f3 | sum_sizes)")"

# What an interrupted step left behind goes before the disk is looked at: that step writes it from the start.
leftover=0
drop_partial() {  # drop_partial STEP FILE...
  local f
  ! is_done "$1" quiet || return 0
  for f in "${@:2}"; do
    [[ -f "$f" ]] || continue
    leftover=$(( leftover + $(fsize "$f") ))
    (( DRY )) || { log "removing $f, left by an interrupted step"; rm -f "$f"; }
  done
}
if has_step decode; then drop_partial decode "$DEC"/*.partial; fi
if has_step ple; then drop_partial ple "$PK/$ROWS.partial"; fi
drop_partial pack "$PK/$DGXW.partial"
if has_step drafter-pack; then   # Muse's packer writes FILE.part and renames it
  drop_partial pack "$PK/$DGXW.partial.part"
  drop_partial drafter-pack "$PK/$DDGXW.partial" "$PK/$DDGXW.partial.part"
fi

# After an update the packer is another one. Its finished packs are hashed here, before the disk is looked at: a released
# pack counts as written. A dry run does not hash: it adds up what a real run writes if a pack is not a released one.
unsure=0
plan_pack() {  # plan_pack STEP BYTES
  local rc=0; is_done "$1" quiet || rc=$?
  if (( rc == 2 && ! DRY )); then rc=0; is_done "$1" || rc=$?; fi
  case "$rc" in 0) ;; 2) unsure=$(( unsure + $2 )) ;; *) need=$(( need + $2 )) ;; esac
}

# Disk: every output still to be written, plus 2% and 4 GiB. Decoded shards already in place count as written.
need=0
if has_step decode; then
  is_done decode quiet || need=$(( need + $(mf decoded | while IFS=$'\t' read -r _ p s _; do [[ "$(fsize "$DEC/$p")" == "$s" ]] || echo "$s"; done | sum_sizes) ))
fi
if has_step ple; then plan_pack ple "$(msize packed "$ROWS")"; fi
if has_step tokenizer; then is_done tokenizer quiet || need=$(( need + $(mf tokenizer | cut -f3 | sum_sizes) )); fi
plan_pack pack "$(dgxw_bytes)"
if has_step drafter-pack; then drafter_mf plan_pack drafter-pack "$(ddgxw_bytes)"; fi
want=$(( need + need / 50 + (4 << 30) ))
probe="$OUT"; while [[ ! -d "$probe" ]]; do probe="$(dirname "$probe")"; done
avail=$(df -B1 --output=avail "$probe" | tail -1 | tr -d ' ')
(( ! DRY )) || avail=$(( avail + leftover ))   # a real run has removed them
if [[ "$CHECKPOINT" == fp4local ]]; then
  log "disk: $(gib "$need") still to write (all outputs: $(gib "$(mf decoded | cut -f3 | sum_sizes)") decoded + $(gib "$(msize packed "$ROWS")") rows + $(gib "$(msize packed "$DGXW")") packed); $(gib "$want") wanted with margin, $(gib "$avail") free on $probe"
else
  log "disk: $(gib "$need") still to write (all outputs: $(has_step ple && echo "$(gib "$(msize packed "$ROWS")") rows + ")$(has_step drafter-pack && echo "$(gib "$(ddgxw_bytes)") drafter + ")$(gib "$(dgxw_bytes)") packed$([[ "$(msize packed "$DGXW")" == - ]] && echo ", estimated: not pinned yet")); $(gib "$want") wanted with margin, $(gib "$avail") free on $probe"
fi
(( need == 0 || avail >= want )) || { log "not enough free disk on $probe"; exit 4; }
(( unsure == 0 )) || log "disk: up to $(gib "$unsure") more if a real run finds that a finished pack is not a released one"

if (( ! DRY )); then
  mf hub | awk -F'\t' '{print $4 "  " $2}' > "$ST/expected-hub.sha256"
  [[ -z "$DREV" ]] || drafter_mf mf hub | awk -F'\t' '{print $4 "  " $2}' > "$ST/expected-drafter.sha256"
  mf decoded | awk -F'\t' '$2 ~ /^model-[0-9]+-of-[0-9]+\.safetensors$/ {print $4 "  " $2}' > "$ST/expected-decoded-shards.sha256"
  mf decoded | awk -F'\t' '$2 !~ /^model-[0-9]+-of-[0-9]+\.safetensors$/ {print $4 "  " $2}' > "$ST/expected-decoded-other.sha256"
fi

# --- 1. hub-verify -----------------------------------------------------------------------------------------------
verify_hub() {  # verify_hub STEP SNAPSHOT LIST: SNAPSHOT as the step sees it, LIST its file of hashes in OUT/prepare
  local rc
  if (( SKIP_HUB_VERIFY )); then log "step $1: skipped (--skip-hub-verify)"; return 0; fi
  if is_done "$1"; then log "step $1: done earlier, skipped"; return 0; fi
  begin "$1"
  if step_py csf_decode.py --verify "$2" "$P_OUT/prepare/$3" --jobs "$JOBS"; then
    finish "$1" done; mark "$1"
  else
    rc=$?; finish "$1" failed
    # csf_decode.py ends with 1 for a file that differs; docker's own errors and a stopped container have other codes.
    if (( rc == 1 )); then log "the Hub snapshot does not match the pinned sha256 (see above); download it again"
    else log "the check of the Hub snapshot could not run (exit code $rc, see above)"; fi
    exit 5
  fi
}
verify_hub hub-verify "$P_HUB" expected-hub.sha256
if has_step drafter-verify; then verify_hub drafter-verify "$P_DHUB" expected-drafter.sha256; fi

# --- 2. decode ---------------------------------------------------------------------------------------------------
if ! has_step decode; then log "step decode: not needed for $CHECKPOINT"
elif is_done decode; then log "step decode: done earlier, skipped"
else
  begin decode
  (( DRY )) || mkdir -p "$DEC"
  if step_py csf_decode.py "$P_HUB" "$C_DEC" \
       --expect "$P_OUT/prepare/expected-decoded-shards.sha256" --sums-out "$P_OUT/$DEC_REPO_NAME/SHA256SUMS.decoded" &&
     step_py csf_decode.py --verify "$C_DEC" "$P_OUT/prepare/expected-decoded-other.sha256" --jobs "$JOBS" &&
     { (( DRY )) || outputs_ok decode; }; then
    finish decode done; mark decode
  else finish decode failed; exit 5; fi
fi

# --- 3. ple ------------------------------------------------------------------------------------------------------
record_sha() {  # record_sha FILE [PATH]: hash it (at PATH), compare with the manifest if pinned, record it in packed/SHA256SUMS
  local f="$1" got want; want=$(msha packed "$f")
  (( DRY )) && { show sha256sum "$PK/$f"; return 0; }
  got=$(nice -n 10 sha256sum "${2:-$PK/$f}" | cut -d' ' -f1)
  if [[ "$want" == - ]]; then log "$f sha256 $got (not pinned in the manifest)"
  elif [[ "$got" == "$want" ]]; then log "$f sha256 $got matches the manifest"
  else log "$f sha256 $got differs from the manifest's $want"; return 1; fi
  { grep -v "  $f\$" "$PK/SHA256SUMS" 2>/dev/null || true; echo "$got  $f"; } > "$PK/SHA256SUMS.tmp" && mv "$PK/SHA256SUMS.tmp" "$PK/SHA256SUMS"
}
if ! has_step ple; then log "step ple: not needed for $CHECKPOINT$([[ $CHECKPOINT == muse ]] || echo ' (the server reads the PLE rows from the checkpoint)')"
elif is_done ple; then log "step ple: done earlier, skipped"
else
  begin ple
  if step_py ple_repack_nvfp4.py "$C_CKPT" "$P_OUT/packed/$ROWS" &&
     { (( DRY )) || outputs_ok ple || { log "$ROWS is $(fsize "$PK/$ROWS") bytes, want $(msize packed "$ROWS")"; false; }; } &&
     { record_sha "$ROWS" || { rm -f "$PK/$ROWS"; false; }; }; then
    finish ple done; mark ple "sha256 $(awk -v f="$ROWS" '$2 == f {print $1}' "$PK/SHA256SUMS" 2>/dev/null)"
  else finish ple failed; exit 5; fi
fi

# --- 3b. tokenizer (Qwen4) ---------------------------------------------------------------------------------------
# tools/qwen4_tokenizer.py (standard-library Python) reads the snapshot's tiktoken.model, tokenizer_config.json and
# the pre-tokenize pattern in tokenization_qwen4.py as data: it imports and runs nothing from the checkpoint. It runs
# without the GPU (runc, no NVIDIA devices) and without the network. Its outputs' sha256 must equal the manifest's.
if ! has_step tokenizer; then log "step tokenizer: not needed for $CHECKPOINT"
elif is_done tokenizer; then log "step tokenizer: done earlier, skipped"
else
  begin tokenizer
  (( DRY )) || mkdir -p "$TK"
  if if (( NATIVE )); then run env CUDA_VISIBLE_DEVICES= python3 -I -B "$P_TOOLS/qwen4_tokenizer.py" "$P_HUB" "$P_OUT/tokenizer"
     else run "${RUN[@]}" --runtime runc -e NVIDIA_VISIBLE_DEVICES=void --network none --entrypoint python3 "$IMAGE" \
       -I -B "$P_TOOLS/qwen4_tokenizer.py" "$P_HUB" "$P_OUT/tokenizer"; fi; then
    ok=1
    if (( ! DRY )); then
      while IFS=$'\t' read -r _ p s h; do
        got=$(sha256sum "$TK/$p" 2>/dev/null | cut -d' ' -f1)
        if [[ "$(fsize "$TK/$p")" == "$s" && "$got" == "$h" ]]; then log "tokenizer/$p sha256 $got matches the manifest"
        else log "tokenizer/$p: $(fsize "$TK/$p") bytes, sha256 ${got:-none}; want $s bytes, $h"; ok=0; fi
      done < <(mf tokenizer)
    fi
    if (( ok )); then finish tokenizer done; mark tokenizer
    else finish tokenizer failed; exit 5; fi
  else finish tokenizer failed; exit 5; fi
fi

# --- 4. pack (Muse: no GPU) ----------------------------------------------------------------------------------------
# muse_pack STEP SNAPSHOT [--drafter]: SNAPSHOT as the step sees it. The packer's own line says that the pack is whole.
muse_pack() {
  local step="$1" snapshot="$2" file rev mem from=0 ok=1; shift 2
  file="$(pack_file "$step")" rev="$(step_rev "$step")"
  if is_done "$step"; then log "step $step: done earlier, skipped"; return 0; fi
  if (( ! DRY )); then
    mem=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    (( mem >= MIN_MEM_GIB )) || { log "step $step: MemAvailable is $mem GiB; the pack needs $MIN_MEM_GIB"; exit 2; }
  fi
  begin "$step"
  (( DRY )) || { rm -f "$PK/$file.partial" "$PK/$file.partial.part"; from=$(wc -l < "$ST/prepare-weights.log"); }
  if (( NATIVE )); then run "$WEIGHTS_BIN" write "$snapshot" "$P_OUT/packed/$file.partial" "$@" || ok=0
  else run "${RUN[@]}" --runtime runc -e NVIDIA_VISIBLE_DEVICES=void --network none --entrypoint "/opt/dgxer/$MODEL/dgx-weights" "$IMAGE" \
    write "$snapshot" "$P_OUT/packed/$file.partial" "$@" || ok=0; fi
  if (( ok && ! DRY )); then
    grep -q "^MUSE PACK write: OK: .* revision $rev\$" < <(tail -n "+$((from + 1))" "$ST/prepare-weights.log") || { log "$file.partial: the packer did not report a whole pack of revision $rev"; ok=0; }
    [[ "$(head -c 8 "$PK/$file.partial" 2>/dev/null)" == DGXW0001 ]] || { log "$file.partial: bad magic"; ok=0; }
    [[ "$(head -c 80 "$PK/$file.partial" 2>/dev/null | tail -c 64 | tr -d '\0')" == "$rev" ]] || { log "$file.partial: header revision is not $rev"; ok=0; }
    size_ok "$PK/$file.partial" "$file" || { log "$file.partial is $(fsize "$PK/$file.partial") bytes, want $(msize packed "$file") (- = not pinned: any non-empty file)"; ok=0; }
  fi
  # Only a pack with the right hash replaces an earlier one.
  if (( ok )) && record_sha "$file" "$PK/$file.partial" && { (( DRY )) || mv "$PK/$file.partial" "$PK/$file"; }; then
    finish "$step" done; mark "$step" "sha256 $(awk -v f="$file" '$2 == f {print $1}' "$PK/SHA256SUMS" 2>/dev/null)"
  else finish "$step" failed; exit 5; fi
}

# --- 4. pack (GPU) -----------------------------------------------------------------------------------------------
if has_step drafter-pack; then
  muse_pack pack "$P_HUB"
  drafter_mf muse_pack drafter-pack "$P_DHUB" --drafter
elif is_done pack; then log "step pack: done earlier, skipped"
else
  if (( ! DRY )); then
    mem=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    (( mem >= MIN_MEM_GIB )) || { log "step pack: MemAvailable is $mem GiB; the pack needs $MIN_MEM_GIB (stop other GPU or memory-heavy work)"; exit 2; }
    # One GPU job at a time: the pack and a server do not fit in memory together (live_servers above).
    if ! servers="$(live_servers)"; then
      while IFS= read -r l; do log "step pack: $l"; done <<<"$servers"; exit 2
    fi
    if command -v nvidia-smi >/dev/null; then
      gpu_users="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
      if [[ -n "$gpu_users" ]]; then
        log "step pack: WARNING: other processes already use the GPU; the pack may run out of memory (stop them first):"
        sed 's/^/   /' <<<"$gpu_users"
      fi
    else
      log "step pack: WARNING: nvidia-smi not found; cannot check for other GPU processes"
    fi
  fi
  begin pack
  (( DRY )) || rm -f "$PK/$DGXW.partial"
  if if (( NATIVE )); then run env "DGX_CHECKPOINT=$C_CKPT" "$WEIGHTS_BIN" cold ${COLD_ARGS[@]+"${COLD_ARGS[@]}"} "$P_OUT/packed/$DGXW.partial"
     else run "${RUN[@]}" --gpus all --ulimit memlock=-1:-1 --security-opt "seccomp=$SECCOMP" -e "DGX_CHECKPOINT=$C_CKPT" \
       --entrypoint "/opt/dgxer/$MODEL/dgx-weights" "$IMAGE" cold ${COLD_ARGS[@]+"${COLD_ARGS[@]}"} "$P_OUT/packed/$DGXW.partial"; fi; then
    ok=1
    if (( ! DRY )); then
      [[ "$(head -c 8 "$PK/$DGXW.partial")" == DGXW0001 ]] || { log "$DGXW.partial: bad magic"; ok=0; }
      [[ "$(head -c 80 "$PK/$DGXW.partial" | tail -c 64 | tr -d '\0')" == "$REV" ]] || { log "$DGXW.partial: header revision is not $REV"; ok=0; }
      size_ok "$PK/$DGXW.partial" "$DGXW" || { log "$DGXW.partial is $(fsize "$PK/$DGXW.partial") bytes, want $(msize packed "$DGXW") (- = not pinned: any non-empty file)"; ok=0; }
    fi
    # Only a pack with the right hash replaces an earlier one.
    if (( ok )) && record_sha "$DGXW" "$PK/$DGXW.partial" && { (( DRY )) || mv "$PK/$DGXW.partial" "$PK/$DGXW"; }; then finish pack done; mark pack "sha256 $(awk -v f="$DGXW" '$2 == f {print $1}' "$PK/SHA256SUMS" 2>/dev/null)"
    else finish pack failed; exit 5; fi
  else finish pack failed; exit 5; fi
fi

# --- weights.env -------------------------------------------------------------------------------------------------
# fp4local: the decoded snapshot and the repacked PLE rows; qwen4-fp4local: the Hub snapshot and the repacked rows. nvfp4
# and qwen4: the server reads the PLE rows from the checkpoint's shards under MODEL_HOST; DGX_PLE_ROWS is written empty
# so that sourcing this file clears a value another weights.env left in the shell (empty = unset to the server). The
# Qwen4 checkpoints add the converted tokenizer and the checkpoint's chat template (host paths; tools/serve-engine.sh
# mounts each read-only).
weights_env() {
  if has_step decode; then
    echo "# Written by tools/prepare-weights.sh $(date -Iseconds). Source it before tools/serve-engine.sh."
    echo "MODEL_HOST=$DEC_REPO"
  else
    echo "# Written by tools/prepare-weights.sh --checkpoint $CHECKPOINT $(date -Iseconds).$(has_step drafter-pack || echo " Source it before tools/serve-engine.sh.")"
    echo "MODEL_HOST=$(dirname "$(dirname "$HUB")")"
  fi
  echo "MODEL_REV=$REV"
  echo "PACKED=$PK/$DGXW"
  if has_step ple; then echo "DGX_PLE_ROWS=/packed/$ROWS"; else echo "DGX_PLE_ROWS="; fi
  # The Qwen3.8 checkpoints write both empty, for the same reason as DGX_PLE_ROWS: a Qwen4 weights.env sourced earlier
  # in the shell must not hand its tokenizer to a Qwen3.8 server.
  if has_step tokenizer; then
    echo "TOKENIZER=$TK/tokenizer.json"
    echo "CHAT_TEMPLATE=$HUB/tokenizer-compat/chat_template.jinja"
  else
    echo "TOKENIZER="
    echo "CHAT_TEMPLATE="
  fi
  if has_step drafter-pack; then
    echo "DRAFTER_HOST=$(dirname "$(dirname "$DHUB")")"
    echo "DRAFTER_REV=$DREV"
    echo "DRAFTER_PACKED=$PK/$DDGXW"
  fi
  # Always written, so that a BF16 weights.env sourced earlier does not carry bf16 to an FP8 pack.
  if [[ "$DENSE" == bf16 ]]; then echo "DENSE_PRECISION=bf16"; else echo "DENSE_PRECISION="; fi
}
if (( DRY )); then
  log "would write $OUT/weights.env"
  weights_env | grep -v '^#' | sed 's/^/weights.env: /'
else
  weights_env > "$OUT/weights.env"
  log "wrote $OUT/weights.env"
fi
log "prepare-weights: finished"
