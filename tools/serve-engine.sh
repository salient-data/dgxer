#!/usr/bin/env bash
# Starts the dgxer engine server in a Docker container named $NAME, listening on
# $BIND_HOST:$PORT (default 127.0.0.1:8100). It reads its configuration from the
# environment, honours DRY_RUN=1 (prints the configuration and the docker command),
# and returns once the container runs. The server is ready when GET /health
# answers 200; follow the boot with `docker logs -f $NAME`.
#
#   set -a; . "$W/weights.env"; set +a        # written by tools/prepare-weights.sh
#   IMAGE=dgxer:<release> ENGINE=cuda MAXLEN=262144 BIND_HOST=0.0.0.0 EXTRA_ARGS=--pack-admission \
#     DGX_LANE_CAP=off DGX_COPY=1 PASS_ENV="DGX_LANE_CAP DGX_PLE_ROWS DGX_COPY" \
#     API_KEY_FILE="$HOME/.config/dgxer/api-key" tools/serve-engine.sh
#
# Variables:
#   IMAGE       the release image dgxer:<release>  (required; tools/build-image.sh). The model's server is
#               /opt/dgxer/<model>/dgx-serve-cuda in it, the model following from MODEL_REV
#   ENGINE      cuda | mock  (required). cuda serves the model. mock is for tests of a client: it repeats the prompt
#   PACKED      packed weight file (.dgxw), ENGINE=cuda only (weights.env sets it)
#   MOCK        echo | echo-eos                      (default echo)
#   MOCK_DELAY_MS                                    (default 5)
#   NAME        container name                      (default dgxer-engine)
#   BIND_HOST   listen address                      (default 127.0.0.1)
#   PORT                                             (default 8100)
#   MAXLEN      max model length                    (default 262144; for ENGINE=cuda
#               it is also the engine's context per lane)
#   KV_TOKENS   ENGINE=cuda only: the KV page pool shared by the lanes, in tokens
#               (default 1000000, about 12.2 GiB plus 2 GiB for the MTP layer)
#   LANES, SNAPSHOTS  ENGINE=cuda only: concurrent sequences (default 8) and
#               prefix-cache snapshots (default 16; about 59 MB each with Qwen3.8, 33 MB with Qwen4)
#   MODEL_HOST  HF repo dir of the checkpoint       (default models--nvidia--Qwen3.8-Flash-Next-FP4-Local in the Hub cache:
#               $HF_HUB_CACHE, else $HF_HOME/hub, else $XDG_CACHE_HOME/huggingface/hub, else ~/.cache/huggingface/hub;
#               ENGINE=cuda requires it set explicitly, normally by sourcing the weights.env that
#               tools/prepare-weights.sh writes, which points at the decoded copy)
#   MODEL_REV   snapshot revision                   (default 3c1a551a78413644741ed0057952b51e4d9df940)
#   MODEL_NAME  the served model name (--model; GET /v1/models lists it). Default: qwen4-35b-nvidia for a Qwen4
#               checkpoint's MODEL_REV, mock-echo for ENGINE=mock, otherwise qwen3.8-flash-next
#   TOKENIZER, CHAT_TEMPLATE  ENGINE=cuda only, optional: a tokenizer.json and a chat template (host files),
#               each mounted read-only and passed as --tokenizer and --chat-template. The weights.env of
#               prepare-weights.sh --checkpoint qwen4 sets both. Unset: the server reads the checkpoint's own.
#   DENSE_PRECISION  ENGINE=cuda, Qwen4 only: fp8 (default; empty means fp8) or bf16 (EXPERIMENTAL). bf16
#               passes --qwen4-dense-precision bf16 and needs the BF16 dense pack from
#               tools/prepare-weights.sh --checkpoint qwen4 --dense bf16, whose weights.env sets it.
#   EXTRA_ARGS  more server arguments (space-separated), e.g. --pack-admission
#   PASS_ENV    names of environment variables to pass into the container, e.g. the
#               DGX_* settings above and DGX_PLE_ROWS from weights.env
#   API_KEY_FILE  optional file holding an API key: mounted read-only into the
#               container and passed as --api-key-file, so every route but /health
#               requires `Authorization: Bearer <key>` or `x-api-key: <key>`.
#               Unset: no key; use that only with BIND_HOST=127.0.0.1.
#   DRY_RUN=1   print, do not start
#
# Refusals (exit 2): any engine when a container named $NAME already runs or $PORT
# is in use. ENGINE=cuda warns when other processes already use the GPU: the
# server takes about 100 GiB of the Spark's unified memory, so run one GPU engine
# at a time.
set -euo pipefail

IMAGE="${IMAGE:?IMAGE is required (tools/build-image.sh prints one)}"
ENGINE="${ENGINE:?ENGINE is required: cuda serves the model, mock only repeats the prompt, for tests of a client}"
PACKED="${PACKED:-}"
MOCK="${MOCK:-echo}"
MOCK_DELAY_MS="${MOCK_DELAY_MS:-5}"
NAME="${NAME:-dgxer-engine}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-8100}"
MAXLEN="${MAXLEN:-262144}"
KV_TOKENS="${KV_TOKENS:-1000000}"
LANES="${LANES:-8}"
SNAPSHOTS="${SNAPSHOTS:-16}"
# Defaults follow the README and the qwen38 recipe: FP4-Local at 3c1a551a.
MODEL_HOST_SET="${MODEL_HOST:+1}"
MODEL_HOST="${MODEL_HOST:-${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}/models--nvidia--Qwen3.8-Flash-Next-FP4-Local}"
MODEL_REV="${MODEL_REV:-3c1a551a78413644741ed0057952b51e4d9df940}"
if [[ "$ENGINE" == cuda && -z "$MODEL_HOST_SET" ]]; then
  echo "ERROR: ENGINE=cuda needs MODEL_HOST: source the weights.env that tools/prepare-weights.sh wrote (see README)" >&2; exit 3
fi

[[ -f "$MODEL_HOST/snapshots/$MODEL_REV/config.json" ]] || { echo "ERROR: no checkpoint at $MODEL_HOST/snapshots/$MODEL_REV" >&2; exit 3; }
# Absolute, symlinks kept: docker reads a relative path in -v as the name of a volume.
MODEL_HOST="$(realpath -ms "$MODEL_HOST")"
PACKED="${PACKED:+$(realpath -ms "$PACKED")}"

# The Qwen4 checkpoints: NVFP4 (00b1f612, 8e5a3e90) and FP4-Local (fffdb878). Every other revision is Qwen3.8.
case "$MODEL_REV" in
  00b1f612ea8c24739c2fc38d010d92ce54349e22|8e5a3e908c39c939720386f56dccabdcc4da79d1|fffdb878884da620f04712f9f7c787ef8c5cd546)
    NAMED=qwen4-35b-nvidia; FAMILY=qwen4 ;;
  10be8b0abc62ea899ac715f7d9ad29517b203604)
    echo "ERROR: this script does not serve Muse Glimmer: start it with dgxer start --recipe muse-nvfp4" >&2; exit 3 ;;
  *) NAMED=qwen3.8-flash-next; FAMILY=qwen38 ;;
esac
# A client must not take the mock for the model.
[[ "$ENGINE" != mock ]] || NAMED=mock-echo
MODEL_NAME="${MODEL_NAME:-$NAMED}"
ARGS=(--host "$BIND_HOST" --port "$PORT" --checkpoint "/hfrepo/snapshots/$MODEL_REV"
      --model "$MODEL_NAME" --max-model-len "$MAXLEN")
# Hardened as `dgxer start --backend container` runs it: a read-only root with a small /tmp in memory, no
# capabilities, no new privileges, the caller's uid:gid. The label marks the container as a dgxer server. The host's
# network (BIND_HOST decides who can reach it), but the container's own IPC namespace: the server uses no shared memory.
# --init: docker's init is PID 1 and forwards SIGTERM, so `docker stop` ends the server at once (it has no handler).
DOCKER=(docker run -d --name "$NAME" --label "dgxer.run=$FAMILY" --restart no --init --network host
        --ulimit memlock=-1:-1 --read-only --tmpfs /tmp:rw,nosuid,nodev,size=64m -e HOME=/tmp --cap-drop ALL
        --security-opt no-new-privileges --user "$(id -u):$(id -g)" -v "$MODEL_HOST:/hfrepo:ro")
case "$ENGINE" in
  mock)
    # The API server with the mock engine (the image's default entrypoint only prints its usage).
    DOCKER+=(--entrypoint "/opt/dgxer/$FAMILY/dgx-serve")
    ARGS+=(--engine mock --mock "$MOCK" --mock-delay-ms "$MOCK_DELAY_MS") ;;
  cuda)
    [[ -n "$PACKED" && -f "$PACKED" ]] || { echo "ERROR: ENGINE=cuda needs PACKED=<file.dgxw> (got '${PACKED}')" >&2; exit 3; }
    # The GPU engine is its own binary, one per model in the image (/opt/dgxer/<model>/dgx-serve-cuda). It reads
    # weights and PLE rows with io_uring, which Docker's default seccomp profile
    # blocks (io_uring_setup: EPERM): docker/seccomp-io-uring.json is that default
    # profile plus io_uring_setup, io_uring_enter and io_uring_register.
    SECCOMP="$(cd "$(dirname "$0")/.." && pwd)/docker/seccomp-io-uring.json"
    DOCKER+=(--gpus all -v "$(dirname "$PACKED"):/packed:ro" --security-opt "seccomp=$SECCOMP"
             --entrypoint "/opt/dgxer/$FAMILY/dgx-serve-cuda")
    ARGS+=(--packed "/packed/$(basename "$PACKED")" --lanes "$LANES" --snapshots "$SNAPSHOTS" --kv-tokens "$KV_TOKENS")
    # The dense precision (experimental bf16 opt-in): Qwen4 only; the server checks that the pack matches.
    case "${DENSE_PRECISION:-fp8}" in
      fp8) ;;
      bf16)
        [[ "$FAMILY" == qwen4 && "$MODEL_REV" != fffdb878884da620f04712f9f7c787ef8c5cd546 ]] || {
          echo "ERROR: DENSE_PRECISION=bf16 is for Qwen4's NVFP4 checkpoint only" >&2; exit 3; }
        ARGS+=(--qwen4-dense-precision bf16) ;;
      *) echo "ERROR: DENSE_PRECISION must be fp8 or bf16, not '$DENSE_PRECISION'" >&2; exit 3 ;;
    esac
    # The tokenizer and chat template, when given: one read-only file mount each (the real path, so a Hub-cache
    # symlink into blobs/ mounts its file).
    if [[ -n "${TOKENIZER:-}" ]]; then
      [[ -f "$TOKENIZER" ]] || { echo "ERROR: TOKENIZER '$TOKENIZER' is not a file" >&2; exit 3; }
      DOCKER+=(-v "$(realpath "$TOKENIZER"):/run/dgxer/tokenizer.json:ro"); ARGS+=(--tokenizer /run/dgxer/tokenizer.json)
    fi
    if [[ -n "${CHAT_TEMPLATE:-}" ]]; then
      [[ -f "$CHAT_TEMPLATE" ]] || { echo "ERROR: CHAT_TEMPLATE '$CHAT_TEMPLATE' is not a file" >&2; exit 3; }
      DOCKER+=(-v "$(realpath "$CHAT_TEMPLATE"):/run/dgxer/chat_template.jinja:ro"); ARGS+=(--chat-template /run/dgxer/chat_template.jinja)
    fi ;;
  *) echo "ERROR: ENGINE must be mock or cuda, not '$ENGINE'" >&2; exit 2 ;;
esac
if [[ -n "${API_KEY_FILE:-}" ]]; then
  [[ -f "$API_KEY_FILE" && -r "$API_KEY_FILE" ]] || { echo "ERROR: API_KEY_FILE '$API_KEY_FILE' is not a readable file" >&2; exit 3; }
  # The key stays in the file: neither the command line nor this script's output shows it.
  DOCKER+=(-v "$(cd "$(dirname "$API_KEY_FILE")" && pwd)/$(basename "$API_KEY_FILE"):/run/dgxer/api-key:ro")
  ARGS+=(--api-key-file /run/dgxer/api-key)
fi
# EXTRA_ARGS: more server arguments (e.g. --pack-admission); PASS_ENV: names of
# environment variables handed to the container (e.g. DGX_PLE_ROWS DGX_COPY).
for v in ${PASS_ENV:-}; do DOCKER+=(-e "$v"); done
# shellcheck disable=SC2206
ARGS+=(${EXTRA_ARGS:-})
DOCKER+=("$IMAGE" "${ARGS[@]}")

echo "image      : $IMAGE"
if [[ "$ENGINE" == mock ]]; then echo "engine     : mock ($MOCK, ${MOCK_DELAY_MS} ms/token)"; else echo "engine     : cuda (dgx-serve-cuda, $LANES lanes, $SNAPSHOTS snapshots), packed weights $PACKED"; fi
echo "checkpoint : $(basename "$MODEL_HOST") @ ${MODEL_REV:0:8}"
[[ "$ENGINE" == cuda && "${DENSE_PRECISION:-fp8}" == bf16 ]] && echo "dense      : bf16 (experimental)"
echo "listen     : $BIND_HOST:$PORT"
echo "container  : $NAME"
if [[ -n "${API_KEY_FILE:-}" ]]; then echo "api key    : required (file $API_KEY_FILE)"; else echo "api key    : none"; fi
if [[ -n "${DRY_RUN:-}" ]]; then printf '%q ' "${DOCKER[@]}"; echo; exit 0; fi

[[ "$NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo "ERROR: NAME=$NAME is no name for a container" >&2; exit 2; }
if docker ps --format '{{.Names}}' | grep -qxF -- "$NAME"; then
  echo "ERROR: $NAME is already running; stop it first (docker rm -f $NAME)" >&2; exit 2
fi
# A stopped container of that name goes only if it is dgxer's own; by its id, so that no other one goes. The filter
# is a pattern, in which a dot stands for any character.
old="$(docker ps -a --no-trunc --filter "name=^/${NAME//./\\.}\$" --format '{{.ID}} {{.Label "dgxer.run"}}')" || { echo "ERROR: docker ps failed" >&2; exit 2; }
if [[ -n "$old" && -z "${old#* }" ]]; then
  echo "ERROR: a stopped container named $NAME exists and is not dgxer's (it has no label dgxer.run); remove or rename it, or set NAME" >&2; exit 2
fi
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
  echo "ERROR: port $PORT is in use" >&2; exit 2
fi
if [[ "$ENGINE" == cuda ]]; then
  # One GPU engine at a time: two model servers do not fit in the Spark's 121 GiB of usable memory.
  if command -v nvidia-smi >/dev/null; then
    gpu_users="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
    if [[ -n "$gpu_users" ]]; then
      echo "WARNING: other processes already use the GPU; the engine may run out of memory (stop them first):" >&2
      sed 's/^/  /' <<<"$gpu_users" >&2
    fi
  else
    echo "WARNING: nvidia-smi not found; cannot check for other GPU processes" >&2
  fi
fi

[[ -z "$old" ]] || docker rm "${old%% *}" >/dev/null
"${DOCKER[@]}" >/dev/null
sleep 1
docker ps --format '{{.Names}} {{.Status}}' | awk -v n="$NAME" '"x" $1 == "x" n { print; runs = 1 } END { exit !runs }' || { docker logs "$NAME" 2>&1 | tail -20; exit 1; }
echo "started; ready when http://$BIND_HOST:$PORT/health answers (docker logs -f $NAME)"
