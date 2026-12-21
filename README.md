# dgxer

dgxer is a native Rust and CUDA inference engine for one NVIDIA DGX Spark. Its kernels are hand-written for the
Spark's GB10 GPU (sm_121a). It serves two models, one per build (`DGX_MODEL`, see [Build](#build)):

- **Qwen3.8-Flash-Next** (`DGX_MODEL=qwen38`): the text tower, from NVIDIA's `nvidia/Qwen3.8-Flash-Next-FP4-Local`
  checkpoint (or `nvidia/Qwen3.8-Flash-Next-NVFP4`). The routed experts are NVFP4. The attention, GDN and
  shared-expert layers run as 128x128-block FP8.
- **Qwen4-35B-A3B** (`DGX_MODEL=qwen4`): from NVIDIA's `nvidia/Qwen4-35B-NVFP4` checkpoint. The routed experts are
  NVFP4. The checkpoint's BF16 weights outside the routed experts run as FP8 by default (`qwen4_dense_precision`
  in `SETTINGS.md`).

Both speculate with the checkpoint's MTP head and with copy drafts, and cache prefixes and finished turns. One
process answers the OpenAI and Anthropic HTTP APIs.

dgxer is distributed as source. You build the binaries and the two container images on your own Spark, with your
own CUDA Toolkit. The model weights are not part of dgxer; you obtain them separately (see [Model](#model)).

- [Prerequisites](#prerequisites)
- [Build](#build)
- [The dgxer command](#the-dgxer-command)
- [Quickstart](#quickstart)
- [API](#api)
- [Known limits](#known-limits)
- [Images: why there are two](#images-why-there-are-two)
- [Model](#model)
- [Tests](#tests)
- [License and notices](#license-and-notices)

## Prerequisites

| Need | Detail |
|---|---|
| Hardware | One NVIDIA DGX Spark (GB10, 128 GB unified memory, about 121 GiB usable). The binaries contain sm_121a code only and run on no other GPU. |
| OS and driver | DGX OS or Ubuntu 24.04 on aarch64, with the NVIDIA driver. |
| Build tools | Rust 1.95.0 through `rustup`: `rust-toolchain.toml` pins it, and rustup installs it on the first build if it is missing. And the NVIDIA CUDA Toolkit 13.0 at `/usr/local/cuda` (set `CUDA_HOME` for another path). The CUDA Toolkit is NVIDIA's, under NVIDIA's license; install it yourself. |
| Shell tools | `curl` and `openssl`, which the Quickstart uses. |
| Containers | Docker with the NVIDIA Container Toolkit: `docker run --rm --gpus all ubuntu:24.04 true` must work. |
| Memory | dgxer takes about 100 GiB of the 121 GiB, so keep other processes under about 15 GiB while it serves. The pack step of weight preparation needs 90 GiB MemAvailable. |
| Disk | 95.2 GiB for the Hub checkpoint plus 197.5 GiB for the prepared weights, about 293 GiB in all. `prepare-weights.sh` checks for the outputs plus 2% and 4 GiB before it starts. After preparation you can delete the Hub checkpoint: the server reads only the prepared files. Rerunning `prepare-weights.sh` needs it again. With NVIDIA's NVFP4 checkpoint instead: 123.6 GiB for the Hub checkpoint, which the server keeps reading, plus 71.4 GiB (76,620,234,752 bytes) for the packed file. |
| Hugging Face | The `hf` CLI (`huggingface_hub`), logged in with `hf auth login`. Accept the model's terms on its model page with the same account if it asks. `hf download` and `prepare-weights.sh` both find the cache at `$HF_HUB_CACHE`, default `~/.cache/huggingface/hub`. If your cache lives elsewhere, set `HF_HUB_CACHE` for both. `serve-engine.sh` takes the checkpoint's directory from `weights.env` and mounts it whole, so a Hub snapshot's links into `blobs/` resolve inside the container. |
| Network | Clients reach the server over plain HTTP on port 8100. Put it on a private network, or behind a TLS proxy, because the API key travels in a request header. |

## Build

**One-line install.** `curl -fsSL https://dgxer.com/install.sh | sh` builds the newest release from source on the
Spark and installs it under your prefix (default `~/.local`). Run `sh install.sh --help`, or read the script's header,
for `--version`, `--prefix`, `--model`, `--dry-run`, `--uninstall` and `--rollback`. To build by hand instead:

A build serves one model, and `DGX_MODEL` picks it: `qwen38` or `qwen4`. A build without it, or with any other
value, stops with one line naming `DGX_MODEL`. From the repository root, on the Spark, build the model you serve:

```bash
# Qwen3.8-Flash-Next
DGX_MODEL=qwen38 PREP=1 TAG=dgxer-engine:qwen38 tools/build-engine-image.sh

# Qwen4-35B-A3B
DGX_MODEL=qwen4 PREP=1 TAG=dgxer-engine:qwen4 tools/build-engine-image.sh
```

Each run builds `dgx-serve`, `dgx-serve-cuda` and `dgx-weights` in release mode, then two images from the same
tree: the server image (`TAG`, here `dgxer-engine:qwen38`) and the weight-preparation image (`TAG` with
`dgxer-prep` in place of `dgxer-engine`, here `dgxer-prep:qwen38`). Every build compiles the kernels for its model
and takes a while; both runs use the same `target/` directory, so the second recompiles everything. Both images carry `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` and the
third-party license texts in `/opt/dgxer/`.

## The dgxer command

`install.sh` also installs `dgxer`, which runs a model from a **recipe**: one TOML file that holds the model and
checkpoint, the build, the weight preparation and the serve settings. The built-in recipes are `qwen4` (the default),
`qwen38` and `qwen4-bf16` (experimental). Your own recipes go in `${XDG_CONFIG_HOME:-~/.config}/dgxer/recipes/` and
can extend a built-in one with `extends = "qwen4"`.

```bash
[ -f ~/.config/dgxer/api-key ] || { install -d -m 0700 ~/.config/dgxer; ( umask 077; openssl rand -hex 32 > ~/.config/dgxer/api-key ); }   # the API key the recipes use (once)
dgxer doctor                          # GPU, driver, memory, binaries, checkpoint, weights, disk, API key, port
dgxer prepare --set prepare.out=/data/dgxer-weights-qwen4   # verify the checkpoint, convert, pack (once)
dgxer start --detach                  # serve in the background; returns when /health answers 200
dgxer status                          # the running server, its health and log; the recipe's stages
dgxer stop
```

These run on the host (the native backend, the default): `dgxer prepare` runs the preparation steps with the
host's `python3` and the installed `dgx-weights-<model>`, and `dgxer start` runs the installed
`dgx-serve-cuda-<model>` with a config file written from the recipe's `[serve]` table. Without `--detach`, the server
runs in the foreground in place of `dgxer`. From a source checkout, `dgxer build` builds both binaries into
`target-<model>/`, and `prepare` and `start` run in that checkout use them.

`dgxer recipe list`, `show NAME --resolved --origin`, `diff A B` and `validate` read and check recipes; `--set
key=value` (a `[serve]` key) or `--set section.key=value` overrides one value for one command. `build`, `prepare` and
`start` take `--dry-run`, which prints the commands and files and runs nothing. The container backend
(`--backend container`) prints its Docker commands with `--dry-run` only; it runs them from v1.5.

## Quickstart

This Quickstart serves Qwen3.8-Flash-Next from the `DGX_MODEL=qwen38` images. To serve Qwen4-35B-A3B, build the
`DGX_MODEL=qwen4` images and follow [Qwen4-35B-A3B](#qwen4-35b-a3b) below instead. That section lists every step it
needs, with the same step numbers as this one.

Run every step from the repository root. `W` holds the prepared weights; pick a disk with about 205 GiB free.

```bash
W=/data/dgxer-weights
mkdir -p "$W"

# 1. The checkpoint, at the revision dgxer serves by default (95.2 GiB, into the Hugging Face cache).
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local --revision b9ce18a6887e18c089fdea8509a33e63429a3300

# 2. Prepare the weights: verify the download, decode its CSF scales, repack the PLE table, write the packed file.
#    Resumable: rerun the same command after an interruption. Logs go to $W/prepare/.
tools/prepare-weights.sh --image dgxer-prep:qwen38 --out "$W"

# 3. An API key, in a file outside the repository, readable only by you.
install -d -m 0700 ~/.config/dgxer
( umask 077; openssl rand -hex 32 > ~/.config/dgxer/api-key )

# 4. Serve on this machine only (127.0.0.1), port 8100, with the key required, in the container dgxer-qwen38.
#    Then wait until GET /health answers 200: at most 30 minutes. The wait fails (returns non-zero, with a message)
#    if the container exits or the time runs out, so a script with `set -e` stops there.
set -a; . "$W/weights.env"; set +a
NAME=dgxer-qwen38 IMAGE=dgxer-engine:qwen38 ENGINE=cuda MAXLEN=262144 BIND_HOST=127.0.0.1 EXTRA_ARGS=--pack-admission \
  DGX_LANE_CAP=off DGX_COPY=1 PASS_ENV="DGX_LANE_CAP DGX_PLE_ROWS DGX_COPY" \
  API_KEY_FILE="$HOME/.config/dgxer/api-key" tools/serve-engine.sh
wait_dgxer() {  # wait_dgxer CONTAINER
  for i in $(seq 360); do
    curl -sf http://127.0.0.1:8100/health >/dev/null && { echo "the server is up"; return 0; }
    [ -n "$(docker ps -q -f "name=^$1\$")" ] || { docker logs --tail 20 "$1"; echo "the server exited" >&2; return 1; }
    sleep 5
  done
  echo "the server did not answer /health within 30 minutes" >&2; return 1
}
wait_dgxer dgxer-qwen38

# 5. A first request. printf is a shell builtin, so the key never appears on a command line. -f makes curl fail
#    on an HTTP error (401, 5xx) instead of printing the error body as if it were an answer.
printf 'header = "Authorization: Bearer %s"\n' "$(cat ~/.config/dgxer/api-key)" |
  curl -sf -K - http://127.0.0.1:8100/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 64}'
```

A working server answers step 5 with a JSON chat completion: the reply is in `choices[0].message.content`. If a
step fails after step 4, stop the server with `docker rm -f dgxer-qwen38` before you retry; it holds about 100 GiB.

What the steps do:

- `tools/prepare-weights.sh` (with the default `--checkpoint fp4local`) runs four steps, each inside the prep image:
  1. **hub-verify** hashes the 33 Hub files against `tools/weights/fp4local-b9ce18a6.manifest`.
     `--skip-hub-verify` skips the hashing and keeps the size check.
  2. **decode** runs `tools/csf_decode.py`. It decodes the checkpoint's CSF-compressed NVFP4 scales into standard
     E4M3 scales. It checks that each matrix re-encodes byte-identically, and checks every shard's sha256 as it is
     written.
  3. **ple** runs `tools/ple_repack_nvfp4.py`, which writes the 28.6 GiB PLE row table.
  4. **pack** runs `dgx-weights cold` on the GPU, which writes the 70.3 GiB `.dgxw` file the server boots from.

  At the end, the script writes `$W/weights.env`. That file sets `MODEL_HOST`, `MODEL_REV`, `PACKED` and
  `DGX_PLE_ROWS` for `serve-engine.sh`. For this checkpoint `MODEL_HOST` is the decoded copy under `$W`, not the
  Hub cache, which is why the Hub checkpoint can be deleted after preparation.
- `tools/serve-engine.sh` starts the container that `NAME` names (default `dgxer-engine`; here `dgxer-qwen38`) and
  returns. The first boot reads 75 GB. To follow it, run `docker logs -f dgxer-qwen38` in another terminal. Stop the
  server with `docker rm -f dgxer-qwen38`.
- `wait_dgxer` returns 0 once `GET /health` answers 200. It returns 1, with a message, when the container has exited
  (after printing its last 20 log lines) or after 30 minutes.
- The container uses the host's network, and `BIND_HOST` is the address the server listens on. `127.0.0.1` serves
  this machine only. To serve other machines, set `BIND_HOST=0.0.0.0` and keep the key: requests then cross your
  network as plain HTTP (see Prerequisites, Network).
- `serve-engine.sh` mounts the key file read-only into the container. It never passes the key as an argument or an
  environment variable. The server compares the key in constant time and never logs it, and its startup config
  line never prints it.
- Without `API_KEY_FILE`, the server needs no key. Do that only with `BIND_HOST=127.0.0.1`.
- `DGX_TURN_CACHE=0` turns the turn cache off and `DGX_COPY=0` turns copy drafts off. Add the variable to `PASS_ENV`.
- Step 4's variables: the header of `tools/serve-engine.sh` explains its own (`NAME`, `IMAGE`, `ENGINE`, `MAXLEN`,
  `BIND_HOST`, `EXTRA_ARGS`, `PASS_ENV`, `API_KEY_FILE`), and `SETTINGS.md` explains the server settings
  (`--pack-admission`, `DGX_LANE_CAP`, `DGX_COPY`, `DGX_PLE_ROWS`).

### NVIDIA's NVFP4 checkpoint instead

dgxer can also serve `nvidia/Qwen3.8-Flash-Next-NVFP4` at revision `fc694b54fb0174e0913e6adf86691ef85a4ead47`. The
engine runs the same kernels on it: the routed experts are NVFP4, and the pack step turns the checkpoint's BF16
attention, GDN and shared-expert weights into the same 128x128-block FP8. Two parts differ: the MTP head's experts
are FP8, and the server reads the PLE rows from the checkpoint's own shards.

`tools/prepare-weights.sh --checkpoint nvfp4` prepares it. There is nothing to decode or repack, so the script
runs two steps: **hub-verify** (the 25 Hub files against `tools/weights/nvfp4-fc694b54.manifest`) and **pack**. The
pack needs the GPU and 90 GiB MemAvailable (see Prerequisites). Give it its own `--out` directory, with about 77 GiB
free: the script refuses a directory that holds the other checkpoint's files. Only one server fits in memory, so stop
a running FP4-Local server first (`docker rm -f dgxer-qwen38`). The steps keep the Quickstart's numbers; step 3, the
API key, is the Quickstart's.

```bash
WN=/data/dgxer-weights-nvfp4
mkdir -p "$WN"

# 1. The checkpoint (123.6 GiB, into the Hugging Face cache). Keep it after packing: the server reads its PLE rows
#    from the shards. It must be the cache copy, not an `hf download --local-dir` copy.
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54fb0174e0913e6adf86691ef85a4ead47

# 2. Verify the download and write the packed file (71.4 GiB). The packed file records revision fc694b54, and the
#    server refuses it with any other checkpoint. Resumable, like Quickstart step 2.
tools/prepare-weights.sh --checkpoint nvfp4 --image dgxer-prep:qwen38 --out "$WN"

# 4. Serve, with this weights.env, then wait until GET /health answers 200 (the wait fails on an exited container
#    or after 30 minutes). weights.env sets MODEL_HOST to the checkpoint's directory in the Hugging Face cache. It
#    also sets DGX_PLE_ROWS empty. The server reads this checkpoint's PLE rows from the shards and ignores
#    DGX_PLE_ROWS; the empty value clears a rows path that an FP4-Local weights.env sourced earlier may have left in
#    the shell.
set -a; . "$WN/weights.env"; set +a
NAME=dgxer-qwen38 IMAGE=dgxer-engine:qwen38 ENGINE=cuda MAXLEN=262144 BIND_HOST=127.0.0.1 EXTRA_ARGS=--pack-admission \
  DGX_LANE_CAP=off DGX_COPY=1 PASS_ENV="DGX_LANE_CAP DGX_COPY" \
  API_KEY_FILE="$HOME/.config/dgxer/api-key" tools/serve-engine.sh
wait_dgxer() {  # wait_dgxer CONTAINER
  for i in $(seq 360); do
    curl -sf http://127.0.0.1:8100/health >/dev/null && { echo "the server is up"; return 0; }
    [ -n "$(docker ps -q -f "name=^$1\$")" ] || { docker logs --tail 20 "$1"; echo "the server exited" >&2; return 1; }
    sleep 5
  done
  echo "the server did not answer /health within 30 minutes" >&2; return 1
}
wait_dgxer dgxer-qwen38
```

The API key (Quickstart step 3) is shared by both checkpoints: if you already made one, keep it, because making a
new one stops every client that uses the old key. Step 5, the first request, is Quickstart step 5 unchanged.

### Qwen4-35B-A3B

dgxer serves Qwen4-35B-A3B from `nvidia/Qwen4-35B-NVFP4` at revision `8e5a3e908c39c939720386f56dccabdcc4da79d1`.
That one checkpoint holds everything the server reads: the weights, the tokenizer files and the chat template
(`tokenizer-compat/chat_template.jinja`). Build the `DGX_MODEL=qwen4` images first (see [Build](#build)), and stop
a running Qwen3.8 server (`docker rm -f dgxer-qwen38`): one fits in memory at a time. Give the preparation its own
`--out` directory, with about 25 GiB free. Run every step from the repository root. The steps keep the Quickstart's
numbers.

```bash
W4=/data/dgxer-weights-qwen4
mkdir -p "$W4"

# 1. The checkpoint (43.7 GiB, into the Hugging Face cache). Keep it after packing: the server reads its PLE rows
#    and the chat template from it. It must be the cache copy, not an `hf download --local-dir` copy.
hf download nvidia/Qwen4-35B-NVFP4 --revision 8e5a3e908c39c939720386f56dccabdcc4da79d1

# 2. Prepare the weights: verify the download, convert the tokenizer, write the packed file (22.6 GB). Resumable,
#    like Quickstart step 2.
tools/prepare-weights.sh --checkpoint qwen4 --image dgxer-prep:qwen4 --out "$W4"

# 3. The API key, as in Quickstart step 3. It is shared by both models: if ~/.config/dgxer/api-key exists, this
#    keeps it, because a new key stops every client that uses the old one.
[ -f ~/.config/dgxer/api-key ] || { install -d -m 0700 ~/.config/dgxer; ( umask 077; openssl rand -hex 32 > ~/.config/dgxer/api-key ); }

# 4. Serve on this machine only (127.0.0.1), port 8100, with the key required, in the container dgxer-qwen4. Then
#    wait until GET /health answers 200 (the wait fails on an exited container or after 30 minutes).
#    weights.env also sets TOKENIZER and CHAT_TEMPLATE, which serve-engine.sh mounts read-only, and the server's
#    model name follows from MODEL_REV: qwen4-35b-nvidia.
set -a; . "$W4/weights.env"; set +a
NAME=dgxer-qwen4 IMAGE=dgxer-engine:qwen4 ENGINE=cuda MAXLEN=262144 BIND_HOST=127.0.0.1 \
  API_KEY_FILE="$HOME/.config/dgxer/api-key" tools/serve-engine.sh
wait_dgxer() {  # wait_dgxer CONTAINER
  for i in $(seq 360); do
    curl -sf http://127.0.0.1:8100/health >/dev/null && { echo "the server is up"; return 0; }
    [ -n "$(docker ps -q -f "name=^$1\$")" ] || { docker logs --tail 20 "$1"; echo "the server exited" >&2; return 1; }
    sleep 5
  done
  echo "the server did not answer /health within 30 minutes" >&2; return 1
}
wait_dgxer dgxer-qwen4

# 5. A first request, at reasoning effort low, so the model thinks briefly and the answer reliably fits in
#    max_tokens. Thinking counts toward max_tokens: at the default effort (high) a request can spend all of it
#    thinking and return an empty answer, so give it a larger max_tokens. "reasoning_effort": "off" answers without
#    thinking.
printf 'header = "Authorization: Bearer %s"\n' "$(cat ~/.config/dgxer/api-key)" |
  curl -sf -K - http://127.0.0.1:8100/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model": "qwen4-35b-nvidia", "messages": [{"role": "user", "content": "Say hello."}], "reasoning_effort": "low", "max_tokens": 1024}'
```

A working server answers step 5 with a JSON chat completion: the reply is in `choices[0].message.content`. Stop the
server with `docker rm -f dgxer-qwen4`.

Qwen4 needs none of the Quickstart's tuning variables: `--pack-admission`, `DGX_COPY=1` and `DGX_LANE_CAP=off` are
the built-in defaults on both models (`SETTINGS.md`), and Qwen4 reads its PLE rows from the checkpoint, so it needs no
`DGX_PLE_ROWS`.

What step 2 does, inside the prep image like the Qwen3.8 steps:

1. **hub-verify** hashes the 27 Hub files against `tools/weights/qwen4-nvfp4-8e5a3e90.manifest`.
2. **tokenizer** runs `tools/qwen4_tokenizer.py` (standard-library Python), without the GPU or the network. It
   reads the checkpoint's `tiktoken.model`, `tokenizer_config.json` and the pre-tokenize pattern in
   `tokenization_qwen4.py` as data: it imports and runs nothing from the checkpoint. It writes
   `$W4/tokenizer/tokenizer.json`, and the step checks both outputs' sha256 against the manifest.
3. **pack** runs `dgx-weights cold` on the GPU and writes `$W4/packed/qwen4-35b-nvidia-8e5a3e90.dgxw`. The packed
   file records revision 8e5a3e90, and the server refuses it with any other checkpoint.

**BF16 dense weights (experimental).** FP8 is the default and the tested configuration. To keep the checkpoint's
BF16 weights outside the routed experts in BF16 instead, prepare a second weights directory with `--dense bf16` and
serve from its weights.env:
`tools/prepare-weights.sh --checkpoint qwen4 --dense bf16 --image dgxer-prep:qwen4 --out /data/dgxer-weights-qwen4-bf16`.
Its packed file, `qwen4-35b-nvidia-8e5a3e90-bf16.dgxw`, is about 25.8 GB instead of 22.6 GB, and serving it uses
correspondingly more memory. Its weights.env sets `DENSE_PRECISION=bf16`, which `tools/serve-engine.sh` passes to the
server as `--qwen4-dense-precision bf16`. The server refuses a BF16 pack served as FP8, and an FP8 pack served as
BF16. This option may change or be removed in a later release.

### Clients

- **OpenAI SDKs and tools:** base URL `http://<host>:8100/v1`, API key = the key file's contents, model
  `qwen3.8-flash-next` (Qwen3.8 Quickstart) or `qwen4-35b-nvidia` (Qwen4 steps): the server's `--model` name,
  which `GET /v1/models` lists. They send the key as `Authorization: Bearer <key>`.
- **Anthropic clients** send it as `x-api-key: <key>`. Either header works on every route.
- **Claude Code**, on the client machine, after copying the key there over a secure channel:

  ```bash
  export ANTHROPIC_BASE_URL=http://<host>:8100
  export ANTHROPIC_API_KEY="$(cat ~/.config/dgxer/api-key)"
  claude
  ```

- **Model names, both models.** One server serves one model, and it answers a request whatever model name the
  request gives. `/v1/chat/completions` and `/v1/completions` report the server's `--model` name in the response;
  `/v1/messages` and `/v1/responses` echo the name the request sent. So Claude Code, which asks for Claude model
  names, gets Qwen3.8-Flash-Next or Qwen4-35B-A3B, whichever the server runs, under the name it asked for.

## API

All routes share port 8100 and one model, with up to 8 requests decoding at once (`LANES`, default 8).

| Route | API | Notes |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions | Streaming, tools (Qwen3-Coder XML parsed into `tool_calls`), `response_format` JSON schema, `reasoning_effort`, logprobs, `min_p`, `min_tokens`, `parallel_tool_calls: false`, cached-token usage |
| `POST /v1/completions` | OpenAI Completions | Streaming, logprobs |
| `POST /v1/responses` | OpenAI Responses, **stateless** | The whole conversation in `input`. `previous_response_id`, `store: true`, `background`, `conversation` and stored prompts are refused. |
| `POST /v1/messages` | Anthropic Messages | Streaming, `tool_use` / `tool_result`, thinking blocks (placeholder signature), `output_config.format` JSON schema. No assistant prefill. Server tools are dropped. |
| `POST /v1/messages/count_tokens` | Anthropic | |
| `GET /v1/models` | OpenAI | |
| `POST /tokenize`, `POST /detokenize` | token ids | |
| `GET /metrics` | Prometheus | Includes `dgx_worker_resets_total`, `dgx_lane_errors_total{kind="nonfinite"\|"catchup"}` (`catchup` is reserved and stays 0 today), `dgx_nonfinite_cache_rejects_total` and `dgx_prompt_snap_skipped_total{reason="rejected"\|"check_busy"}` (see Device errors below) |
| `GET /health` | | **No key needed.** 200 once the engine has warmed up, else 503. After a worker reset it is still 200, with the body `degraded: worker reset at <time>, <reason>` (an empty body means ok). |

- **Text only.** Image, audio, video, file and document parts are accepted on every route. Each one is replaced
  by a short note saying it was omitted, so a conversation that holds one keeps working.
- **Authentication.** With a key configured, every route but `/health` needs it. A missing or wrong key gets HTTP
  401, with the Anthropic error envelope under `/v1/messages`.
- **Tools.** A malformed function tool (a `"function"` tool with no `function` object or no name), tool-call
  `arguments` that are not a JSON object, or a `/v1/messages` `tool_use` input that is not an object gets HTTP
  400 naming the index (for example `tools[2].function`). A tool of another type is not run by this server: on
  `/v1/messages` (Anthropic server or client tools such as `web_search_*` or `text_editor_*`), and on the other
  routes with Qwen3.8 (OpenAI `custom` and the like), it is left out of the prompt, the request proceeds, and the
  server log gets a `warning: left out of the prompt` line naming it. On the other routes with Qwen4, the
  official Qwen4 encoder's rule applies instead: a tool of type X (not `function`) with a `function` object gets
  HTTP 400 (`type must be "function"`); a tool of type X without one is wrapped as a function tool and offered
  to the model.
- **Chat logprobs.** A streamed and a non-streamed chat response carry the same entries: one for each token whose
  text is returned, whole or in part (a token that a stop string cuts keeps its entry; a token the stop string removes
  entirely has none), and one for the end-of-turn token. With `include_reasoning: false`, no token sampled while the
  model reasons has an entry, nor does the `</think>` token, so the hidden text is nowhere in the response.
- **Refused rather than ignored (HTTP 400):** `n` other than 1, `best_of` other than 1, a non-empty `logit_bias`,
  `echo: true`, `presence_penalty`, `frequency_penalty` or `repetition_penalty` away from neutral, and
  `prompt_logprobs`.
- **Integer parameters are validated as sent (HTTP 400).** `max_tokens` and `max_completion_tokens` must be at
  least 1 (0 is refused), `top_logprobs` and an integer `logprobs` 0 to 20, `top_k` -1 or more (up to 2147483647),
  `seed` 0 or more, `stop_token_ids` a list of non-negative integers below 2^32. A negative, fractional, string or
  out-of-range value is refused with a message naming the field and the value, not treated as omitted. A JSON
  `null` means absent, and `max_completion_tokens: null` does not hide `max_tokens`.
- **Logprobs.** A reported logprob is the raw target log-probability (logit minus log-sum-exp), also for a token
  outside the row's 20 listed alternatives. A logprob that is not finite is reported as `-9999.0`, never `null`.
- **Token-id prompts.** A `/v1/completions` prompt given as token ids gets HTTP 400 if any id is at or above the
  tokenizer's vocabulary size.
- **Request limits.** Two independent limits apply, checked in this order:
  - **Body size.** A request body above 64 MiB gets HTTP 413, with a JSON error naming the limit
    (`DGX_MAX_BODY_BYTES` changes it).
  - **Context.** A body within that size, but whose prompt plus `max_tokens` exceeds the usable context (below),
    gets HTTP 400. A request that passes runs to its `max_tokens` unless it stops earlier.

  Under load, more than `DGX_MAX_WAITING` queued requests (default 256) get HTTP 429 with `Retry-After`. With
  `DGX_QUEUE_TIMEOUT_S` set (default off), a request still queued past it gets 503, or an error event if it is
  already streaming.
- **When a stream starts.** A streamed request sends no bytes, headers included, until it is validated, rendered and
  tokenized, so every error found up to then keeps its HTTP status (400, 413, 429, 503), as for a non-streamed
  request. That silence grows with the prompt's length: the server reads, renders and tokenizes the whole prompt
  before it sends the headers.
  Then the headers and a first event go out at once: one `:` comment on `/v1/chat/completions` and
  `/v1/completions`, `message_start` and a `ping` on `/v1/messages`, `response.created` and `response.in_progress`
  on `/v1/responses`. After that, the OpenAI-style routes and `/v1/responses` send a `:` comment after every
  `sse_ping_s` seconds (default 10) without an event; `/v1/messages` sends a `ping` event every `sse_ping_s` seconds
  until the generation ends. The preparation runs off the server's async workers, as do
  `/tokenize`, `/detokenize` and `/v1/messages/count_tokens`, so one long prompt does not delay other streams' events
  or `/health`.
- **Structured output limits.** A JSON schema, regex, choice list or Lark grammar is checked before it is compiled.
  One over a limit gets HTTP 400 with a message that names the limit:
  - Lark: 1 MiB, 20,000 rules, and a reference chain of 5,000 (weighted by the rules' sizes).
  - JSON schema: 256 KiB and 64 levels of nesting, also as `%json` inside Lark and in tool parameters. A chain of
    `$ref` hops may reach 4,000 levels, counting each referenced definition's own nesting (a cycle counts every
    definition in it once). Options are bounded too: a schema
    whose `anyOf`, `oneOf` or `allOf` options, applied to their sibling keywords, would expand past 4,000,000
    schema nodes is refused.
  - Regex and choice lists: 64 KiB.

  At most 2 grammars compile at a time; other requests wait in arrival order. The compile queue waits up to
  `DGX_QUEUE_TIMEOUT_S`, or 30 s when that is off; past it the request gets 503 with `Retry-After`. A request that
  compiles then waits for a lane (engine admission) as usual. A grammar that crashes the compiler gets HTTP 500
  "structured output: grammar compiler failed", and the server keeps running.
- **Context and sampling.** The usable context is `--max-model-len` (default 262,144) less a margin for the
  decoding rounds in flight: 262,080 tokens with copy drafts on (`DGX_COPY=1`) and 262,112 with them off. `GET
  /v1/models` reports it as `max_model_len`, and the startup log prints it. The checkpoint's sampling defaults apply
  (temperature 1.0, top_p 0.95, top_k 20). Qwen3.8: reasoning efforts map onto the chat template's `low`,
  `medium` and `xhigh`. Qwen4: `off`, `low`, `high` and `xhigh` as they are, and `none` -> `off`, `minimal` ->
  `low`, `medium` -> `high`, `max` -> `xhigh` (SETTINGS.md, "Qwen4 reasoning effort names"). On either model any
  other effort value gets HTTP 400 naming the accepted ones; none is run at a default instead.

- **Device errors.** A device error no longer ends the server.
  - **One request.** If the GPU flags a single request's lane (a NaN or infinity in the model's output), only
    that request fails: HTTP 500 for a non-streaming request, an error event for a
    streaming one, with the message `non-finite value in the model's output (request <id>); the request was
    stopped`. Its KV pages are freed and nothing of it is cached. Every other request carries on, and the log
    names the request id. `dgx_lane_errors_total` counts these.
  - **No lane to blame.** The GPU's round-error bits (more rows than the captured graph covers) guard invariants
    of how rounds are built and are not expected in service; the server handles them anyway. It fails every
    request that is decoding or prefilling, resets its worker state
    (lanes, queued rounds, the prefix cache) and keeps serving; requests still waiting for a lane stay queued.
    `dgx_worker_resets_total` counts these. `/health` stays 200 but its body says
    `degraded: worker reset at <time>, <reason>` (UTC) until `DGX_HEALTH_CLEAN_ROUNDS` rounds (default 100) have
    finished with no device error, then returns to an empty 200.
  - **Nothing non-finite is cached.** Before the prefix cache takes a finished turn (or, with `DGX_PROMPT_SNAP=1`,
    a prompt end), one GPU kernel scans its KV pages and snapshot for NaN or infinity. The scan runs alongside the
    other requests and does not pause them. A follow-up of that conversation waits for the answer rather than
    prefill from scratch. A hit keeps the turn out of the cache: a log line names the request, and
    `dgx_nonfinite_cache_rejects_total` (or `dgx_prompt_snap_skipped_total{reason="rejected"}`) counts it.
    `DGX_CACHE_INSERT_CHECK=0` turns the scan off.
  - **The reset itself fails.** If a CUDA call fails during the reset, or the GPU does not finish its queued work
    within 30 s, the process writes one line to stderr and exits with code 70, and does not serve on that context. It does not re-initialise CUDA in place, so a
    supervisor or restart policy (systemd `Restart=`, `docker run --restart unless-stopped`) is expected to start
    it again.
- **Exit codes.** `dgx-serve-cuda` exits with:
  - **1** when it cannot start: a malformed setting, a missing or mismatched checkpoint or pack, or a CUDA error
    while loading. The reason is on stderr.
  - **70** when a worker reset fails (see Device errors above). A supervisor should restart the server.
  - **71** when the PLE row reader failed or stalled. A supervisor should restart the server.
  - Otherwise it runs until a signal stops it.

The full contract is in the module comments of `crates/server/src/api.rs`, `anthropic.rs` and `responses.rs`.

## Known limits

- **One box, one GPU, a model per build.** A build serves the model `DGX_MODEL` named, and one server runs at a
  time.
  - **Qwen3.8-Flash-Next** (`DGX_MODEL=qwen38`): `nvidia/Qwen3.8-Flash-Next-FP4-Local` at revision `b9ce18a6` by
    default, or `nvidia/Qwen3.8-Flash-Next-NVFP4` at `fc694b54` (see
    [NVIDIA's NVFP4 checkpoint instead](#nvidias-nvfp4-checkpoint-instead)). The packed file records the revision,
    and the server refuses a pack from any other.
  - **Qwen4-35B-A3B** (`DGX_MODEL=qwen4`): `nvidia/Qwen4-35B-NVFP4` at revision `8e5a3e90` only, with the
    `tokenizer.json` that `tools/qwen4_tokenizer.py` writes (see
    [Qwen4-35B-A3B](#qwen4-35b-a3b)).

  The binaries run on GB10 (sm_121a) only.
- **Concurrent sequences share one KV page pool** of 1M tokens; a prompt that does not fit waits.
- **Greedy output can differ with batch composition.** Requests share verify rounds, so at a near-tie between two
  tokens, what else is running can decide the pick. Batch equality is tested only at a fixed draft depth.
- **The default decode path is not run-to-run deterministic for some prompts.** The same greedy request, sent
  twice to the same build, can differ after some tokens. The server has no setting that makes it reproducible:
  the row-identity mode used in dgxer's own release checks exists only in its development tools, for one sequence.
- **Constrained requests verify one token per round**, without drafts: JSON schema, grammar and `min_tokens`.
- **Usable context.** 262,080 tokens with copy drafts on and 262,112 with them off, at the default
  `--max-model-len 262144`: the server keeps the rest for the decoding rounds in flight. A prompt that fills the
  usable context is refused as `prompt is too long: N tokens > M maximum`.

## Images: why there are two

`tools/build-engine-image.sh` with `PREP=1` builds two images from the same commit:

- the server image: Ubuntu 24.04 with `dgx-serve` and `dgx-serve-cuda`;
- the prep image: the same base with `dgx-weights`, `csf_decode.py`, `ple_repack_nvfp4.py`, and Ubuntu's `python3`
  and `python3-numpy`.

The server image stays minimal for these reasons:

- **Attack surface.** The server listens on the network for weeks at a time. Python has no part in serving, so the
  server image carries no interpreter.
- **Privileges.** Preparation writes about 200 GiB to a host directory. The server mounts the weights read-only.
- **Lifecycle.** Preparation runs once per checkpoint revision; serving runs continuously.

The server reads only packed files whose layout version matches its own. Build both images in one run, from one
commit. `prepare-weights.sh` redoes the pack step when a different prep image made the existing pack.

## Model

dgxer does not include model weights. You download them from Hugging Face and use them under their own terms:

- **Served checkpoint:** [`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)
  at revision `b9ce18a6887e18c089fdea8509a33e63429a3300`, under the NVIDIA Open Model Agreement. Its model card
  identifies the base model's terms.
- **Alternative served checkpoint, and the reference tests' checkpoint** (see
  [NVIDIA's NVFP4 checkpoint instead](#nvidias-nvfp4-checkpoint-instead) and [Tests](#tests)):
  [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) at revision
  `fc694b54fb0174e0913e6adf86691ef85a4ead47`, under the NVIDIA Open Model License.
- **Base model:** Qwen3.8-Flash-Next, under the Qwen Community License 1.0.
- **Qwen4 served checkpoint** (see [Qwen4-35B-A3B](#qwen4-35b-a3b)):
  [`nvidia/Qwen4-35B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-NVFP4) at revision
  `8e5a3e908c39c939720386f56dccabdcc4da79d1`, under the Apache License 2.0 as its model card states.
- **Qwen4 base model:** Qwen4-35B-A3B, under the Apache License 2.0 as its model card states.

Qwen3.8-Flash-Next and Qwen4-35B-A3B are models of the Qwen team. NVIDIA, DGX, DGX Spark and CUDA are trademarks of NVIDIA
Corporation. dgxer is an independent project; no endorsement by either is implied.

## Tests

`cargo test --workspace` runs the CPU tests. Tests that launch CUDA are `#[ignore]`; run them with
`cargo test -- --ignored` on a Spark. The kernel reference tests compare against fixtures that you generate
locally from your own copy of the checkpoint: see [crates/TEST-FIXTURES.md](crates/TEST-FIXTURES.md).

## License and notices

Salient Data licenses its contributions to dgxer under the [Apache License 2.0](LICENSE). Third-party components keep
their own licenses: see [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
