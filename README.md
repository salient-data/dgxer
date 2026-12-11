# dgxer

dgxer is a native Rust and CUDA inference engine. It serves one model, Qwen3.8-Flash-Next, on one NVIDIA DGX
Spark. Its kernels are hand-written for the Spark's GB10 GPU (sm_121a). It serves the model's text tower from
NVIDIA's `nvidia/Qwen3.8-Flash-Next-FP4-Local` checkpoint. The routed experts are NVFP4. The attention, GDN and
shared-expert layers run as 128x128-block FP8. It speculates with the checkpoint's MTP head and with copy drafts,
and it caches prefixes and finished turns. One process answers the OpenAI and Anthropic HTTP APIs.

dgxer is distributed as source. You build the binaries and the two container images on your own Spark, with your
own CUDA Toolkit. The model weights are not part of dgxer; you obtain them separately (see [Model](#model)).

- [Prerequisites](#prerequisites)
- [Build](#build)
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

From the repository root, on the Spark:

```bash
PREP=1 TAG=dgxer-engine:local tools/build-engine-image.sh
```

The script builds `dgx-serve`, `dgx-serve-cuda` and `dgx-weights` in release mode, then two images from the same
tree: the server image `dgxer-engine:local` and the weight-preparation image `dgxer-prep:local`. The first build
compiles every kernel and takes a while. Both images carry `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` and the
third-party license texts in `/opt/dgxer/`.

## Quickstart

Run every step from the repository root. `W` holds the prepared weights; pick a disk with about 205 GiB free.

```bash
W=/data/dgxer-weights

# 1. The checkpoint, at the revision dgxer serves by default (95.2 GiB, into the Hugging Face cache).
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local --revision b9ce18a6887e18c089fdea8509a33e63429a3300

# 2. Prepare the weights: verify the download, decode its CSF scales, repack the PLE table, write the packed file.
#    Resumable: rerun the same command after an interruption. Logs go to $W/prepare/.
tools/prepare-weights.sh --image dgxer-prep:local --out "$W"

# 3. An API key, in a file outside the repository, readable only by you.
install -d -m 0700 ~/.config/dgxer
( umask 077; openssl rand -hex 32 > ~/.config/dgxer/api-key )

# 4. Serve on this machine only (127.0.0.1), port 8100, with the key required. Then wait for the server: at most
#    30 minutes, and stop waiting if the container exits.
set -a; . "$W/weights.env"; set +a
IMAGE=dgxer-engine:local ENGINE=cuda MAXLEN=262144 BIND_HOST=127.0.0.1 EXTRA_ARGS=--pack-admission \
  DGX_LANE_CAP=off DGX_COPY=1 PASS_ENV="DGX_LANE_CAP DGX_PLE_ROWS DGX_COPY" \
  API_KEY_FILE="$HOME/.config/dgxer/api-key" tools/serve-engine.sh
for i in $(seq 360); do
  curl -sf http://127.0.0.1:8100/health >/dev/null && break
  docker ps -q -f name=^dgxer-engine$ | grep -q . || { docker logs --tail 20 dgxer-engine; echo "the server exited"; break; }
  sleep 5
done

# 5. A first request. printf is a shell builtin, so the key never appears on a command line. -f makes curl fail
#    on an HTTP error (401, 5xx) instead of printing the error body as if it were an answer.
printf 'header = "Authorization: Bearer %s"\n' "$(cat ~/.config/dgxer/api-key)" |
  curl -sf -K - http://127.0.0.1:8100/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 64}'
```

A working server answers step 5 with a JSON chat completion: the reply is in `choices[0].message.content`. If a
step fails after step 4, stop the server with `docker rm -f dgxer-engine` before you retry; it holds about 100 GiB.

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
- `tools/serve-engine.sh` starts the container `dgxer-engine` and returns. The first boot reads 75 GB. To follow
  it, run `docker logs -f dgxer-engine` in another terminal. Stop the server with `docker rm -f dgxer-engine`.
- The container uses the host's network, and `BIND_HOST` is the address the server listens on. `127.0.0.1` serves
  this machine only. To serve other machines, set `BIND_HOST=0.0.0.0` and keep the key: requests then cross your
  network as plain HTTP (see Prerequisites, Network).
- `serve-engine.sh` mounts the key file read-only into the container. It never passes the key as an argument or an
  environment variable. The server compares the key in constant time and never logs it, and its startup config
  line never prints it.
- Without `API_KEY_FILE`, the server needs no key. Do that only with `BIND_HOST=127.0.0.1`.
- `DGX_TURN_CACHE=0` turns the turn cache off and `DGX_COPY=0` turns copy drafts off. Add the variable to `PASS_ENV`.
- Step 4's variables: the header of `tools/serve-engine.sh` explains its own (`IMAGE`, `ENGINE`, `MAXLEN`,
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
a running FP4-Local server first (`docker rm -f dgxer-engine`).

```bash
WN=/data/dgxer-weights-nvfp4

# 1. The checkpoint (123.6 GiB, into the Hugging Face cache). Keep it after packing: the server reads its PLE rows
#    from the shards. It must be the cache copy, not an `hf download --local-dir` copy.
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54fb0174e0913e6adf86691ef85a4ead47

# 2. Verify the download and write the packed file (71.4 GiB). The packed file records revision fc694b54, and the
#    server refuses it with any other checkpoint. Resumable, like Quickstart step 2.
tools/prepare-weights.sh --checkpoint nvfp4 --image dgxer-prep:local --out "$WN"

# 3. Serve as in Quickstart step 4, with this weights.env, then wait with the same loop as Quickstart step 4.
#    weights.env sets MODEL_HOST to the checkpoint's directory in the Hugging Face cache. It also sets DGX_PLE_ROWS
#    empty. The server reads this checkpoint's PLE rows from the shards and ignores DGX_PLE_ROWS; the empty value
#    clears a rows path that an FP4-Local weights.env sourced earlier may have left in the shell.
set -a; . "$WN/weights.env"; set +a
IMAGE=dgxer-engine:local ENGINE=cuda MAXLEN=262144 BIND_HOST=127.0.0.1 EXTRA_ARGS=--pack-admission \
  DGX_LANE_CAP=off DGX_COPY=1 PASS_ENV="DGX_LANE_CAP DGX_COPY" \
  API_KEY_FILE="$HOME/.config/dgxer/api-key" tools/serve-engine.sh
```

The API key (Quickstart step 3) is shared by both checkpoints: if you already made one, keep it, because making a
new one stops every client that uses the old key. Then send the first request as in Quickstart step 5.

### Clients

- **OpenAI SDKs and tools:** base URL `http://<host>:8100/v1`, API key = the key file's contents, model
  `qwen3.8-flash-next`. They send the key as `Authorization: Bearer <key>`.
- **Anthropic clients** send it as `x-api-key: <key>`. Either header works on every route.
- **Claude Code**, on the client machine, after copying the key there over a secure channel:

  ```bash
  export ANTHROPIC_BASE_URL=http://<host>:8100
  export ANTHROPIC_API_KEY="$(cat ~/.config/dgxer/api-key)"
  claude
  ```

  The server answers every model name Claude Code asks for with Qwen3.8-Flash-Next and echoes the name back.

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
| `GET /metrics` | Prometheus | |
| `GET /health` | | **No key needed.** 200 once the engine has warmed up, else 503. |

- **Text only.** Image, audio, video, file and document parts are accepted on every route. Each one is replaced
  by a short note saying it was omitted, so a conversation that holds one keeps working.
- **Authentication.** With a key configured, every route but `/health` needs it. A missing or wrong key gets HTTP
  401, with the Anthropic error envelope under `/v1/messages`.
- **Refused rather than ignored (HTTP 400):** `n` other than 1, `best_of` other than 1, a non-empty `logit_bias`,
  `echo: true`, `presence_penalty`, `frequency_penalty` or `repetition_penalty` away from neutral, and
  `prompt_logprobs`.
- **Request limits.** Two independent limits apply, checked in this order:
  - **Body size.** A request body above 64 MiB gets HTTP 413, with a JSON error naming the limit
    (`DGX_MAX_BODY_BYTES` changes it).
  - **Context.** A body within that size, but whose prompt plus `max_tokens` exceeds the 262,144-token context,
    gets HTTP 400.

  Under load, more than `DGX_MAX_WAITING` queued requests (default 256) get HTTP 429 with `Retry-After`. With
  `DGX_QUEUE_TIMEOUT_S` set (default off), a request still queued past it gets 503, or an error event if it is
  already streaming.
- **Context and sampling.** The context is up to 262,144 tokens. The checkpoint's sampling defaults apply
  (temperature 1.0, top_p 0.95, top_k 20). Reasoning efforts map onto the chat template's `low`, `medium` and
  `xhigh`.

The full contract is in the module comments of `crates/server/src/api.rs`, `anthropic.rs` and `responses.rs`.

## Known limits

- **One model, one box, one GPU.** The default runs `nvidia/Qwen3.8-Flash-Next-FP4-Local` at revision `b9ce18a6`.
  The only other checkpoint is `nvidia/Qwen3.8-Flash-Next-NVFP4` at `fc694b54` (see
  [NVIDIA's NVFP4 checkpoint instead](#nvidias-nvfp4-checkpoint-instead)). The packed file records the revision, and
  the server refuses a pack from any other. The binaries run on GB10 (sm_121a) only.
- **Concurrent sequences share one KV page pool** of 1M tokens; a prompt that does not fit waits.
- **Greedy output can differ with batch composition.** Requests share verify rounds. Batch equality is tested only
  at a fixed draft depth.
- **The default decode path is not run-to-run deterministic for some prompts.** The same greedy request, sent
  twice to the same build, can differ after some tokens. The server has no setting that makes it reproducible:
  the row-identity mode used in dgxer's own release checks exists only in its development tools, for one sequence.
- **Constrained requests verify one token per round**, without drafts: JSON schema, grammar and `min_tokens`.
- **Prompt length.** A prompt that fills the context is refused as `prompt is too long: N tokens > M maximum`.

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

Qwen3.8-Flash-Next is a model of the Qwen team. NVIDIA, DGX, DGX Spark and CUDA are trademarks of NVIDIA
Corporation. dgxer is an independent project; no endorsement by either is implied.

## Tests

`cargo test --workspace` runs the CPU tests. Tests that launch CUDA are `#[ignore]`; run them with
`cargo test -- --ignored` on a Spark. The kernel reference tests compare against fixtures that you generate
locally from your own copy of the checkpoint: see [crates/TEST-FIXTURES.md](crates/TEST-FIXTURES.md).

## License and notices

Salient Data licenses its contributions to dgxer under the [Apache License 2.0](LICENSE). Third-party components keep
their own licenses: see [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
