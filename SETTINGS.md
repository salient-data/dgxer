# Engine settings (dgx-serve-cuda)

This page lists every setting of the GPU server `dgx-serve-cuda`. The code is `crates/serving/src/config.rs`:
its `SETTINGS` table has the same rows as the table below, and a test fails when a row is missing here or when
this file is absent. Every default equals the value the code had before the setting existed, so a server
started without a config file and without new flags or variables behaves as it did before the settings table.

## Names and precedence

A setting has one snake_case name `n`, spelt three ways:

- config file key: `n`;
- environment variable: `DGX_` followed by `n` in capitals (`copy_first` is `DGX_COPY_FIRST`);
- command-line flag: `--` followed by `n` with `_` written as `-` (`kv_tokens` is `--kv-tokens`). A boolean
  setting takes `--n` for true, `--no-n` for false, or `--n=true|false|1|0`. Every other flag takes its value
  as the next argument or as `--n=VALUE`.

The flags and variables that existed before the table keep working. Two old flags do not follow the rule and
stay as aliases: `--max-ctx` (of `max_model_len`) and `--prefill-interleave` (sets `prefill_first` false).
`--no-spec`, `--no-pack-admission` and `--pack-admission` already follow it.

Precedence, highest first:

1. the command line;
2. the environment;
3. the config file: `--config PATH`, else the file `DGX_CONFIG` names;
4. the built-in default.

A server that `dgxer start` runs in a container reads only the recipe's settings, not the variables of your shell. The start
names the variables that it leaves out. It stops when `DGX_API_KEY`, `DGX_API_KEY_FILE` or `DGX_HOST` asks for something else
than the recipe, and names the setting to use. There is one exception: when the recipe has a key, another `DGX_API_KEY` is only named
in a line, and the recipe's key counts.

In a recipe, `api_key_file` names a file, or is `"unset"` for a server without a key.

These are errors, so a typo cannot pass silently:

- a setting given twice on the command line, by any of its flags. Before the settings table the last flag won;
- a key given twice in the file;
- a file key that the table does not have;
- a value outside the setting's type or range;
- a retired setting, by its flag, its file key or its variable (set to anything but empty). The error names the
  setting and why it went. The one retired setting is `qwen4_unknown_effort`, removed in v1.1 before any release
  shipped it: Qwen4 now maps `reasoning_effort` names itself (see "Qwen4 reasoning effort names" below).

`--print-config` prints every setting and where its value came from (`default`, `file PATH:LINE`,
`env DGX_...` or `cli --flag`), then exits. It needs no checkpoint and loads nothing. Each output line is also
a config file line. Unset settings and the API key are printed as comment lines.

`--check-memory` reads the settings, the packed weights' header and the checkpoint's headers, then exits without
loading anything. It refuses a checkpoint of another model as a start does. It prints `memory_needed_bytes = N`, the memory that
the server takes and 8 GiB that stay free. `memory_part_* = ` lines give that number by part, and
`memory_pool_pages`, `memory_context_pages` and `memory_page_tokens` the pool's size. When a start would refuse now, it also prints what the refusal would say, one `memory_refusal = ` line
each: the sum, then the ways to get room, with the largest `kv_tokens` that fits at the other settings. With `vision` on, a
start refuses when less than N bytes are available; a Muse server does so with `vision` off too. With `vision` off, a Qwen server refuses only when its weights and 8 GiB do not fit. When
the rest does not fit, `memory_note = ` lines say the same as a refusal, and the start goes on; one such line says when less than 8 GiB stay free. With `--print-config` too, the settings come first. `dgxer start` and `dgxer doctor` use it.

At startup the server prints one line before any other:

```text
dgx-serve-cuda: config: 102 settings, M non-default: name=value ...
```

With no changes the line reads `config: 102 settings, 0 non-default`. The API key is shown as `<set>`. Every
other startup line is unchanged at defaults, so scripts that match them keep working: the round
config line, the prefill mode line, kv reservation, prompt-end snapshots and the http line. Since v1.7 a `kv renewal`
line follows kv reservation: it names the renewal chunk and the 60 s backfill window (see `reserve_max_new`); a request
waiting for pages logs one `[kv] deferral:` line, and `/health` and `dgxer status` show `waiting for KV pages: req N,
S s`. Since v1.1 the prefill
mode line of a Qwen4 server reads `prefill interleaved, 65536 row-layers per round` at defaults (see `prefill_first`);
Qwen3.8's still reads `prefill first (...)`. A Muse server's reads `prefill interleaved, 8192 row-layers per round`, and
behind it stands `prefill quantum 500 ms per decode round (whole layers)`: the time decides there, not the row-layers.

### Qwen4 reasoning effort names

Qwen4's encoder has four effort levels: `off`, `low`, `high` and `xhigh`. On all three routes (`reasoning_effort` on
`/v1/chat/completions`, `output_config.effort` or `effort` on `/v1/messages`, `reasoning.effort` on `/v1/responses`) a Qwen4 server also accepts the
OpenAI names that agent clients send, and maps each to a level. No setting changes this table:

| Requested | Level |
|---|---|
| `off`, `low`, `high`, `xhigh` | the same |
| `none` | `off` |
| `minimal` | `low` |
| `medium` | `high` (Qwen4 has no medium; high is its default) |
| `max` | `xhigh` |

Any other value gets HTTP 400 naming this table. In v1.1 pre-release builds, the setting `qwen4_unknown_effort`
(default `default`) ran an unknown value at `qwen4_default_effort` with a log warning, so `none` ran at high. At
startup a Qwen4 server prints the table once: `dgx-serve-cuda: qwen4 effort names off, low, high, xhigh; mapped:
none -> off, minimal -> low, medium -> high, max -> xhigh`. Qwen3.8 keeps its own names (`none`, `minimal`, `low`,
`medium`, `high`, `xhigh`, `max`, mapped onto its chat template's levels); any other value is HTTP 400 there too,
as in v1.

### Muse Glimmer reasoning effort names

Muse Glimmer's encoder has four effort levels: `low`, `medium`, `high` and `xhigh`. The model cannot answer without
thinking, so its lowest level stands for "no thinking". No setting changes this table:

| Requested | Level |
|---|---|
| `low`, `medium`, `high`, `xhigh` | the same |
| `none`, `minimal` | `low` |
| `max` | `xhigh` |
| nothing | `xhigh`, the model's own default |

`enable_thinking: false` gives `low`, whatever effort stands beside it. Any other value gets HTTP 400.

### Thinking before a constrained answer, and thinking budgets

These rules have no setting. They apply to all three models. The tags are those of the Qwen models. Muse Glimmer ends its thinking
with `<|eom|>` where they write `</think>`, and it always thinks: `enable_thinking: false` is its lowest effort level. So on Muse the
model thinks before a constrained answer or a forced call then too, unless `max_tokens` is 512 or less.

- **Forced tool calls.** A request that forces a tool call with thinking on can think before the call:
  `tool_choice` names a function or is `required` (on `/v1/messages`, `tool` or `any`). The tool grammar
  applies from `</think>`, or from a `<tool_call>` that ends thinking. Thinking stops (only `</think>` is
  allowed) when fewer than 512 tokens of `max_tokens` are left, so the call can complete. With thinking off,
  the grammar applies from the first token, as in v1.
- **JSON schema, `json_object`, regex, choice and grammar.** With thinking on, the model thinks first and the constraint
  applies from the token after `</think>`. The answer is exactly what the constraint describes, and the thinking is returned as
  reasoning. The same 512-token rule ends the thinking. So a request with `max_tokens` of 512 or less answers without
  thinking. Up to v1.9 the constraint applied to the thinking itself, and such a reply had no answer.
- **`thinking.budget_tokens` on `/v1/messages`.**
  - It must be an integer of at least 1 and below `max_tokens`. Any other value gets HTTP 400: "set
    budget_tokens below max_tokens, or leave it out".
  - There is no floor of 1024, unlike Anthropic's hosted API. Every request the hosted API accepts passes here.
  - With thinking disabled, the field is ignored, as on the hosted API.
- **How a budget is enforced.**
  - A request with a budget is a masked lane when `max_tokens` − `budget_tokens` is more than 256: once the
    budget is spent, only `</think>` is allowed.
  - A masked lane runs without speculative decoding for the whole request. So such a request decodes slower
    than one without a budget.
  - When `max_tokens` − `budget_tokens` is 256 or less, `max_tokens` already ends thinking within 256 tokens of
    the budget. That request is not masked and keeps speculative decoding.
  - A constrained request, a forced tool call among them, is a masked lane in any case. Its thinking stops at the smaller of the budget and the
    512-token reserve rule above.

### Host names

A server without an API key answers a request only when its `Host` names the server: an IP address, `localhost`, the
machine's own host name, or that name with `.local`. `allowed_hosts` adds further names, for example the name that a
reverse proxy or a private network gives the machine: `--allowed-hosts spark.example,models.example`. Any other name gets
HTTP 403, and the message names the setting. This keeps a web page in a browser on the same network from using the server
under a name of its own. A server with an API key does not check the name.

### Stream budget

`stream_budget_bytes` bounds what one streaming response may hold between the server and a slow client. Without
it, a client that stays connected but stops reading made the server queue every later event in memory (a token
with top-20 logprobs is about 1.6 KB of SSE), up to the whole completion.

- **What is counted.** The serialized size of each queued event, plus its event name and 16 bytes of framing. The
  count goes down as the client takes events. TCP and HTTP buffers hold more beyond it, uncounted.
- **Why 16 MiB.** The largest healthy event rate is a stream with top-20 logprobs at full decode speed, about
  1.6 KB per token (1,655 bytes measured on the test event, framing included), at an assumed ceiling of 200 tokens
  per second for one stream (an assumption, not a measurement), 0.33 MB/s. A client that reads normally holds a few
  events at a time. 16 MiB is about 10,000 such tokens: a client has to stop reading for a long time
  before it is cancelled, while a
  plain-text stream (about 0.3 KB per token) takes 55,000 tokens. Eight streams at the limit are 128 MiB, small
  beside the 100 GiB the engine holds.
- **What the client sees.** One error event naming the budget, then the end of the stream. A client that has
  not read the backlog sees the error after it, in order. The request stops as on a disconnect, and its lane
  and pages are freed through the same path.
- **Metrics.** `dgx_stream_outstanding_bytes_max` (the most any stream has had queued and unread),
  `dgx_stream_budget_cancelled_total` and `dgx_stream_budget_bytes`.
- **Streamed logprobs** are not kept for the end of the response: the final chunk carries only the logprobs of
  tokens no chunk has carried.

## How values reach the engine

Some settings are read by `dgx-serve-cuda` itself (column "used by": `binary`). The others are read deep in
the engine from their `DGX_*` variable (`env`). For those, the server writes a value from the config file or
the command line into the variable at startup, before any thread exists, so the engine's readers need no other
path. The server never writes a default. It rewrites an environment value only for an *existing* boolean variable
(see below).

The server checks every environment value, of an *existing* variable (one marked *existing* in the table, which
existed before the settings table) and of a new one alike, and every config file and command-line value, against the
setting's type and range. A malformed value stops the server at start, and the error names the variable and the
values it accepts. A boolean takes `1`, `0`, `true` or `false`; any other word (`yes`, `off`, `on`) is refused. The
old readers of some existing variables only tested whether the variable was set, or whether it was not `0`, so
`DGX_MOE_RESIDUAL=0` or `DGX_TURN_CACHE=false` used to leave the feature on. The server now writes such a
variable back as `1`, or `0`, or removes it, so that `0` and `false` mean off. A new variable set to an empty string
counts as unset; an existing variable set to an empty string is refused, except `DGX_SNAP_RETENTION`,
`DGX_MOE_W4A16`, `DGX_ROUND_SOFT_MS`, `DGX_PF_TOPK`, `DGX_PLE_ROWS` and `DGX_CHECKPOINT`, where empty means unset.

Values written into the environment take these forms:

| Kind of setting | Written as |
|---|---|
| boolean | `1` or `0` |
| presence-tested switch (the reader only checks whether the variable is set, so `0` would also turn it on) | `1` for true; the variable is removed for false |
| empty string | the variable is removed |
| anything else | the value as given |

Other binaries, such as benches and checks, read the same `DGX_*` variables directly, with the same defaults.
A value that does not parse makes them panic with the variable's name.

## Config file

The config file is a flat `key = value` subset of TOML:

- one setting per line;
- `#` starts a comment;
- strings go in double quotes, with the escapes `\"`, `\\`, `\n`, `\t` and `\r`;
- integers may contain `_` between digits, as in TOML;
- floats and `true` / `false` are written bare;
- tables, arrays and single-quoted strings are not accepted.

The parser is hand-written (`parse_file` in config.rs), because the workspace pins every dependency and has no
TOML crate.

```toml
# dgx-serve-cuda.toml
lanes = 64
kv_tokens = 770_000
copy = false
copy_first = 251
lane_cap = "off"
ple_sqpoll_cpus = "17,18"
```

In a container, `tools/serve-engine.sh` forwards only the variables listed in `PASS_ENV`. To use a config file there, mount the file into the container yourself and pass
`--config /path/in/container` through `EXTRA_ARGS`. Alternatively, list the `DGX_*` names in `PASS_ENV`.

## Which checkpoint

Each Qwen model's server serves either of two checkpoints, Muse Glimmer's serves one. Weight preparation chooses it; no server setting does.
`tools/prepare-weights.sh --checkpoint` takes:

| Value | Checkpoint | Revision |
|---|---|---|
| `fp4local` (the default) | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | `3c1a551a78413644741ed0057952b51e4d9df940`, or the earlier `b9ce18a6887e18c089fdea8509a33e63429a3300` |
| `nvfp4` | `nvidia/Qwen3.8-Flash-Next-NVFP4` | `fc694b54fb0174e0913e6adf86691ef85a4ead47` |
| `qwen4` | `nvidia/Qwen4-35B-A3B-NVFP4` | `00b1f612ea8c24739c2fc38d010d92ce54349e22`, or the earlier `8e5a3e908c39c939720386f56dccabdcc4da79d1` |
| `qwen4-fp4local` | `nvidia/Qwen4-35B-A3B-FP4-Local` | `fffdb878884da620f04712f9f7c787ef8c5cd546` |
| `muse` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, with its drafter `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `10be8b0abc62ea899ac715f7d9ad29517b203604`, the drafter `29586efd3008f8df8f0c6fd573ec283e3cd85e43` |

Where two revisions are listed, the script takes the one that the output directory was prepared from. For a new directory
it takes the newest one in the Hugging Face cache. `--revision` names one.

The script refuses any other value and prints the checkpoint and revision it prepares. It writes `weights.env`,
whose `MODEL_HOST`, `MODEL_REV` and `PACKED` give `tools/serve-engine.sh` the `checkpoint` and `packed` settings
below. For the two FP4-Local checkpoints it also sets `DGX_PLE_ROWS` (`ple_rows`). For the two NVFP4 checkpoints it
writes `DGX_PLE_ROWS=` empty, which leaves `ple_rows` unset and clears a value that another `weights.env` left in the
shell: the server reads their PLE table from the checkpoint's shards. The packed file records its checkpoint's
revision, and the server refuses it with a checkpoint of another revision.

## Settings

Columns:

- **Default:** empty means unset; the meaning column says what unset does.
- **Used by:** `binary` (dgx-serve-cuda reads the value) or `env` (the engine reads the variable).
- **Variable:** *existing* means it existed before the settings table.
- **Read at:** the file where the value is read.
- **Flags:** the environment variable is always `DGX_` plus the name in capitals.

### Server and HTTP

| Name | Flags | Default | Used by | Variable | Meaning | Read at |
|---|---|---|---|---|---|---|
| `host` | `--host` | `127.0.0.1` | binary | new | Address the HTTP server binds. | crates/serving/src/bin/dgx-serve-cuda.rs |
| `port` | `--port` | `8011` | binary | new | TCP port the HTTP server binds (0 to 65535). | dgx-serve-cuda.rs |
| `checkpoint` | `--checkpoint` | (unset) | binary | existing (`DGX_CHECKPOINT`) | Checkpoint directory (config.json, tokenizer). Unset: the Hugging Face cache snapshot of the built-in revision. | dgx-serve-cuda.rs; crates/model/src/lib.rs |
| `model` | `--model` | `qwen3.8-flash-next` | binary | new | Model name the API reports and accepts. | dgx-serve-cuda.rs |
| `packed` | `--packed` | (unset) | binary | new | Packed weight file (.dgxw). Unset: `$HOME/.cache/dgxer/qwen38-flash-next.dgxw`. | dgx-serve-cuda.rs |
| `drafter_checkpoint` | `--drafter-checkpoint` | (unset) | binary | new | Muse Glimmer only: checkpoint directory of its drafter. Set it together with `drafter_packed`; one alone is refused at start. Unset: no drafts. It needs `spec`. A Qwen server refuses it. | dgx-serve-cuda.rs (main); crates/muse/src/load.rs (check_drafter_files) |
| `drafter_packed` | `--drafter-packed` | (unset) | binary | new | Muse Glimmer only: the drafter's packed weight file (.dgxw). Set it together with `drafter_checkpoint`. A file of another revision or an incomplete file is refused at start. A Qwen server refuses it. | dgx-serve-cuda.rs (main); crates/muse/src/load.rs (check_drafter_files) |
| `chat_template` | `--chat-template` | (unset) | binary | new | Chat template file (Jinja). Unset: `chat_template.jinja` in the checkpoint directory. | dgx-serve-cuda.rs (main); crates/server/src/lib.rs (app_state_with_files) |
| `tokenizer` | `--tokenizer` | (unset) | binary | new | Tokenizer file (Hugging Face `tokenizer.json` format). Unset: `tokenizer.json` in the checkpoint directory. | dgx-serve-cuda.rs (main); crates/server/src/lib.rs (app_state_with_files) |
| `qwen4_default_effort` | `--qwen4-default-effort` | `high` | binary | new | Qwen4 only: the reasoning effort (`off`, `low`, `high` or `xhigh`) when a request sets neither `reasoning_effort` nor `enable_thinking`. It is the default on every route: chat completions, Responses and Anthropic messages (there, also when `thinking` is enabled with no effort, unless the default is `off`). A request's own `enable_thinking: false` (Anthropic: `thinking` disabled) still gives off, and a request's own effort always wins. Logged at boot on Qwen4 as `qwen4 default effort <v>`. | dgx-serve-cuda.rs (main); crates/server/src/api.rs (qwen4_prompt); crates/server/src/anthropic.rs (chat_body) |
| `qwen4_dense_precision` | `--qwen4-dense-precision` | `fp8` | binary | new | Qwen4 only: the precision of the checkpoint's BF16 weights outside the routed experts: the dense weights and the MTP experts (BF16 in nvidia/Qwen4-35B-NVFP4). `fp8`: both packed to FP8 128x128 blocks. `bf16`: both kept BF16 (the MTP head's dense weights stay FP8), served from a native BF16 dense pack written by `weights cold --dense-bf16-native`. The pack's format must match the setting: a Qwen4 build refuses an FP8 pack under `bf16`, and a BF16 pack under `fp8`, at startup with exit nonzero. Any other value is refused naming it. A Qwen3.8 build accepts and ignores the setting, as it does the other `qwen4_` settings. | crates/serving/src/config.rs (check_qwen4_dense_precision); dgx-serve-cuda.rs (main) |
| `max_model_len` | `--max-model-len`, `--max-ctx` | `262144` | binary | new | The server's max_model_len and the engine's context per lane. At most the build's kernel ceiling (MAX_CTX in kernels/shapes.def): 262,144 for Qwen3.8 and Muse Glimmer; 1,048,576 for Qwen4 since v1.7, 262,144 before. A Qwen4 build holds two sets of kernels: up to 262,144 the server loads those of the shorter context, above it those of the longer one. The start log (`kernels: qwen4 up to 262144 tokens`), `/health`'s `x-dgxer-kernels` header and `dgxer status` name the loaded set. Since v1.4 a larger value stops the server at start with a message naming the limit; before, a release build accepted it. | dgx-serve-cuda.rs |
| `api_key` | `--api-key` | (unset) | binary | new | API key that every route but /health requires. Unset: no key. Redacted in all output. Prefer `api_key_file`. An empty key that is given is refused, as before. | dgx-serve-cuda.rs |
| `api_key_file` | `--api-key-file` | (unset) | binary | new | File that holds the API key (trimmed). Wins over `api_key`. | dgx-serve-cuda.rs |
| `allowed_hosts` | `--allowed-hosts` | (unset) | binary | new | Without an API key: further host names, separated by commas, under which clients may reach the server. IP addresses, `localhost`, the machine's own name and its `.local` name always work. Any other name gets HTTP 403. With a key the server does not check the name. See "Host names" above. | dgx-serve-cuda.rs (main); crates/server/src/auth.rs (HostNames::new) |
| `max_body_bytes` | `--max-body-bytes` | `67108864` | env | existing | Request body limit for every route, in bytes (64 MiB). | crates/server/src/api.rs |
| `retry_after_s` | `--retry-after-s` | `5` | env | new | Retry-After seconds on a 429 (queue full) or a 503 (queue timeout). | crates/server/src/api.rs |
| `sse_ping_s` | `--sse-ping-s` | `10` | env | new | Seconds between keep-alive events on a stream: Anthropic ping events on `/v1/messages`; SSE comments (`:` lines, which clients skip) on `/v1/responses`, `/v1/chat/completions` and `/v1/completions` after that long without an event, so a long prefill before the first token does not trip a client's idle timeout. `/v1/chat/completions` and `/v1/completions` also send one comment as soon as the stream opens, after the request is validated and tokenized (README: When a stream starts). | crates/server/src/api.rs |
| `stream_budget_bytes` | `--stream-budget-bytes` | `16777216` | env | new | Per-stream budget of streamed output the client has not read yet, in bytes (16 MiB). The server counts each queued SSE event's serialized bytes and subtracts them when the client takes them. A stream that would go over the budget is cancelled: the engine request stops as on a disconnect, the client gets one error event that names the budget (chat and completions: `{"error": {..., "type": "stream_budget_exceeded", "code": 408}}` then `[DONE]`; `/v1/messages`: an `error` event; `/v1/responses`: `response.failed`) and the stream ends. 0 turns the budget off. Applies to all four streaming routes. See "Stream budget" below. | crates/server/src/stream_budget.rs (stream_budget_bytes) |
| `max_waiting` | `--max-waiting` | `256` | env | existing | Requests submitted and not yet admitted to a lane. Over it, routes answer 429. | crates/server/src/engine.rs |
| `queue_timeout_s` | `--queue-timeout-s` | `0` | env | existing | Seconds a request may wait for a lane before it ends with 503. 0: no timeout. It also bounds the wait for a grammar compile slot (2 compile at a time), separately: up to this many seconds, or 30 s when it is 0, then 503; a request that compiles then waits for a lane as usual. | crates/server/src/engine.rs |

### Image input

| Name | Flags | Default | Used by | Variable | Meaning | Read at |
|---|---|---|---|---|---|---|
| `vision` | `--vision`, `--no-vision` | `false` | binary | new | Accept images (data: URIs) on the chat, Anthropic and Responses routes. With it on, the check at the server's start also counts the key-value pool (`kv_tokens`), the snapshots, the vision tower, the prompt pass buffers (`pass_rows`), the lanes' state, the n-gram row cache (`ple_cache_bytes`), 4 GiB for the GPU context and the process, and the host memory of pictures. | dgx-serve-cuda.rs |
| `vision_max_image_pixels` | `--vision-max-image-pixels` | `16777216`; `3211264` (Muse) | binary | new | Largest image the model sees, in pixels. A larger one is made smaller. Muse Glimmer: 4,096 image tokens of 28 x 28 pixels, which is also the most that a Muse server accepts here. The rest of this row is about the Qwen models. At least `vision_min_pixels`. A larger limit also raises the host memory kept for decoding pictures: 4469 MiB at the default, 9083 MiB with no limit in effect. The vision tower's buffers grow with the limit without such an end. The check at the server's start counts both and refuses what does not fit. The setting has no maximum. The vision tower takes at most 8192 patches of 16 pixels on a picture's side: a picture whose resized form is longer gets HTTP 400, which the default limit never causes at the default `vision_max_aspect`. | dgx-serve-cuda.rs |
| `vision_max_decoded_bytes` | `--vision-max-decoded-bytes` | `4294967296` | binary | new | Most bytes of pixels that one request's images may take together, at 3 bytes a pixel (4 GiB). Over it, HTTP 400. The number of image tokens has no limit but the context. | dgx-serve-cuda.rs |
| `vision_min_pixels` | `--vision-min-pixels` | `65536` | env | new | Smallest resized image in pixels (the preprocessor's min_pixels). Smaller images are scaled up. No effect on Muse Glimmer, which has no such limit. | crates/server/src/vision.rs |
| `vision_max_aspect` | `--vision-max-aspect` | `200.0` | env | new | Largest accepted ratio of an image's long side to its short side. No effect on Muse Glimmer: it refuses an image that would take more than 4,096 tokens because it is too long and narrow. | crates/server/src/vision.rs |
| `vision_steps_per_round` | `--vision-steps-per-round` | `2` (Qwen4), `1` (Qwen3.8, Muse) | binary | new | Steps of the vision tower queued beside each decode round while a picture is read, 1 to 4. More steps read a picture sooner and slow running answers meanwhile. It has no effect while no answer runs and no prompt is read: the tower then has the GPU to itself. | dgx-serve-cuda.rs |

### Scheduler and admission

| Name | Flags | Default | Used by | Variable | Meaning | Read at |
|---|---|---|---|---|---|---|
| `lanes` | `--lanes` | `8` | binary | new | Concurrent sequences, 1 to 64 (MAX_LANES). With copy drafts at most `copy_max_lanes` (default 32). Muse Glimmer: at most 32 with `spec` on, and at most 8 with its drafter. | dgx-serve-cuda.rs |
| `snapshots` | `--snapshots` | `16`; `32` (Muse) | binary | new | Prefix-cache snapshot slots, about 59 MB each on Qwen3.8, 33 MB on Qwen4 and 126 MB on Muse. At most 65536; Muse Glimmer: at most 1024. | dgx-serve-cuda.rs |
| `kv_tokens` | `--kv-tokens` | `600000` | binary | new | KV page pool shared by the lanes, in tokens. The pool always holds at least one lane's context. At most 68719476736; the memory ends far below. | dgx-serve-cuda.rs |
| `pass_rows` | `--pass-rows` | `16384`; `2048` (Muse) | binary | new | Most prompt rows in one layer-major prefill pass, at least 2048. Muse Glimmer: at most 4096. | dgx-serve-cuda.rs |
| `prefill_rows_per_round` | `--prefill-rows-per-round` | `65536` (Qwen4), `8192` (Qwen3.8, Muse) | binary | new | With `prefill_first` off: prefill row-layers per decode round. | dgx-serve-cuda.rs |
| `prefill_first` | `--prefill-first`, `--no-prefill-first`, `--prefill-interleave` | `false` (Qwen4, Muse), `true` (Qwen3.8) | binary | new | A prompt's passes run to their end while lanes decode. False interleaves them with the rounds. Since v1.1 a Qwen4 server interleaves by default at 65536 row-layers per round, which shortens the decode stall while a long prompt prefills. Muse interleaves by time, see `prefill_quantum_ms`. Qwen3.8 keeps prefill first. Logged at boot as `prefill first (...)` or `prefill interleaved, N row-layers per round`. | dgx-serve-cuda.rs |
| `pack_admission` | `--pack-admission`, `--no-pack-admission` | `true` | binary | new | Prefill prompts that arrive together in one packed pass (speculative rounds only). | dgx-serve-cuda.rs |
| `admit_window_ms` | `--admit-window-ms` | `2` | binary | new | With `pack_admission`: milliseconds to wait after an idle wake for the rest of a burst. | dgx-serve-cuda.rs |
| `first_round_ahead` | `--first-round-ahead`, `--no-first-round-ahead` | `false` | binary | new | After a pass starts lanes, queue their first round before the next pass opens, and open no pass until that round is launched (speculative rounds only). Off by default for every model, because the late first round it fixes is rare. Leave it off unless you measure your own workload. | dgx-serve-cuda.rs |
| `prefill_quantum_ms` | `--prefill-quantum-ms` | `0` (Qwen4, Qwen3.8), `500` (Muse) | binary | new | With `prefill_first` off: the GPU time in milliseconds of prefill enqueued between decode rounds. The server plans each piece of prefill from a per-layer cost model and corrects the model by measured piece times. A long prompt's QSA layers are cut between indexer selection groups of 4096 rows to fit, which launches the same kernels over the same rows. On Muse a piece ends only between two layers, and the end of a pass runs directly behind its last piece. Each finished prompt logs a `prefill quantum:` line with its pieces, sub-chunks and forced pieces. `0` is off: `prefill_rows_per_round` decides, as before. | dgx-serve-cuda.rs |
| `reserve_max_new` | `--reserve-max-new` | `16384` | env | new | Most new tokens admission reserves KV pages for at a time: min(max_tokens, this). A lane that has used its reservation renews it by min(tokens to max_tokens, this) when the pool covers that above every other reservation; a request that does not fit waits, and for 60 s later requests that fit in the free pages go first (since v1.7). So a new request cannot take pages that are reserved for a running one. Several long answers together can still need more pages than the pool has; then an answer can end with an error that says `KV pages exhausted`. Raise `kv_tokens`, or send fewer long requests at once. To rule that error out, set this to `max_ctx` or more: every answer is then reserved in full before it starts, up to its `max_tokens`. In a test of the scheduler, 24 answers of 30,000 tokens each went to a pool of 102,400 tokens: at the default 10 of 24 completed, with the full reservation 24 of 24. Fewer long answers then run at once and the others wait, so give each request a `max_tokens`; one without it reserves the rest of the context. The default is unchanged. `/metrics` shows the pool as `dgx_kv_pages`: total, free, evictable, promised and unreserved pages. Printed in the kv reservation and kv renewal lines. | crates/sched/src/sched.rs |
| `round_tokens` | `--round-tokens` | `32` | env | new | Page margin ahead of a lane's known length, in tokens: two queued rounds of a draft. At least 32; the worker also asserts at least 2 x (draft depth + 1). | crates/sched/src/sched.rs |
| `default_lanes` | `--default-lanes` | `6` | env | new | Lanes of `LaneTable::new` and `Scheduler::new`. A library default only: the server passes `lanes`. | crates/sched/src/lane.rs |
| `turn_cache` | `--turn-cache`, `--no-turn-cache` | `true` | env | existing | Cache a finished turn's state as a completion, for the conversation's next request. | crates/serving/src/worker.rs |
| `prompt_snap` | `--prompt-snap`, `--no-prompt-snap` | `false` | env | existing | Cache each prompt's end state, and turn on keep-turns eviction. | crates/serving/src/worker.rs |
| `snap_retention` | `--snap-retention` | (unset) | env | existing | Snapshot retention. Unset or `""` is the model's default: `recent2` on every model (on Qwen3.8 since v1.1; `lru` before). `lru`: least recently used. `recent2`: each session keeps its two newest snapshots, and sessions with a common beginning count as separate ones. When these fill every slot, a finished turn or a new prompt takes its own session's older one, or the one of another session that costs the fewest tokens to read again (long unused ones count as cheaper). Any other value fails at start. `prompt_snap` takes precedence. Logged at boot as `snapshot retention Lru` or `Recent2`. | crates/serving/src/worker.rs |
| `decode_page_swap` | `--decode-page-swap`, `--no-decode-page-swap` | `true` | env | new | A prefill-written copy of a cached block replaces a page the decode kernels wrote (a prompt's last row, or a completion's rows), so a restore reads the KV a cold prefill writes. False keeps the first page, as before this setting. Logged at boot as `decode page swap on` or `off`. | crates/serving/src/worker.rs |
| `health_clean_rounds` | `--health-clean-rounds` | `100` | env | new | After a worker reset (a device error with no lane to blame), `/health` answers 200 with `degraded: worker reset at <time>, <reason>` until this many rounds have finished with no device error, 1 to 1,000,000,000. A malformed value stops the server at start. | crates/serving/src/worker.rs |
| `cache_insert_check` | `--cache-insert-check`, `--no-cache-insert-check` | `true` | env | new | Before the prefix cache takes a finished turn, one kernel scans the KV rows and snapshots that the cache would take for NaN or infinity, on the stream with no wait; the lane's pages stay held until the answer, and a follow-up of that conversation waits for it rather than prefill cold. A hit keeps the turn out of the cache (a log line and `dgx_nonfinite_cache_rejects_total`). False caches unchecked, as before this setting. Logged at boot as `cache insert check on` or `off`. With `prompt_snap`, the prompt-end snapshot goes through the same check (counted in `dgx_prompt_snap_skipped_total{reason}` when not cached), and the lane is freed only after that check answers. | crates/serving/src/worker.rs |
| `nonspec_max_rows` | `--nonspec-max-rows` | `8` | binary | new | Rows of a round without speculation (`spec` false). | dgx-serve-cuda.rs |

### Speculative rounds

| Name | Flags | Default | Used by | Variable | Meaning | Read at |
|---|---|---|---|---|---|---|
| `spec` | `--spec`, `--no-spec` | `true` | binary | new | Speculative multi-lane rounds (MTP and copy drafts). False decodes one token per lane per step. | dgx-serve-cuda.rs |
| `fixed_depth` | `--fixed-depth` | (unset) | binary | new | Every lane drafts this deep, with no confidence stop (test mode). Unset: adaptive depth up to 8. Muse Glimmer: 0 to 15, above 0 only with its drafter; unset: 15 with the drafter, 0 without. | dgx-serve-cuda.rs |
| `conf_stop` | `--conf-stop` | (unset) | binary | new | Draft confidence stop. Unset: 0.7, or 0.0 with `fixed_depth`. A Muse server refuses it, and the three below, above 0: its drafter gives all drafts of a round at once. | dgx-serve-cuda.rs |
| `batch_depth` | `--batch-depth` | (unset) | binary | new | Draft depth while two or more lanes run. Unset: the single-lane depth (8). | dgx-serve-cuda.rs |
| `batch_conf_stop` | `--batch-conf-stop` | (unset) | binary | new | Confidence stop while two or more lanes run. Unset: `conf_stop`. | dgx-serve-cuda.rs |
| `cum_stop` | `--cum-stop` | (unset) | binary | new | Cumulative draft stop: drafting stops once the product of the drafts' probabilities falls below it. Unset: 0, off. | dgx-serve-cuda.rs |
| `round_rows` | `--round-rows` | `64` | env | existing | Verify rows of a round over all lanes: 32, 40, 48 or 64. Above 32, padded row tiers. | crates/spec/src/round.rs |
| `copy_first` | `--copy-first` | `255` | env | existing | RoundState::flags bits: 1 copy-first, 2 remainder, 4 S2 copy rows, 8 S2 min tier, 16 probe, 32 shadow, 64 shadow greedy, 128 probe greedy. | crates/spec/src/round.rs |
| `lane_cap` | `--lane-cap` | (unset) | env | existing | Lane-adaptive depth: `off`, `on` (3,8,2.0) or `lo,hi,thr`. Unset: off. | crates/spec/src/driver.rs |
| `lane_window` | `--lane-window` | `8` | env | new | Rounds of a lane's acceptance that the lane cap averages. | crates/spec/src/driver.rs |
| `round_soft_ms` | `--round-soft-ms` | (unset) | env | existing | Soft row cap budget, in ms. Unset or 0: the soft cap is off. | crates/spec/src/driver.rs |
| `round_soft_alpha` | `--round-soft-alpha` | `0.3` | env | existing | Soft row cap: EWMA weight. | crates/spec/src/driver.rs |
| `round_soft_rows` | `--round-soft-rows` | `48` | env | existing | Soft row cap: rows of the first tier. | crates/spec/src/driver.rs |
| `round_soft_rows2` | `--round-soft-rows2` | `32` | env | existing | Soft row cap: rows of the second tier. 0: no second tier. | crates/spec/src/driver.rs |
| `round_soft_probe` | `--round-soft-probe` | `32` | env | existing | Soft row cap: rounds at the second tier before the cap drops back. | crates/spec/src/driver.rs |
| `soft_48_to_64` | `--soft-48-to-64` | `1.12` | env | new | Soft row cap: a 48-row body's time to a 64-row body's. | crates/spec/src/driver.rs |
| `cost_alpha` | `--cost-alpha` | `0.2` | env | new | Depth cost model: EMA weight of a new observation. | crates/spec/src/depth.rs |
| `cost_prior` | `--cost-prior` | `0.7` | env | new | Depth cost model: the acceptance probability assumed before any observation. Not the confidence stop. | crates/spec/src/depth.rs |
| `rounds_queued` | `--rounds-queued` | `2` | env | new | Rounds MultiRound keeps queued: 1 or 2. Not above 2, because the page margin and the context-end check cover two rounds. | crates/engine/src/round_forward.rs |
| `round_watchdog_s` | `--round-watchdog-s` | `10` | env | new | Seconds SpecRound waits on a stuck round, a drain or the last PLE round before it fails. | crates/engine/src/round_forward.rs |
| `round_watchdog_long_s` | `--round-watchdog-long-s` | `20` | env | new | Seconds MultiRound::drain waits for the rounds in flight before it fails. | crates/engine/src/round_forward.rs |

### Copy drafts

| Name | Flags | Default | Used by | Variable | Meaning | Read at |
|---|---|---|---|---|---|---|
| `copy` | `--copy`, `--no-copy` | `true`; `false` (Muse) | env | existing | Copy drafts: n-gram continuations of the lane's own text, in speculative rounds. A Muse server has none and refuses `true`. Up to `copy_max_lanes` lanes (default 32). | crates/engine/src/copy_index.rs |
| `copy_match` | `--copy-match` | `12` | env | existing | Match length K. | crates/engine/src/copy_index.rs |
| `copy_width` | `--copy-width` | `15,31` | env | existing | The first width, or `W0,WMAX` for the first and the widest (at most 31). | crates/engine/src/copy_index.rs |
| `copy_buckets_log2` | `--copy-buckets-log2` | `19` | env | existing | log2 of the index buckets per lane. 19 gives 17 MiB a lane at 262,144 tokens; 64 lanes take about 1.1 GiB. | crates/engine/src/copy_index.rs |
| `copy_c_min` | `--copy-c-min` | `2` | env | new | Shortest continuation proposed. A copy with fewer drafts accepted silences the lane. | crates/engine/src/copy_index.rs |
| `copy_max_lanes` | `--copy-max-lanes` | `32` | env | new | Most lanes copy drafts run on. With copy on and more lanes, the server refuses to start. 33 to 64 is not validated: the server prints a startup line saying so. | crates/engine/src/copy_index.rs |
| `copy_shadow_min_len` | `--copy-shadow-min-len` | `0` | env | existing | Shadow length gate. 0: off. | crates/spec/src/round.rs |
| `copy_shadow_min_emit` | `--copy-shadow-min-emit` | `0` | env | existing | Shadow emit gate. 0: off. | crates/spec/src/round.rs |
| `copy_sampled_min_len` | `--copy-sampled-min-len` | `0` | env | existing | Sampled length gate. 0: off. | crates/spec/src/round.rs |
| `copy_probe` | `--copy-probe` | `4` | env | new | Drafts of an unproven copy that is a probe. A RoundState field; it was `RND_COPY_PROBE`. | crates/spec/src/round.rs |
| `copy_mtp_reserve` | `--copy-mtp-reserve` | `2` | env | new | Under copy-first: the drafts an MTP lane keeps ahead of copied drafts. It was `RND_MTP_RESERVE`. | crates/spec/src/round.rs |
| `copy_proven_num` | `--copy-proven-num` | `2` | env | new | A copy is proven when it landed at least num/den of its drafts; a shadow span is proven when that share of it matched. num must not exceed den. | crates/spec/src/round.rs |
| `copy_proven_den` | `--copy-proven-den` | `3` | env | new | Denominator of the proven fraction (2/3). | crates/spec/src/round.rs |
| `copy_silent_rounds` | `--copy-silent-rounds` | `2` | env | new | Rounds a lane's copy lookup stays silent after a copy with fewer than `copy_c_min` drafts accepted. | crates/spec/src/round.rs |
| `min_tier_rows` | `--min-tier-rows` | `40` | env | new | With `copy_first` bit 8: rounds of 33 to this many rows trim copied drafts back to 32 (33 to 64). It was `RND_MIN_TIER_ROWS`, and the server's row-reach check uses it. | crates/spec/src/round.rs |

### Engine forward and MoE

| Name | Flags | Default | Used by | Variable | Meaning | Read at |
|---|---|---|---|---|---|---|
| `kv_bf16` | `--kv-bf16`, `--no-kv-bf16` | `false`; `true` (Muse) | binary | new | Keep the target layers' KV cache in BF16 instead of FP8. This doubles its bytes per token. A Muse server refuses `false`. | dgx-serve-cuda.rs |
| `grid_stride` | `--grid-stride`, `--no-grid-stride` | `true` | env | existing | Grid-stride forward kernels. | crates/engine/src/lib.rs |
| `hc_fuse` | `--hc-fuse`, `--no-hc-fuse` | `true` | env | existing | Fused hyper-connection kernels in prefill. | crates/engine/src/prefill.rs |
| `pf_topk` | `--pf-topk` | (unset) | env | existing | Prefill top-512 selector: unset or `""` is the default of the loaded kernels (`sb` for the Qwen models since v1.13; Muse Glimmer has no such selector); `rc`, the selector before v1.13; `sb`, the same selection in one pass; `check`, a diagnostic that runs both and compares them. Any other value fails at load. | crates/engine/src/prefill.rs |
| `moe_w4a16` | `--moe-w4a16` | (unset) | env | existing | W4A16 MoE prefill: unset or `""` is the model's default (on for Qwen4 builds since 2026-12-14, off for Qwen3.8); `0`/`off`/`false`/`no` off (W4A4, with option B where the pack has it); `1`/`on`/`true`/`yes` on; `warp` the warp variant. Any other value fails at load, naming the variable and value. | crates/moe/src/prefill.rs |
| `moe_w4a16_tiled_min` | `--moe-w4a16-tiled-min` | `0` | env | existing | W4A16 MoE prefill: rows from which the tiled kernel runs. | crates/moe/src/prefill.rs |
| `moe_residual` | `--moe-residual`, `--no-moe-residual` | `false` | env | existing | MoE prefill residual path. Presence-tested. | crates/moe/src/prefill.rs |
| `moe_static_scale` | `--moe-static-scale`, `--no-moe-static-scale` | `false` | env | existing | MoE prefill static activation scales instead of per-row scales. Presence-tested. | crates/moe/src/prefill.rs |

### PLE

| Name | Flags | Default | Used by | Variable | Meaning | Read at |
|---|---|---|---|---|---|---|
| `ple_rows` | `--ple-rows` | (unset) | env | existing | PLE rows file. Unset: `$HOME/.cache/dgxer/ple-<rev>-nvfp4.rows`. | crates/ple/src/table.rs |
| `ple_history_copy` | `--ple-history-copy`, `--no-ple-history-copy` | `false` | env | existing | Copy PLE predecessors per hashed token instead of reading them in place (A/B path). Presence-tested. | crates/spec/src/driver.rs |
| `ple_cache_bytes` | `--ple-cache-bytes` | `2000000000` | env | new | Pinned PLE row cache, in bytes. | crates/ple/src/reader.rs |
| `ple_cache_ways` | `--ple-cache-ways` | `16` | env | new | PLE row cache ways per set, 1 to 256. | crates/ple/src/reader.rs |
| `ple_rings` | `--ple-rings` | `2` | env | new | io_uring rings of the PLE reader. | crates/ple/src/reader.rs |
| `ple_queue_depth` | `--ple-queue-depth` | `256` | env | new | Reads in flight per ring. | crates/ple/src/reader.rs |
| `ple_sqpoll` | `--ple-sqpoll`, `--no-ple-sqpoll` | `true` | env | new | Kernel-side submission polling (SQPOLL). | crates/ple/src/reader.rs |
| `ple_sqpoll_idle_ms` | `--ple-sqpoll-idle-ms` | `1000` | env | new | Idle time of an SQPOLL thread before it sleeps, in ms. | crates/ple/src/reader.rs |
| `ple_sqpoll_cpus` | `--ple-sqpoll-cpus` | `17,18` | env | new | CPUs of the SQPOLL threads, one per ring, or `none`. Host-specific: GB10 X925 cores. | crates/ple/src/reader.rs |
| `ple_reader_cpu` | `--ple-reader-cpu` | `16` | env | new | CPU of the PLE reader thread, or `none`. Host-specific. | crates/ple/src/reader.rs |
| `ple_poll_ms` | `--ple-poll-ms` | `1` | env | new | How long an idle PLE reader waits for a command before it checks its rings again, in ms. | crates/ple/src/reader.rs |

## Diagnostic variables outside the table

These variables turn on debugging output or test modes. They are read only from the environment, the config
file does not accept them, and `--print-config` does not list them:

- `DGX_SERVE_DEBUG`
- `DGX_KV_TRACE`
- `DGX_PICTURE_TRACE`
- `DGX_SERVE_ROUND_TRACE`
- `DGX_ROUND_DEBUG`
- `DGX_ROUND_PAD_MIN`
- `DGX_PREFILL_PROFILE`
- `DGX_PF_SCORE_DUMP` and `DGX_PF_SCORE_DUMP_EVERY`
- `DGX_MOE_INPUT_SCALE_MULT` and `DGX_MOE_DN_SCALE_MULT`
- `DGX_PLE_CHECKPOINT`

## Fixed at build

The constants below size host-mapped structs, shared-memory arrays or kernel templates, so each one stays a
build constant. To change one, edit the constant and its mirror. The kernels are compiled by
`crates/kernels/build.rs`, which reads three build options:

- `DGX_KERNELS_GENCODE` (default `arch=compute_121a,code=sm_121a`): the `-gencode` value.
- `DGX_KERNELS_DEFINES` (default unset): `NAME=VALUE` items separated by spaces or commas, each passed to nvcc
  as `-DNAME=VALUE`. It accepts only the three names that a kernel already reads through `#ifndef`:
  - `MOE_EXPERT_STAGES` (default 3, kernels/moe.cu);
  - `MOE_EXPERT_REGS` (default 224, kernels/moe.cu);
  - `MOE_PF_PREFETCH` (default 6, kernels/moe_prefill.cu).

  Unset, the nvcc command is the same as before. These three set occupancy and pipelining.
- `DGX_KERNELS_LINEINFO` (default unset; since v1.5): `1` compiles the kernels with `-lineinfo`, for a profiler's
  source view. Release builds have no line tables, because nvcc 13.0 writes its absolute working directory into them
  and has no prefix map for device code. A build with `1` therefore names its build directory and does not reproduce
  a published hash (README, "Reproducing a release binary"). The SASS is the same either way.

`dgxer build` sets `RUSTFLAGS`, `CFLAGS` and `CXXFLAGS` to path maps, replacing the caller's values, and
refuses to build while `CARGO_ENCODED_RUSTFLAGS` is set.

| Constant | Value | Source | Why it is fixed |
|---|---|---|---|
| `MAX_LANES` / `RND_MAX_SEQ` / `MAX_SEQ` | 64 | crates/sched/src/lane.rs; kernels/round.cu; crates/spec/src/round.rs | Sizes every per-lane array in the host-mapped `RoundState` (Rust mirror layout-checked by `round_layout`) and `round_copy`'s shared arrays. Round kernels launch 1 x 64 threads. The lane count (`lanes`) is runtime up to it. |
| `MAILBOX_OPS` / `RND_MAILBOX_OPS` | 128 | crates/sched/src/lane.rs; kernels/round.cu | Static `ops[]` of the host-mapped mailbox, mirrored in CUDA. Must be at least 2 x MAX_LANES. |
| `RND_MAX_ROWS` / `MAX_ROWS` / `FWD_MAX_ROWS` / `MOE_MAX_ROWS_WIDE` | 64 | kernels/round.cu; crates/spec/src/round.rs; crates/engine/src/lib.rs; kernels/moe.cu | Static arrays in `RoundState`, cost-model arrays, MoE wide plan arrays and `BlockPlan<64>` templates. `round_rows` is runtime up to it. |
| `EXACT_ROWS` / `TIERS` | 32 / [48, 64] | crates/spec/src/round.rs; kernels/round.cu | Each tier is a captured graph body. |
| dense `MAX_ROWS`, m8/m16/m32 GEMV/HC templates | 32 | crates/kernels/src/dense.rs; kernels/gemv.cu | The row count is a template parameter, for speed. |
| QSA `ATT_ROWS` | 9 | kernels/qsa.cu | constexpr shared-memory layout; the 1/2/4-piece split depends on it. |
| Context ceiling | Qwen3.8 262,144 tokens; Qwen4 1,048,576 | kernels/shapes.def (`MAX_CTX`), kernels/qsa.cu (`UNION_MAP_WORDS`), kernels/qsa_attend_u16.cuh (`MAP_WORDS`), kernels/qsa.cu (`TK_RUN`), kernels/qsa_prefill.cu (`SB_WORDS`) | Shared-memory bitmaps. `max_model_len` is runtime below it. A Qwen4 build also compiles every kernel for 262,144 tokens (crates/kernels/build.rs, `SHORT_CTX`); `crates/kernels/src/lib.rs` (`KernelModule`) holds the sizes of each set. |
| KV page size | 64 | kernels/qsa.cu; crates/sched/src/prefix.rs; crates/engine/src/lib.rs | constexpr in the QSA kernels (`CK_PER_PAGE = PAGE / CR`). |
| Snapshot interval `SNAP_EVERY` | 2048 | crates/sched/src/prefix.rs; crates/engine/src/lib.rs | Sizes the snapshot-slot buffer and the prefix-cache policy. The two copies must agree. |
| MTP draft vocabulary | 65,600 rows | kernels/mtp.cu | constexpr in the kernel and fixed in the packed head layout; changing it needs a new pack. |
| `MAX_CAND` / `MAX_OUT` / `RND_MAX_DRAFT` | 64 / 32 / 31 | kernels/sample.cuh; kernels/round.cu | Per-row candidate arrays and block top-k; the draft ring and GDN pending rows. |
| Copy index layout: `COPY_WAYS`, `COPY_BUCKET_WORDS`, `COPY_MAX_K` / `_W` / `_MATCH` | 7, 8, 32 | kernels/copy.cuh; crates/engine/src/copy_index.rs | The bucket format and the proposal row width. The copy-draft lane cutoff is not in this group: it is the setting `copy_max_lanes`. |
| `GS_CAP` | 256 | kernels/gdn.cu; kernels/qsa.cu | Static shared list, with a fallback above it. It does not bind at 64 lanes. |
| `MOE_ROUTE_MAX_ROWS` | 2048 | kernels/moe.cu | Static `topk_id[...]` plan arrays. |
| dense `GRID` / `MOE_HO_BLOCKS` | 48 | crates/kernels/src/dense.rs; kernels/moe.cu | One CTA per SM on GB10's 48 SMs. Sizes `LM_CAND` / `LM_STATS` and `ho_*[]`. |
| Tile, thread and shared-memory constexprs | — | gemv / hc / gdn / qsa / moe / prefill .cu | Occupancy and pipelining. |

Fixed by the model, not tunable: hidden size 2560; 4 hyper-connection streams; GDN 16/48 heads x 128; QSA 24
query and 2 KV heads x 256; indexer top-k 512 blocks with compression 4; MoE 512 experts, top-10, inter 640;
vocabulary 248320; PLE 16 n-gram heads; conv K 4, dilation 3.
