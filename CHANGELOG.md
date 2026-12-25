# Changelog

What changed for the people who run dgxer, newest first. The full notes of a release are on its
[release page](https://github.com/salient-data/dgxer/releases). Prepared weights stay valid across releases unless an entry
says otherwise.

## v1.10 (December 2026)

- `install.sh` installs from the published container image by default. It needs no Rust and no CUDA Toolkit.
  `--from-source` builds on your machine, as before.
- **New: a guided setup.** On a terminal, `install.sh` goes on with `dgxer setup`. It checks the machine, asks which recipes to
  run, downloads and prepares them, starts the server and sends one test request. Arrow keys choose from lists; `--plain` asks
  with numbers. It needs no `hf` command.
  `install.sh --no-setup` leaves it out, and `--yes --recipe NAME` runs it without questions.
- `dgxer setup` and `dgxer doctor` check system settings that can slow a server down: clocks, CPU limits, disk read-ahead, memory
  daemons. Setup offers fixes, shows every `sudo` command before it asks, and takes its changes back with `dgxer setup --undo`.
- `dgxer connect claude`, `codex` or `opencode` prints the lines that point the tool at your server.
- **Changed:** `install.sh` can run one `sudo` command: it offers to add you to Docker's group. It shows the command and asks first;
  `--yes` does not agree to it.
- `dgxer prepare` and `dgxer start` use a folder in your home when you cannot write under `/data`, and print the folder.
- `dgxer report` writes a text file about your installation for a problem report. It sends nothing.
- `dgxer service` prints a systemd user unit that starts the server at boot and again after a failure.
- `dgxer start --foreground` stays until the server ends, on both backends.
- A request that waits longer than the queue timeout is answered while a long prompt is being read.
- **Fixed: a JSON schema or another output constraint with thinking on gave an empty answer.** The model now thinks first, and
  the constraint applies to the answer. With `max_tokens` of 512 or less there is no thinking, and the answer comes.
- **Fixed: an answer that shows a tool call lost its text from there on,** in a request without tools. The markup is now text
  like any other.
- **Fixed: with thinking on, a stop string of line breaks gave an empty answer.** The blank line between the thinking and the
  answer no longer counts.
- `/v1/responses` leaves out tools that this server does not run, such as `web_search`. Before, such a request got HTTP 400.
- Constrained replies: fixes for numbers, stop strings, calls that were cut, and blank space.
- `reserve_max_new` at `max_model_len` or more reserves every answer in full, so none ends early because the page pool is
  full. `SETTINGS.md` says when to use it. The default is unchanged.
- `/metrics` shows the page pool: `dgx_kv_pages`, with total, free, evictable, promised and unreserved pages.
- A follow-up that waits for the check of its last turn no longer keeps a processor core busy.

Not in v1.10: a request with a thinking budget, an output constraint or a forced tool call still decodes one token per round,
without drafts, its thinking included. A budget within 256 tokens of `max_tokens` keeps the drafts.
A request with an answer format (a JSON schema, for example) and tools still gets its answer in that format at once: the model
cannot call a tool and may invent the answer.

Known issues, planned for v1.11 (the README's "Known limits" has the ways around them):

- Text that repeats long parts of the conversation can change a later part of the reply a little.
- A stop string that is part of `<|im_end|>`, such as `end`, can match at the end of a reply and leave `<|im_` in the text.
- If the server stops answering, restart it.

## v1.9 (2026-12-23)

- A published container image for Linux ARM64, `ghcr.io/salient-data/dgxer:v1.9`, and an image with the sources of what it holds.
- `dgxer status` shows a container's server with its own process id and its log command, and lists it once.
- `dgxer start` ends with an error when the server binary does not answer within 60 seconds.

## v1.8 (2026-12-22)

- Four NVIDIA checkpoints, each with a built-in recipe. New: `qwen4-fp4local` and `qwen38-nvfp4`. Newer revisions for `qwen4`
  and `qwen38`; the older ones are still accepted.
- A prompt stops being read when its client closes the connection.
- A request that waits for KV cache pages no longer empties the prefix cache or keeps a processor core busy.
- Tags such as `</think>` inside a conversation's history are read as text.
- Qwen4 no longer samples a reserved token. A sampled answer with a fixed seed can differ from v1.7.
- A stop string inside a tool call is reported as a stop, and no longer as a tool call.

## v1.7 (2026-12-22)

- The recipe `qwen4-1m`: Qwen4-35B-A3B with a context of 1,048,576 tokens.
- A new request no longer takes the KV cache pages of a running answer.
- A reply that is cut inside a tool's name no longer returns a call with a shortened name.
- A grammar that proves too complex during an answer returns HTTP 400 with the reason, and no longer 500.

## v1.6 (2026-12-22)

- A quickstart with recipes for both models.
- `dgxer doctor` uses each recipe's own need for disk space.
- **Changed:** preparation looks for the Hugging Face cache in the order that `hf download` uses. If you set `HF_HOME` or
  `XDG_CACHE_HOME`, it now reads the checkpoint from there.
- `dgxer stop` waits until the server has fully ended.

## v1.5 (2026-12-21)

- The container backend runs: `--backend container` for `build`, `prepare` and `start`, from one image for every model.
- `dgxer update`, with `--check`, `--version`, `--rollback` and `--restart`.
- Two builds with the same toolchain give the same bytes, whatever folder you build in.
- **Changed:** `tools/build-engine-image.sh` is retired. Use `tools/build-image.sh`.

## v1.4 (2026-12-21)

- `dgxer build`, `prepare` and `start` run natively. New: `dgxer stop`, `status` and `doctor`.
- **Changed:** the built-in recipes read an API key from `~/.config/dgxer/api-key`, and the server does not start without it.

## v1.3 (2026-12-20)

- The `dgxer` command and recipes.

## v1.2 (2026-12-20)

- `install.sh`, the installer.
- BF16 dense weights for Qwen4, as an experiment.
- A streamed request sends its headers and a first event as soon as its prompt is tokenized.

## v1.1.1 (2026-12-19)

- The prefill step passes every argument to the output-layer kernel. Served output did not change.

## v1.1 (2026-12-19)

- Qwen4-35B-A3B, with scripted preparation of the weights.
- A large grammar, a failed grammar, a failed row reader or an error in one request no longer stops every session.
- **Changed:** some requests that v1 accepted by mistake get HTTP 400.

## v1 (2026-12-11)

- The first release: Qwen3.8-Flash-Next on one DGX Spark.
