# Changelog

What changed for the people who run dgxer, newest first. The full notes of a release are on its
[release page](https://github.com/salient-data/dgxer/releases). Prepared weights stay valid across releases unless an entry
says otherwise.

## v1.13.1

A release with fixes, most of them for coding clients and for servers that run as a service. Restart running servers after the
update: `dgxer update --restart`. Some requests with a wrong field, which used to be answered, now get HTTP 400 (see "Changed").

**Update if several people share one server.** Qwen3.8 and Qwen4: an answer could begin with a few tokens that belonged to another
request's answer. Such an answer could also end too early or fail. This is repaired. v1.13, v1.12.2 and probably all earlier versions
are affected; Muse Glimmer is not. It was found in a code review, and we know of no report from a user.

**Coding clients and requests**

- **Codex can use the tools of MCP servers.** Before, `/v1/responses` left them out of the prompt, so the model never saw them. The
  model gets each one under a joined name such as `mcp__jira__search`, and the call goes back in the two fields that Codex expects.
  The names of all these functions, each counted with its namespace, may come to 128 KiB; beyond that the request gets HTTP 400.
- **A conversation that began on a hosted API goes on here.** Calls and results of tools that ran there, such as a web search, become
  a short note. Before, every later turn got HTTP 400.
- **Changed: a field for structured output is applied or refused.** With a wrong type or an unknown name you got free text; now you
  get HTTP 400, and the message names the field.
- **Changed: `temperature` or `top_p` sent as text gets HTTP 400, and so does a `temperature` below 0.** Before, the server used its
  own default for a text and did not say so.
- **Fixed, on Qwen4: thinking can be turned off on `/v1/messages` by a client that also sends an effort.** The request got HTTP 400.
- Fixed, on Qwen4: `/v1/responses` takes Qwen4's own effort names, `off` among them.
- Fixed, on Qwen4: a tool sent without its `function` object works in full: its numbers arrive as numbers, and `tool_choice` can name it.
- **Fixed, with the Qwen models: an answer that the model writes after a call inside its thinking is no longer lost.** The reply holds
  it beside the call.
- Fixed: on `/v1/messages` a whole number of more than 19 digits in a tool call is no longer rounded.
- **Fixed: a forced call holds only values from the list that the schema gives.** This now covers lists behind a `$ref`, in an
  option of `anyOf` or `oneOf`, `const`, OpenAPI's `nullable`, and lists that hold null or numbers beside texts. The program gets
  each value with its own type.
- **Changed: OpenAPI's `nullable: true` is read, also in calls that are not forced.** When the model writes `null` for a parameter
  that allows text, the program gets `null`. In version 1.13 it got the text `"null"`. A program with a test such as `x == "null"`
  has to test for null too. With the Qwen models the same holds for `NULL`.
- Changed, also in calls that are not forced: when a parameter allows only listed values, a listed text arrives as this text. With
  `{"enum": ["007", 7]}` the written `007` is now the text `"007"`; in version 1.13 it was the number 7. The README's known limits
  name the lists for which this does not hold.
- Changed: when a parameter's schema lists two values that are written alike, such as `"1"` and `1`, or `"null"` and null, the
  program gets the first of them, and a listed `1` goes before true. A program with such a schema has to take both types.
- **Fixed: a forced call takes `Optional[Class]`, `list[Class]` and `dict[str, Class]`, as Pydantic writes them.** The request got
  HTTP 400.
- Changed: tools whose lists and class definitions come to more than 1 MiB, counted once for each parameter that uses them, get
  HTTP 400 in a forced call.
- Changed: a forced call also gets HTTP 400 when a listed text holds the model's own call markup. The message names the text.
- A forced call of a tool whose parameters do not stand in `properties` at the top of its schema still comes without parameters, as in
  version 1.13. Now the server's log names the tool (see the README, "Known limits").
- Changed, on Muse Glimmer: a function with the name `self`, `commentary`, `user` or `developer` gets HTTP 400, and the message names
  it. These names are the model's own: a call of such a function did not arrive as a call.
- Changed: a forced call gets HTTP 400 when the options and references in the schemas of its tools, inside one another, stand for more
  work than the server allows for one request. Many thousand listed texts with `<` or `&` beside very long names count too.
  Ordinary tools are far below this limit (see the README, "Known limits").
- Fixed, with the Qwen models: thinking that goes on behind a tool call is no longer in the `logprobs` of a request with
  `include_reasoning: false`, and a stop string in it no longer ends the reply.
- Fixed, on Qwen3.8: an earlier tool call sent back with `"arguments": null` is a call without parameters. The request got HTTP 400.
- Fixed: on `/v1/messages` and `/v1/responses` the first line of an answer keeps its indentation.
- Fixed: a prompt that is too long gets the error code `context_length_exceeded` on `/v1/responses`, so a client can shorten the
  conversation. A body that is too large gets Anthropic's form of error on `/v1/messages`.
- **Several new sessions with one beginning, such as a system prompt, keep it in the prefix cache in most cases.** In version 1.13
  they could push it out when a few other long sessions were in the cache, and each later session read it again. It can still
  happen with about 7 or more other long sessions, most often when each new session starts after the end of the one before (see
  the README, "Sessions in the prefix cache").
- Fixed: with `admit_window_ms` at a minute or more, `/health` no longer says that the GPU stands still while the server waits.
- `/metrics` shows the counters of drafted tokens from the start of the server, not only after the first round.

**The `dgxer` command**

- **`dgxer update --restart` stops your servers only after the download.** If the download fails, they go on. If the update is cut off
  later, `dgxer status` names the servers that it stopped and did not begin to start again. An install from source still downloads and
  builds while they are stopped, and `--rollback` stops them without a download first.
- `dgxer update` no longer goes back to an older release unless you name it with `--version`.
- Fixed: `dgxer update --restart` stops nothing when the other release does not have a running server's recipe, such as `muse-nvfp4`
  on the way back to v1.12.2. In v1.13 that server stopped and did not start again.
- Fixed: `dgxer update --restart` and a `dgxer start` of the same recipe at the same moment no longer cross each other
  while the server stops. Do not start a server yourself while the other release is being installed.
- **`dgxer prepare` checks the prepared weights that are there and writes a damaged file again.** Before, it looked at their size only.
  The check reads the whole file, about a minute per 20 GB.
- Fixed: `dgxer connect` names the API key file of the server that runs, also when `dgxer start --set api_key_file=FILE` named it.
- `dgxer update --restart` also stops nothing if the path of a server's API key file needs an environment variable that the shell does
  not have. Fixed: it refused although `DGX_API_KEY_FILE` named the same file as the recipe.
- **Changed: `dgxer start` checks the machine before it loads anything.** An NVIDIA driver below version 580 stops the start, and so
  does too little memory where the server refused before. Other programs on the GPU, a locked GPU clock and a full disk are warnings,
  each with what to do.
- With image input off, a Qwen server warns before it loads when its key-value cache does not fit into memory, and names the ways to
  get room. The start goes on as before.
- Changed: `kv_tokens` and `snapshots` have an upper limit. A number far beyond any machine's memory was accepted, and the server
  then started without room for a request.
- `dgxer start` waits while another model is still loading, so that the two do not run out of memory together. After 30 minutes
  (`--wait SECONDS` changes that) it stops and says what to do.
- **`dgxer service` takes `--backend`, `--image` and `--set`.** The unit starts its server again after an upgrade of Docker and
  keeps the log of one that failed. Once the unit has ended, it no longer stops a server that you start after that. If you started
  the same server by hand before, in a container, the unit takes it over and also stops it; a server without a container keeps the unit
  from starting. It knows the folders that your shell names in `XDG_CONFIG_HOME`, `XDG_STATE_HOME`, `XDG_DATA_HOME` and
  `XDG_CACHE_HOME`. A unit that you have goes on working; make it again to get all of this.
- **Changed: `dgxer start --foreground` ends with 1, not with 143, when Docker stopped the server's container.** The service unit then
  starts it again.
- `dgxer report` and `dgxer doctor` end also when Docker or the NVIDIA driver does not answer. `dgxer stop` does so when Docker is
  silent before the stop begins.
- `dgxer doctor` and `dgxer setup` show the driver, the firmware and DGX OS beside the versions that the release was tested with, and
  the free memory in large blocks. Fixed: after an update of DGX OS they showed an older version.
- Fixed: `dgxer doctor`, with image input on, no longer leaves an empty folder where a missing API key file or packed file should be.
- Fixed: a `chat_template` or `tokenizer` file that a recipe names reaches the server in a container.
- **Changed: in a container install, `dgxer start` refuses a recipe that names weight files by their path on your machine.** The server
  cannot see them there. The message says what to do.
- Fixed: `dgxer recipe validate` left its settings file, which can hold an API key, in the folder for temporary files when it was
  stopped.
- `install.sh --rollback` checks first that the commands of the older version can be linked. Before, it could stop between two
  versions.
- **Fixed: uninstalling removes only what the installer wrote.** Before, it deleted the folder of the installed versions with all that
  was in it, also source trees that you had changed and weights that you had prepared there. Now these stay, and it names them. From a
  container install the folder `src` stays too when an installer before v1.13.1 made it, because those kept no list of its files.
- Changed: installing again over an incomplete version moves the version's folder, a model's folder or a changed source tree aside,
  under a name with `.old` at its end or before a number, and no longer deletes it. The temporary folders of an install that
  stopped (`src.tmp`, and names that begin with `.stage-` or `.target-`) are still deleted. Only these count as incomplete: a
  container install without its `dgxer` command, its `qwen4/COMPLETE` or the right `IMAGE`, and a built model without its
  `COMPLETE`. When another file is missing, uninstall first and then install again.
- New: installing, updating and rolling back stop with a message when `current` or `previous` in `~/.local/share/dgxer` is
  something else than a link into `versions/`. Before, it was replaced.

**For those who run the scripts themselves**

- **Changed: `tools/serve-engine.sh` needs `ENGINE=cuda` or `ENGINE=mock`.** Without it, the script started a server for tests that only
  repeats the prompt.
- **Changed: the server's `--check-memory` also answers with image input off,** and can be asked together with `--print-config`.
- Fixed: `tools/build-image.sh` works on a machine that never pulled the base image.
- Changed: `tools/prepare-weights.sh` takes a whole number in `MIN_MEM_GIB` and refuses anything else.
- Fixed, on Muse Glimmer: two runs of the packing program for the same file no longer write into each other; the second one is refused.
  `tools/prepare-weights.sh` already allowed only one run.
- Changed: preparing weights by hand on a file system without locks stops when an unfinished file is there, and says so.
- Changed, on Muse Glimmer: `snapshots` above 1024 is refused at the start, with the reason.
- Fixed: a dot in the `NAME` of `tools/serve-engine.sh` stands for a dot, not for any character.
- Fixed: a build of a release image, or of its sources image, stops when the commit or its files change on the way.

## v1.13

dgxer now runs a third model, Muse Glimmer 1.5 30B. Restart running servers after the update: `dgxer update --restart`.

- **New model: Muse Glimmer 1.5 30B, recipe `muse-nvfp4`.** It is Meta's NVFP4 checkpoint with the drafter that Meta
  publishes for it. `dgxer setup` offers it. An install from source needs `--model muse` in addition. Meta's usage policy
  applies.
- Muse has the same APIs, tool calls, answers under a JSON schema and prefix cache as the Qwen models, and up to 8 answers
  at once. It always thinks before it answers; `reasoning_effort` sets how much. Image input is off by default, as with
  the other models.
- **Long sessions stay in the prefix cache better when many short requests come in.**
- A turn that ends at a stop string keeps its prompt in the prefix cache, so the next turn does not read it again.
- Long prompts are read a little faster with Qwen4.
- **Changed, on Qwen4 with image input on: a picture is read faster beside running answers, and those answers run slower
  meanwhile.** `vision_steps_per_round = 1` in the recipe restores the old balance.
- **Changed: a draft depth or a number of lanes that the server cannot hold is refused before the model loads.** The
  message names the setting.
- Fixed: when two or more long requests ran at the same time, the next turn of one session could read its whole prompt
  again. The answers were right, but came later.
- Fixed: in rare cases a prompt could be read with wrong values for some of its tokens.
- Fixed: the counters of accepted drafts hold every place of a wide draft.
- **Fixed, on Qwen4: tools whose JSON keys are in another order are accepted.**
- **Fixed, on Qwen4: a conversation with an attached file goes on, also when image input is off.** The same holds for a
  text part that names no type.
- **Fixed, on Qwen4: a very large whole number in a tool call no longer makes every later turn fail.** On `/v1/messages`
  such a number is still rounded.
- `dgxer update --restart` starts again only the servers that it stopped. Before a rollback to a release without Muse, stop
  Muse: that release cannot start it.
- After an update, `dgxer prepare` no longer asks for free disk space for weights that are already prepared.
- `dgxer setup` and `dgxer connect` use the address of the server that runs, and a key that stands in the recipe. They
  never print the key.
- `dgxer setup`, run from a source build that is not installed, no longer prints a PATH line with an empty folder. If your
  `~/.profile` holds `export PATH=":$PATH"`, remove that line.
- An error about a setting names the file, the line and the setting.
- `tools/serve-engine.sh` removes a stopped container of its name only if dgxer made it.
- `THIRD_PARTY_NOTICES.md` now lists the parts of the Qwen4 and Muse prompt templates that dgxer's source contains.

## v1.12.2

A release with fixes. Please update if you use image input or have an API key in a recipe, and restart running servers:
`dgxer update --restart`. If your server gets its API key from an environment variable, set it in the shell before you run this.

- **Fixed, with image input on: in rare cases the server used a small part of one picture, in its top left corner, for another
  picture,** also between users of one server. In our test, this led to some wrong answers about that part.
- **Fixed: an API key written directly in a recipe or given with `--set api_key=...` could be read by other users of the machine,** in
  the server's settings file or its lock file. If others can log in there, change such a key, and start the recipe once: that
  replaces both files. A key in an `api_key_file` was not affected.
- `dgxer start --dry-run`, `dgxer recipe show` and `dgxer recipe diff` no longer print such a key.
- **Changed: the name of a server setting in a recipe or in `--set` has only lowercase letters, digits and `_`.** Others are refused.
- `dgxer update --restart` stops nothing if a server got its API key from an environment variable that the shell does not have.
- Fixed: a follow-up that comes in the moment its last answer ends no longer reads the whole conversation again.
- **Changed: `pass_rows` must be at least 2048.** A smaller value stopped the server at the first longer prompt.

## v1.12.1

This release has security fixes, so please update. Restart running servers after the update: `dgxer update --restart`.

- **Changed: `dgxer start` refuses an empty `api_key_file`.** For a server without a key, write `api_key_file = "unset"`. Change
  your own recipes before you update, otherwise the server stays down after the restart until you do.
- **Changed: in a container install, `dgxer start` stops when `DGX_API_KEY`, `DGX_API_KEY_FILE` or `DGX_HOST` differs from the
  recipe,** and names the setting to use. It lists the other `DGX_` variables of your shell that the server does not read.
- **New in `GET /metrics`:** `vllm:prefix_cache_queries_total` and `vllm:prefix_cache_hits_total`, the prompt tokens of the finished
  requests and how many of them came from the prefix cache.
- **A client whose network is gone for 300 seconds loses its connection, and its request ends.** Before, such a request could go on
  to its end. A client that waits for its answer keeps its connection. One that stops reading for 300 seconds can lose it, once the
  connection's buffers are full.
- Each token goes out at once, without waiting for the client to confirm the one before.
- A bad file in your recipe folder no longer stops the commands that do not need it. They name it in a warning.
- Fixed: a server start in a container shows the server's own error when it ends early, and `dgxer setup` no longer takes a program
  that only prints its memory need for a running server.
- Fixed: preparing weights again after a stopped or failed run, and what the installer keeps when a new download of the source fails
  or dgxer is uninstalled.

## v1.12

- **Faster follow-ups when several sessions share a beginning,** for example eight sessions of one coding agent with the same system
  prompt. The prefix cache now keeps the newest state of each session. Before, such sessions counted as one conversation and
  pushed each other out, so a follow-up often read its whole prompt again.
- **Small pictures go first.** A request whose pictures are small, one Full HD screenshot for example, no longer waits behind every
  large picture that arrived before it. A large picture still gets its turn after a limited number of small ones, and a picture that
  has begun is finished.
- **New setting: `vision_steps_per_round`,** 1 to 4, default 1. A higher value reads a picture sooner while other answers run, and slows
  those answers meanwhile. The default behaves as v1.11.

## v1.11

- **New: image input for both models.** It is off by default in every recipe. Turn it on with `vision = true` in the recipe's
  `[serve]` table, or with `--set vision=true` on `dgxer start`. No other setting changes with it. Send pictures as `data:` URIs,
  in PNG, JPEG, GIF or WebP.
- With image input on, the server checks at its start whether the memory is enough for everything it will need. If not, it does
  not start, and names what is missing and which settings give room. `dgxer doctor --set vision=true` says the same before.
- **Clearer recipe names.** `qwen4` is now `qwen4-nvfp4`, `qwen4-1m` is `qwen4-nvfp4-1m`, and `qwen38` is `qwen38-fp4local`. The old
  names keep working in commands, in your own recipes and in service units. The settings are the same, and no weights are prepared
  again. JSON output keeps the old names in its fields and has the new one in `display_name`.
- **Changed: a video or audio part in a message gets HTTP 400** that names the part. Before, some routes replaced it by a note and
  answered. In a tool result it becomes a short note on every route, and the conversation goes on.
- With Qwen4 and image input off, a picture becomes a short note, as with Qwen3.8. Before, `/v1/chat/completions` answered with
  HTTP 400.
- **Changed: a server without an API key checks the name under which it is called.** IP addresses, `localhost`, the machine's own
  name and its `.local` name work as before. Add another name in the recipe's `[serve]` table: `allowed_hosts = "spark.example"`,
  several as `"a,b"`. Any other name gets HTTP 403, and the message names the setting. With an API key nothing changes.
- **Changed: every `POST` request needs the header `Content-Type: application/json`.** Claude Code, Codex and opencode send it.
  With `curl`, add `-H 'Content-Type: application/json'`.
- **Changed: the rules for reading tool calls are stricter.** A call without the `<tool_call>` wrapper counts only at the start of a
  line, outside a code block, and with the name of a tool that the request offers. Text inside an argument stays text. A
  repeated argument keeps its first value.
- **Changed: when a tool call is cut short, its arguments are open JSON,** without the closing brace. `/v1/messages` without a
  stream leaves the call out.
- `/v1/messages` answers with the stop reason `model_context_window_exceeded` when the context is full.
- Arguments of tools whose schema uses `$ref` get the right type.
- Stop strings apply to the text of the answer only.
- Fixed: a reply that repeats long parts of the conversation could come out different in a later part.
- `top_p` must lie between 0 and 1. Any other value gets HTTP 400.
- `dgxer connect claude` prints the setting that makes Claude Code sum up a long session before the server's context is full.
- Exit code 72: the engine stopped on an error. `dgxer service` starts the server again.
- The server refuses a prepared weight file that is shorter than it should be, and says so at the start. Prepare the recipe again
  in that case.
- `dgxer report` says whether `allowed_hosts` is set, without its value.
- `dgxer doctor` warns when less than 107 GiB are available for Qwen3.8 (before: 100 GiB). It does not refuse a start.

Known issues are in the [issue list](https://github.com/salient-data/dgxer/issues).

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
