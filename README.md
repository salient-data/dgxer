# dgxer, by Salient Data

Salient Data's dgxer is a native Rust and CUDA inference engine for one NVIDIA DGX Spark. Its kernels are hand-written for the
Spark's GB10 GPU (sm_121a). It serves three models, each with its own server binary. The two Qwen models run from either of two
NVIDIA checkpoints, Muse Glimmer from Meta's:

| Model | Checkpoint | Recipe |
|---|---|---|
| **Qwen4-35B-A3B** | `nvidia/Qwen4-35B-A3B-NVFP4` | `qwen4-nvfp4` |
| **Qwen4-35B-A3B** | `nvidia/Qwen4-35B-A3B-FP4-Local` | `qwen4-fp4local` |
| **Qwen3.8-Flash-Next** | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | `qwen38-fp4local` |
| **Qwen3.8-Flash-Next** | `nvidia/Qwen3.8-Flash-Next-NVFP4` (Built on NVIDIA Cosmos) | `qwen38-nvfp4` |
| **Muse Glimmer 1.5 30B** | `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, with its drafter | `muse-nvfp4` |

In all four Qwen checkpoints the routed experts are NVFP4. The attention, GDN and shared-expert layers run as 128x128-block FP8; for
Qwen4 that is a default (`qwen4_dense_precision` in `SETTINGS.md`).

All three models read text and pictures. Image input is off by default; `vision = true` in a recipe turns it on
([Image input](SETTINGS.md#image-input)).

The Qwen models speculate with the checkpoint's MTP head and with copy drafts, Muse with its drafter. All three cache
prefixes and finished turns. One process answers the OpenAI and Anthropic HTTP APIs.

`install.sh` installs one prebuilt container image and the `dgxer` command, which runs the models from it. It then asks which
models you want, and downloads, prepares and starts them (the [Quickstart](#quickstart)). You compile nothing. Developers can [build from source](#build-from-source) instead. The model weights
are not part of dgxer; you obtain them separately (see [Model](#model)).

- [Prerequisites](#prerequisites)
- [Quickstart](#quickstart)
- [Step by step](#step-by-step)
- [Update, roll back, uninstall](#update-roll-back-uninstall)
- [The image without the installer](#the-image-without-the-installer)
- [Build from source](#build-from-source)
- [The dgxer command](#the-dgxer-command)
- [Manual steps with Docker](#manual-steps-with-docker)
- [Clients](#clients)
- [API](#api)
- [Known limits](#known-limits)
- [The image: one for every model](#the-image-one-for-every-model)
- [Model](#model)
- [Tests](#tests)
- [License and notices](#license-and-notices)

## Prerequisites

| Need | Detail |
|---|---|
| Hardware | One NVIDIA DGX Spark (GB10, 128 GB unified memory, about 121 GiB usable). The binaries contain sm_121a code only and run on no other GPU. |
| OS and driver | DGX OS or Ubuntu 24.04 on aarch64, with the NVIDIA driver. |
| Containers | Docker with the NVIDIA Container Toolkit. `docker run --rm --gpus all ubuntu:24.04 true` must work without `sudo`, so your user must be in the `docker` group. If only that is missing, `install.sh` offers to add you. |
| Shell tools | `curl`. The [step-by-step](#step-by-step) commands also use `openssl`. |
| Only to [build from source](#build-from-source) | `git` and a C compiler (`sudo apt install git build-essential`). Rust 1.95.0 through `rustup`: `rust-toolchain.toml` pins it, and rustup installs it on the first build if it is missing. The NVIDIA CUDA Toolkit 13.0 at `/usr/local/cuda` (set `CUDA_HOME` for another path); it is NVIDIA's, under NVIDIA's license, and you install it yourself. And `python3` for `dgxer prepare`, with NumPy for an FP4-Local checkpoint (`sudo apt install python3-numpy`). The container image has its own Python and NumPy. |
| Memory | With Qwen3.8, dgxer takes about 100 GiB of the 121 GiB, so keep other processes under about 14 GiB while it serves. Qwen4 takes about 44 GiB, or 50 GiB with `qwen4-nvfp4-1m`, and Muse Glimmer about 37 GiB. `dgxer doctor` warns when less than 107 GiB are available for Qwen3.8, 100 GiB for Qwen4, or 53 GiB for Muse Glimmer. With image input on (the `vision` setting), the start needs more: 116.6 GiB available with `qwen38-nvfp4`, 115.6 GiB with `qwen38-fp4local`, 62.4 GiB with `qwen4-nvfp4`, 71.9 GiB with `qwen4-nvfp4-1m`, 62.1 GiB with `qwen4-fp4local`, 65.6 GiB with `qwen4-bf16` (experimental) and 60.6 GiB with `muse-nvfp4`. For Qwen3.8 with pictures, set `kv_tokens = 459000` first: the need at the start is then 109 GiB (`qwen38-nvfp4`). A Spark with a few programs open has 116 to 118 GiB available, too close to 116.6. While it reads large pictures, `qwen4-nvfp4` takes up to 53 GiB and `muse-nvfp4` up to 44 GiB. `dgxer doctor --set vision=true` says what your settings need. The pack step of weight preparation needs 90 GiB MemAvailable, or 4 GiB for Muse Glimmer. |
| Disk, `qwen4-nvfp4` | 43.7 GiB for the Hub checkpoint, which the server keeps reading, plus 26 GiB free for the prepared weights. |
| Disk, `qwen4-fp4local` | 32.0 GiB for the Hub checkpoint, which the server keeps reading, plus 38 GiB free for the prepared weights. |
| Disk, `qwen38-nvfp4` | 123.6 GiB for the Hub checkpoint, which the server keeps reading, plus 77 GiB free for the prepared weights. |
| Disk, `muse-nvfp4` | 18.0 GiB for the two Hub checkpoints, the model's and its drafter's, which the server keeps reading, plus 21 GiB free for the prepared weights. |
| Disk, `qwen38-fp4local` | About 293 GiB in all: 95.2 GiB for the Hub checkpoint and 197.5 GiB for the prepared weights. The disk that holds the prepared weights needs 206 GiB free, because preparation first checks for its outputs plus 2% and 4 GiB. After preparation you can delete the Hub checkpoint: the server reads only the prepared files. Preparing again needs it again. |
| Hugging Face | `dgxer setup` downloads with `curl` and needs no account, unless a model page asks for one. The [step-by-step](#step-by-step) commands use the `hf` CLI ([how to install it](https://huggingface.co/docs/huggingface_hub/guides/cli)), logged in with `hf auth login`. Accept the model's terms on its model page with the same account if it asks. Downloads, `dgxer doctor` and preparation all use the same cache: `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`. If you set one of the variables, set it for all three. |
| Network | Clients reach the server over plain HTTP on port 8100. Put it on a private network, or behind a TLS proxy, because the API key travels in a request header. |

## Quickstart

```bash
curl -fsSL https://dgxer.com/install.sh | sh
```

The installer checks your machine, shows these terms, pulls the image by its digest and links the `dgxer` command:

> Salient Data licenses its DGXER contributions under Apache-2.0. By using the NVIDIA components, you agree to the
> [NVIDIA container license](https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf) and
> applicable [CUDA terms](https://docs.nvidia.com/cuda/archive/13.0.3/eula/index.html). Run NVIDIA proprietary software only
> on systems with NVIDIA GPUs. Other components retain their own licenses. See `/opt/dgxer/THIRD_PARTY_NOTICES.md` and
> `/opt/dgxer/SOURCES` for details.

Then it starts `dgxer setup`, which takes you to a running server in four steps:

1. **This machine.** It shows your DGX OS, driver, CUDA, Docker and memory, and checks the settings that can slow a server
   down. It offers a fix where it has one, shows the command first, and changes nothing without your yes.
2. **What to run.** You choose one or more recipes from a list with their download and disk sizes.
3. **Where and how.** The folder for the prepared weights, which server starts now, and whether it starts at every boot.
4. **Summary.** It lists everything that will happen, with each model's license. You choose Start, Change an answer or Quit.
   Nothing is downloaded before you choose Start.

It then downloads, prepares and starts the model, sends one test request, and prints the lines for Claude Code, Codex and
OpenCode. Enter at every question gives you `qwen4-nvfp4`, with no change to your system.

- **What must be free:** the sizes in the list of recipes and 20 GiB to spare on each disk, and 90 GiB of free memory
  (4 GiB for Muse) while the weights are prepared. A recipe that does not fit on the disk cannot be chosen, and setup says why.
- **Ctrl-C stops it, and `dgxer setup` goes on later.** Files that are there are not downloaded again. Run it again to add a recipe, too.
- **Keys:** the arrow keys move, space marks, Enter goes on, Esc stops. `dgxer setup --plain`, or `DGXER_PLAIN=1`, asks with
  numbers in plain lines instead, for a screen reader for example. Setup does so by itself on a terminal that is narrower than
  60 columns or cannot move the cursor.
- **Without questions:** `curl -fsSL https://dgxer.com/install.sh | sh -s -- --yes --recipe qwen4-nvfp4`. This never changes the system:
  `dgxer setup --system-fixes` makes the changes that setup advises. In a script, `dgxer setup` without `--yes --recipe`
  changes nothing, says how to go on and returns 3.
- **Look first:** `dgxer setup --dry-run` shows what it would do. `--no-setup` after `sh -s --` installs the command only.
- **Take the changes back:** `dgxer setup --undo` restores the old values of the system changes that setup made.
- **More clients:** `dgxer connect claude`, `codex` or `opencode` prints a tool's lines again.

A log of each run is in `~/.local/state/dgxer/setup.log`. It holds no key and no reply. dgxer sends nothing about you or
your machine anywhere.

## Step by step

These commands do what `dgxer setup` does, one at a time.

dgxer runs a model from a **recipe**: one file that names the checkpoint, the weight preparation and the server's
settings. These steps use the built-in recipes. They run in the container image that step 1 installs.

| Recipe | Model and checkpoint | Download | Prepared weights go to |
|---|---|---|---|
| `qwen4-nvfp4` | Qwen4-35B-A3B, NVFP4 | 43.7 GiB | `/data/dgxer-weights-qwen4`, 26 GiB free |
| `qwen4-fp4local` | Qwen4-35B-A3B, FP4-Local | 32.0 GiB | `/data/dgxer-weights-qwen4-fp4local`, 38 GiB free |
| `qwen38-fp4local` | Qwen3.8-Flash-Next, FP4-Local | 95.2 GiB | `/data/dgxer-weights`, 206 GiB free |
| `qwen38-nvfp4` | Qwen3.8-Flash-Next, NVFP4 | 123.6 GiB | `/data/dgxer-weights-nvfp4`, 77 GiB free |
| `muse-nvfp4` | Muse Glimmer 1.5 30B, NVFP4, and its drafter | 18.0 GiB | `/data/dgxer-weights-muse`, 21 GiB free |

If you have no preference, take `qwen4-nvfp4` for Qwen4-35B-A3B and `qwen38-fp4local` for Qwen3.8-Flash-Next.

**1. Install dgxer and make an API key.** The installer checks your machine, shows the [terms](#quickstart), pulls the image
by its digest, and copies the `dgxer` command out of it. One image serves every recipe. Make sure `~/.local/bin` is on your `PATH`
afterwards. The key line keeps a key that already exists, because a new one stops every client that uses the old one.

```bash
curl -fsSL https://dgxer.com/install.sh | sh -s -- --no-setup
[ -f ~/.config/dgxer/api-key ] || { install -d -m 0700 ~/.config/dgxer; ( umask 077; openssl rand -hex 32 > ~/.config/dgxer/api-key ); }
dgxer recipe list
```

**2. Download the checkpoint, prepare the weights and start the server**, for one recipe. Run one server at a
time. If your user cannot write under `/data`, the prepared weights go to a folder of the same name in `~/.local/share`, and
the commands print the folder they use. For another disk, first write your own recipe, as [below](#your-own-recipe), and
use its name in these commands.

Qwen4-35B-A3B, from the NVFP4 checkpoint:

```bash
hf download nvidia/Qwen4-35B-A3B-NVFP4 --revision 00b1f612ea8c24739c2fc38d010d92ce54349e22
dgxer doctor --recipe qwen4-nvfp4
dgxer prepare --recipe qwen4-nvfp4
dgxer start --recipe qwen4-nvfp4 --detach
```

Qwen4-35B-A3B, from the FP4-Local checkpoint:

```bash
hf download nvidia/Qwen4-35B-A3B-FP4-Local --revision fffdb878884da620f04712f9f7c787ef8c5cd546
dgxer doctor --recipe qwen4-fp4local
dgxer prepare --recipe qwen4-fp4local
dgxer start --recipe qwen4-fp4local --detach
```

Qwen3.8-Flash-Next, from the FP4-Local checkpoint:

```bash
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local --revision 3c1a551a78413644741ed0057952b51e4d9df940
dgxer doctor --recipe qwen38-fp4local
dgxer prepare --recipe qwen38-fp4local
dgxer start --recipe qwen38-fp4local --detach
```

Qwen3.8-Flash-Next, from the NVFP4 checkpoint:

```bash
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54fb0174e0913e6adf86691ef85a4ead47
dgxer doctor --recipe qwen38-nvfp4
dgxer prepare --recipe qwen38-nvfp4
dgxer start --recipe qwen38-nvfp4 --detach
```

Muse Glimmer 1.5 30B, from the NVFP4 checkpoint, with the drafter that Meta publishes for it:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --revision 10be8b0abc62ea899ac715f7d9ad29517b203604
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43
dgxer doctor --recipe muse-nvfp4
dgxer prepare --recipe muse-nvfp4
dgxer start --recipe muse-nvfp4 --detach
```

Qwen4-35B-A3B with a context of 1,048,576 tokens instead of 262,144:

```bash
hf download nvidia/Qwen4-35B-A3B-NVFP4 --revision 00b1f612ea8c24739c2fc38d010d92ce54349e22
dgxer doctor --recipe qwen4-nvfp4-1m
dgxer prepare --recipe qwen4-nvfp4-1m
dgxer start --recipe qwen4-nvfp4-1m --detach
```

Use `qwen4-nvfp4-1m` only when you need more than 262,144 tokens: below that, `qwen4-nvfp4` is the faster choice. It uses
the same download, prepared weights and server binary as `qwen4-nvfp4`: if you have prepared that one, skip `prepare`. If
your weights are in another directory, write a recipe of your own with `extends = "qwen4-nvfp4-1m"` and the same `out`. While
it serves, the server holds about 50 GiB of memory, and with `qwen4-nvfp4` about 44 GiB. A prompt near the limit takes several minutes to its
first token (see [Known limits](#known-limits)).

- **After an update from v1.7 or earlier, download nothing.** Those releases used revision `8e5a3e90` of the Qwen4 NVFP4
  checkpoint (then named `nvidia/Qwen4-35B-NVFP4`) and `b9ce18a6` of Qwen3.8 FP4-Local. Weights prepared from them keep
  working. To move to the newer revision, download it and prepare it into another directory (`prepare.out` in a recipe
  of [your own](#your-own-recipe)).
- `hf download` puts the checkpoint in the Hugging Face cache. Do not use `--local-dir`: preparation reads the cache.
- `dgxer doctor` checks the GPU, memory, Docker, the image, checkpoint, disk, API key, port and the system's settings. Each line says `ok`,
  `WARN` or `FAIL`, with what to do. The memory line asks the recipe's server what its start check needs, once the weights are
  prepared. The driver, the firmware and DGX OS stand beside the versions that the release was tested with. The last line counts them, and the command fails if any check says `FAIL`.
  Before the first preparation it warns that the weights are not prepared. That is expected. Read the other warnings
  before you go on: too little free memory and a port in use are warnings too.
- `dgxer prepare` verifies the download, converts it and writes the packed file. It is needed once, and its last line
  starts with `prepared`. After an interruption, run the same command again and it resumes. Run it again also to check the
  prepared weights: it reads them all, about a minute per 20 GB, and writes a damaged file again. A start does not look for that.
- `dgxer start --detach` returns when the server is ready and prints `ready in ... s` with the address. It waits at most
  30 minutes (`--wait SECONDS` changes that). With the recipe that `prepare` had, it finds the files that `prepare` wrote. The
  first start reads the whole packed file from disk: 22.6 GB for Qwen4, 75 GB for Qwen3.8. If the server fails to
  start, the command prints the end of its log. It refuses a port that is in use, also by a server in a container.
  Before it loads anything it checks the machine. It stops only when the driver is too old or the server would refuse
  for lack of memory. With a Qwen model and image input off, that is when the weights do not fit; too little memory for the
  rest is a warning.
  So are other programs on the GPU, a locked GPU clock and a full disk, each with what to do.

**3. Send a first request.** It works for every model.

```bash
printf 'header = "Authorization: Bearer %s"\n' "$(cat ~/.config/dgxer/api-key)" |
  curl -sS --fail-with-body -K - http://127.0.0.1:8100/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model": "dgxer", "messages": [{"role": "user", "content": "Say hello."}], "reasoning_effort": "low", "max_tokens": 1024}'
```

The answer is JSON, and the reply is in `choices[0].message.content`. On an error, curl prints the server's message and
returns a non-zero status. Thinking counts toward `max_tokens`, so a small limit can end a request before the model
answers. `printf` is a shell builtin, so the key never appears on a command line. One server serves one model and
answers whatever model name the request gives.

**4. Look at the server, or stop it.**

```bash
dgxer status      # the running server, its address, its health and where its log is
dgxer stop
```

Without `--recipe`, `dgxer status` lists every server that `dgxer` started, and `dgxer stop` stops the one that runs.

**5. Start it at boot, if you want that.** `dgxer service` prints a systemd user unit that runs the server and starts it
again after a failure. It changes nothing itself:

```bash
mkdir -p ~/.config/systemd/user
dgxer service --recipe qwen4-nvfp4 > ~/.config/systemd/user/dgxer.service
dgxer stop        # the unit starts its own server, on the same port
systemctl --user daemon-reload
systemctl --user enable --now dgxer.service
sudo loginctl enable-linger "$USER"      # start it at boot, before you log in
```

Give `dgxer service` the options that you start the server with: `--backend`, `--image` and `--set`. The unit then has them
too. A unit from v1.13 or earlier goes on working. Make it again with `dgxer service`: when the server of such an old unit has
ended, its stop also stops a server that you started yourself since.

`journalctl --user -u dgxer` shows what the unit did, and after a failure the end of the server's log. While the unit is on,
stop the server with `systemctl --user stop dgxer`. After `dgxer update --restart` the server runs outside the unit: run `dgxer stop`, then `systemctl --user restart
dgxer`. To remove the unit, run `systemctl --user disable --now dgxer.service` and delete the file.

**If something goes wrong,** run `dgxer report`, with `--recipe` if you do not use the default one. It writes a text file
to add to a problem report: versions, the recipe's settings, the results of `dgxer doctor`, the state of the servers, and
counts of error lines in their logs. It leaves out keys, prompts, replies, paths, names and addresses. It sends nothing.
Read the file before you share it.

### Your own recipe

To change a setting, write your own recipe that extends a built-in one (`dgxer recipe list` shows them), and use its name with
`--recipe` in `doctor`, `prepare` and `start`. This one keeps Qwen4's prepared weights on another disk:

```bash
mkdir -p ~/.config/dgxer/recipes
cat > ~/.config/dgxer/recipes/qwen4-nvfp4-big-disk.toml <<'EOF'
[recipe]
name = "qwen4-nvfp4-big-disk"
extends = "qwen4-nvfp4"

[prepare]
out = "/mnt/big/dgxer-weights-qwen4"
EOF
dgxer recipe validate qwen4-nvfp4-big-disk      # prints "ok" and the recipe's name
```

Server settings go in a `[serve]` table of the same file, for example `port = 8101`; `SETTINGS.md` lists them. If you
change the port, change it in your requests too. To let other machines connect, see [Clients](#clients).

## Update, roll back, uninstall

```bash
dgxer update --check       # print the installed and the newest release; change nothing
dgxer update               # install the newest release and switch to it
dgxer update --rollback    # switch back to the previous release
```

`dgxer update` reads the published installer, install.sh from the repository's main branch, and prints its sha256. The
installer pulls the new release's image and puts the release beside the installed one, which stays in place if anything
fails. `--version vX.Y` picks another release. Container installs start with v1.10. Afterwards `dgxer update` lists the
recipes whose build or prepare settings changed, so you know which need `dgxer prepare` again. Model weights and prepared
packs are never touched.

- Update refuses while a server that `dgxer start` started is running; `--restart` stops those servers and starts
  them again afterwards. They stop only after the download, and not at all when the release is installed already. If the
  update is cut off, `dgxer status` names the servers it stopped and the command that starts each one again.
- It also refuses while `${XDG_STATE_HOME:-~/.local/state}/dgxer/NO-BUILDS` exists. Create that file to keep updates away
  during a job that needs the machine to itself.
- v1.12.2 and older releases have no Muse Glimmer. Stop Muse before a rollback to one of them: that release cannot start it.
- An install that was built from source stays one: `dgxer update` builds the new release. With `--restart`, its servers stay
  stopped during the build. To move it to the container image, run the installer with `--container`; your weights, recipes
  and API key stay.
- To uninstall, add `-s -- --uninstall` after `sh` in the install line. It removes the command and lists the container
  images, which you remove with `docker rmi`. It leaves weights, recipes and the API key, and lists the prepared weights'
  folders with their sizes. In the folder of the installed versions it removes only what the installer wrote. It names what
  stays there, such as a source tree with changes of your own: delete that yourself when you no longer need it.
  An unchanged source tree goes with its `.git` folder, and a build folder goes as a whole, so keep no files of your own in those.
- Releases before v1.11 know the recipes `qwen4-nvfp4`, `qwen4-nvfp4-1m` and `qwen38-fp4local` by their old names only:
  `qwen4`, `qwen4-1m` and `qwen38`. Before you go back to such a release, change `extends` in your own recipes to the old name,
  which works in every release. What `dgxer` wrote itself needs no change.
- An install from source that holds Muse alone looks incomplete to v1.12.2 and older. If you went back to such a release,
  `dgxer update --rollback` does not switch forward again: it says that the version is not complete and changes nothing. Run
  `dgxer update` instead.
- Releases before v1.10 look for prepared weights under `/data` only. If yours are in `~/.local/share` and you go back to
  such a release, add `--set prepare.out=~/.local/share/dgxer-weights-qwen4` (with your folder's name) to its commands.

## The image without the installer

`ghcr.io/salient-data/dgxer:v1.13.1` holds the server of each model, the preparation tools and the `dgxer` command. You can use it
without `install.sh`. The same [terms](#quickstart) apply. The source code of what the image holds is in a second
image, `ghcr.io/salient-data/dgxer:v1.13.1-sources`. The [notices](THIRD_PARTY_NOTICES.md#the-container-image) say how to copy
the files out of it.

**1. Pull the image, and copy the `dgxer` command out of it.** The command runs on the host and starts the containers.
`dgxer setup` needs an installed `dgxer`, so make the key yourself.

```bash
IMAGE=ghcr.io/salient-data/dgxer:v1.13.1
docker pull "$IMAGE"
mkdir dgxer
docker run --rm --entrypoint tar "$IMAGE" -C /opt/dgxer/host -ch . | tar x -C dgxer
cd dgxer
[ -f ~/.config/dgxer/api-key ] || { install -d -m 0700 ~/.config/dgxer; ( umask 077; openssl rand -hex 32 > ~/.config/dgxer/api-key ); }
```

**2. Download the checkpoint, prepare the weights and start the server.** This is `qwen4-nvfp4`. For another recipe, take its
`hf download` line from [Step by step](#step-by-step) and change the recipe's name.

```bash
hf download nvidia/Qwen4-35B-A3B-NVFP4 --revision 00b1f612ea8c24739c2fc38d010d92ce54349e22
bin/dgxer prepare --backend container --image "$IMAGE" --recipe qwen4-nvfp4
bin/dgxer start --backend container --image "$IMAGE" --recipe qwen4-nvfp4 --detach
```

Then send the first request of [Step by step](#step-by-step).

**3. Look at the server, or stop it.**

```bash
bin/dgxer status
bin/dgxer stop
```

The recipes, the prepared weights and the API key are the same as with an installed `dgxer`, so you can change from one to
the other. To use a newer image, pull it and copy the command out of it into a new directory: `dgxer update` is for an
installed `dgxer`. [The image](#the-image-one-for-every-model) says what is inside.

## Build from source

For developers. You need the build tools of the [Prerequisites](#prerequisites). This builds the newest release on the Spark,
with your own CUDA Toolkit, and installs it under your prefix (default `~/.local`):

```bash
curl -fsSL https://dgxer.com/install.sh | sh -s -- --from-source --model both
```

`--model` is `qwen4` (the default), `qwen38` or `muse`, or several with commas, such as `qwen4,muse`; `both` means
`qwen4,qwen38`. Every other step is the [Quickstart](#quickstart)'s, with the same recipes. They then run on the host,
without Docker. Run `sh install.sh --help`, or read the script's header, for `--version`, `--prefix`, `--dry-run`,
`--uninstall` and `--rollback`.

> Salient Data develops DGXER independently for use with NVIDIA DGX Spark. No sponsorship or endorsement by NVIDIA,
> the Qwen team or Meta is implied. NVIDIA, DGX, DGX Spark and CUDA are trademarks of NVIDIA Corporation. Salient Data licenses
> its own DGXER contributions under Apache License 2.0. Third-party components retain their respective licenses. Users
> obtain model checkpoints separately and are responsible for the applicable model terms.

**Updating a source install.** The commands are the [same](#update-roll-back-uninstall). `dgxer update --check` reads the
release tags once; it changes nothing and sends nothing. `dgxer update` builds the newest release beside the installed one,
and prints the installer's commit and sha256. `--version` also takes older releases. `dgxer update --rollback` needs no
rebuild.

**Your own container image.** Instead of pulling the published image, you can build one. From the repository root, on the
Spark:

```bash
tools/build-image.sh        # at a release tag: dgxer:v1.13.1 (the tag's name); anywhere else: dgxer:dev
```

For each model it builds `dgx-serve-cuda`, `dgx-weights` and `dgx-serve` the way `dgxer build` does (see
[Reproducing a release binary](#reproducing-a-release-binary)), each model into its own `target-<model>/`. It then
builds one image, `dgxer:<release>`. Each model's build compiles its kernels and takes a while. `tools/build-python.sh` builds
the image's NumPy, in a sandbox without network (`sudo apt install bubblewrap`). It downloads its inputs once and checks
each one's sha256 (`docker/python/inputs.tsv`). `tools/build-sources-image.sh` builds the matching sources image. [The
image](#the-image-one-for-every-model) says what is inside.

## The dgxer command

`install.sh` also installs `dgxer`, which runs a model from a recipe, as the [Quickstart](#quickstart) shows. A recipe is
one TOML file that holds the model and checkpoint, the build, the weight preparation and the serve settings. The
built-in recipes are `qwen4-nvfp4` (the default when you give no `--recipe`), `qwen4-nvfp4-1m` (the same weights and server
binary with a context of 1,048,576 tokens instead of 262,144; use it only when you need more than 262,144 tokens, because
`qwen4-nvfp4` is the faster choice below that), `qwen4-fp4local`, `qwen38-fp4local`, `qwen38-nvfp4`, `muse-nvfp4` and `qwen4-bf16`
(experimental). Your own recipes go in `${XDG_CONFIG_HOME:-~/.config}/dgxer/recipes/` and can extend a built-in one with
`extends = "qwen4-nvfp4"` in the `[recipe]` table.

Before v1.11, `qwen4-nvfp4` was named `qwen4`, `qwen4-nvfp4-1m` was `qwen4-1m`, and `qwen38-fp4local` was `qwen38`. The old names
work everywhere, and mean the same recipes. The files that `dgxer` writes keep them, so that an update or a rollback finds
its servers. A file of your own with one of these names, old or new, comes first: that name then means your file.

`dgxer recipe list`, `show NAME --resolved --origin`, `diff A B` and `validate` read and check recipes; `--set
key=value` (a `[serve]` key) or `--set section.key=value` overrides one value for one command. Give the same
`--set prepare.out=DIR` to `doctor`, `prepare` and `start`, or put it in a recipe of your own. `build`, `prepare` and
`start` take `--dry-run`, which prints the commands and files and runs nothing.

`dgxer` has two backends. The container backend runs the servers and the preparation in the release image; it is the default
of a container install. The native backend runs them on the host; it is the default of a source install and in a source
checkout. `--backend native` or `--backend container` picks one for one command, and `backend` in a recipe's
`[container]` table for that recipe.

### The container backend

`prepare` runs `tools/prepare-weights.sh` in the image. `start` runs the model's server in a container with a read-only
root (a small `/tmp` in memory), no capabilities, no new privileges, and your own user and group. It first checks that the
image was built with the recipe's build settings, and the settings themselves with the image's server and the GPU hidden.
`build --backend container` runs `tools/build-image.sh`, in a source checkout. `--image REF` picks the image. The default is
the recipe's `container.image`, else the image of the container install, else `dgxer:<release>` (`dgxer:dev` for a
development build of `dgxer`). `dgxer` pulls an image only with `--pull`. `dgxer stop` and `dgxer status` handle these
containers like native servers; `docker logs` shows such a server's log.

`dgxer start` reports a server as ready when `/health` answers and the port belongs to the container. With a rootless
Docker, or one that remaps user ids, `dgxer` cannot see who holds the port and accepts any answer. If another program
took the port while the weights were loading, the server then exits after the ready message, and `dgxer status` says so.
Where Docker remaps user ids, the server may be unable to read the settings file of a recipe with an `api_key`, because
only its owner can. Use `api_key_file` there, with a file that the container's user can read, and delete the recipe's old
settings file (`<recipe>.serve.toml` in its weights folder) once.

### The native backend

`dgxer prepare` runs the preparation steps with the host's `python3` and the installed `dgx-weights-<model>`, and `dgxer
start` runs the installed `dgx-serve-cuda-<model>` with a config file written from the recipe's `[serve]` table. Without
`--detach`, the server runs in the foreground in place of `dgxer`. From a source checkout, `dgxer build` builds both
binaries into `target-<model>/`, and `prepare` and `start` run in that checkout use them.

### Reproducing a release binary

`dgxer build` makes its binaries independent of where you build. It maps the paths a binary would otherwise hold to
fixed names:
- the source tree → `/dgxer`;
- the target directory → `/dgxer/target`;
- Cargo's home → `/cargo`;
- rustup's home → `/rustup`.

It does this with rustc's `--remap-path-prefix` and, for C code that dependencies compile, gcc's `-ffile-prefix-map`.
The binaries then name no directory or user of your machine. Two checkouts at different paths build the same bytes.

To check a release's published `sha256` for a binary, build the same tag with the same toolchain:

| What | Version |
|---|---|
| Rust | 1.95.0, from `rust-toolchain.toml` |
| CUDA Toolkit | 13.0 (nvcc V13.0.88) |
| gcc | Ubuntu 13.3.0-6ubuntu2~24.04.2, the C compiler of Ubuntu 24.04. It compiles the C code of one dependency, and its version string is in the binary. |
| Dependencies | `Cargo.lock`, used with `--locked` |

```bash
git clone https://github.com/salient-data/dgxer && cd dgxer && git checkout <tag>
cargo build --release --locked -p dgx-cli --bin dgxer
target/release/dgxer build --recipe qwen4-nvfp4          # or --recipe qwen38-fp4local
sha256sum target-qwen4/release/dgx-serve-cuda target-qwen4/release/examples/weights
```

The build sets `RUSTFLAGS`, `CFLAGS` and `CXXFLAGS` itself, replacing any values in your environment. It refuses to run
while `CARGO_ENCODED_RUSTFLAGS` is set. Leave `DGX_KERNELS_GENCODE`, `DGX_KERNELS_DEFINES` and `DGX_KERNELS_LINEINFO`
unset: each changes the kernels.

`DGX_KERNELS_LINEINFO=1` adds the kernels' line tables, for a profiler's source view. nvcc writes its working directory
into them, so that build names its build directory and does not reproduce. `tools/build-image.sh` builds the image's
binaries with `dgxer build`, so they carry the same path maps.

## Manual steps with Docker

These steps do what [Step by step](#step-by-step) does, without the `dgxer` command: two scripts run the preparation and
the server in the release image. Use them when you want to see or change each command. They are the same configuration
as the built-in recipes, and they can share a prepared weights directory with `dgxer`: both write the same files,
`weights.env` included. A second preparation in that directory checks the files. It keeps the pack if the same
`dgx-weights` made it, or if the release lists the pack's sha256 (see
[The image](#the-image-one-for-every-model)). An installed release and an image of the same release hold the same
`dgx-weights`, if both were built with the [same tools](#reproducing-a-release-binary).

Run every step from the root of a dgxer source tree, in one shell. Do this once, for either Qwen model (Muse has
no manual steps with Docker: `dgxer` starts it):

1. Get the source at a release tag, for its scripts: `git clone --branch v1.13.1 https://github.com/salient-data/dgxer && cd
   dgxer`. Then get the image under the name `dgxer:v1.13.1`, one of two ways:
   - pull it: `docker pull ghcr.io/salient-data/dgxer:v1.13.1 && docker tag ghcr.io/salient-data/dgxer:v1.13.1 dgxer:v1.13.1`. Its
     [terms](#quickstart) apply;
   - build it with `tools/build-image.sh` (see [Build from source](#build-from-source)). A build outside a release tag is `dgxer:dev`, so use that
     name in the commands instead.
2. Make the API key: the line in step 1 of [Step by step](#step-by-step) that starts with `[ -f ~/.config/dgxer/api-key ]`.
3. Define `wait_dgxer`, which the serve steps below use. It returns 0 once `GET /health` answers 200. It returns 1, with
   a message, when the container has exited (after printing its last 20 log lines) or after about 30 minutes, so a
   script with `set -e` stops there.

```bash
wait_dgxer() {  # wait_dgxer CONTAINER [PORT]
  local end=$(( $(date +%s) + 1800 ))
  while [ "$(date +%s)" -lt "$end" ]; do
    curl -sf --max-time 5 "http://127.0.0.1:${2:-8100}/health" >/dev/null && { echo "the server is up"; return 0; }
    [ -n "$(docker ps -q -f "name=^$1\$")" ] || { docker logs --tail 20 "$1"; echo "the server exited" >&2; return 1; }
    sleep 5
  done
  echo "the server did not answer /health within 30 minutes" >&2; return 1
}
```

Then follow the section of one model. Afterwards, send the first request of [Step by step](#step-by-step). To use another port, add
`PORT=8101` before `tools/serve-engine.sh`, and give the port to `wait_dgxer` and to your clients. The script refuses to
start on a port that is in use.

Run one server at a time. Stop a server with `docker rm -f` and its container's name, also before you retry
a failed step: a running server holds up to about 100 GiB. When no such container exists, the command prints
`No such container` and still returns 0.

### Qwen3.8-Flash-Next

`W` holds the prepared weights; pick a disk with 206 GiB free.

```bash
W=/data/dgxer-weights
mkdir -p "$W"

# The checkpoint, at the revision dgxer serves by default (95.2 GiB, into the Hugging Face cache).
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local --revision 3c1a551a78413644741ed0057952b51e4d9df940

# Prepare the weights: verify the download, decode its CSF scales, repack the PLE table, write the packed file.
# Resumable: rerun the same command after an interruption. Logs go to $W/prepare/.
tools/prepare-weights.sh --image dgxer:v1.13.1 --out "$W"

# Serve on this machine only (127.0.0.1), port 8100, with the key required, in the container dgxer-qwen38.
set -a; . "$W/weights.env"; set +a
NAME=dgxer-qwen38 IMAGE=dgxer:v1.13.1 ENGINE=cuda MAXLEN=262144 BIND_HOST=127.0.0.1 EXTRA_ARGS=--pack-admission \
  DGX_LANE_CAP=off DGX_COPY=1 PASS_ENV="DGX_LANE_CAP DGX_PLE_ROWS DGX_COPY" \
  API_KEY_FILE="$HOME/.config/dgxer/api-key" tools/serve-engine.sh
wait_dgxer dgxer-qwen38
```

What the steps do:

- `tools/prepare-weights.sh` (with the default `--checkpoint fp4local`) runs four steps, each inside the image:
  1. **hub-verify** hashes the 34 Hub files against `tools/weights/fp4local-3c1a551a.manifest`.
     `--skip-hub-verify` skips the hashing and keeps the size check.
  2. **decode** runs `tools/csf_decode.py`. It decodes the checkpoint's CSF-compressed NVFP4 scales into standard
     E4M3 scales. It checks that each matrix re-encodes byte-identically, and checks every shard's sha256 as it is
     written.
  3. **ple** runs `tools/ple_repack_nvfp4.py`, which writes the 28.6 GiB PLE row table.
  4. **pack** runs `dgx-weights cold` on the GPU, which writes the 70.3 GiB `.dgxw` file the server boots from.

  The script mounts the checkpoint's directory from the Hugging Face cache into the container. It finds the cache from
  the host's environment (see [Prerequisites](#prerequisites), Hugging Face), so you pass no variable to the container
  yourself.

  At the end, the script writes `$W/weights.env`, plain `KEY=VALUE` lines, which is why the steps read it between
  `set -a` and `set +a`. It sets `MODEL_HOST`, `MODEL_REV`, `PACKED` and `DGX_PLE_ROWS` for `serve-engine.sh`. For this
  checkpoint `MODEL_HOST` is the decoded copy under `$W`, not the Hub cache, which is why the Hub checkpoint can be
  deleted after preparation.
- **Changing models in one shell** is safe. Every `weights.env` sets all of these variables, and `TOKENIZER`,
  `CHAT_TEMPLATE` and `DENSE_PRECISION` too. One that a checkpoint does not use is set empty, which clears the value
  from another model's file.
- `tools/serve-engine.sh` starts the container that `NAME` names (default `dgxer-engine`; here `dgxer-qwen38`) and
  returns. The first boot reads 75 GB. To follow it, run `docker logs -f dgxer-qwen38` in another terminal. Stop the
  server with `docker rm -f dgxer-qwen38`.
- The container uses the host's network, and `BIND_HOST` is the address the server listens on. `127.0.0.1` serves
  this machine only. To serve other machines, set `BIND_HOST=0.0.0.0` and keep the key: requests then cross your
  network as plain HTTP (see Prerequisites, Network).
- `serve-engine.sh` mounts the key file read-only into the container. By itself it does not pass the key as an argument or
  an environment variable. Do not put a key into `EXTRA_ARGS` or `PASS_ENV`: the script prints both, and Docker keeps
  them in the container's configuration. The server compares the key in constant time and never logs it, and its startup config
  line never prints it.
- Without `API_KEY_FILE`, the server needs no key. Do that only with `BIND_HOST=127.0.0.1`.
- `DGX_TURN_CACHE=0` turns the turn cache off and `DGX_COPY=0` turns copy drafts off. Add the variable to `PASS_ENV`.
- The variables before `tools/serve-engine.sh`: the header of `tools/serve-engine.sh` explains its own (`NAME`, `IMAGE`, `ENGINE`, `MAXLEN`,
  `BIND_HOST`, `EXTRA_ARGS`, `PASS_ENV`, `API_KEY_FILE`), and `SETTINGS.md` explains the server settings
  (`--pack-admission`, `DGX_LANE_CAP`, `DGX_COPY`, `DGX_PLE_ROWS`).

### Qwen3.8-Flash-Next from the NVFP4 checkpoint

Built on NVIDIA Cosmos: this credit is for the checkpoint `nvidia/Qwen3.8-Flash-Next-NVFP4`.

dgxer also serves `nvidia/Qwen3.8-Flash-Next-NVFP4` at revision `fc694b54fb0174e0913e6adf86691ef85a4ead47`. The
engine runs the same kernels on it: the routed experts are NVFP4, and the pack step turns the checkpoint's BF16
attention, GDN and shared-expert weights into the same 128x128-block FP8. Two parts differ: the MTP head's experts
are FP8, and the server reads the PLE rows from the checkpoint's own shards.

`tools/prepare-weights.sh --checkpoint nvfp4` prepares it. There is nothing to decode or repack, so the script
runs two steps: **hub-verify** (the 25 Hub files against `tools/weights/nvfp4-fc694b54.manifest`) and **pack**. The
pack needs the GPU and 90 GiB MemAvailable (see Prerequisites). Give it its own `--out` directory, with about 77 GiB
free: the script refuses a directory that holds the other checkpoint's files. Only one server fits in memory, so stop
a running FP4-Local server first (`docker rm -f dgxer-qwen38`). The image, the API key and `wait_dgxer` are the ones
from the start of [Manual steps with Docker](#manual-steps-with-docker).

```bash
WN=/data/dgxer-weights-nvfp4
mkdir -p "$WN"

# The checkpoint (123.6 GiB, into the Hugging Face cache). Keep it after packing: the server reads its PLE rows
#    from the shards. It must be the cache copy, not an `hf download --local-dir` copy.
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54fb0174e0913e6adf86691ef85a4ead47

# Verify the download and write the packed file (71.4 GiB). The packed file records revision fc694b54, and the
#    server refuses it with any other checkpoint. Resumable.
tools/prepare-weights.sh --checkpoint nvfp4 --image dgxer:v1.13.1 --out "$WN"

# Serve, with this weights.env, then wait until GET /health answers 200. weights.env sets MODEL_HOST to the checkpoint's
#    directory in the Hugging Face cache. It also sets DGX_PLE_ROWS empty. The server reads this checkpoint's PLE rows
#    from the shards and ignores DGX_PLE_ROWS; the empty value clears a rows path that an FP4-Local weights.env sourced
#    earlier may have left in the shell.
set -a; . "$WN/weights.env"; set +a
NAME=dgxer-qwen38 IMAGE=dgxer:v1.13.1 ENGINE=cuda MAXLEN=262144 BIND_HOST=127.0.0.1 EXTRA_ARGS=--pack-admission \
  DGX_LANE_CAP=off DGX_COPY=1 PASS_ENV="DGX_LANE_CAP DGX_COPY" \
  API_KEY_FILE="$HOME/.config/dgxer/api-key" tools/serve-engine.sh
wait_dgxer dgxer-qwen38
```

Stop it with `docker rm -f dgxer-qwen38`.

### Qwen4-35B-A3B

dgxer serves Qwen4-35B-A3B from `nvidia/Qwen4-35B-A3B-NVFP4` at revision `00b1f612ea8c24739c2fc38d010d92ce54349e22`.
That one checkpoint holds everything the server reads: the weights, the tokenizer files and the chat template
(`tokenizer-compat/chat_template.jinja`). Give each model its own `--out` directory; this one needs 26 GiB free. The
image, the API key and `wait_dgxer` are the ones from the start of
[Manual steps with Docker](#manual-steps-with-docker).

```bash
W4=/data/dgxer-weights-qwen4
mkdir -p "$W4"

# The checkpoint (43.7 GiB, into the Hugging Face cache). Keep it after packing: the server reads its PLE rows
# and the chat template from it. It must be the cache copy, not an `hf download --local-dir` copy.
hf download nvidia/Qwen4-35B-A3B-NVFP4 --revision 00b1f612ea8c24739c2fc38d010d92ce54349e22

# Prepare the weights: verify the download, convert the tokenizer, write the packed file (22.6 GB). Resumable:
# rerun the same command after an interruption.
tools/prepare-weights.sh --checkpoint qwen4 --image dgxer:v1.13.1 --out "$W4"

# Serve on this machine only (127.0.0.1), port 8100, with the key required, in the container dgxer-qwen4.
# weights.env also sets TOKENIZER and CHAT_TEMPLATE, which serve-engine.sh mounts read-only, and the server's
# model name follows from MODEL_REV: qwen4-35b-nvidia.
set -a; . "$W4/weights.env"; set +a
NAME=dgxer-qwen4 IMAGE=dgxer:v1.13.1 ENGINE=cuda MAXLEN=262144 BIND_HOST=127.0.0.1 \
  API_KEY_FILE="$HOME/.config/dgxer/api-key" tools/serve-engine.sh
wait_dgxer dgxer-qwen4
```

The first boot reads the 22.6 GB packed file. While it serves, the server holds about 44 GiB of memory. Stop it with
`docker rm -f dgxer-qwen4`.

Qwen4 needs none of the Qwen3.8 steps' tuning variables: `--pack-admission`, `DGX_COPY=1` and `DGX_LANE_CAP=off` are
the built-in defaults on both Qwen models (`SETTINGS.md`), and Qwen4 reads its PLE rows from the checkpoint, so it needs no
`DGX_PLE_ROWS`.

What `tools/prepare-weights.sh --checkpoint qwen4` does, inside the image like the Qwen3.8 steps:

1. **hub-verify** hashes the 27 Hub files against `tools/weights/qwen4-nvfp4-00b1f612.manifest`.
2. **tokenizer** runs `tools/qwen4_tokenizer.py` (standard-library Python), without the GPU or the network. It
   reads the checkpoint's `tiktoken.model`, `tokenizer_config.json` and the pre-tokenize pattern in
   `tokenization_qwen4.py` as data: it imports and runs nothing from the checkpoint. It writes
   `$W4/tokenizer/tokenizer.json`, and the step checks both outputs' sha256 against the manifest.
3. **pack** runs `dgx-weights cold` on the GPU and writes `$W4/packed/qwen4-35b-nvidia-00b1f612.dgxw`. The packed
   file records revision 00b1f612, and the server refuses it with any other checkpoint.

**BF16 dense weights (experimental).** FP8 is the default and the tested configuration. To keep the checkpoint's
BF16 weights outside the routed experts in BF16 instead, prepare a second weights directory, with 29 GiB free. It needs
no other download than `qwen4-nvfp4`.
- With the `dgxer` command, use the recipe `qwen4-bf16` with `doctor`, `prepare` and `start`, as in [Step by step](#step-by-step). It writes to
  `/data/dgxer-weights-qwen4-bf16`, or to the folder of that name in `~/.local/share`, as the other recipes do.
- With Docker, prepare with `--dense bf16`, then run the serve step above with `. /data/dgxer-weights-qwen4-bf16/weights.env`:
  `tools/prepare-weights.sh --checkpoint qwen4 --dense bf16 --image dgxer:v1.13.1 --out /data/dgxer-weights-qwen4-bf16`.

Its packed file, `qwen4-35b-nvidia-00b1f612-bf16.dgxw`, is about 25.8 GB instead of 22.6 GB, and serving it uses
correspondingly more memory. Its weights.env sets `DENSE_PRECISION=bf16`, which `tools/serve-engine.sh` passes to the
server as `--qwen4-dense-precision bf16`. The server refuses a BF16 pack served as FP8, and an FP8 pack served as
BF16. This option may change or be removed in a later release.

### Qwen4-35B-A3B from the FP4-Local checkpoint

dgxer also serves Qwen4-35B-A3B from `nvidia/Qwen4-35B-A3B-FP4-Local` at revision
`fffdb878884da620f04712f9f7c787ef8c5cd546`, with the same server binary and settings. Its n-gram (PLE) table is 4-bit, so
preparation writes a row table beside the packed file, and the server reads the PLE rows from there. Give it its own
`--out` directory, with 38 GiB free. The image, the API key and `wait_dgxer` are the ones from the start of
[Manual steps with Docker](#manual-steps-with-docker).

```bash
WF=/data/dgxer-weights-qwen4-fp4local
mkdir -p "$WF"

# The checkpoint (32.0 GiB, into the Hugging Face cache). Keep it after packing: the server reads the checkpoint's
# configuration and the chat template from it. It must be the cache copy, not an `hf download --local-dir` copy.
hf download nvidia/Qwen4-35B-A3B-FP4-Local --revision fffdb878884da620f04712f9f7c787ef8c5cd546

# Prepare the weights: verify the download, write the PLE row table (11.9 GiB), convert the tokenizer, write the packed
# file. Resumable: rerun the same command after an interruption.
tools/prepare-weights.sh --checkpoint qwen4-fp4local --image dgxer:v1.13.1 --out "$WF"

# Serve as for the NVFP4 checkpoint, with DGX_PLE_ROWS from weights.env passed to the server.
set -a; . "$WF/weights.env"; set +a
NAME=dgxer-qwen4 IMAGE=dgxer:v1.13.1 ENGINE=cuda MAXLEN=262144 BIND_HOST=127.0.0.1 PASS_ENV=DGX_PLE_ROWS \
  API_KEY_FILE="$HOME/.config/dgxer/api-key" tools/serve-engine.sh
wait_dgxer dgxer-qwen4
```

Stop it with `docker rm -f dgxer-qwen4`.

## Clients

The server listens on `127.0.0.1`, so only this machine can connect. To let other machines connect, set
`host = "0.0.0.0"` in your recipe's `[serve]` table (`BIND_HOST=0.0.0.0` in the manual steps) and keep the API key.
Requests then cross your network as plain HTTP (see [Prerequisites](#prerequisites), Network).

- **OpenAI SDKs and tools:** base URL `http://<host>:8100/v1`, API key = the key file's contents, model
  `qwen3.8-flash-next`, `qwen4-35b-nvidia` or `muse-glimmer-1.5-30b`: the server's `--model` name, which `GET
  /v1/models` lists. They send the key as `Authorization: Bearer <key>`.
- **Anthropic clients** send it as `x-api-key: <key>`. Either header works on every route.
- **Claude Code**, on the client machine, after copying the key there over a secure channel:

  ```bash
  export ANTHROPIC_BASE_URL=http://<host>:8100
  export ANTHROPIC_API_KEY="$(cat ~/.config/dgxer/api-key)"
  export CLAUDE_CODE_AUTO_COMPACT_WINDOW=190000
  claude
  ```

  The last setting makes Claude Code sum up a long session before the server's context is full. Claude Code does not ask a
  server for its context, and takes 1,000,000 tokens for a model that it does not know. 190000 fits a context of 262,144 tokens
  (tested with Claude Code 2.1.358);
  `dgxer connect claude` prints the value for your server. Without it, a long session can end with "Prompt is too long".

  With Muse, Claude Code sends all tools of your MCP servers in full with every request. Many tools make the prompt longer.

- **Codex** uses `/v1/responses`. Put this in `~/.codex/config.toml` on the client machine, with the model name that
  `GET /v1/models` lists, and set `DGXER_KEY` to the key before you start `codex`:

  ```toml
  model = "qwen4-35b-nvidia"
  model_provider = "dgxer"

  [model_providers.dgxer]
  name = "dgxer"
  base_url = "http://<host>:8100/v1"
  env_key = "DGXER_KEY"
  wire_api = "responses"
  ```

- **OpenCode:** add a provider with `"npm": "@ai-sdk/openai-compatible"` to `opencode.json`. Its `options` are the `baseURL`
  `http://<host>:8100/v1` and the key as `apiKey`, and its `models` holds the model name that `GET /v1/models` lists.
- **Model names, every model.** One server serves one model, and it answers a request whatever model name the
  request gives. `/v1/chat/completions` and `/v1/completions` report the server's `--model` name in the response;
  `/v1/messages` and `/v1/responses` echo the name the request sent. So Claude Code, which asks for Claude model
  names, gets the model that the server runs, under the name it asked for.
  The echo is compatibility behaviour only: the model that answers is always the one the server serves (`GET
  /v1/models` and the startup line name it), never the model the request named. When you show dgxer's output to
  other people, name the served model, and do not present the output as coming from the model or vendor the request
  named.

## API

All routes share port 8100 and one model, with up to 8 requests decoding at once (`LANES`, default 8).

| Route | API | Notes |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions | Streaming, tools (each model's own markup parsed into `tool_calls`), `response_format` JSON schema, `reasoning_effort`, logprobs, `min_p`, `min_tokens`, `parallel_tool_calls: false`, cached-token usage |
| `POST /v1/completions` | OpenAI Completions | Streaming, logprobs |
| `POST /v1/responses` | OpenAI Responses, **stateless** | The whole conversation in `input`. `previous_response_id`, `store: true`, `background`, `conversation` and stored prompts are refused. |
| `POST /v1/messages` | Anthropic Messages | Streaming, `tool_use` / `tool_result`, thinking blocks (placeholder signature), `output_config.format` JSON schema. No assistant prefill. Server tools are dropped. |
| `POST /v1/messages/count_tokens` | Anthropic | Counts the prompt that `/v1/messages` would build. That route joins a message's content blocks with a blank line, so the count can be a token above `/tokenize` for the same content. |
| `GET /v1/models` | OpenAI | |
| `POST /tokenize`, `POST /detokenize` | token ids | |
| `GET /metrics` | Prometheus | Includes `vllm:prefix_cache_queries_total` and `vllm:prefix_cache_hits_total`: the prompt tokens of the finished requests and how many of them came from the prefix cache, `dgx_worker_resets_total`, `dgx_lane_errors_total{kind="nonfinite"\|"catchup"}` (`catchup` is reserved and stays 0 today), `dgx_nonfinite_cache_rejects_total` and `dgx_prompt_snap_skipped_total{reason="rejected"\|"check_busy"}` (see Device errors below) |
| `GET /health` | | **No key needed.** 200 once the engine has warmed up, else 503. After a worker reset it is still 200, with the body `degraded: worker reset at <time>, <reason>`. While a request waits for KV cache pages, the body has a line `waiting for KV pages: req N, S s`. An empty body means neither. The header `x-dgxer-kernels` names the longest context the loaded kernels serve. |

- **Video and audio are not read.** In a message (system, developer, user or assistant) a video or audio part gets
  HTTP 400 naming the part, on `/v1/chat/completions` (and `/tokenize`), `/v1/messages` (and `count_tokens`) and
  `/v1/responses`. In a tool result (a `tool` message, a `tool_result` block, a `function_call_output` item) it is
  replaced by a short note saying it was omitted, so the conversation keeps working, and the server log gets a line
  with the kind and the count.
- **Pictures.** Without `--vision` (the default), a picture is replaced by a short note saying it was omitted. With
  `--vision`, the model reads the pictures of user messages and tool results: PNG, JPEG, GIF or WebP, sent as `data:`
  URIs (a remote URL or a stored file there gets HTTP 400). Of an animated GIF or WebP it reads the first frame. A
  picture in a system or developer message, or in a chat assistant message, is still replaced by the note. With or
  without `--vision`, a picture gets HTTP 400 in a `/v1/messages` system block or assistant message and in a
  `/v1/responses` assistant message.
- **Files and documents** in user messages and tool results are replaced by a short note saying they were omitted.
- **A conversation that began on a hosted API** can go on here. The calls and results of tools that ran there (blocks whose type ends in
  `_tool_use` or `_tool_result` on `/v1/messages`, such as `server_tool_use`; items whose type ends in `_call` or `_call_output` on
  `/v1/responses`, such as `web_search_call`) are replaced by a short note. The model does not see what they held.
- **Authentication.** With a key configured, every route but `/health` needs it. A missing or wrong key gets HTTP
  401, with the Anthropic error envelope under `/v1/messages`.
- **Tools.** A malformed function tool (a `"function"` tool with no `function` object or no name), tool-call
  `arguments` that are not a JSON object, or a `/v1/messages` `tool_use` input that is not an object gets HTTP
  400 naming the index (for example `tools[2].function`). A tool of another type is not run by this server: on
  `/v1/messages` (Anthropic server or client tools such as `web_search_*` or `text_editor_*`), on `/v1/responses`
  (`web_search`, a `namespace` that is no MCP server's, and the like), and on `/v1/chat/completions`
  with Qwen3.8 (OpenAI `custom` and the like), it is left out of the prompt, the request proceeds, and the
  server log gets a `warning: left out of the prompt` line naming it. On `/v1/chat/completions` with Qwen4, the
  official Qwen4 encoder's rule applies instead: a tool of type X (not `function`) with a `function` object gets
  HTTP 400 (`type must be "function"`); a tool of type X without one is wrapped as a function tool and offered
  to the model.
- **Namespaces on `/v1/responses`.** Codex sends the tools of an MCP server as one `namespace` tool. The model gets each function in it under
  a joined name, for example `mcp__jira__search`. Its call goes back with the function's own `name` and its `namespace`.
  This holds for namespaces whose name starts with `mcp__`. Others, such as Codex's own groups, are left out of the prompt, and the
  server log names them.
  Two functions that would get the same joined name get HTTP 400, and the message names both.
  Tools in a namespace that are no functions are left out, and `defer_loading` has no effect there.
- **A tool call that is cut short.** When the token limit or a stop string ends an answer inside a call's arguments, the reply
  holds the call without the parameter that was cut, and its arguments are open JSON: the closing brace is missing.
  Without a stream, `/v1/messages` leaves the call out. A client may send such a call
  back in the conversation: the model then reads its text as unfinished. The reason for the end is not `tool_calls` or
  `tool_use`:
  - the token limit: `length` on `/v1/chat/completions`, `max_tokens` on `/v1/messages`, and status `incomplete` on `/v1/responses`,
    for the response and for the call. When the request asked for more tokens than the context had room for, `/v1/messages`
    says `model_context_window_exceeded`;
  - a stop string: `stop` on `/v1/chat/completions` and `stop_sequence` on `/v1/messages`.

  Do not run the last call of such an answer. A call that is cut inside its name is not returned.
- **Text around a tool call.** The reply holds the text before the first call, and the calls. Text that the model writes after a
  call is not returned. A call that the model writes while it thinks counts too; when the model then closes the thinking part
  and answers, the reply holds that answer beside the call.
- **Numbers in tool arguments.** A number keeps the value and the type that the model wrote: `1.0` stays a decimal number, and
  a whole number keeps every digit, also in a field of type `number`. In a parameter that also allows text, a number arrives as
  text with Muse Glimmer: `7` for "integer or string" arrives as `"7"`. With the Qwen models it arrives as a number, and so
  does `007`, as 7.
- **Text that may be `null`.** Write `"type": ["string", "null"]` as in JSON Schema, or `"nullable": true` as in OpenAPI. If the
  model writes `null`, the program gets `null`. When the word `"null"` stands in the parameter's list of allowed values, the
  program gets the entry of that list, and the first one if the list holds both.
- **Tool calls need tools.** In a request without tools, the markup of a tool call is text like any other.
- **Stop strings apply to the answer.** A stop string that the model writes while it thinks does not end the reply. The blank
  line that follows the thinking does not end it either: a stop string of blanks or line breaks counts from the answer's first
  character. On `/v1/completions`, which returns raw text, a stop string counts from the first token.
- **A reply that ends inside the thinking part** (by the token limit, for example) has its reasoning and no answer: `content`
  is `null` on `/v1/chat/completions`. The reason for the end is the same as for any other reply.
- **Constrained answers follow the thinking.** With thinking on, a JSON schema, regex, choice or grammar applies to the answer
  and not to the thinking before it. The thinking ends when 512 tokens of `max_tokens` are left, so that the answer still
  comes; with `max_tokens` of 512 or less there is no thinking. The whole request, thinking included, decodes one token
  a round.
- **Blank space in constrained JSON** is limited to 130 characters in a row, so that a reply cannot fill up with line breaks.
- **Chat logprobs.** A streamed and a non-streamed chat response carry the same entries: one for each token whose
  text is returned, whole or in part (a token that a stop string cuts keeps its entry; a token the stop string removes
  entirely has none), and one for the end-of-turn token. On the Qwen models, with `include_reasoning: false`, no token
  sampled while the model reasons has an entry, nor does the `</think>` token, so the hidden text is nowhere in the
  response. The exception is `return_token_ids: true`: it returns the ids of all tokens, those of the hidden reasoning
  included. This is not promised for Muse Glimmer.
- **Refused rather than ignored (HTTP 400),** on `/v1/chat/completions` and `/v1/completions`: `n` other than 1, `best_of`
  other than 1, a non-empty `logit_bias`, `echo: true`, and `presence_penalty`, `frequency_penalty` or `repetition_penalty`
  away from neutral. `/v1/completions` also refuses `prompt_logprobs`; `/v1/chat/completions` ignores it.
- **Structured output is applied or refused (HTTP 400),** on the same two routes. `structured_outputs` takes `json`, `json_object`, `regex`,
  `choice` or `grammar`; `guided_json`, `guided_regex`, `guided_choice` and `guided_grammar` work too; `response_format`
  takes `text`, `json_object` or `json_schema`. A field with a wrong type or an unknown name in `structured_outputs` is refused, and the
  message names it. A `response_format` may hold its `schema` directly, without the `json_schema` object around it.
- **Sampling fields of the other two routes.** `/v1/messages` reads `max_tokens`, `temperature`, `top_p`, `top_k` and
  `stop_sequences`. `/v1/responses` reads `max_output_tokens`, `temperature` and `top_p`. Both ignore every other sampling
  field, for example `seed`, `min_tokens` or `logit_bias`, without an error.
- **Integer parameters are validated as sent (HTTP 400).** `max_tokens` and `max_completion_tokens` must be at
  least 1 (0 is refused), `top_logprobs` and an integer `logprobs` 0 to 20, `top_k` -1 or more (up to 2147483647),
  `seed` 0 or more, `stop_token_ids` a list of non-negative integers below 2^32. A negative, fractional, string or
  out-of-range value is refused with a message naming the field and the value, not treated as omitted. The same holds
  for `temperature` (a number of at least 0), `top_p` and `min_p` (numbers from 0 to 1) on every route that reads them. A JSON
  `null` means absent, and `max_completion_tokens: null` does not hide `max_tokens`.
- **Logprobs.** A reported logprob is the raw target log-probability (logit minus log-sum-exp), also for a token
  outside the row's 20 listed alternatives. A logprob that is not finite is reported as `-9999.0`, never `null`.
- **Token-id prompts.** A `/v1/completions` prompt given as token ids gets HTTP 400 if any id is at or above the
  tokenizer's vocabulary size.
- **Request limits.** Two independent limits apply, checked in this order:
  - **Body size.** A request body above 64 MiB gets HTTP 413, with a JSON error naming the limit
    (`DGX_MAX_BODY_BYTES` changes it), under `/v1/messages` in the Anthropic error envelope.
  - **Context.** A body within that size, but whose prompt plus `max_tokens` exceeds the usable context (below),
    gets HTTP 400 on `/v1/chat/completions` and `/v1/completions`. On `/v1/messages` and `/v1/responses` the answer gets the
    tokens that are left, and only a prompt that is too long gets HTTP 400, on `/v1/responses` with the error code
    `context_length_exceeded`. A request that passes runs to its `max_tokens` unless it stops earlier or
    the space for its tokens runs out (`KV pages exhausted`, see below).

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

  A grammar that passes these checks can still prove too complex while the answer is generated. Then the request gets
  HTTP 400 with the reason, or an error event if it is already streaming.

  At most 2 grammars compile at a time; other requests wait in arrival order. The compile queue waits up to
  `DGX_QUEUE_TIMEOUT_S`, or 30 s when that is off; past it the request gets 503 with `Retry-After`. A request that
  compiles then waits for a lane (engine admission) as usual. A grammar that crashes the compiler gets HTTP 500
  "structured output: grammar compiler failed", and the server keeps running.
- **Context and sampling.** The usable context is `--max-model-len` (default 262,144) less a margin for the decoding
  rounds in flight: 262,080 tokens with copy drafts on (`DGX_COPY=1`) and 262,112 with them off, or with Muse Glimmer.
  `GET /v1/models` reports it as `max_model_len`, and the startup log prints it. The checkpoint's sampling defaults
  apply (temperature 1.0, top_p 0.95, top_k 20, or 64 with Muse Glimmer). Qwen3.8: reasoning efforts map onto the chat
  template's `low`, `medium` and `xhigh`. Qwen4: `off`, `low`, `high` and `xhigh` as they are, and `none` -> `off`,
  `minimal` -> `low`, `medium` -> `high`, `max` -> `xhigh` (SETTINGS.md, "Qwen4 reasoning effort names"). Muse Glimmer:
  `low`, `medium`, `high` and `xhigh` as they are, `none` and `minimal` -> `low`, `max` -> `xhigh`; it cannot answer
  without thinking (SETTINGS.md, "Muse Glimmer reasoning effort names"). On every model any other effort value gets HTTP
  400 naming the accepted ones; none is run at a default instead. On `/v1/messages`,
  `"thinking": {"type": "disabled"}` wins over an effort in the same request, which is then ignored; Muse Glimmer
  then thinks at `low`.

- **Device errors.** A device error no longer ends the server.
  - **One request.** If the GPU flags a single request's lane (a NaN or infinity in the model's output), only
    that request fails: HTTP 500 for a non-streaming request, an error event for a
    streaming one, with the message `non-finite value in the model's output (request <id>); the request was
    stopped`. Its KV pages are freed and nothing of it is cached. Every other request carries on, and the log
    names the request id. `dgx_lane_errors_total` counts these.
  - **No lane to blame.** The GPU's round-error bits (more rows than the captured graph covers) guard invariants
    of how rounds are built and are not expected in service; the server handles them anyway. It fails every
    request that is decoding or prefilling, resets its worker state
    (lanes, queued rounds, the prefix cache) and keeps serving; requests still waiting for a lane stay queued, except
    those with pictures, which fail too.
    `dgx_worker_resets_total` counts these. `/health` stays 200 but its body says
    `degraded: worker reset at <time>, <reason>` (UTC) until `DGX_HEALTH_CLEAN_ROUNDS` rounds (default 100) have
    finished with no device error, then returns to an empty 200.
  - **Nothing non-finite is cached.** Before the prefix cache takes a finished turn (or, with `DGX_PROMPT_SNAP=1`,
    a prompt end), one GPU kernel scans the KV rows and the snapshots that the cache would take for NaN or infinity. The scan runs alongside the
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
  - **72** when the engine stopped on any other error. Open requests get an error first. A supervisor should restart the
    server.
  - Otherwise it runs until a signal stops it.

  With `dgxer start --foreground`, as in the unit of `dgxer service`, a server in a container that Docker stopped, for example
  in an upgrade of Docker, ends with **1** and not with 143. The unit then starts it again.

The full contract is in the module comments of `crates/server/src/api.rs`, `anthropic.rs` and `responses.rs`.

## Known limits

- **One box, one GPU, a model per server.** Each model has its own server binary (`dgx-serve-cuda-<model>` when
  installed, `/opt/dgxer/<model>/dgx-serve-cuda` in the image), and one server runs at a time.
  - **Qwen3.8-Flash-Next:** `nvidia/Qwen3.8-Flash-Next-FP4-Local` at revision `3c1a551a` or `b9ce18a6` (recipe
    `qwen38-fp4local`), and `nvidia/Qwen3.8-Flash-Next-NVFP4` at `fc694b54` (recipe `qwen38-nvfp4`).
  - **Qwen4-35B-A3B:** `nvidia/Qwen4-35B-A3B-NVFP4` at revision `00b1f612`, or `8e5a3e90` under its earlier name
    `nvidia/Qwen4-35B-NVFP4` (recipe `qwen4-nvfp4`), and `nvidia/Qwen4-35B-A3B-FP4-Local` at `fffdb878` (recipe
    `qwen4-fp4local`). Both need the `tokenizer.json` that `tools/qwen4_tokenizer.py` writes, which preparation runs.
  - **Muse Glimmer 1.5 30B:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` at revision `10be8b0a`, together with its drafter
    `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` at `29586efd` (recipe `muse-nvfp4`). `dgxer` starts it only with the drafter.
  - The packed file records the revision it was made from, and the server refuses it with a checkpoint of any other.

  The binaries run on GB10 (sm_121a) only.
- **Concurrent sequences share one KV page pool** of 1,000,000 tokens (1,200,000 with `qwen4-nvfp4-1m`). A request that does not fit waits,
  and for up to 60 seconds later requests that fit may go ahead of it. It cannot take pages that are reserved for a
  running answer. Several long answers together can still need more pages than the pool has: then an answer can end with
  an error that says `KV pages exhausted`. The setting `reserve_max_new` can rule that out (see [`SETTINGS.md`](SETTINGS.md)).
  The prefix cache uses the same pool. A request that starts can push out the
  prompts that were used least recently; a request that waits pushes out nothing.
- **One long prompt at a time.** While the server reads a long prompt, a new request waits for its first token until that
  prompt is read. With `qwen4-nvfp4-1m` and a prompt near 1,048,576 tokens that can take several minutes. Close the long
  request to stop it. The pool of `qwen4-nvfp4-1m` holds one such prompt at a time: it has 18,750 pages of 64 tokens, and the
  prompt takes up to 16,384 of them. Other requests share what is left. With `qwen4-nvfp4-1m`, running answers can stop for a
  moment while a very long prompt is read, now and then for more than half a second.
- **Large pictures take time.** One picture alone, until the first token of the answer: a Full HD screenshot (1920 x 1080) takes
  about 1 second, a 4K screenshot (3840 x 2160) about 5 seconds with Qwen4 and 6 seconds with Qwen3.8, and a picture at the size
  limit of 16,777,216 pixels 17 to 19 seconds. Pictures are read one at a time. A request with small pictures, up to one Full HD
  screenshot, goes before older requests with large ones, but it waits for the picture that is being read. After a limited number
  of small ones the oldest large one has its turn. Screenshots above Full HD count as large and keep their place in line. While
  other answers run, a large picture can take up to about five times as long as alone. Those answers go on meanwhile, but more
  slowly; `vision_steps_per_round` shifts the balance (default 2 with Qwen4, 1 with the other models). Several large pictures are read one after the other, so beside running
  answers the last one can wait for minutes; a higher `vision_steps_per_round` shortens that. With Qwen3.8 running answers can
  pause for some seconds while a very long prompt or a picture at the size limit is read. Send a smaller picture, or set a lower
  `vision_max_image_pixels`: a larger picture is then made smaller first. The times are those of the Qwen models. Muse
  Glimmer sees a picture at 4,096 tokens at most: 1,792 x 1,792 pixels, or the same area in another shape. A larger one
  is made smaller first, so small text in a 4K screenshot can get lost: send the part that matters. A picture so long
  and narrow that it would still take more tokens gets HTTP 400.
- **Sessions in the prefix cache.** The prefix cache keeps states of 16 points by default (`snapshots`), 32 with Muse
  Glimmer, and up to two for each session. Up to 8 sessions that run at the same time normally keep their place: a
  follow-up reads only what came after the last full 2,048 tokens of its session's previous prompt. Two cases take
  longer. When a session has ended and a new one starts with the same beginning, such as a system prompt, the first
  session's next turn can read its own part again; this happens once for each new common beginning. With more than 8
  sessions, those that have ended included, a follow-up can read part of its prompt again: the cache may keep a shared beginning
  and drop one session's own last part, also when only 8 of them run. A common beginning can also lose its place: with
  about 7 or more other long sessions in the cache, most often when new sessions run one after another, each after the end
  of the one before. This concerns prompts that go on past the next full 2,048 tokens behind the common beginning. Then
  each new session reads it again. Numbers that are computed again can round differently, so greedy output can differ at a
  near-tie.
- **A tag in an old answer.** An assistant message that you send back without a reasoning field can still hold one live
  `</think>`: its first one is read as the end of its reasoning. Every other special spelling in a conversation's history is text.
- **Greedy output can differ with batch composition.** Requests share verify rounds, so at a near-tie between two
  tokens, what else is running can decide the pick. Batch equality is tested only at a fixed draft depth.
- **The default decode path is not run-to-run deterministic for some prompts.** The same greedy request, sent
  twice to the same build, can differ after some tokens. The server has no setting that makes it reproducible:
  the row-identity mode used in dgxer's own release checks exists only in its development tools, for one sequence.
- **A `seed` does not make a sampled answer repeatable.** What else is running, and small differences between runs, can
  change it.
- **Constrained requests verify one token per round**, without drafts, so they are slower: JSON schema, grammar, `min_tokens`,
  a forced tool call, and a thinking budget more than 256 tokens below `max_tokens`. Muse Glimmer is clearly slower there
  than in free text.
- **An answer format and tools in one request.** A JSON schema, `json_object`, a regex, a choice list or a Lark grammar applies
  from the start of the answer. So the model cannot call a tool in such a request, and it may invent an answer that fits the
  format, with status 200. Send the tools without a format, and ask for the format in a request of its own when the tools are done.
  Codex with `--output-schema` sends its schema together with its tools, so this limit applies: leave the option out.
- **Lists of allowed values in tool calls.** With automatic tool choice the model sees such a list, and dgxer does not enforce
  it: check the value in your program. A forced tool call holds only values from the list, also when the list comes from a
  class (`$ref`, as pydantic writes an `Enum`) or allows `null`. The next point names the exceptions.
- **What a forced call does not enforce.** A few schemas leave a parameter as free text, so a value outside the schema can
  come: a parameter that is itself a class (a plain `$ref` to an object), a list behind 64 or more references and options in
  a row (beside a type other than text, the request can get HTTP 400 instead), a list inside `anyOf` or `oneOf` beside the
  schema `false`, and a list with a very large whole number: one that 64 bits do not hold, or one from 2^53 on that is written
  with a point or an exponent, such as `1e16`. In the last two cases a listed text such as `"007"` can also arrive as a number.
  Rules about a text, such as `pattern`, `minLength` and `format`, are not enforced either, nor is every rule that stands
  beside a list of values. Let each `$ref` point into the schema's `$defs` or `definitions`: a reference by `$id` is not
  followed, and one to another parameter, such as `#/properties/a`, can get HTTP 400 or leave free text. Check these values
  in your program.
- **Listed texts beside other kinds of values in a forced call.** Some parameters allow listed texts beside numbers, objects or arrays,
  with a class (`$ref`) among them, such as Pydantic's `Color | int` or `Color | list[int]`. Such a request can get HTTP 400, and the
  message names the parameter. Where it is taken, as with `Item | Literal["auto"]`, the list may not be enforced: then any text can
  come. Check the value in your program.
- **Parameters that do not stand in `properties`.** A forced call has the parameters that stand in `properties` at the top of
  the function's schema, and no others. When a function has its parameters only behind a `$ref`, in `allOf`, `anyOf` or `oneOf`,
  or under any name (`additionalProperties`, `patternProperties`), a forced call comes without parameters, and the server's log
  names the function. Write the parameters in `properties` at the top, or leave the choice of the tool to the model. What stands
  beside `properties`, such as a `oneOf` that asks for one of two parameters, is not enforced.
- **`strict` in a tool definition has no effect.** With automatic tool choice no call is held to its schema.
- **Known issues** are in the [issue list](https://github.com/salient-data/dgxer/issues) of this repository.
- **Call markup in a list of allowed values.** A forced call is refused with HTTP 400 when one of the listed texts holds the
  model's own call markup in such a way that the value would reach your program changed. The message names the text.
  Version 1.13 took such a request, also when the model then wrote another of the texts.
  So is a request with more than 20,000 listed texts that hold `<` or `&`.
- **Very large lists in a forced call.** The lists and class definitions of all tools may come to 1 MiB, counted once for each
  parameter that uses them. Beyond that the request gets HTTP 400.
- **Options and references inside one another.** They let a short schema stand for very many values. The server limits the work
  for the tools of one request. A forced call beyond the limit gets HTTP 400. Reading a call that the model made without being
  forced has a limit of its own. Beyond that one the call arrives all the same, and its values get their types as in version 1.13,
  without a look at the listed values. The server's log then names the tool.
- **`min_tokens` with a tool call.** The reply cannot end before `min_tokens`. After a forced call the model must then write more
  calls until the count is reached. With Muse, `parallel_tool_calls: false` ends the reply after its one call all the same.
  Leave `min_tokens` out of such requests.
- **`tool_choice: "none"` with tools in the request.** If the model writes a call all the same, the call is removed from the
  reply, and `content` can be `null`.
- **Usable context.** 262,080 tokens with copy drafts on and 262,112 with them off, or with Muse Glimmer, at the default
  `--max-model-len 262144`; 1,048,512 and 1,048,544 with `qwen4-nvfp4-1m`. The server keeps the rest for the decoding rounds in flight. A prompt that fills the
  usable context is refused as `prompt is too long: N tokens > M maximum`.

## The image: one for every model

The published image and the one `tools/build-image.sh` builds hold the same files. They start from NVIDIA's CUDA base image
for Ubuntu 24.04, which stays unchanged, and add one directory, `/opt/dgxer/`:
- `<model>/` holds each model's three binaries, and `bin/dgxer` the command;
- `tools/` holds the preparation scripts, and `python/` the Python and NumPy they run on;
- `host/` holds what the host needs to use the image: the command, the preparation script, the recipes and the installer;
- `pins.tsv` lists the sha256 of every binary, and `packages.tsv` the version of every package;
- `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` and `licenses/` hold the terms, and `SOURCES` says where each part's source
  code is.

The image holds no model weights, no tokenizer files, no compiler and no NVIDIA driver: the NVIDIA Container Toolkit adds your host's driver
when a container starts. Its default command prints its usage and exits; `dgxer` and `tools/serve-engine.sh` name the
binary to run.

Python ships for weight preparation only. The server never runs it, and `dgxer start --backend container` runs the
server so that it could not change the image anyway:
- **Read-only root.** The container's file system is read-only, with a 64 MiB `/tmp` in memory.
- **No privileges.** No capabilities, no new privileges (setuid binaries do nothing), and your own user and group.
- **Read-only weights.** The checkpoint, the packed file, the tokenizer, the template, the API key and the config
  file are mounted read-only.
- **Host-local by default.** The container uses the host's network, and the server listens on `127.0.0.1` unless you
  set `host`, so only this machine can reach it. It has its own IPC namespace: the server shares no memory with
  other processes.

Preparation runs as your user too, and writes only to its `--out` directory.

The server reads only packed files whose layout version matches its own. `prepare-weights.sh` keeps an existing pack
when the same `dgx-weights` made it. With another `dgx-weights`, it keeps the pack only if its sha256 is listed in
`tools/weights/packs.tsv` for that preparation, and otherwise packs again. It decides this before it checks the free
disk, so a pack that it keeps needs no more room.

`/opt/dgxer/pins.tsv` lists the sha256 of every binary in the image. It checks integrity (a file changed after the
build), not authenticity: it was written by whoever built the image.

## Model

dgxer does not include model weights. You download them from Hugging Face and use them under their own terms:

| Checkpoint | Revision | License, as its model card states |
|---|---|---|
| [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) | `00b1f612ea8c24739c2fc38d010d92ce54349e22` | Apache License 2.0 |
| [`nvidia/Qwen4-35B-A3B-FP4-Local`](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local) | `fffdb878884da620f04712f9f7c787ef8c5cd546` | Apache License 2.0 |
| [`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | `3c1a551a78413644741ed0057952b51e4d9df940` | NVIDIA Open Model Agreement |
| [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4), Built on NVIDIA Cosmos | `fc694b54fb0174e0913e6adf86691ef85a4ead47` | NVIDIA Open Model License |
| [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | `10be8b0abc62ea899ac715f7d9ad29517b203604` | Apache License 2.0; Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/main/USAGE_POLICY.md) |
| [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), the drafter | `29586efd3008f8df8f0c6fd573ec283e3cd85e43` | Apache License 2.0 |

- **Base models:** Qwen3.8-Flash-Next, under the Qwen Community License 1.0, and Qwen4-35B-A3B, under the Apache License
  2.0 as its model card states. Each checkpoint's model card identifies its base model's terms.
- `nvidia/Qwen3.8-Flash-Next-NVFP4` is also the reference tests' checkpoint (see [Tests](#tests)).

Qwen3.8-Flash-Next and Qwen4-35B-A3B are models of the Qwen team. Muse Glimmer is a model of Meta. NVIDIA, DGX, DGX Spark
and CUDA are trademarks of NVIDIA Corporation. dgxer is an independent project; no endorsement by any of them is implied.

## Tests

A build is for one model, which `DGX_MODEL` names: `qwen4`, `qwen38` or `muse`. This command runs the CPU tests of the
build for Qwen4:

```bash
DGX_MODEL=qwen4 cargo test --release --workspace
```

Tests that launch CUDA are `#[ignore]`. To run them on a Spark, add `-- --ignored` to the command. The kernel reference
tests compare against fixtures that you generate locally from your own copy of the checkpoint: see
[crates/TEST-FIXTURES.md](crates/TEST-FIXTURES.md).

## License and notices

Salient Data licenses its contributions to dgxer under the [Apache License 2.0](LICENSE). Third-party components keep
their own licenses: see [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
