#!/bin/sh
# dgxer installer: installs dgxer on an NVIDIA DGX Spark (GB10) under a prefix, from the prebuilt container image or
# from source.
#
#   sh install.sh [options]
#   curl -fsSL <url of this file> | sh -s -- [options]
#
# Options:
#   --container        install the prebuilt container image and the dgxer command (the default)
#   --from-source      build dgxer on this machine instead (for developers; needs CUDA's nvcc and Rust)
#   --version vX.Y.Z   the release to install (default: the newest release this script pins, see pinned_sha)
#   --prefix DIR       install root, an absolute path (default: ~/.local)
#   --model M          with --from-source: qwen4, qwen38 or muse, or several with commas (default: qwen4); both means
#                      qwen4,qwen38; a build serves one model, the container image serves all of them
#   --recipe NAME      what dgxer setup downloads, prepares and starts afterwards (several: repeat it)
#   --no-setup         install only; dgxer setup does the rest at any time
#   --yes              answer yes to every question (installing Rust, uninstalling); with --recipe, setup asks nothing
#                      either. It never agrees to a change of the system
#   --fetch-only       check the host and fetch what the install needs, the image or the source; install nothing. Servers
#                      may run meanwhile
#   --dry-run          check the host and print every step; change nothing and fetch nothing
#                      (from source, it reads the release tag's commit with git ls-remote)
#   --uninstall        remove what this script installed under the prefix; container images and prepared weights stay,
#                      and are listed
#   --rollback         switch back to the previously installed version, without a rebuild
#   -h, --help         print this help
#
# Without --container or --from-source, a prefix that holds an install keeps its kind: a source install is updated
# from source. A new prefix gets the container.
#
# A container install checks the host (Linux aarch64, a GB10 GPU, the NVIDIA driver, memory, Docker with the NVIDIA
# Container Toolkit, free disk); shows the license notice; pulls the image by the digest pinned here; checks that a
# container sees the GPU; and copies the dgxer command and its text files out of the image.
#
# A source install checks the host (also nvcc, git and a C compiler); installs Rust with rustup only if cargo is
# missing and you agree; clones the release tag and checks its commit against the one pinned here; and builds each
# model with cargo.
#
# Both link their commands into PREFIX/bin and keep each version side by side in PREFIX/share/dgxer/versions; the
# links switch to a new version only after everything before succeeded, and the previous version stays for --rollback.
# Running the script again with a newer --version upgrades in place.
#
# On a terminal it then starts `dgxer setup`, which asks which models to run and shows everything it will do before it
# downloads, prepares and starts them.
#
# It uses sudo for one thing only: to add you to Docker's group when Docker does not answer you. It shows the command
# first and asks; --yes does not agree to it. What it never does: change Docker's configuration, download a model by
# itself, ask for or store a token, or send telemetry.
#
# Every line of this file before the last one only defines functions: a download cut off part-way runs nothing.

# The source repository. DGXER_REPO_URL replaces it (a mirror); the pinned commits are checked either way.
repo_url_default() { echo https://github.com/salient-data/dgxer.git; }

# The newest release this script installs by default.
default_version() { echo v1.13.1; }

# The commit each release tag must point to. The script refuses a tag it does not list, and a tag whose commit
# differs. A release adds its line here after it is tagged (the tagged tree cannot contain its own commit).
pinned_sha() {
	case "$1" in
	v1.13.1) echo 950f1812d266f9917b336ae60906053269372f18 ;;
	v1.13) echo 872874a33b16a939ed6f1af2df7f2e7de9518fed ;;
	v1.12.2) echo 6cecea46b6487dceb9d446c4fbb67722d9c078b2 ;;
	v1.12.1) echo ed6f87728e5ca40cfb9e510db146a37ec164ef67 ;;
	v1.12) echo ae84916a1b45e6476e6b58bcddec8117182f6607 ;;
	v1.11) echo 248c7682cd54588639f2f30bbb12e11ac7cd7003 ;;
	v1.10) echo 592c99c1df42e41d05d31d5bf7f4e9dd5ff2583f ;;
	v1.9) echo 5681f96f5155d06c219d7b0e48f93baf9984b213 ;;
	v1.8) echo b4c731ed8ca311820eebd375bbfc9ca8056fdb04 ;;
	v1.7) echo 6a3cf90e53f48bcfb5ed610ef09803a38edbb7b1 ;;
	v1.6) echo 9e86cfeb338d237b3b32907f4de5d382de1c3ece ;;
	v1.5) echo 1c56acf3e7306bd2e6d2d492a0b13730a98c26c2 ;;
	v1.4) echo d8b9849974ac3b765f54d24f7421db54b3e03b9a ;;
	v1.3) echo 8cadef71872322302236dd9384dade296c2fd7d6 ;;
	v1.2) echo aa77e41c8a2ed93b42b8e0eb3d4e6f3f28c98608 ;;
	v1.1.1) echo a491300bdb06bb209f59301f891763befed982a7 ;;
	v1.1) echo e3aeffeffb48cfc2a7e9b46fae9923489c6f9973 ;;
	*) return 1 ;;
	esac
}

# The image repository. DGXER_IMAGE_REPO replaces it (a mirror); the pinned digests are checked either way.
image_repo_default() { echo ghcr.io/salient-data/dgxer; }

# The digest of each release's container image. A release adds its line here after its image is uploaded (the image
# holds this script, so it cannot contain its own digest). Container installs start with v1.10: an older release's
# dgxer command does not know them.
pinned_digest() {
	case "$1" in
	v1.13.1) echo sha256:3b40385822d9b3de49fe9240a7ee7514a314a072c5252322e320046b70b8b965 ;;
	v1.13) echo sha256:67c537af061611255e994f777537a578b596a1307ce3f7038632da0d6afb7f5a ;;
	v1.12.2) echo sha256:cd0ac8499587f56859a1e13ea58708302bcced4d9233ac1e1518246e8ce643e1 ;;
	v1.12.1) echo sha256:cd06a850746807aa2998475e17725f46a29232dfd2d58e7540125623648ae1e1 ;;
	v1.12) echo sha256:a7c552bee213cc2599b12b084fad4643b1822baca62fcb61d91d49d57b4cc862 ;;
	v1.11) echo sha256:2513c340576b358c5d72ae22058d1fb5da6df9487b1b29ae6adc542c6db72997 ;;
	v1.10) echo sha256:002bc339c19feb5565352fca3d81f618c5bf89e5a444159cd24c292b610cf03f ;;
	*) return 1 ;;
	esac
}

# Minimums: the toolchain dgxer releases are built and verified with (nvcc 13.0 compiles the sm_121a kernels; the
# 580 driver runs them), the disk a release build needs (one model's release target directory measured 2.1-3.2 GB;
# the floor leaves room for the sources, Rust's crates and the binaries), the disk the image needs (under 1 GB
# unpacked, and its layers while they are unpacked) and a GB10's memory.
minimums() {
	DRIVER_MIN=580
	NVCC_MIN=13.0
	NVCC_TESTED=13.0.88
	DISK_MIN_GIB_ONE=20
	DISK_MIN_GIB_MORE=5 # for each further model
	ALL_MODELS="qwen4 qwen38 muse"
	MUSE_SINCE=1.13
	DISK_MIN_GIB_IMAGE=3
	MEM_MIN_GIB=100
}

say() { printf '%s\n' "$*"; }
err() { printf 'install.sh: %s\n' "$*" >&2; }
die() {
	err "$*"
	exit 1
}

usage() {
	if [ -f "$1" ] && grep -q '^# dgxer installer' "$1"; then
		sed -n '2,/^# Every line/p' "$1" | sed -e '$d' -e 's/^# \{0,1\}//'
	else
		say "usage: install.sh [--container | --from-source] [--version vX.Y.Z] [--prefix DIR] [--model qwen4|qwen38|muse|both|LIST] [--recipe NAME] [--no-setup] [--yes] [--fetch-only] [--dry-run] [--uninstall] [--rollback]"
	fi
}

# Removes what this run has not finished: the directory in $CLEAN, never an installed version.
cleanup() { [ -z "$CLEAN" ] || rm -rf "$CLEAN"; }

# Runs a command, or prints it in a dry run. Every change to the host goes through here.
run() {
	if [ "$DRY_RUN" = 1 ]; then
		say "would run: $*"
	else
		say "+ $*"
		"$@"
	fi
}

# Asks a yes/no question on the terminal (stdin is the download when piped). --yes answers yes; no terminal is no.
confirm() {
	if [ "$YES" = 1 ]; then
		return 0
	fi
	if [ "$DRY_RUN" = 1 ]; then
		say "would ask: $1 [y/N]"
		return 0
	fi
	if ! (: </dev/tty) 2>/dev/null; then
		err "$1: no terminal to ask on; run again with --yes to agree"
		return 1
	fi
	printf '%s [y/N] ' "$1" >/dev/tty
	read -r answer </dev/tty || answer=
	case "$answer" in
	y | Y | yes | YES | Yes) return 0 ;;
	*) return 1 ;;
	esac
}

# version_ge A B: true when dotted version A >= B (numeric fields; missing fields count as 0).
version_ge() {
	awk -v a="$1" -v b="$2" 'BEGIN {
		na = split(a, x, "."); nb = split(b, y, "."); n = na > nb ? na : nb
		for (i = 1; i <= n; i++) { p = x[i] + 0; q = y[i] + 0; if (p > q) exit 0; if (p < q) exit 1 }
		exit 0 }'
}

find_nvcc() {
	if [ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]; then
		echo "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc"
	else
		command -v nvcc 2>/dev/null
	fi
}

# The nearest existing directory at or above $1, for df.
existing_parent() {
	d=$1
	while [ ! -d "$d" ]; do d=$(dirname "$d"); done
	echo "$d"
}

fail() {
	err "requirement: $*"
	fails=$((fails + 1))
}

# The checks below list every failed requirement at once, count them in $fails and change nothing.
check_platform() {
	os=$(uname -s 2>/dev/null || echo unknown)
	arch=$(uname -m 2>/dev/null || echo unknown)
	if [ "$os" != Linux ]; then
		fail "Linux on aarch64 is required, as on a DGX Spark (this host runs $os)"
	elif [ "$arch" != aarch64 ]; then
		fail "an aarch64 (arm64) host is required, as on a DGX Spark (this host is $arch)"
	fi
	if command -v nvidia-smi >/dev/null 2>&1; then
		gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)
		case "$gpu" in
		*GB10*) ;;
		*) fail "an NVIDIA GB10 GPU is required (nvidia-smi reports: ${gpu:-no GPU})" ;;
		esac
		drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1)
		if [ -z "$drv" ] || ! version_ge "$drv" "$DRIVER_MIN"; then
			fail "NVIDIA driver $DRIVER_MIN or newer is required (found: ${drv:-none})"
		fi
	else
		fail "nvidia-smi was not found: the NVIDIA driver is required, with a GB10 GPU"
	fi
}

check_memory() {
	mem_kib=$(awk '/^MemTotal:/ { print $2 }' "${DGXER_INSTALL_MEMINFO:-/proc/meminfo}" 2>/dev/null) || mem_kib=
	if [ -z "$mem_kib" ]; then
		fail "could not read the memory size"
	elif [ "$mem_kib" -lt $((MEM_MIN_GIB * 1048576)) ]; then
		fail "$MEM_MIN_GIB GiB of memory is required (this host has $((mem_kib / 1048576)) GiB)"
	fi
}

# What a container install needs beyond the platform: the tools, a Docker daemon that answers without sudo, the NVIDIA
# Container Toolkit, and room for the image where Docker keeps its data.
check_docker() {
	missing=
	for t in curl tar sha256sum; do
		command -v "$t" >/dev/null 2>&1 || missing="$missing $t"
	done
	[ -z "$missing" ] ||
		fail "missing tools:$missing. Install them, then run this script again: sudo apt-get install -y curl tar coreutils"
	docker_v= docker_free_kib=
	if ! command -v docker >/dev/null 2>&1; then
		fail "docker was not found: Docker with the NVIDIA Container Toolkit is required (https://docs.docker.com/engine/install/)"
		return 0
	fi
	docker_v=$(docker info --format '{{.ServerVersion}}' 2>/dev/null) || docker_v=
	if [ -z "$docker_v" ]; then
		fail "the Docker daemon does not answer without sudo. If it runs, add yourself to its group and log in again: sudo usermod -aG docker \"\$USER\""
		return 0
	fi
	case "$(docker info --format '{{json .Runtimes}}' 2>/dev/null)" in
	*'"nvidia"'*) ;;
	*) fail "Docker does not know the NVIDIA runtime. Install the NVIDIA Container Toolkit, then: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker" ;;
	esac
	docker_dir=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null) || docker_dir=
	docker_free_kib=$(df -Pk "${docker_dir:-/}" 2>/dev/null | awk 'NR == 2 { print $4 }')
	if [ -z "$docker_free_kib" ]; then
		fail "could not read the free disk space at ${docker_dir:-the Docker directory}"
	elif [ "$docker_free_kib" -lt $((DISK_MIN_GIB_IMAGE * 1048576)) ]; then
		fail "$DISK_MIN_GIB_IMAGE GiB of free disk is required for the image at $docker_dir, which has $((docker_free_kib / 1048576)) GiB free"
	fi
}

# $1 as one word for a shell.
quote() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }

# From here on, docker runs with the docker group. A shell that was open before the user joined the group does not have
# it, and sg gives it to one command at a time.
use_docker_group() {
	NEW_GROUP=1
	docker() {
		dk=docker
		for dk_arg in "$@"; do dk="$dk $(quote "$dk_arg")"; done
		sg docker -c "$dk"
	}
}

# True when only the group keeps Docker from answering the user $me, who is not in it. A user who joined it after this
# shell was opened gets it here.
needs_docker_group() {
	sock=${DGXER_INSTALL_DOCKER_SOCK:-/var/run/docker.sock}
	command -v docker >/dev/null 2>&1 && command -v sg >/dev/null 2>&1 || return 1
	[ -S "$sock" ] && [ ! -w "$sock" ] && [ "$(stat -c %G "$sock" 2>/dev/null)" = docker ] || return 1
	# It answers already, perhaps on another socket.
	! docker info --format '{{.ServerVersion}}' >/dev/null 2>&1 || return 1
	me=$(id -un 2>/dev/null) || return 1
	case "$me" in '' | -* | .* | *[!A-Za-z0-9._@-]*) return 1 ;; esac
	case " $(id -nG "$me" 2>/dev/null) " in
	*" docker "*)
		say "docker: you are in Docker's group since your last login; using it now"
		use_docker_group
		return 1
		;;
	esac
}

# When only the group keeps Docker from answering: joins it, if the user agrees. This is the one use of sudo.
docker_group() {
	needs_docker_group || return 0
	# --yes is no consent to this, and without a terminal nobody can give it: check_docker prints the command.
	[ "$YES" = 0 ] && [ "$DRY_RUN" = 0 ] && (: </dev/tty) 2>/dev/null || return 0
	say ""
	say "Docker runs, but it does not answer you: you are not in its group. This command adds you:"
	say "  sudo usermod -aG docker $me"
	say "Who is in this group can become root on this machine. dgxer setup --undo takes you out again."
	confirm "Run it now?" || return 0
	run sudo usermod -aG docker "$me" || return 0
	JOINED=1
	case "${XDG_STATE_HOME:-}" in
	/*) state=$XDG_STATE_HOME/dgxer ;;
	*) state=$HOME/.local/state/dgxer ;;
	esac
	{ mkdir -p "$state" && printf '{"time":%s,"change":"docker-group","user":"%s"}\n' "$(date +%s)" "$me" >>"$state/system-changes.jsonl"; } ||
		say "note: the change could not be recorded. To undo it: sudo gpasswd -d $me docker"
	use_docker_group
}

preflight_container() {
	fails=0
	check_platform
	check_memory
	[ "$fails" -gt 0 ] || docker_group
	check_docker
	if [ "$fails" -gt 0 ]; then
		err "to build dgxer on this machine without Docker, add --from-source"
		[ "$JOINED" = 0 ] || die "$fails requirement(s) not met; nothing was installed (you are in Docker's group now)"
		die "$fails requirement(s) not met; nothing was changed"
	fi
	say "host: $os $arch, $gpu, driver $drv, Docker $docker_v, $((docker_free_kib / 1048576)) GiB free at $docker_dir, $((mem_kib / 1048576)) GiB memory"
}

preflight_source() {
	fails=0
	check_platform
	nvcc=$(find_nvcc) || nvcc=
	if [ -n "$nvcc" ]; then
		# The kernel build reads CUDA_HOME (default /usr/local/cuda): point it at the nvcc found.
		CUDA_HOME=$(dirname "$(dirname "$nvcc")")
		export CUDA_HOME
		nv=$("$nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -n 1)
		if [ -z "$nv" ] || ! version_ge "$nv" "$NVCC_MIN"; then
			fail "CUDA nvcc $NVCC_MIN or newer is required (found $nvcc: ${nv:-unknown version})"
		fi
		nvfull=$("$nvcc" --version 2>/dev/null | sed -n 's/.*, V\([0-9][0-9.]*\).*/\1/p' | head -n 1)
	else
		fail "nvcc was not found (looked in ${CUDA_HOME:-/usr/local/cuda}/bin and PATH): CUDA $NVCC_MIN or newer is required; set CUDA_HOME if it is elsewhere"
	fi
	need=$((DISK_MIN_GIB_ONE - DISK_MIN_GIB_MORE))
	for m in $MODELS; do need=$((need + DISK_MIN_GIB_MORE)); done
	where=$(existing_parent "$SHARE")
	free_kib=$(df -Pk "$where" 2>/dev/null | awk 'NR == 2 { print $4 }')
	if [ -z "$free_kib" ]; then
		fail "could not read the free disk space at $where"
	elif [ "$free_kib" -lt $((need * 1048576)) ]; then
		fail "$need GiB of free disk is required at $where, which has $((free_kib / 1048576)) GiB free (--model $MODEL). Why: a model's release build directory measured 2.1-3.2 GB while it builds, and the floor adds room for the sources, Rust's crates, the binaries and the previous version kept for --rollback"
	fi
	check_memory
	missing=
	for t in git curl cc; do
		command -v "$t" >/dev/null 2>&1 || missing="$missing $t"
	done
	if [ -n "$missing" ]; then
		fail "missing tools:$missing. Install them, then run this script again: sudo apt-get install -y git curl build-essential"
	fi
	if [ "$fails" -gt 0 ]; then
		die "$fails requirement(s) not met; nothing was changed"
	fi
	say "host: $os $arch, $gpu, driver $drv, nvcc $nv, $((free_kib / 1048576)) GiB free at $where, $((mem_kib / 1048576)) GiB memory"
	if [ -n "$nvfull" ] && [ "$nvfull" != "$NVCC_TESTED" ] && version_ge "$nvfull" "$NVCC_TESTED"; then
		say "note: this machine has nvcc $nvfull. Releases are built and tested with nvcc $NVCC_TESTED. Newer versions are not tested."
	fi
}

# Puts cargo on PATH, installing Rust with rustup only if cargo is missing and the user agrees.
ensure_rust() {
	if command -v cargo >/dev/null 2>&1; then
		say "rust: cargo found ($(command -v cargo))"
		return 0
	fi
	if [ -x "$HOME/.cargo/bin/cargo" ]; then
		PATH="$HOME/.cargo/bin:$PATH"
		export PATH
		say "rust: cargo found ($HOME/.cargo/bin/cargo)"
		return 0
	fi
	say "rust: cargo was not found. The build needs Rust; rustup can install it in ~/.rustup and ~/.cargo (no sudo)."
	confirm "Install Rust with rustup (https://sh.rustup.rs)?" ||
		die "Rust is required; install it from https://rustup.rs, then run this script again"
	run sh -c "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain none"
	PATH="$HOME/.cargo/bin:$PATH"
	export PATH
	# curl | sh hides a failed download, so check the result.
	if [ "$DRY_RUN" != 1 ] && ! command -v cargo >/dev/null 2>&1; then
		die "rustup did not install cargo (was https://sh.rustup.rs reachable?); install Rust from https://rustup.rs, then run again"
	fi
}

# Checks that the release tag on the server still points to the pinned commit (one git ls-remote).
check_remote_tag() {
	got=$(git ls-remote "$REPO_URL" "refs/tags/$VERSION^{}" 2>/dev/null | awk 'NR == 1 { print $1 }')
	[ -n "$got" ] || got=$(git ls-remote "$REPO_URL" "refs/tags/$VERSION" 2>/dev/null | awk 'NR == 1 { print $1 }')
	[ -n "$got" ] || die "could not read tag $VERSION from $REPO_URL (offline, or no such tag)"
	[ "$got" = "$SHA" ] || die "tag $VERSION at $REPO_URL points to $got, not the pinned $SHA; refusing to build it"
	say "source: $REPO_URL tag $VERSION = $SHA (pinned)"
}

# Moves $1, which can hold somebody's own files, to the first free name beside it: $old.
put_aside() {
	old=$1.old
	n=2
	while [ -e "$old" ] || [ -L "$old" ]; do
		old=$1.old-$n
		n=$((n + 1))
	done
	run mv "$1" "$old"
}

# In each folder that this script fills: the files that it wrote there, with their sums. An uninstall removes those that
# still are as they stand in it.
LIST=INSTALLED.sha256
list_files() { (cd "$1" && find . -type f ! -path "./$LIST" -exec sha256sum {} +) >"$1/$LIST"; }

# Clones the tag into VDIR/src, or reuses a clean clone already at the pinned commit.
fetch_source() {
	src=$VDIR/src
	if [ -d "$src/.git" ] && [ "$(git -C "$src" rev-parse HEAD 2>/dev/null)" = "$SHA" ] &&
		[ -z "$(git -C "$src" status --porcelain 2>/dev/null)" ]; then
		say "source: reusing $src"
		return 0
	fi
	run mkdir -p "$VDIR"
	run rm -rf "$src.tmp"
	[ "$DRY_RUN" = 1 ] || CLEAN=$src.tmp
	run git clone --quiet --depth 1 --branch "$VERSION" "$REPO_URL" "$src.tmp"
	if [ "$DRY_RUN" = 1 ]; then
		say "would check: the clone's HEAD is $SHA"
	else
		head=$(git -C "$src.tmp" rev-parse HEAD)
		if [ "$head" != "$SHA" ]; then
			die "the clone of $VERSION is at $head, not the pinned $SHA; removed it"
		fi
	fi
	# The tree that this version runs with stays until the new one is here. It can hold somebody's changes.
	if [ -e "$src" ]; then
		put_aside "$src"
		say "source: the earlier tree is kept as $old"
	fi
	run mv "$src.tmp" "$src"
	CLEAN=
}

# The binaries a release builds: lines of "bin|example PACKAGE TARGET INSTALLED-NAME". A source tree may list its
# own in tools/install-bins.txt (a release that adds a binary adds it there); otherwise these three. $1: a model, whose
# own list tools/install-bins-MODEL.txt goes first.
bin_list() {
	if [ -n "${1:-}" ] && [ -f "$VDIR/src/tools/install-bins-$1.txt" ]; then
		grep -v '^[[:space:]]*\(#\|$\)' "$VDIR/src/tools/install-bins-$1.txt"
	elif [ -f "$VDIR/src/tools/install-bins.txt" ]; then
		grep -v '^[[:space:]]*\(#\|$\)' "$VDIR/src/tools/install-bins.txt"
	else
		say "bin dgx-server dgx-serve dgx-serve"
		say "bin dgx-serving dgx-serve-cuda dgx-serve-cuda"
		case "${1:-}" in
		muse) say "bin dgx-muse muse_pack dgx-weights" ;;
		*) say "example dgx-loader weights dgx-weights" ;;
		esac
	fi
}

# $1 through symlinks, as the compiler will see it; a path that does not exist yet keeps its last part and resolves
# its parent, and one whose parent is missing too (a dry run) stays as it is. The same rule as `dgxer build`
# (crates/cli/src/native.rs, resolved).
resolve_path() {
	if [ -d "$1" ]; then
		(cd "$1" && pwd -P)
	elif [ -d "$(dirname "$1")" ]; then
		printf '%s/%s\n' "$(cd "$(dirname "$1")" && pwd -P)" "${1##*/}"
	else
		printf '%s\n' "$1"
	fi
}

# Sets RFLAGS and CFLAGS_MAP for a build of the tree $1 into the target $2. They map Cargo's home to /cargo,
# rustup's to /rustup, the tree to /dgxer and the target to /dgxer/target, in that order (rustc and gcc apply the
# last match), so the binaries name none of this machine's paths. They are the flags `dgxer build` uses
# (crates/cli/src/native.rs, remap_rustflags and remap_cflags); crates/cli/tests/install_parity.rs checks the two
# agree.
path_maps() {
	RFLAGS=
	CFLAGS_MAP=
	for pair in "${CARGO_HOME:-$HOME/.cargo}=/cargo" "${RUSTUP_HOME:-$HOME/.rustup}=/rustup" "$(resolve_path "$1")=/dgxer" "$(resolve_path "$2")=/dgxer/target"; do
		case "$pair" in
		*[[:space:]]*) die "${pair%=*} contains whitespace, which RUSTFLAGS cannot carry: install to a path without spaces" ;;
		esac
		RFLAGS="${RFLAGS:+$RFLAGS }--remap-path-prefix=$pair"
		CFLAGS_MAP="${CFLAGS_MAP:+$CFLAGS_MAP }-ffile-prefix-map=$pair"
	done
}

# Builds one model into VDIR/.stage-M, then moves it to VDIR/M. A model already built for this version is kept.
build_model() {
	m=$1
	if [ -f "$VDIR/$m/COMPLETE" ]; then
		say "build: $VERSION $m is already built ($VDIR/$m)"
		return 0
	fi
	stage=$VDIR/.stage-$m
	target=$VDIR/.target-$m
	run rm -rf "$stage" "$target"
	# The target directory is not cleaned up after a broken-off run: it is large, and the next run removes it.
	[ "$DRY_RUN" = 1 ] || CLEAN=$stage
	run mkdir -p "$stage/bin"
	if [ "$DRY_RUN" = 1 ] && [ ! -d "$VDIR/src" ]; then
		say "note: the clone's tools/install-bins.txt, if it has one, replaces the binary list below"
	fi
	lines=$(bin_list "$m")
	# CARGO_ENCODED_RUSTFLAGS would replace RUSTFLAGS and drop the path maps; RUSTFLAGS, CFLAGS and CXXFLAGS are set,
	# not appended to, so the caller's own values cannot change the binaries.
	[ -z "${CARGO_ENCODED_RUSTFLAGS:-}" ] ||
		die "CARGO_ENCODED_RUSTFLAGS is set: it would replace the build's path remapping; unset it and run again"
	path_maps "$VDIR/src" "$target"
	# A here-document, not a pipe: the loop runs in this shell, so die stops the script.
	while read -r kind pkg tgt name; do
		[ -n "$kind" ] || continue
		case "$kind" in
		bin) flag=--bin out=$target/release/$tgt ;;
		example) flag=--example out=$target/release/examples/$tgt ;;
		*) die "tools/install-bins.txt: unknown kind '$kind'" ;;
		esac
		run env -C "$VDIR/src" DGX_MODEL="$m" DGXER_VERSION="$VERSION" CARGO_TARGET_DIR="$target" RUSTFLAGS="$RFLAGS" CFLAGS="$CFLAGS_MAP" CXXFLAGS="$CFLAGS_MAP" cargo build --release --locked -p "$pkg" "$flag" "$tgt" ||
			die "the $m build of $tgt failed; the installed version is unchanged"
		run cp "$out" "$stage/bin/$name" || die "could not copy $out; the installed version is unchanged"
		if [ "$DRY_RUN" != 1 ] && [ ! -x "$stage/bin/$name" ]; then
			die "$stage/bin/$name is missing after the build; the installed version is unchanged"
		fi
	done <<EOF
$lines
EOF
	if [ "$DRY_RUN" = 1 ]; then
		say "would write: $stage/COMPLETE ($VERSION $SHA)"
	else
		printf '%s %s\n' "$VERSION" "$SHA" >"$stage/COMPLETE"
		list_files "$stage" || die "could not write $stage/$LIST; the installed version is unchanged"
	fi
	if [ -e "$VDIR/$m" ]; then
		put_aside "$VDIR/$m"
		say "build: the earlier folder was not complete; it is kept as $old"
	fi
	run mv "$stage" "$VDIR/$m"
	CLEAN=
	run rm -rf "$target"
}

# The kind of the version directory $1 (as SHARE/current names it: versions/<name>): container, source, or nothing
# when there is none.
kind_of() {
	[ -n "$1" ] && [ -d "$SHARE/$1" ] || return 0
	if [ "$(cat "$SHARE/$1/KIND" 2>/dev/null)" = container ]; then echo container; else echo source; fi
}

# A version directory's name as people read it: v1.10-container is "v1.10 (container)".
shown() {
	case "$1" in
	*-container) echo "${1%-container} (container)" ;;
	*) echo "$1" ;;
	esac
}

# The terms beside every pull of the image; the text is the one published with the image.
license_notice() {
	cat <<EOF

Salient Data licenses its DGXER contributions under Apache-2.0. By using the NVIDIA components, you agree to the
NVIDIA container license (https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf) and
applicable CUDA terms (https://docs.nvidia.com/cuda/archive/13.0.3/eula/index.html). Run NVIDIA proprietary software only
on systems with NVIDIA GPUs. Other components retain their own licenses. See /opt/dgxer/THIRD_PARTY_NOTICES.md and
/opt/dgxer/SOURCES for details.
The source code of what is in the image: ${IMAGE%@*}:$1-sources

EOF
}

# Makes the image $IMAGE (repository@digest) of release $1 present: pulls it unless it is, and names it
# REPOSITORY:<release>, so that Docker's cleanup of unnamed images does not take it.
get_image() {
	if docker image inspect "$IMAGE" >/dev/null 2>&1; then
		say "image: $IMAGE is already here"
	else
		license_notice "$1"
		run docker pull "$IMAGE" ||
			die "could not pull $IMAGE (offline, or the registry does not have it); the installed version is unchanged"
	fi
	run docker tag "$IMAGE" "${IMAGE%@*}:$1" || die "could not name the image; the installed version is unchanged"
}

# Checks that a container started from $IMAGE sees the GPU.
check_gpu_in_container() {
	if [ "$DRY_RUN" = 1 ]; then
		say "would check: a container started with --gpus all sees the GB10 GPU (nvidia-smi)"
		return 0
	fi
	seen=$(docker run --rm --gpus all --network none --entrypoint nvidia-smi "$IMAGE" --query-gpu=name --format=csv,noheader 2>&1) || :
	case "$seen" in
	*GB10*) say "gpu: a container sees the $seen" ;;
	*) die "a container started with --gpus all does not see the GPU; the installed version is unchanged. Check the NVIDIA Container Toolkit. Docker said: $seen" ;;
	esac
}

# Stops a container install; cleanup removes its unfinished stage directory.
stage_die() { die "$*; the installed version is unchanged"; }

# VDIR holds this release's whole container install, of this image.
container_complete() {
	[ -f "$VDIR/qwen4/COMPLETE" ] && [ -x "$VDIR/qwen4/bin/dgxer" ] && [ "$(cat "$VDIR/IMAGE" 2>/dev/null)" = "$IMAGE" ]
}

# Copies the host's files out of the image into a stage directory, checks the dgxer command against the image's own
# label, and moves the stage to VDIR. The layout below VDIR is a source install's: src/ (the image's host files),
# qwen4/bin/dgxer and qwen4/COMPLETE, so that the install.sh of an older release can roll back to it. KIND and IMAGE
# tell the dgxer command what it is.
install_container() {
	if container_complete; then
		say "install: $VERSION is already installed ($VDIR)"
		return 0
	fi
	stage=$SHARE/versions/.stage-$VERSION-container
	run rm -rf "$stage"
	[ "$DRY_RUN" = 1 ] || CLEAN=$stage
	run mkdir -p "$stage/src" "$stage/qwen4/bin"
	if [ "$DRY_RUN" = 1 ]; then
		say "would copy: /opt/dgxer/host of the image to $stage/src"
		say "would check: the dgxer command's sha256 is the one the image's label states"
		say "would write: $stage/KIND, $stage/IMAGE and $stage/qwen4/COMPLETE"
	else
		# To a file first: a pipe would hide a copy that stops part-way. The files need no GPU.
		docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void --network none --entrypoint tar "$IMAGE" \
			-C /opt/dgxer/host -ch . >"$stage/host.tar" || stage_die "could not copy the host files out of the image"
		tar -x -f "$stage/host.tar" -C "$stage/src" || stage_die "could not unpack the image's host files"
		rm -f "$stage/host.tar"
		find "$stage/src" -type d -empty -delete || stage_die "could not tidy the image's host files"
		want=$(docker image inspect -f '{{index .Config.Labels "dgxer.bin.dgxer.sha256"}}' "$IMAGE" 2>/dev/null) || want=
		got=$(sha256sum "$stage/src/bin/dgxer" 2>/dev/null | awk '{ print $1 }')
		[ -n "$got" ] && [ "$got" = "$want" ] ||
			stage_die "the dgxer command copied out of the image has sha256 ${got:-none}, and the image's label states ${want:-none}"
		is=$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.version"}}' "$IMAGE" 2>/dev/null) || is=
		[ "$is" = "$VERSION" ] || stage_die "the image is release ${is:-unknown}, not $VERSION"
		cp "$stage/src/bin/dgxer" "$stage/qwen4/bin/dgxer" && chmod 755 "$stage/qwen4/bin/dgxer" ||
			stage_die "could not copy the dgxer command"
		{ echo container >"$stage/KIND" && printf '%s\n' "$IMAGE" >"$stage/IMAGE" &&
			printf '%s %s\n' "$VERSION" "$SHA" >"$stage/qwen4/COMPLETE" && list_files "$stage"; } || stage_die "could not write $stage"
	fi
	if [ -e "$VDIR" ]; then
		put_aside "$VDIR"
		say "install: the earlier folder was not complete; it is kept as $old"
	fi
	run mv "$stage" "$VDIR"
	CLEAN=
}

# Whether $1 is a link to a version, as switch_to makes them.
is_switch_link() {
	[ -L "$1" ] || return 1
	case "$(readlink "$1")" in versions/?*) ;; *) return 1 ;; esac
}

# Stops before anything changes when something else stands where switch_to puts its links.
check_switch_links() {
	for f in "$SHARE/current" "$SHARE/previous" "$SHARE/.current.tmp" "$SHARE/.previous.tmp"; do
		if is_switch_link "$f" || { [ ! -e "$f" ] && [ ! -L "$f" ]; }; then continue; fi
		die "$f was not made by this script; move it away, then run again"
	done
}

# Points SHARE/current at VDIR (and SHARE/previous at the old current) with atomic renames.
switch_to() {
	new=versions/$1
	old=$(readlink "$SHARE/current" 2>/dev/null || true)
	if [ "$old" = "$new" ]; then
		say "switch: $(shown "$1") is already the current version"
		return 0
	fi
	if [ -n "$old" ]; then
		run ln -sfn "$old" "$SHARE/.previous.tmp"
		run mv -Tf "$SHARE/.previous.tmp" "$SHARE/previous"
	fi
	run ln -sfn "$new" "$SHARE/.current.tmp"
	run mv -Tf "$SHARE/.current.tmp" "$SHARE/current"
}

# Links PREFIX/bin/NAME-MODEL to every binary of every model the version holds, and PREFIX/bin/NAME to the default
# model's (qwen4 when the version holds it); of a container install ($2) only PREFIX/bin/dgxer. Then removes the links
# into SHARE that point at nothing. Never replaces a file that is not one of these links.
link_bins() {
	vdir=$SHARE/versions/$1
	VDIR=$vdir
	run mkdir -p "$BIN"
	if [ "$2" = container ]; then
		link "$SHARE/current/qwen4/bin/dgxer" "$BIN/dgxer"
	else
		link_models
	fi
	for f in "$BIN"/*; do
		[ -L "$f" ] || continue
		case "$(readlink "$f")" in
		"$SHARE"/*) [ -e "$f" ] || run rm -f "$f" ;;
		esac
	done
}

# Reads --model into MODELS, in the order of ALL_MODELS. dgxer update passes `both` for the two models of the releases
# before v1.13, so the word keeps its meaning.
read_models() {
	case "${MODEL:=qwen4}" in
	both) want=qwen4,qwen38 ;;
	*) want=$MODEL ;;
	esac
	bad="--model must be qwen4, qwen38, muse, both, or a list such as qwen4,muse (got '$MODEL')"
	case ",$want," in *,,* | *[!a-z0-9,]*) die "$bad" ;; esac
	for m in $(printf '%s' "$want" | tr ',' ' '); do
		case " $ALL_MODELS " in *" $m "*) ;; *) die "$bad" ;; esac
	done
	MODELS=
	for m in $ALL_MODELS; do
		case ",$want," in *",$m,"*) MODELS="${MODELS:+$MODELS }$m" ;; esac
	done
}

link_models() {
	# The models the version holds; a dry run adds the ones it would have built.
	models=
	for m in $ALL_MODELS; do
		if [ -f "$vdir/$m/COMPLETE" ]; then
			models="$models $m"
		elif [ "$DRY_RUN" = 1 ]; then
			case " ${MODELS:-} " in *" $m "*) models="$models $m" ;; esac
		fi
	done
	[ -n "$models" ] || die "$vdir holds no built model"
	# shellcheck disable=SC2086 # split the model list into words
	set -- $models
	default=$1
	for m in "$@"; do
		names=$(ls "$vdir/$m/bin" 2>/dev/null) || names=
		[ -n "$names" ] || names=$(bin_list "$m" | awk '{ print $4 }')
		for n in $names; do
			link "$SHARE/current/$m/bin/$n" "$BIN/$n-$m"
			if [ "$m" = "$default" ]; then link "$SHARE/current/$m/bin/$n" "$BIN/$n"; fi
		done
	done
}

# True when $1 is free for a link: absent, or one of this script's links into SHARE.
ours_or_free() {
	if [ -e "$1" ] || [ -L "$1" ]; then
		case "$(readlink "$1" 2>/dev/null)" in
		"$SHARE"/*) return 0 ;;
		*) return 1 ;;
		esac
	fi
}

# Before any build, pull or switch: every link this install ($1: its kind) will make must be free, so a run never
# stops half-switched. $2, for a rollback: the folder of the version it goes to, whose own commands count.
check_bin_conflicts() {
	taken=
	if [ "$1" = container ]; then
		ours_or_free "$BIN/dgxer" || taken=" $BIN/dgxer"
	elif [ -n "${2:-}" ]; then
		for m in $ALL_MODELS; do
			[ -f "$2/$m/COMPLETE" ] || continue
			names=$(ls "$2/$m/bin" 2>/dev/null) || names=
			for n in $names; do
				for f in "$n" "$n-$m"; do
					case "$taken " in *" $BIN/$f "*) continue ;; esac
					ours_or_free "$BIN/$f" || taken="$taken $BIN/$f"
				done
			done
		done
	else
		names=$(bin_list | awk '{ print $4 }')
		for n in $names; do
			ours_or_free "$BIN/$n" || taken="$taken $BIN/$n"
			for m in $ALL_MODELS; do
				ours_or_free "$BIN/$n-$m" || taken="$taken $BIN/$n-$m"
			done
		done
	fi
	[ -z "$taken" ] || die "these exist and were not installed by this script; move them away, then run again:$taken"
}

link() {
	ours_or_free "$2" || die "$2 exists and was not installed by this script; move it away, then run again"
	run ln -sfn "$1" "$2"
}

next_steps() {
	vdir=$SHARE/versions/$1
	# The default recipe's name in that release.
	rel=${1%-container} recipe=qwen4
	! version_ge "${rel#v}" 1.11 || recipe=qwen4-nvfp4
	say ""
	if [ "$DRY_RUN" = 1 ]; then
		say "Dry run finished; nothing was changed. Without --dry-run this installs dgxer $(shown "$1") in $vdir, linked from $BIN."
		return 0
	fi
	say "dgxer $(shown "$1") is installed in $vdir, linked from $BIN."
	case ":$PATH:" in
	*":$BIN:"*) ;;
	*) say "Add $BIN to PATH, for example: export PATH=\"$BIN:\$PATH\"" ;;
	esac
	if [ "$2" = container ]; then
		say "The servers run in the container image $IMAGE."
	fi
	if has_setup; then
		say "Next, on a terminal: it asks which models to run, then downloads, prepares and starts them:"
		say "  dgxer setup"
		say "Or without a question:"
		say "  dgxer setup --yes --recipe $recipe"
	elif [ -e "$BIN/dgxer" ] || grep -qs '[[:space:]]dgxer$' "$vdir/src/tools/install-bins.txt"; then
		say "Next: prepare the weights and serve them as the README's quickstart shows ($vdir/src/README.md)."
		say "To see the settings each configuration uses:"
		say "  dgxer recipe list"
		say "  dgxer recipe show $recipe"
	else
		say "This release has no dgxer command. Its README ($vdir/src/README.md) prepares the weights and"
		say "serves them with Docker images built from that source tree; this script did not build the images."
	fi
	say "Give each request \"max_tokens\": 2048 or more: at the default reasoning effort, thinking counts toward max_tokens."
	say "This script downloaded no model."
}

# The installed release has dgxer setup (from v1.10 on).
has_setup() { [ -x "$BIN/dgxer" ] && "$BIN/dgxer" setup --help >/dev/null 2>&1; }

# This script's parent is this install's dgxer command: dgxer update runs it.
run_by_dgxer() {
	real=$(cd -P "$SHARE" 2>/dev/null && pwd) || return 1
	case "$(readlink "/proc/$PPID/exe" 2>/dev/null)" in
	"$real"/versions/*/*/bin/dgxer*) return 0 ;;
	*) return 1 ;;
	esac
}

# The last step of an install: dgxer setup in place of this script, when somebody can answer it or --yes and --recipe
# answer everything. Else it prints what to do next. An update never starts it.
finish() {
	if [ "$DRY_RUN" = 1 ]; then
		next_steps "$1" "$2"
		[ "$NO_SETUP" = 1 ] || say "From v1.10 on it then starts dgxer setup, when there is a terminal to ask on."
		return 0
	fi
	if [ "$NO_SETUP" = 1 ] || run_by_dgxer || ! has_setup; then
		next_steps "$1" "$2"
		return 0
	fi
	if [ "$YES" = 1 ] && [ -n "$RECIPES" ]; then
		in=/dev/null
	elif [ "$YES" = 0 ] && [ -t 1 ] && (: </dev/tty) 2>/dev/null; then
		in=/dev/tty
	else
		next_steps "$1" "$2"
		# The return code is 0, because the install is complete. So the last line says what is not.
		say "This run set up no model and started no server. Next, on a terminal: dgxer setup"
		return 0
	fi
	say "dgxer $(shown "$1") is installed in $SHARE/versions/$1, linked from $BIN."
	say ""
	set -- setup
	[ "$YES" = 0 ] || set -- "$@" --yes
	for r in $RECIPES; do set -- "$@" --recipe "$r"; done
	if [ "$NEW_GROUP" = 1 ]; then
		cmd="exec env DGXER_SETUP_NEW_GROUP=1 $(quote "$BIN/dgxer")"
		for a in "$@"; do cmd="$cmd $(quote "$a")"; done
		exec sg docker -c "$cmd" <"$in"
	fi
	exec "$BIN/dgxer" "$@" <"$in"
}

# The processes running a binary from this install (pid and path), read from /proc. The one exception is this
# script's parent when it is this install's dgxer command: `dgxer update` runs this script and waits for it, and it
# is a client, not a server.
running_servers() {
	real=$(cd -P "$SHARE" 2>/dev/null && pwd) || return 0
	for p in /proc/[0-9]*; do
		e=$(readlink "$p/exe" 2>/dev/null) || continue
		if [ "${p#/proc/}" = "$PPID" ]; then
			case "$e" in "$real"/versions/*/*/bin/dgxer) continue ;; esac
		fi
		case "$e" in "$real"/*) say "pid ${p#/proc/}: $e" ;; esac
	done
}

# The images of this prefix's container installs, one repository@digest a line.
installed_images() {
	for f in "$SHARE"/versions/*-container/IMAGE; do
		if [ -f "$f" ]; then cat "$f"; fi
	done | sort -u
}

# The running dgxer containers of those images. A container keeps running whatever this script does to the files, but
# the command that started it would be gone or changed.
running_containers() {
	images=$(installed_images)
	[ -n "$images" ] && command -v docker >/dev/null 2>&1 || return 0
	docker ps --no-trunc --filter label=dgxer.run --format '{{.Image}} {{.Names}}' 2>/dev/null | while read -r image name; do
		case "
$images
" in
		*"
$image
"*) say "container $name: $image" ;;
		esac
	done
}

# Installing, rolling back and uninstalling all refuse while a server from this install is running.
refuse_if_running() {
	busy=$(running_servers)
	[ -z "$busy" ] || die "stop the dgxer processes running from $SHARE first, then run again: $busy"
	# Without the group, docker ps fails and shows no server.
	[ -z "$(installed_images)" ] || needs_docker_group || :
	busy=$(running_containers)
	[ -z "$busy" ] || die "stop the dgxer servers of this install first (dgxer stop), then run again: $busy"
}

# The folders under /data and the home that dgxer prepare filled, one "SIZE PATH" a line.
weights_folders() {
	case "${XDG_DATA_HOME:-}" in
	/*) data=$XDG_DATA_HOME ;;
	*) data=$HOME/.local/share ;;
	esac
	for d in "${DGXER_INSTALL_DATA:-/data}"/dgxer-weights* "$data"/dgxer-weights*; do
		if [ -f "$d/weights.env" ] || [ -d "$d/prepare" ]; then
			size=$(du -sh "$d" 2>/dev/null | awk 'NR == 1 { print $1 }') || size=
			say "${size:-?} $d"
		fi
	done
}

# What an uninstall takes away. It removes only what it has just shown to be this script's own, item by item, so that a
# change made a moment ago counts too. In doubt it stays. GONE: what went or needs no word, one path a line.
take() {
	GONE="$GONE$1
"
	run rm -rf "$1"
}

# Removes those of the folders $@ that are empty now.
drop_empty() {
	[ "$DRY_RUN" = 0 ] || return 0
	for folder in "$@"; do rmdir "$folder" 2>/dev/null || :; done
}

# Only looks: git may not write its index here, and nothing in the environment points it elsewhere.
look() {
	env -u GIT_DIR -u GIT_WORK_TREE -u GIT_INDEX_FILE GIT_OPTIONAL_LOCKS=0 GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.fsmonitor \
		GIT_CONFIG_VALUE_0=false git -C "$@" 2>/dev/null
}

# Whether cargo filled the folder $1, and no weights lie in it.
is_build_output() {
	[ -d "$1" ] && [ ! -L "$1" ] && { [ -f "$1/CACHEDIR.TAG" ] || [ -f "$1/.rustc_info.json" ]; } || return 1
	weights=$(find "$1" \( -name weights.env -o -name '*.dgxw' -o -name '*.safetensors' -o -name prepare -type d \) -print) || return 1
	[ -z "$weights" ]
}

# Whether the tree $1 is the clone of the tag $2 at the commit $3 and holds nothing else but build output: no change, also
# none that git was told to overlook, no other file, and no branch, tag, stash or commit that was made here.
is_release_clone() {
	[ -n "$3" ] && [ -d "$1/.git" ] && [ ! -L "$1" ] && [ ! -L "$1/.git" ] && [ ! -e "$1/.git/worktrees" ] || return 1
	[ "$(look "$1" rev-parse HEAD)" = "$3" ] || return 1
	refs=$(look "$1" for-each-ref '--format=%(refname)') && past=$(look "$1" log -g --format=%H HEAD) && files=$(look "$1" ls-files -v) || return 1
	[ -z "$(say "$refs" | grep -v '^refs/remotes/' | grep -vxF "refs/tags/$2")" ] || return 1
	[ -z "$past" ] || [ -z "$(say "$past" | grep -vxF "$3")" ] || return 1
	! say "$files" | grep -q '^[a-zS]' || return 1
	found=$(look "$1" status --porcelain --ignored --untracked-files=normal) || return 1
	[ -n "$found" ] || return 0
	while read -r mark path; do
		case "$mark $path" in
		'!! target/' | '!! target-'*/) is_build_output "$1/${path%/}" || return 1 ;;
		*) return 1 ;;
		esac
	done <<EOF
$found
EOF
}

# The text of the mark $1, which an install writes as a plain file. Nothing else is opened: a pipe would be waited for.
mark() { [ -f "$1" ] && [ ! -L "$1" ] && cat "$1" 2>/dev/null; }

# Whether the folder $1 holds the mark of a finished install or build of the release $2.
has_mark() { case "$(mark "$1/COMPLETE")" in "$2 "*) ;; *) return 1 ;; esac; }

# Whether $1 is $2 or a name that put_aside gives it: $2.old, $2.old-2, $2.old-3 ...
is_aside() {
	case "${1#"$2"}" in
	'' | .old) ;;
	.old-1 | .old-0* | .old-*[!0-9]* | .old-) return 1 ;;
	.old-*) ;;
	*) return 1 ;;
	esac
}

# Whether the path $1 below the folder $2 is known not to exist: no folder on the way to it is closed to this user.
is_gone() {
	[ ! -e "$1" ] && [ ! -L "$1" ] || return 1
	way=${1%/*}
	while [ "$way" != "$2" ] && [ ! -d "$way" ]; do way=${way%/*}; done
	[ -x "$way" ]
}

# Takes the files that the list of the folder $1 names and that are unchanged, and then the list. It stays as long as
# one of its files does, or may: the next uninstall must know too that this one was changed.
take_listed() {
	# The x keeps a line break at the end of a name, which a shell drops there.
	real=$(cd -P "$1" && printf '%sx' "$PWD") || return 0
	real=${real%x}
	count=0
	stays=0
	while IFS= read -r line; do
		f=${line#*  }
		in=${f%/*}
		# Not through a link that somebody put in the place of a folder.
		if [ "$(cd -P "$1/$in" 2>/dev/null && printf '%sx' "$PWD")" = "$real${in#.}x" ] && [ -f "$1/$f" ] && [ ! -L "$1/$f" ] &&
			sum=$(sha256sum <"$1/$f") && [ "${sum%% *}" = "${line%%  *}" ] && { [ "$DRY_RUN" = 1 ] || rm -f "$1/$f"; }; then
			GONE="$GONE$1/${f#./}
"
			count=$((count + 1))
		elif ! is_gone "$1/${f#./}" "$1"; then
			stays=1
		fi
	done <"$1/$LIST"
	if [ "$DRY_RUN" = 1 ]; then say "would remove: $count files that $1/$LIST names"; else say "removed: $count files that $1/$LIST names"; fi
	folders=$(sed 's/^[0-9a-f]*  //' "$1/$LIST" | awk -F/ '{ p = $1; for (i = 2; i < NF; i++) { p = p "/" $i; print p } }' | sort -ru)
	if [ "$stays" = 0 ]; then
		take "$1/$LIST"
	else
		# What is left is named by its files, so the list needs no line of its own.
		GONE="$GONE$1/$LIST
"
	fi
	while IFS= read -r sub; do drop_empty "$1/${sub#./}"; done <<EOF
$folders
EOF
}

# Takes the files $2... in the folder $1, which an installer without a list wrote.
take_known() {
	in=$1
	shift
	[ ! -L "$in/bin" ] || return 0
	for f in "$@"; do
		if [ -f "$in/$f" ] && [ ! -L "$in/$f" ]; then take "$in/$f"; fi
	done
	drop_empty "$in/bin" "$in"
}

# Whether the folder $1 has a name that this script gives to the folder of a version, and in it stands what an install
# leaves: a list, the mark of a finished model, a container's two files, or the release's clone. Each release so far has
# written these marks. Sets release, and container to 1 when the name is a container install's.
is_install() {
	release=${1##*/}
	container=0
	case "$release" in
	.stage-*-container)
		release=${release#.stage-}
		release=${release%-container}
		container=1
		;;
	*-container*)
		is_aside "$release" "${release%%-container*}-container" || return 1
		release=${release%%-container*}
		container=1
		;;
	esac
	case "$release" in
	v[0-9]*) ;;
	*) return 1 ;;
	esac
	case "${release#v}" in
	*[!0-9.]*) return 1 ;;
	esac
	for list in "$1/$LIST" "$1"/*/"$LIST" "$1"/.stage-*/"$LIST"; do
		if [ -f "$list" ] && [ ! -L "$list" ]; then return 0; fi
	done
	if [ "$(mark "$1/KIND")" = container ] && mark "$1/IMAGE" >/dev/null; then return 0; fi
	for d in "$1"/* "$1"/.stage-*; do
		! has_mark "$d" "$release" || return 0
	done
	commit=$(pinned_sha "$release") || return 1
	for tree in "$1"/src "$1"/src.tmp "$1"/src.old*; do
		! is_release_clone "$tree" "$release" "$commit" || return 0
	done
	return 1
}

# Takes the folder $1 of one model: by its list, or without one by the names that the earlier installers wrote, and then
# only when it holds the mark of a finished build of the release $2.
take_model() {
	[ -d "$1" ] && [ ! -L "$1" ] || return 0
	if [ -f "$1/$LIST" ] && [ ! -L "$1/$LIST" ]; then
		take_listed "$1"
	elif has_mark "$1" "$2"; then
		take_known "$1" bin/dgx-serve bin/dgx-serve-cuda bin/dgx-weights bin/dgxer COMPLETE
	fi
	drop_empty "$1"
}

# Takes what this script wrote into the folder $1 of a version.
take_version() {
	is_install "$1" || return 0
	if [ -f "$1/$LIST" ] && [ ! -L "$1/$LIST" ]; then
		# It names the command below qwen4 too, so the rules for installs without a list have no place here.
		take_listed "$1"
		drop_empty "$1"
		return 0
	fi
	if [ "$container" = 1 ]; then
		[ ! -d "$1/src" ] || UNLISTED=1
		take_known "$1" KIND IMAGE
		take_model "$1/qwen4" "$release"
		drop_empty "$1"
		return 0
	fi
	commit=
	for d in "$1"/* "$1"/.stage-*; do
		if has_mark "$d" "$release"; then commit=$(mark "$d/COMPLETE" | awk 'NR == 1 { print $2 }') && break; fi
	done
	[ -n "$commit" ] || commit=$(pinned_sha "$release") || commit=
	for tree in "$1"/src "$1"/src.tmp "$1"/src.old*; do
		[ "$tree" = "$1/src.tmp" ] || is_aside "$tree" "$1/src" || continue
		if is_release_clone "$tree" "$release" "$commit"; then take "$tree"; fi
	done
	for m in $ALL_MODELS; do
		if is_build_output "$1/.target-$m"; then take "$1/.target-$m"; fi
		take_model "$1/.stage-$m" "$release"
		for d in "$1/$m" "$1/$m".old*; do
			if is_aside "$d" "$1/$m"; then take_model "$d" "$release"; fi
		done
	done
	drop_empty "$1"
}

# What is left below SHARE, one path a line: of the versions each folder in them, else what lies in SHARE itself. A line
# break in a name is shown as a question mark. A folder that is closed to this user is named itself.
left_over() {
	{
		printf '%s\n' "$GONE"
		find "$SHARE/" -mindepth 1 \( ! -type d -o ! -readable -o ! -executable -o -empty \) -print0 2>/dev/null | tr '\n\000' '?\n'
	} | TOP=$SHARE awk '
		!files && $0 == "" { files = 1; next }
		!files { gone[$0] = 1; next }
		{
			for (p = $0; length(p) > length(ENVIRON["TOP"]);) {
				if (p in gone) next
				if (!sub(/\/[^\/]*$/, "", p)) break
			}
			n = split(substr($0, length(ENVIRON["TOP"]) + 2), part, "/")
			most = part[1] == "versions" ? 3 : 1
			p = ENVIRON["TOP"]
			for (i = 1; i <= n && i <= most; i++) p = p "/" part[i]
			print p
		}' | sort -u
}

do_uninstall() {
	case "$SHARE" in
	*/share/dgxer) ;;
	*) die "refusing to uninstall from $SHARE" ;;
	esac
	if [ ! -d "$SHARE" ]; then
		say "nothing to uninstall: $SHARE does not exist"
		return 0
	fi
	confirm "Remove what this script installed in $SHARE, and its links in $BIN?" || die "not uninstalled"
	images=$(installed_images)
	for f in "$BIN"/*; do
		[ -L "$f" ] || continue
		case "$(readlink "$f")" in
		"$SHARE"/*) run rm -f "$f" ;;
		esac
	done
	GONE=''
	UNLISTED=0
	for f in "$SHARE/current" "$SHARE/previous" "$SHARE/.current.tmp" "$SHARE/.previous.tmp"; do
		if is_switch_link "$f"; then take "$f"; fi
	done
	for f in "$SHARE"/versions/* "$SHARE"/versions/.stage-*; do
		if [ -d "$f" ] && [ ! -L "$f" ] && [ ! -L "$SHARE/versions" ]; then take_version "$f"; fi
	done
	drop_empty "$SHARE/versions" "$SHARE"
	if [ -d "$SHARE" ]; then others=$(left_over); else others=; fi
	if [ -n "$others" ]; then
		say "$SHARE stays: it holds what this script did not write, or what was changed since. Delete it when you no longer need it:"
		say "$others"
		[ "$UNLISTED" = 0 ] || say "The installers before v1.13.1 kept no list of the files in src, so a container install's src stays. It holds no weights unless you put them there."
	fi
	if [ -n "$images" ]; then
		say "These container images stay; docker image ls --digests ${images%%@*} shows their names, and docker image rm removes them:"
		say "$images"
	fi
	weights=$(weights_folders)
	if [ -n "$weights" ]; then
		say "These prepared weights stay (a folder that you chose yourself is not listed); delete them when you no longer need them:"
		say "$weights"
	fi
	if [ "$DRY_RUN" = 1 ]; then
		say "Dry run finished; nothing was removed."
		return 0
	fi
	say "Uninstalled. Rust (rustup self uninstall) and downloaded models (the Hugging Face cache) are left as they were."
}

do_rollback() {
	check_switch_links
	prev=$(readlink "$SHARE/previous" 2>/dev/null) || die "no previous version to roll back to"
	[ -d "$SHARE/$prev" ] || die "the previous version $SHARE/$prev is gone"
	# Everything that can be missing is checked before the switch.
	complete=
	for m in $ALL_MODELS; do [ ! -f "$SHARE/$prev/$m/COMPLETE" ] || complete=1; done
	[ -n "$complete" ] || die "the previous version $SHARE/$prev is not complete; nothing was changed"
	kind=$(kind_of "$prev")
	if [ "$kind" = container ]; then
		IMAGE=$(cat "$SHARE/$prev/IMAGE" 2>/dev/null) || IMAGE=
		[ -n "$IMAGE" ] || die "$SHARE/$prev/IMAGE names no image; nothing was changed"
		command -v docker >/dev/null 2>&1 || die "docker was not found, and $(shown "${prev#versions/}") needs it; nothing was changed"
		rel=${prev#versions/}
		get_image "${rel%-container}"
	fi
	check_bin_conflicts "$kind" "$SHARE/$prev"
	cur=$(readlink "$SHARE/current" 2>/dev/null || true)
	run ln -sfn "$prev" "$SHARE/.current.tmp"
	run mv -Tf "$SHARE/.current.tmp" "$SHARE/current"
	if [ -n "$cur" ]; then
		run ln -sfn "$cur" "$SHARE/.previous.tmp"
		run mv -Tf "$SHARE/.previous.tmp" "$SHARE/previous"
	fi
	link_bins "${prev#versions/}" "$kind"
	to=$(shown "${prev#versions/}") from=$(shown "${cur#versions/}")
	if [ "$DRY_RUN" = 1 ]; then
		say "Dry run finished; nothing was changed. Without --dry-run this switches to $to${cur:+ (from $from)}."
		return 0
	fi
	say "Rolled back to $to${cur:+ (from $from)}."
}

main() {
	set -eu
	CLEAN=
	# A signal ends the script through exit, so that cleanup runs in every shell.
	trap cleanup EXIT
	trap 'exit 129' HUP
	trap 'exit 130' INT
	trap 'exit 143' TERM
	minimums
	REPO_URL_DEFAULT=$(repo_url_default)
	VERSION=
	PREFIX=${HOME:?HOME is not set}/.local
	MODEL=
	KIND=
	YES=0
	DRY_RUN=0
	FETCH_ONLY=0
	NO_SETUP=0
	RECIPES=
	NEW_GROUP=0
	JOINED=0
	ACTION=install
	REPO_URL=${DGXER_REPO_URL:-$REPO_URL_DEFAULT}
	# The line that repeats this run, with its options: without them it could install where an uninstall was meant.
	again="curl -fsSL https://dgxer.com/install.sh | sh"
	[ $# = 0 ] || again="$again -s --"
	for a in "$@"; do
		case "$a" in
		'' | *[!A-Za-z0-9._=/-]*) a=$(quote "$a") ;;
		esac
		again="$again $a"
	done
	while [ $# -gt 0 ]; do
		case "$1" in
		--container | --from-source)
			case "$KIND" in
			'' | "${1#--}") KIND=${1#--} ;;
			*) die "--container and --from-source exclude each other" ;;
			esac
			;;
		--version=*) VERSION=${1#*=} ;;
		--version) VERSION=${2:?--version needs a value}; shift ;;
		--prefix=*) PREFIX=${1#*=} ;;
		--prefix) PREFIX=${2:?--prefix needs a value}; shift ;;
		--model=*) MODEL=${1#*=} ;;
		--model) MODEL=${2:?--model needs a value}; shift ;;
		--recipe=*) RECIPES="$RECIPES ${1#*=}" ;;
		--recipe) RECIPES="$RECIPES ${2:?--recipe needs a value}"; shift ;;
		--no-setup) NO_SETUP=1 ;;
		--yes | -y) YES=1 ;;
		--dry-run) DRY_RUN=1 ;;
		--fetch-only) FETCH_ONLY=1 ;;
		--uninstall) ACTION=uninstall ;;
		--rollback) ACTION=rollback ;;
		-h | --help) usage "$0"; exit 0 ;;
		*) die "unknown option '$1' (see --help)" ;;
		esac
		shift
	done
	# Under sudo, HOME is root's, and so would be everything installed. SUDO_USER first: id runs only when it is set.
	if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ] && [ "$(id -u)" = 0 ]; then
		die "do not run this with sudo: it would install into root's home. Run it as $SUDO_USER: $again"
	fi
	case "$PREFIX" in
	/*) PREFIX=${PREFIX%/} ;;
	*) die "--prefix must be an absolute path (got '$PREFIX')" ;;
	esac
	BIN=$PREFIX/bin
	SHARE=$PREFIX/share/dgxer
	[ "$DRY_RUN" = 1 ] && say "dry run: nothing will be changed"
	[ "$FETCH_ONLY" = 0 ] || [ "$ACTION" = install ] || die "--fetch-only does not go with --$ACTION"
	[ -z "$KIND" ] || [ "$ACTION" = install ] || die "--$KIND chooses what to install; it does not go with --$ACTION"
	case "$RECIPES" in
	*[!A-Za-z0-9._\ -]*) die "--recipe takes a recipe's name (got '$RECIPES')" ;;
	esac
	[ -z "$RECIPES" ] || [ "$NO_SETUP" = 0 ] || die "--recipe is for dgxer setup, and --no-setup leaves that out"
	case "$ACTION" in
	uninstall) refuse_if_running; do_uninstall; exit 0 ;;
	rollback) refuse_if_running; do_rollback; exit 0 ;;
	esac
	case "$KIND" in
	container) ;;
	from-source) KIND=source ;;
	*)
		KIND=$(kind_of "$(readlink "$SHARE/current" 2>/dev/null)")
		if [ "$KIND" = source ]; then
			say "$PREFIX holds a source install, so this builds from source (--container switches to the prebuilt container)"
		fi
		KIND=${KIND:-container}
		;;
	esac
	if [ "$KIND" = container ] && [ -n "$MODEL" ]; then
		say "note: --model $MODEL has no effect on a container install: the image serves every model"
	fi
	read_models
	VERSION=${VERSION:-$(default_version)}
	if ! printf '%s\n' "$VERSION" | grep -Eq '^v[0-9]+\.[0-9]+(\.[0-9]+)?$'; then
		die "--version must look like vX.Y.Z (got '$VERSION')"
	fi
	case " $MODELS " in
	*" muse "*) version_ge "${VERSION#v}" "$MUSE_SINCE" || die "release $VERSION has no muse: it came with v$MUSE_SINCE (--model $MODEL)" ;;
	esac
	SHA=$(pinned_sha "$VERSION") || die "this script does not know release $VERSION; get the newest install.sh, or pick one of: v1.13.1 v1.13 v1.12.2 v1.12.1 v1.12 v1.11 v1.10 v1.9 v1.8 v1.7 v1.6 v1.5 v1.4 v1.3 v1.2 v1.1.1 v1.1"
	if [ "$KIND" = container ]; then
		main_container
	else
		main_source
	fi
}

# The release that runs already is not touched, so its servers may go on. Fetching touches no installed release.
refuse_unless_current() {
	[ "$FETCH_ONLY" = 0 ] || return 0
	[ "$(readlink "$SHARE/current" 2>/dev/null)" = "versions/$name" ] && container_complete || refuse_if_running
}

main_container() {
	digest=$(pinned_digest "$VERSION") ||
		die "release $VERSION has no container install in this script (they start with v1.10); add --from-source to build it on this machine"
	IMAGE=${DGXER_IMAGE_REPO:-$(image_repo_default)}@$digest
	name=$VERSION-container
	VDIR=$SHARE/versions/$name
	refuse_unless_current
	say "installing dgxer $VERSION (prebuilt container) into $PREFIX"
	preflight_container
	# Docker answers only now, so only now it shows the servers that run.
	[ "$JOINED" = 0 ] || refuse_unless_current
	check_switch_links
	check_bin_conflicts container
	say "This will: pull the image (under 1 GB), copy the dgxer command to $VDIR and link it in $BIN."
	sudo_line="It uses no sudo."
	[ "$JOINED" = 0 ] || sudo_line="Nothing more needs sudo."
	say "$sudo_line Models come later, and only after dgxer setup has shown you what it will do."
	get_image "$VERSION"
	check_gpu_in_container
	if fetched; then return 0; fi
	install_container
	switch_to "$name"
	link_bins "$name" container
	finish "$name" container
}

# With --fetch-only the run ends here.
fetched() {
	[ "$FETCH_ONLY" = 1 ] || return 1
	say "install: $VERSION is fetched; nothing was installed"
}

main_source() {
	VDIR=$SHARE/versions/$VERSION
	[ "$FETCH_ONLY" = 1 ] || refuse_if_running
	say "installing dgxer $VERSION ($MODELS) into $PREFIX"
	preflight_source
	ensure_rust
	check_remote_tag
	fetch_source
	check_switch_links
	check_bin_conflicts source
	if fetched; then return 0; fi
	for m in $MODELS; do
		build_model "$m"
	done
	switch_to "$VERSION"
	link_bins "$VERSION" source
	finish "$VERSION" source
}

main "$@"
