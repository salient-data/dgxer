#!/bin/sh
# dgxer installer: builds dgxer from source on an NVIDIA DGX Spark (GB10) and installs it under a prefix.
#
#   sh install.sh [options]
#   curl -fsSL <url of this file> | sh -s -- [options]
#
# Options:
#   --version vX.Y.Z   the release to install (default: the newest release this script pins, see pinned_sha)
#   --prefix DIR       install root, an absolute path (default: ~/.local)
#   --model M          qwen4, qwen38 or both (default: qwen4); a build serves one model
#   --yes              answer yes to every question (installing Rust, uninstalling)
#   --dry-run          check the host and print every step; change nothing and fetch nothing
#                      (it reads the release tag's commit with git ls-remote)
#   --uninstall        remove what this script installed under the prefix
#   --rollback         switch back to the previously installed version, without a rebuild
#   -h, --help         print this help
#
# What it does: checks the host (Linux aarch64, a GB10 GPU, the NVIDIA driver and nvcc at their minimum versions,
# free disk, memory, git, curl and a C compiler); installs Rust with rustup only if cargo is missing and you agree;
# clones the release tag and checks its commit against the one pinned here; builds each model with cargo; and links
# the binaries into PREFIX/bin. Each version is kept side by side in PREFIX/share/dgxer/versions/<tag>; the links
# switch to a new version only after its build succeeds, and the previous version stays for --rollback. Running
# the script again with a newer --version upgrades in place.
#
# What it never does: run sudo (it prints the apt-get line instead), download a model, ask for or store a token,
# or send telemetry.
#
# Every line of this file before the last one only defines functions: a download cut off part-way runs nothing.

# The source repository. DGXER_REPO_URL replaces it (a mirror); the pinned commits are checked either way.
repo_url_default() { echo https://github.com/salient-data/dgxer.git; }

# The newest release this script installs by default.
default_version() { echo v1.9; }

# The commit each release tag must point to. The script refuses a tag it does not list, and a tag whose commit
# differs. A release adds its line here after it is tagged (the tagged tree cannot contain its own commit).
pinned_sha() {
	case "$1" in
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

# Minimums: the toolchain dgxer releases are built and verified with (nvcc 13.0 compiles the sm_121a kernels; the
# 580 driver runs them), the disk a release build needs (one model's release target directory measured 2.1-3.2 GB;
# the floor leaves room for the sources, Rust's crates and the binaries) and a GB10's memory.
minimums() {
	DRIVER_MIN=580
	NVCC_MIN=13.0
	DISK_MIN_GIB_ONE=20
	DISK_MIN_GIB_BOTH=25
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
		say "usage: install.sh [--version vX.Y.Z] [--prefix DIR] [--model qwen4|qwen38|both] [--yes] [--dry-run] [--uninstall] [--rollback]"
	fi
}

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

# Checks the host and lists every failed requirement at once. Read-only.
preflight() {
	fails=0
	fail() {
		err "requirement: $*"
		fails=$((fails + 1))
	}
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
	nvcc=$(find_nvcc) || nvcc=
	if [ -n "$nvcc" ]; then
		# The kernel build reads CUDA_HOME (default /usr/local/cuda): point it at the nvcc found.
		CUDA_HOME=$(dirname "$(dirname "$nvcc")")
		export CUDA_HOME
		nv=$("$nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -n 1)
		if [ -z "$nv" ] || ! version_ge "$nv" "$NVCC_MIN"; then
			fail "CUDA nvcc $NVCC_MIN or newer is required (found $nvcc: ${nv:-unknown version})"
		fi
	else
		fail "nvcc was not found (looked in ${CUDA_HOME:-/usr/local/cuda}/bin and PATH): CUDA $NVCC_MIN or newer is required; set CUDA_HOME if it is elsewhere"
	fi
	need=$DISK_MIN_GIB_ONE
	[ "$MODEL" = both ] && need=$DISK_MIN_GIB_BOTH
	where=$(existing_parent "$SHARE")
	free_kib=$(df -Pk "$where" 2>/dev/null | awk 'NR == 2 { print $4 }')
	if [ -z "$free_kib" ]; then
		fail "could not read the free disk space at $where"
	elif [ "$free_kib" -lt $((need * 1048576)) ]; then
		fail "$need GiB of free disk is required at $where, which has $((free_kib / 1048576)) GiB free (--model $MODEL). Why: a model's release build directory measured 2.1-3.2 GB while it builds, and the floor adds room for the sources, Rust's crates, the binaries and the previous version kept for --rollback"
	fi
	mem_kib=$(awk '/^MemTotal:/ { print $2 }' "${DGXER_INSTALL_MEMINFO:-/proc/meminfo}" 2>/dev/null) || mem_kib=
	if [ -z "$mem_kib" ]; then
		fail "could not read the memory size"
	elif [ "$mem_kib" -lt $((MEM_MIN_GIB * 1048576)) ]; then
		fail "$MEM_MIN_GIB GiB of memory is required (this host has $((mem_kib / 1048576)) GiB)"
	fi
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

# Clones the tag into VDIR/src, or reuses a clean clone already at the pinned commit.
fetch_source() {
	src=$VDIR/src
	if [ -d "$src/.git" ] && [ "$(git -C "$src" rev-parse HEAD 2>/dev/null)" = "$SHA" ] &&
		[ -z "$(git -C "$src" status --porcelain 2>/dev/null)" ]; then
		say "source: reusing $src"
		return 0
	fi
	run mkdir -p "$VDIR"
	run rm -rf "$src" "$src.tmp"
	run git clone --quiet --depth 1 --branch "$VERSION" "$REPO_URL" "$src.tmp"
	if [ "$DRY_RUN" = 1 ]; then
		say "would check: the clone's HEAD is $SHA"
	else
		head=$(git -C "$src.tmp" rev-parse HEAD)
		if [ "$head" != "$SHA" ]; then
			rm -rf "$src.tmp"
			die "the clone of $VERSION is at $head, not the pinned $SHA; removed it"
		fi
	fi
	run mv "$src.tmp" "$src"
}

# The binaries a release builds: lines of "bin|example PACKAGE TARGET INSTALLED-NAME". A source tree may list its
# own in tools/install-bins.txt (a release that adds a binary adds it there); otherwise these three.
bin_list() {
	if [ -f "$VDIR/src/tools/install-bins.txt" ]; then
		grep -v '^[[:space:]]*\(#\|$\)' "$VDIR/src/tools/install-bins.txt"
	else
		say "bin dgx-server dgx-serve dgx-serve"
		say "bin dgx-serving dgx-serve-cuda dgx-serve-cuda"
		say "example dgx-loader weights dgx-weights"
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
	run mkdir -p "$stage/bin"
	if [ "$DRY_RUN" = 1 ] && [ ! -d "$VDIR/src" ]; then
		say "note: the clone's tools/install-bins.txt, if it has one, replaces the binary list below"
	fi
	lines=$(bin_list)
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
	fi
	run rm -rf "$VDIR/$m"
	run mv "$stage" "$VDIR/$m"
	run rm -rf "$target"
}

# Points SHARE/current at VDIR (and SHARE/previous at the old current) with atomic renames.
switch_to() {
	new=versions/$1
	old=$(readlink "$SHARE/current" 2>/dev/null || true)
	if [ "$old" = "$new" ]; then
		say "switch: $1 is already the current version"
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
# model's (qwen4 when the version holds it). Removes links into SHARE that point at nothing. Never replaces a file
# that is not one of these links.
link_bins() {
	vdir=$SHARE/versions/$1
	VDIR=$vdir
	run mkdir -p "$BIN"
	# The models the version holds; a dry run adds the ones it would have built.
	models=
	for m in qwen4 qwen38; do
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
		[ -n "$names" ] || names=$(bin_list | awk '{ print $4 }')
		for n in $names; do
			link "$SHARE/current/$m/bin/$n" "$BIN/$n-$m"
			if [ "$m" = "$default" ]; then link "$SHARE/current/$m/bin/$n" "$BIN/$n"; fi
		done
	done
	for f in "$BIN"/*; do
		[ -L "$f" ] || continue
		case "$(readlink "$f")" in
		"$SHARE"/*) [ -e "$f" ] || run rm -f "$f" ;;
		esac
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

# Before any build or switch: every link this install will make must be free, so a run never stops half-switched.
check_bin_conflicts() {
	names=$(bin_list | awk '{ print $4 }')
	taken=
	for n in $names; do
		for f in "$BIN/$n" "$BIN/$n-qwen4" "$BIN/$n-qwen38"; do
			ours_or_free "$f" || taken="$taken $f"
		done
	done
	[ -z "$taken" ] || die "these exist and were not installed by this script; move them away, then run again:$taken"
}

link() {
	ours_or_free "$2" || die "$2 exists and was not installed by this script; move it away, then run again"
	run ln -sfn "$1" "$2"
}

next_steps() {
	vdir=$SHARE/versions/$1
	say ""
	if [ "$DRY_RUN" = 1 ]; then
		say "Dry run finished; nothing was changed. Without --dry-run this installs dgxer $1 in $vdir, linked from $BIN."
		return 0
	fi
	say "dgxer $1 is installed in $vdir, linked from $BIN."
	case ":$PATH:" in
	*":$BIN:"*) ;;
	*) say "Add $BIN to PATH, for example: export PATH=\"$BIN:\$PATH\"" ;;
	esac
	if [ -e "$BIN/dgxer" ] || grep -qs '[[:space:]]dgxer$' "$vdir/src/tools/install-bins.txt"; then
		say "Next: prepare the weights and serve them as the README's quickstart shows ($vdir/src/README.md)."
		say "To see the settings each configuration uses:"
		say "  dgxer recipe list"
		say "  dgxer recipe show qwen4"
	else
		say "This release has no dgxer command. Its README ($vdir/src/README.md) prepares the weights and"
		say "serves them with Docker images built from that source tree; this script did not build the images."
	fi
	say "Give each request \"max_tokens\": 2048 or more: at the default reasoning effort, thinking counts toward max_tokens."
	say "This script downloaded no model."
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

# Installing, rolling back and uninstalling all refuse while a binary from this install is running.
refuse_if_running() {
	busy=$(running_servers)
	[ -z "$busy" ] || die "stop the dgxer processes running from $SHARE first, then run again: $busy"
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
	confirm "Remove $SHARE and its links in $BIN?" || die "not uninstalled"
	for f in "$BIN"/*; do
		[ -L "$f" ] || continue
		case "$(readlink "$f")" in
		"$SHARE"/*) run rm -f "$f" ;;
		esac
	done
	run rm -rf "$SHARE"
	if [ "$DRY_RUN" = 1 ]; then
		say "Dry run finished; nothing was removed."
		return 0
	fi
	say "Uninstalled. Rust (rustup self uninstall) and downloaded models (the Hugging Face cache) are left as they were."
}

do_rollback() {
	prev=$(readlink "$SHARE/previous" 2>/dev/null) || die "no previous version to roll back to"
	[ -d "$SHARE/$prev" ] || die "the previous version $SHARE/$prev is gone"
	cur=$(readlink "$SHARE/current" 2>/dev/null || true)
	run ln -sfn "$prev" "$SHARE/.current.tmp"
	run mv -Tf "$SHARE/.current.tmp" "$SHARE/current"
	if [ -n "$cur" ]; then
		run ln -sfn "$cur" "$SHARE/.previous.tmp"
		run mv -Tf "$SHARE/.previous.tmp" "$SHARE/previous"
	fi
	link_bins "${prev#versions/}"
	if [ "$DRY_RUN" = 1 ]; then
		say "Dry run finished; nothing was changed. Without --dry-run this switches to ${prev#versions/}${cur:+ (from ${cur#versions/})}."
		return 0
	fi
	say "Rolled back to ${prev#versions/}${cur:+ (from ${cur#versions/})}."
}

main() {
	set -eu
	minimums
	REPO_URL_DEFAULT=$(repo_url_default)
	VERSION=
	PREFIX=${HOME:?HOME is not set}/.local
	MODEL=qwen4
	YES=0
	DRY_RUN=0
	ACTION=install
	REPO_URL=${DGXER_REPO_URL:-$REPO_URL_DEFAULT}
	while [ $# -gt 0 ]; do
		case "$1" in
		--version=*) VERSION=${1#*=} ;;
		--version) VERSION=${2:?--version needs a value}; shift ;;
		--prefix=*) PREFIX=${1#*=} ;;
		--prefix) PREFIX=${2:?--prefix needs a value}; shift ;;
		--model=*) MODEL=${1#*=} ;;
		--model) MODEL=${2:?--model needs a value}; shift ;;
		--yes | -y) YES=1 ;;
		--dry-run) DRY_RUN=1 ;;
		--uninstall) ACTION=uninstall ;;
		--rollback) ACTION=rollback ;;
		-h | --help) usage "$0"; exit 0 ;;
		*) die "unknown option '$1' (see --help)" ;;
		esac
		shift
	done
	case "$PREFIX" in
	/*) PREFIX=${PREFIX%/} ;;
	*) die "--prefix must be an absolute path (got '$PREFIX')" ;;
	esac
	BIN=$PREFIX/bin
	SHARE=$PREFIX/share/dgxer
	[ "$DRY_RUN" = 1 ] && say "dry run: nothing will be changed"
	refuse_if_running
	case "$ACTION" in
	uninstall) do_uninstall; exit 0 ;;
	rollback) do_rollback; exit 0 ;;
	esac
	case "$MODEL" in
	qwen4 | qwen38) MODELS=$MODEL ;;
	both) MODELS="qwen4 qwen38" ;;
	*) die "--model must be qwen4, qwen38 or both (got '$MODEL')" ;;
	esac
	VERSION=${VERSION:-$(default_version)}
	if ! printf '%s\n' "$VERSION" | grep -Eq '^v[0-9]+\.[0-9]+(\.[0-9]+)?$'; then
		die "--version must look like vX.Y.Z (got '$VERSION')"
	fi
	SHA=$(pinned_sha "$VERSION") || die "this script does not know release $VERSION; get the newest install.sh, or pick one of: v1.9 v1.8 v1.7 v1.6 v1.5 v1.4 v1.3 v1.2 v1.1.1 v1.1"
	VDIR=$SHARE/versions/$VERSION
	say "installing dgxer $VERSION ($MODELS) into $PREFIX"
	preflight
	ensure_rust
	check_remote_tag
	fetch_source
	check_bin_conflicts
	for m in $MODELS; do
		build_model "$m"
	done
	switch_to "$VERSION"
	link_bins "$VERSION"
	next_steps "$VERSION"
}

main "$@"
