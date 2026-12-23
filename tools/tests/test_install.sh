#!/bin/sh
# Dry-run tests of install.sh. Every case runs install.sh --dry-run (or a refusal that stops before any
# change) in a scratch HOME, with a PATH that holds only links to a few real utilities plus stubs for uname,
# nvidia-smi, nvcc, df, git, curl, cc, cargo and sudo. The stubs log every call; a case fails if anything but
# `git ls-remote` was called, or if the scratch HOME changed. Each case's output (scratch paths written as <W>)
# and exit code must equal tools/tests/install-golden/<case>.out.
#
#   tools/tests/test_install.sh                  run every case (no network)
#   tools/tests/test_install.sh --update-golden  rewrite the golden files (read the diff before committing)
#   tools/tests/test_install.sh --live           also read the public repo's pinned tags with the real git
#                                                ls-remote (network: one read per pinned tag; nothing else)
# shellcheck disable=SC2016 # the stub bodies and the piped runner are literal shell text, expanded where they run
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
INSTALL=$ROOT/install.sh
GOLDEN=$ROOT/tools/tests/install-golden
UPDATE=0
LIVE=0
for a in "$@"; do
	case "$a" in
	--update-golden) UPDATE=1 ;;
	--live) LIVE=1 ;;
	*) echo "usage: $0 [--update-golden] [--live]" >&2; exit 2 ;;
	esac
done
WORK=$(mktemp -d "${TMPDIR:-/tmp}/dgxer-install-test.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
RESULTS=$WORK/results
: >"$RESULTS"
REAL_TOOLS="sh awk sed grep head dirname mkdir ln mv rm cat cp chmod readlink ls env tr sort"
# The commands a dry run may call: the read-only host checks, git ls-remote, and git rev-parse/status on an
# existing clone. Anything else fails the case.
ALLOWED='^(uname|nvidia-smi|nvcc|df) |^git ls-remote |^git -C [^ ]* (rev-parse HEAD|status --porcelain)$'

# Cases run in subshells (for their environment), so results go to a file.
pass() { echo pass >>"$RESULTS"; echo "ok   $1"; }
bad() { echo fail >>"$RESULTS"; echo "FAIL $1: $2"; }

# Writes the stubs into $1/path (and nvcc into $1/cuda/bin), leaving out the names in $NO_STUBS.
setup_stubs() {
	C=$1
	mkdir -p "$C/path" "$C/cuda/bin" "$C/home"
	for t in $REAL_TOOLS; do ln -s "$(command -v "$t")" "$C/path/$t"; done
	stub() { # name, body
		case " ${NO_STUBS:-} " in *" $1 "*) return 0 ;; esac
		f=$C/path/$1
		[ "$1" = nvcc ] && f=$C/cuda/bin/nvcc
		printf '#!/bin/sh\necho "%s $*" >> "$STUB_LOG"\n%s\n' "$1" "$2" >"$f"
		chmod +x "$f"
	}
	stub uname 'case "$1" in -s) echo "${STUB_OS:-Linux}" ;; -m) echo "${STUB_ARCH:-aarch64}" ;; esac'
	stub nvidia-smi 'case "$*" in *name*) echo "${STUB_GPU:-NVIDIA GB10}" ;; *driver_version*) echo "${STUB_DRIVER:-580.196.07}" ;; esac'
	stub nvcc 'echo "nvcc: NVIDIA (R) Cuda compiler driver"; echo "Cuda compilation tools, release ${STUB_NVCC:-13.0}, V${STUB_NVCC:-13.0}.88"'
	stub df 'echo "Filesystem 1024-blocks Used Available Capacity Mounted on"; echo "/dev/nvme0n1p2 3900000000 3400000000 ${STUB_DISK_KB:-438000000} 89% /"'
	stub git 'case "$1" in -C) case "$3" in rev-parse) echo "${STUB_SRC_HEAD:-}" ;; esac ;; ls-remote) case "${STUB_TAG_SHA:-pinned}" in none) exit 0 ;; pinned) case "$3" in *v1.9*) s=5681f96f5155d06c219d7b0e48f93baf9984b213 ;; *v1.8*) s=b4c731ed8ca311820eebd375bbfc9ca8056fdb04 ;; *v1.7*) s=6a3cf90e53f48bcfb5ed610ef09803a38edbb7b1 ;; *v1.6*) s=9e86cfeb338d237b3b32907f4de5d382de1c3ece ;; *v1.5*) s=1c56acf3e7306bd2e6d2d492a0b13730a98c26c2 ;; *v1.4*) s=d8b9849974ac3b765f54d24f7421db54b3e03b9a ;; *v1.3*) s=8cadef71872322302236dd9384dade296c2fd7d6 ;; *v1.2*) s=aa77e41c8a2ed93b42b8e0eb3d4e6f3f28c98608 ;; *v1.1.1*) s=a491300bdb06bb209f59301f891763befed982a7 ;; *v1.1*) s=e3aeffeffb48cfc2a7e9b46fae9923489c6f9973 ;; esac ;; *) s=$STUB_TAG_SHA ;; esac; printf "%s\t%s\n" "$s" "$3" ;; esac'
	for t in curl cc cargo sudo rustup; do stub "$t" 'exit 0'; done
	[ "${STUB_RUSTUP:-}" = 1 ] || rm -f "$C/path/rustup"
	printf 'MemTotal:       %s kB\n' "${STUB_MEM_KB:-125000000}" >"$C/meminfo"
	: >"$C/log"
}

# A prior install under $1/home/.local, as install.sh lays it out: versions given in $SEED_VERSIONS (each with the
# models in $SEED_MODELS), current -> $SEED_CURRENT, previous -> $SEED_PREVIOUS, and the bin links.
seed() {
	S=$1/home/.local/share/dgxer
	B=$1/home/.local/bin
	mkdir -p "$S/versions" "$B"
	for v in $SEED_VERSIONS; do
		mkdir -p "$S/versions/$v/src/.git"
		for m in ${SEED_MODELS:-qwen4}; do
			mkdir -p "$S/versions/$v/$m/bin"
			for n in dgx-serve dgx-serve-cuda dgx-weights; do : >"$S/versions/$v/$m/bin/$n"; done
			echo "$v sha" >"$S/versions/$v/$m/COMPLETE"
		done
	done
	ln -s "versions/$SEED_CURRENT" "$S/current"
	[ -z "${SEED_PREVIOUS:-}" ] || ln -s "versions/$SEED_PREVIOUS" "$S/previous"
	# shellcheck disable=SC2086 # split the model list into words
	set -- ${SEED_MODELS:-qwen4}
	for m in "$@"; do
		for n in dgx-serve dgx-serve-cuda dgx-weights; do
			ln -s "$S/current/$m/bin/$n" "$B/$n-$m"
			[ "$m" != "$1" ] || ln -s "$S/current/$m/bin/$n" "$B/$n"
		done
	done
	ln -s /usr/bin/true "$B/someone-elses-tool"
	echo keep >"$B/a-regular-file"
}

snapshot() {
	(cd "$1" && find . | sort | while read -r f; do
		if [ -L "$f" ]; then echo "$f -> $(readlink "$f")"; else echo "$f"; fi
	done)
}

# check NAME WANT_RC ARGS...: runs install.sh with $RUN (default /bin/sh) in a fresh scratch case.
check() {
	name=$1 want=$2
	shift 2
	C=$WORK/$name
	setup_stubs "$C"
	[ -z "${SEED_VERSIONS:-}" ] || seed "$C"
	[ "${LIVE_GIT:-}" != 1 ] || ln -sf "$(command -v git)" "$C/path/git"
	spid=
	if [ "${SEED_RUNNING:-}" = 1 ]; then
		# A "server" from the seeded install: a copy of sleep at the dgx-serve-cuda path, stopped below.
		srv=$C/home/.local/share/dgxer/versions/$SEED_CURRENT/qwen4/bin/dgx-serve-cuda
		rm -f "$srv"
		cp "$(command -v sleep)" "$srv"
		chmod 755 "$srv"
		"$srv" 60 &
		spid=$!
		sleep 0.2
	fi
	if [ "${PARENT_DGXER:-}" = 1 ]; then
		# As `dgxer update` runs it: install.sh's parent is the install's own dgxer (here a copy of sh at that path,
		# which runs install.sh as a child and waits).
		par=$C/home/.local/share/dgxer/versions/$SEED_CURRENT/qwen4/bin/dgxer
		rm -f "$par"
		cp "$(command -v sh)" "$par"
		chmod 755 "$par"
	fi
	before=$(snapshot "$C/home")
	if [ "${PARENT_DGXER:-}" = 1 ]; then
		set -- "$par" -c '/bin/sh "$0" "$@"; rc=$?; exit $rc' "$INSTALL" "$@"
	elif [ -n "${PIPE:-}" ]; then
		# As `curl ... | sh -s -- ARGS`: the script arrives on stdin.
		set -- /bin/sh -c 'cat "$0" | /bin/sh -s -- "$@"' "$INSTALL" "$@"
	else
		# shellcheck disable=SC2086 # RUN may be "busybox ash"
		set -- ${RUN:-/bin/sh} "$INSTALL" "$@"
	fi
	rc=0
	out=$(cd "$C" && env -i HOME="$C/home" PATH="$C/path" CUDA_HOME="$C/cuda" \
		DGXER_INSTALL_MEMINFO="$C/meminfo" STUB_LOG="$C/log" STUB_OS="${STUB_OS:-}" STUB_ARCH="${STUB_ARCH:-}" \
		STUB_GPU="${STUB_GPU:-}" STUB_DRIVER="${STUB_DRIVER:-}" STUB_NVCC="${STUB_NVCC:-}" \
		STUB_DISK_KB="${STUB_DISK_KB:-}" STUB_TAG_SHA="${STUB_TAG_SHA:-}" STUB_SRC_HEAD="${STUB_SRC_HEAD:-}" "$@" 2>&1) || rc=$?
	if [ -n "$spid" ]; then kill "$spid" 2>/dev/null || true; wait "$spid" 2>/dev/null || true; fi
	out=$(printf '%s\nrc=%s\n' "$out" "$rc" | sed -e "s#$WORK/$name#<W>#g" -e 's/pid [0-9][0-9]*/pid <PID>/g')
	after=$(snapshot "$C/home")
	calls=$(grep -Ev "$ALLOWED" "$C/log" || true)
	gold=$GOLDEN/${GOLD:-$name}.out
	if [ "$UPDATE" = 1 ] && [ -z "${GOLD:-}" ]; then printf '%s\n' "$out" >"$gold"; fi
	if [ "$rc" != "$want" ]; then
		bad "$name" "exit $rc, want $want"; printf '%s\n' "$out" | sed 's/^/     | /'
	elif [ "$before" != "$after" ]; then
		bad "$name" "the scratch HOME changed"
	elif [ -n "$calls" ]; then
		bad "$name" "a dry run called more than the host checks and git ls-remote: $(echo "$calls" | tr '\n' ';')"
	elif [ "${LIVE_GIT:-}" != 1 ] && [ "$out" != "$(cat "$gold" 2>/dev/null)" ]; then
		bad "$name" "output differs from $gold"
		printf '%s\n' "$out" | diff "$gold" - | sed 's/^/     | /' | head -20
	else
		pass "$name"
	fi
}

mkdir -p "$GOLDEN"

# The plans.
check dry-default 0 --dry-run
check dry-both-v1.1 0 --dry-run --model both --version v1.1
check dry-qwen38-prefix 0 --dry-run --model=qwen38 --prefix "$WORK/dry-qwen38-prefix/opt/dgxer/"
(RUN=/usr/bin/dash GOLD=dry-default check dry-default-dash 0 --dry-run)
# (busybox ash is not used: it runs its own df, awk and uname applets ahead of PATH, so the stubs do not apply.)
(RUN="/bin/bash --posix" GOLD=dry-default check dry-default-bash-posix 0 --dry-run)
(PIPE=1 GOLD=dry-default check dry-default-piped 0 --dry-run)
check help 0 --help
(NO_STUBS=cargo check dry-no-rust-yes 0 --dry-run --yes)
(NO_STUBS=cargo check dry-no-rust-ask 0 --dry-run)

# Preflight refusals: each names the missing requirement; none changes anything.
(STUB_ARCH=x86_64 check refuse-x86 1 --dry-run)
(STUB_OS=Darwin STUB_ARCH=arm64 check refuse-darwin 1 --dry-run)
(NO_STUBS=nvidia-smi check refuse-no-driver 1 --dry-run)
(STUB_GPU="NVIDIA H100 80GB HBM3" check refuse-not-gb10 1 --dry-run)
(STUB_DRIVER=575.51.03 check refuse-driver-low 1 --dry-run)
(STUB_NVCC=12.8 check refuse-nvcc-low 1 --dry-run)
(NO_STUBS=nvcc check refuse-no-nvcc 1 --dry-run)
(STUB_DISK_KB=10485760 check refuse-disk-low 1 --dry-run)
(STUB_DISK_KB=23068672 check dry-disk-22g-one-model 0 --dry-run)
(STUB_DISK_KB=23068672 check refuse-disk-22g-both 1 --dry-run --model both)
(STUB_MEM_KB=67108864 check refuse-mem-low 1 --dry-run)
(NO_STUBS="git curl cc" check refuse-no-tools 1 --dry-run)
(STUB_ARCH=x86_64 NO_STUBS="nvidia-smi nvcc git" STUB_MEM_KB=8000000 STUB_DISK_KB=1000 check refuse-everything 1 --dry-run)

# Arguments and the pinned source.
check refuse-unknown-version 1 --dry-run --version v9.9.9
check refuse-bad-version 1 --dry-run --version 1.2
check refuse-bad-model 1 --dry-run --model qwen5
check refuse-relative-prefix 1 --dry-run --prefix opt
check refuse-unknown-option 1 --dry-run --force
(STUB_TAG_SHA=0000000000000000000000000000000000000000 check refuse-tag-moved 1 --dry-run)
(STUB_TAG_SHA=none check refuse-tag-missing 1 --dry-run)

# Against a prior install (seeded by this harness, not by install.sh).
(SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 check dry-upgrade 0 --dry-run --version v1.1.1)
V11=e3aeffeffb48cfc2a7e9b46fae9923489c6f9973
(SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 STUB_SRC_HEAD=$V11 check dry-same-version 0 --dry-run --version v1.1)
(SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 STUB_SRC_HEAD=$V11 check dry-add-model 0 --dry-run --version v1.1 --model both)
(SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 STUB_SRC_HEAD=0000000 check dry-reclone-stale-src 0 --dry-run --version v1.1)
(SEED_VERSIONS="v1.1 v1.1.1" SEED_CURRENT=v1.1.1 SEED_PREVIOUS=v1.1 check dry-rollback 0 --dry-run --rollback)
(SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 check refuse-rollback-none 1 --dry-run --rollback)
(SEED_VERSIONS="v1.1 v1.1.1" SEED_CURRENT=v1.1.1 SEED_PREVIOUS=v1.1 SEED_MODELS="qwen4 qwen38" check dry-uninstall 0 --dry-run --uninstall)
check dry-uninstall-nothing 0 --dry-run --uninstall

# A dry run has installed and fetched nothing, so it must not say that dgxer is installed, nor what the release holds.
# (Each dry case's output equals its golden file, checked above.)
claims=$(grep -lE 'dgxer v[0-9.]+ is installed|has no dgxer command|^Next: |^Uninstalled|^Rolled back' "$GOLDEN"/dry-*.out || true)
if [ -z "$claims" ]; then pass dry-claims-nothing; else bad dry-claims-nothing "a dry run speaks as if it had installed: $(echo "$claims" | sed 's#.*/##' | tr '\n' ' ')"; fi

# A binary from the install is running: install, rollback and uninstall all refuse (the dgxer update safety rule).
(SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 SEED_RUNNING=1 check refuse-running-upgrade 1 --dry-run --version v1.1.1)
(SEED_VERSIONS="v1.1 v1.1.1" SEED_CURRENT=v1.1.1 SEED_PREVIOUS=v1.1 SEED_RUNNING=1 check refuse-running-rollback 1 --dry-run --rollback)
(SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 SEED_RUNNING=1 check refuse-running-uninstall 1 --dry-run --uninstall)
# Run by the install's own dgxer (dgxer update): that parent is not a server, so the upgrade goes ahead; a server
# running beside it still refuses.
(SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 PARENT_DGXER=1 check dry-upgrade-from-dgxer 0 --dry-run --version v1.1.1)
(SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 PARENT_DGXER=1 SEED_RUNNING=1 check refuse-running-from-dgxer 1 --dry-run --version v1.1.1)

# A file in PREFIX/bin that install.sh did not make is never replaced.
C=$WORK/refuse-foreign-file
mkdir -p "$C/home/.local/bin"
echo mine >"$C/home/.local/bin/dgx-serve"
check refuse-foreign-file 1 --dry-run

# Real runs (no --dry-run) in one scratch HOME, with a git that clones by writing a fake tree and a cargo that
# builds by writing a script that prints its name and DGX_MODEL. No network: curl, sudo and rustup must never be
# called. The real ~/.local/bin and ~/.local/share are snapshotted before and after.
real_stubs() {
	C=$1
	cat >"$C/path/git" <<'STUB'
#!/bin/sh
echo "git $*" >> "$STUB_LOG"
case "$1" in
-C) case "$3" in rev-parse) cat "$2/.git/HEAD_SHA" 2>/dev/null ;; esac ;;
clone)
	for a; do dest=$a; done
	tag=; prev=
	for a; do [ "$prev" = --branch ] && tag=$a; prev=$a; done
	case "$tag" in v1.9) s=5681f96f5155d06c219d7b0e48f93baf9984b213 ;; v1.8) s=b4c731ed8ca311820eebd375bbfc9ca8056fdb04 ;; v1.7) s=6a3cf90e53f48bcfb5ed610ef09803a38edbb7b1 ;; v1.6) s=9e86cfeb338d237b3b32907f4de5d382de1c3ece ;; v1.5) s=1c56acf3e7306bd2e6d2d492a0b13730a98c26c2 ;; v1.4) s=d8b9849974ac3b765f54d24f7421db54b3e03b9a ;; v1.3) s=8cadef71872322302236dd9384dade296c2fd7d6 ;; v1.2) s=aa77e41c8a2ed93b42b8e0eb3d4e6f3f28c98608 ;; v1.1.1) s=a491300bdb06bb209f59301f891763befed982a7 ;; v1.1) s=e3aeffeffb48cfc2a7e9b46fae9923489c6f9973 ;; esac
	mkdir -p "$dest/.git" && echo "${STUB_CLONE_SHA:-$s}" > "$dest/.git/HEAD_SHA" && echo "$tag" > "$dest/TAG" ;;
ls-remote)
	case "$3" in *v1.9*) s=5681f96f5155d06c219d7b0e48f93baf9984b213 ;; *v1.8*) s=b4c731ed8ca311820eebd375bbfc9ca8056fdb04 ;; *v1.7*) s=6a3cf90e53f48bcfb5ed610ef09803a38edbb7b1 ;; *v1.6*) s=9e86cfeb338d237b3b32907f4de5d382de1c3ece ;; *v1.5*) s=1c56acf3e7306bd2e6d2d492a0b13730a98c26c2 ;; *v1.4*) s=d8b9849974ac3b765f54d24f7421db54b3e03b9a ;; *v1.3*) s=8cadef71872322302236dd9384dade296c2fd7d6 ;; *v1.2*) s=aa77e41c8a2ed93b42b8e0eb3d4e6f3f28c98608 ;; *v1.1.1*) s=a491300bdb06bb209f59301f891763befed982a7 ;; *v1.1*) s=e3aeffeffb48cfc2a7e9b46fae9923489c6f9973 ;; esac
	printf '%s\t%s\n' "$s" "$3" ;;
esac
STUB
	cat >"$C/path/cargo" <<'STUB'
#!/bin/sh
echo "cargo $* DGX_MODEL=$DGX_MODEL" >> "$STUB_LOG"
kind=; tgt=; prev=
for a; do case "$prev" in --bin) kind=bin tgt=$a ;; --example) kind=example tgt=$a ;; esac; prev=$a; done
[ "$tgt" != "${STUB_CARGO_FAIL:-}" ] || [ "$DGX_MODEL" != "${STUB_CARGO_FAIL_MODEL:-$DGX_MODEL}" ] || { echo "error: build of $tgt failed" >&2; exit 101; }
d=$CARGO_TARGET_DIR/release; [ "$kind" = example ] && d=$d/examples
mkdir -p "$d" && printf '#!/bin/sh\necho "%s model=%s tag=%s"\n' "$tgt" "$DGX_MODEL" "$(cat TAG)" > "$d/$tgt" && chmod +x "$d/$tgt"
STUB
	chmod +x "$C/path/git" "$C/path/cargo"
}

# real NAME WANT_RC ARGS...: one real run in $R (the shared scratch case); prints the output on a wrong exit code.
real() {
	name=$1 want=$2
	shift 2
	: >"$R/log"
	rc=0
	out=$(cd "$R/home" && env -i HOME="$R/home" PATH="$R/path" CUDA_HOME="$R/cuda" DGXER_INSTALL_MEMINFO="$R/meminfo" \
		STUB_LOG="$R/log" STUB_CLONE_SHA="${STUB_CLONE_SHA:-}" STUB_CARGO_FAIL="${STUB_CARGO_FAIL:-}" \
		STUB_CARGO_FAIL_MODEL="${STUB_CARGO_FAIL_MODEL:-}" "$SETSID" -w /bin/sh "$INSTALL" "$@" 2>&1) || rc=$?
	printf '%s\n' "$out" >"$R/out"
	if [ "$rc" != "$want" ]; then
		bad "$name" "exit $rc, want $want"; printf '%s\n' "$out" | sed 's/^/     | /' | tail -15
		return 1
	fi
	if grep -Eq '^(curl|sudo|rustup) ' "$R/log"; then bad "$name" "a network or sudo command ran: $(grep -E '^(curl|sudo|rustup) ' "$R/log")"; return 1; fi
}
# expect NAME TEST...: one assertion about the scratch install.
expect() {
	name=$1
	shift
	if "$@"; then pass "$name"; else bad "$name" "false: $*"; fi
}
is_link_to() { [ "$(readlink "$1")" = "$2" ]; }
runs_as() { [ "$("$1" 2>/dev/null)" = "$2" ]; }
cargo_calls() { [ "$(grep -c '^cargo ' "$R/log")" = "$1" ]; }
no_dir() { [ ! -e "$1" ]; }
no_leftovers() { [ -z "$(ls -d "$S"/versions/*/.stage-* "$S"/versions/*/.target-* "$S"/versions/*/src.tmp "$S"/.current.tmp "$S"/.previous.tmp 2>/dev/null)" ]; }

outside() {
	real_home=$1
	for d in "$real_home/.local/bin" "$real_home/.local/share"; do
		[ -d "$d" ] && find "$d" -maxdepth 1 -printf '%p %T@\n' | sort
	done
	ls -d "$real_home/.local/share/dgxer" 2>/dev/null || true
}
REAL_HOME=$HOME
# setsid gives each real run no controlling terminal, so a question with no --yes is refused, never asked.
SETSID=$(command -v setsid)
outside_before=$(outside "$REAL_HOME")
R=$WORK/real
setup_stubs "$R"
real_stubs "$R"
S=$R/home/.local/share/dgxer
B=$R/home/.local/bin
mkdir -p "$B"
ln -s /usr/bin/true "$B/someone-elses-tool"
echo keep >"$B/a-regular-file"

if real real-fresh 0 --yes --version v1.1; then
	expect real-fresh-current is_link_to "$S/current" versions/v1.1
	expect real-fresh-no-previous no_dir "$S/previous"
	expect real-fresh-complete test -f "$S/versions/v1.1/qwen4/COMPLETE"
	expect real-fresh-three-builds cargo_calls 3
	expect real-fresh-runs runs_as "$B/dgx-serve-cuda" "dgx-serve-cuda model=qwen4 tag=v1.1"
	expect real-fresh-suffixed runs_as "$B/dgx-weights-qwen4" "weights model=qwen4 tag=v1.1"
	expect real-fresh-no-leftovers no_leftovers
fi
if real real-rerun 0 --yes --version v1.1; then
	expect real-rerun-no-build cargo_calls 0
	expect real-rerun-no-clone test -z "$(grep '^git clone' "$R/log")"
fi
if real real-add-model 0 --yes --version v1.1 --model both; then
	expect real-add-model-builds-qwen38-only test "$(grep -c 'DGX_MODEL=qwen38$' "$R/log")" = 3
	expect real-add-model-qwen38 runs_as "$B/dgx-serve-cuda-qwen38" "dgx-serve-cuda model=qwen38 tag=v1.1"
	expect real-add-model-default-stays runs_as "$B/dgx-serve-cuda" "dgx-serve-cuda model=qwen4 tag=v1.1"
fi
if real real-upgrade 0 --yes --version v1.1.1; then
	expect real-upgrade-current is_link_to "$S/current" versions/v1.1.1
	expect real-upgrade-previous is_link_to "$S/previous" versions/v1.1
	expect real-upgrade-runs runs_as "$B/dgx-serve-cuda" "dgx-serve-cuda model=qwen4 tag=v1.1.1"
	expect real-upgrade-drops-dangling no_dir "$B/dgx-serve-cuda-qwen38"
	expect real-upgrade-keeps-old test -x "$S/versions/v1.1/qwen38/bin/dgx-serve-cuda"
fi
if real real-rollback 0 --rollback; then
	expect real-rollback-current is_link_to "$S/current" versions/v1.1
	expect real-rollback-previous is_link_to "$S/previous" versions/v1.1.1
	expect real-rollback-runs runs_as "$B/dgx-serve-cuda" "dgx-serve-cuda model=qwen4 tag=v1.1"
	expect real-rollback-relinks-qwen38 runs_as "$B/dgx-serve-cuda-qwen38" "dgx-serve-cuda model=qwen38 tag=v1.1"
	expect real-rollback-no-build cargo_calls 0
fi
bin_before=$(snapshot "$B")
if (STUB_CARGO_FAIL=dgx-serve-cuda STUB_CARGO_FAIL_MODEL=qwen38 real real-build-fails 1 --yes --version v1.1.1 --model both); then
	expect real-build-fails-current-unchanged is_link_to "$S/current" versions/v1.1
	expect real-build-fails-links-unchanged test "$(snapshot "$B")" = "$bin_before"
	expect real-build-fails-no-model no_dir "$S/versions/v1.1.1/qwen38"
	expect real-build-fails-message grep -q 'build of dgx-serve-cuda failed; the installed version is unchanged' "$R/out"
fi
if real real-uninstall-no-tty 1 --uninstall; then
	expect real-uninstall-no-tty-kept test -d "$S"
fi
if real real-uninstall 0 --yes --uninstall; then
	expect real-uninstall-share-gone no_dir "$S"
	expect real-uninstall-links-gone test -z "$(find "$B" -type l -lname "$S/*")"
	expect real-uninstall-keeps-foreign-link is_link_to "$B/someone-elses-tool" /usr/bin/true
	expect real-uninstall-keeps-file test -f "$B/a-regular-file"
fi
if (STUB_CLONE_SHA=1111111111111111111111111111111111111111 real real-clone-moved 1 --yes --version v1.1); then
	expect real-clone-moved-no-src no_dir "$S/versions/v1.1/src"
	expect real-clone-moved-no-tmp no_dir "$S/versions/v1.1/src.tmp"
	expect real-clone-moved-no-current no_dir "$S/current"
fi
outside_after=$(outside "$REAL_HOME")
if [ "$outside_before" = "$outside_after" ]; then pass "real-outside-unchanged (~/.local/bin, ~/.local/share)"; else
	bad real-outside-unchanged "the real ~/.local changed:"
	printf '%s\n' "$outside_before" >"$WORK/ob"; printf '%s\n' "$outside_after" >"$WORK/oa"; diff "$WORK/ob" "$WORK/oa" | sed 's/^/     | /' | head
fi

# A download cut off at any line runs nothing: no output, no command, no change.
lines=$(wc -l <"$INSTALL")
cut_bad=0
i=1
while [ "$i" -lt "$lines" ]; do
	C=$WORK/cut
	rm -rf "$C"
	setup_stubs "$C"
	o=$(head -n "$i" "$INSTALL" | env -i HOME="$C/home" PATH="$C/path" STUB_LOG="$C/log" /bin/sh -s -- --dry-run 2>/dev/null) || true
	if [ -n "$o" ] || [ -s "$C/log" ] || [ -n "$(ls -A "$C/home")" ]; then
		cut_bad=$((cut_bad + 1))
		[ "$cut_bad" -gt 3 ] || echo "     | cut after line $i: output '$o', log '$(cat "$C/log")'"
	fi
	i=$((i + 1))
done
if [ "$cut_bad" = 0 ]; then pass "truncated-download ($((lines - 1)) cut points)"; else bad truncated-download "$cut_bad cut points ran something"; fi

# Optional: the real tags on the public repo still point to the pinned commits.
if [ "$LIVE" = 1 ]; then
	(LIVE_GIT=1 check live-ls-remote-v1.9 0 --dry-run --version v1.9)
	(LIVE_GIT=1 check live-ls-remote-v1.8 0 --dry-run --version v1.8)
	(LIVE_GIT=1 check live-ls-remote-v1.7 0 --dry-run --version v1.7)
	(LIVE_GIT=1 check live-ls-remote-v1.6 0 --dry-run --version v1.6)
	(LIVE_GIT=1 check live-ls-remote-v1.5 0 --dry-run --version v1.5)
	(LIVE_GIT=1 check live-ls-remote-v1.4 0 --dry-run --version v1.4)
	(LIVE_GIT=1 check live-ls-remote-v1.3 0 --dry-run --version v1.3)
	(LIVE_GIT=1 check live-ls-remote-v1.2 0 --dry-run --version v1.2)
	(LIVE_GIT=1 check live-ls-remote-v1.1.1 0 --dry-run --version v1.1.1)
	(LIVE_GIT=1 check live-ls-remote-v1.1 0 --dry-run --version v1.1)
fi

PASS=$(grep -c pass "$RESULTS" || true)
FAIL=$(grep -c fail "$RESULTS" || true)
echo "test_install: $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
