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
REAL_TOOLS="sh awk sed grep find head dirname mkdir ln mv rm cat cp chmod readlink ls env tr sort tar sha256sum du date rmdir"
# The commands a dry run may call: the read-only host checks, git ls-remote, git rev-parse/status on an existing
# clone, and Docker's read-only queries. Anything else fails the case.
ALLOWED='^(uname|nvidia-smi|nvcc|df) |^git ls-remote |^git -C [^ ]* (rev-parse HEAD|status --porcelain)$|^docker (info|ps|image inspect) '

# Cases run in subshells (for their environment), so results go to a file.
pass() { echo pass >>"$RESULTS"; echo "ok   $1"; }
bad() { echo fail >>"$RESULTS"; echo "FAIL $1: $2"; }

# Writes the stubs into $1/path (and nvcc into $1/cuda/bin), leaving out the names in $NO_STUBS.
setup_stubs() {
	C=$1
	mkdir -p "$C/path" "$C/cuda/bin" "$C/home"
	for t in $REAL_TOOLS; do
		case " ${NO_STUBS:-} " in *" $t "*) continue ;; esac
		ln -s "$(command -v "$t")" "$C/path/$t"
	done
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
	stub git 'case "$1" in -C) case "$3" in rev-parse) echo "${STUB_SRC_HEAD:-}" ;; esac ;; ls-remote) case "${STUB_TAG_SHA:-pinned}" in none) exit 0 ;; pinned) case "$3" in *v1.13.1*) s=950f1812d266f9917b336ae60906053269372f18 ;; *v1.13*) s=872874a33b16a939ed6f1af2df7f2e7de9518fed ;; *v1.12.2*) s=6cecea46b6487dceb9d446c4fbb67722d9c078b2 ;; *v1.12.1*) s=ed6f87728e5ca40cfb9e510db146a37ec164ef67 ;; *v1.12*) s=ae84916a1b45e6476e6b58bcddec8117182f6607 ;; *v1.11*) s=248c7682cd54588639f2f30bbb12e11ac7cd7003 ;; *v1.10*) s=592c99c1df42e41d05d31d5bf7f4e9dd5ff2583f ;; *v1.9*) s=5681f96f5155d06c219d7b0e48f93baf9984b213 ;; *v1.8*) s=b4c731ed8ca311820eebd375bbfc9ca8056fdb04 ;; *v1.7*) s=6a3cf90e53f48bcfb5ed610ef09803a38edbb7b1 ;; *v1.6*) s=9e86cfeb338d237b3b32907f4de5d382de1c3ece ;; *v1.5*) s=1c56acf3e7306bd2e6d2d492a0b13730a98c26c2 ;; *v1.4*) s=d8b9849974ac3b765f54d24f7421db54b3e03b9a ;; *v1.3*) s=8cadef71872322302236dd9384dade296c2fd7d6 ;; *v1.2*) s=aa77e41c8a2ed93b42b8e0eb3d4e6f3f28c98608 ;; *v1.1.1*) s=a491300bdb06bb209f59301f891763befed982a7 ;; *v1.1*) s=e3aeffeffb48cfc2a7e9b46fae9923489c6f9973 ;; esac ;; *) s=$STUB_TAG_SHA ;; esac; printf "%s\t%s\n" "$s" "$3" ;; esac'
	for t in curl cc cargo sudo rustup; do stub "$t" 'exit 0'; done
	docker_stub
	[ "${STUB_RUSTUP:-}" = 1 ] || rm -f "$C/path/rustup"
	printf 'MemTotal:       %s kB\n' "${STUB_MEM_KB:-125000000}" >"$C/meminfo"
	: >"$C/log"
}

# The two releases of the container cases and their made-up commits and image digests. No real release has them, so
# these cases do not change when a release is pinned.
T1=v90.1 T2=v90.2
C1=1111111111111111111111111111111111111111 C2=2222222222222222222222222222222222222222
D1=sha256:$(printf '1%.0s' $(seq 64)) D2=sha256:$(printf '2%.0s' $(seq 64))
REPO=ghcr.io/salient-data/dgxer
# install.sh with those two releases pinned and v90.2 as its default.
SCRIPT_C=$WORK/install-with-test-releases.sh
awk -v t1=$T1 -v t2=$T2 -v c1=$C1 -v c2=$C2 -v d1="$D1" -v d2="$D2" '
	/^default_version\(\)/ { print "default_version() { echo " t2 "; }"; next }
	/^pinned_sha\(\) \{/ { a = c1; b = c2 }
	/^pinned_digest\(\) \{/ { a = d1; b = d2 }
	{ print }
	a != "" && /^\tcase "\$1" in$/ { print "\t" t2 ") echo " b " ;;\n\t" t1 ") echo " a " ;;"; a = "" }
' "$INSTALL" >"$SCRIPT_C"

# A docker for the case in $C. It logs every call. The images it holds are the lines of $C/images, its running
# containers the lines "IMAGE NAME" of $C/ps, and `run ... tar` writes the tar of $C/hostfiles. STUB_DOCKER=down: no
# daemon; =group: it answers only what sg runs. STUB_SIGNAL=HUP|INT|TERM breaks off the copy with it. STUB_RUNTIMES=runc, STUB_PULL=fail, STUB_CTR_GPU, STUB_TAR=cut, STUB_LABEL_SHA and STUB_LABEL_VERSION change
# one answer each.
docker_stub() {
	case " ${NO_STUBS:-} " in *" docker "*) return 0 ;; esac
	mkdir -p "$C/hostfiles/bin" "$C/hostfiles/tools"
	cat >"$C/hostfiles/bin/dgxer" <<'STUB'
#!/bin/sh
case "$*" in
"setup --help") ;;
setup*) echo "setup got: $* group=${DGXER_SETUP_NEW_GROUP:-}" ;;
*) echo "dgxer from the image" ;;
esac
STUB
	chmod 755 "$C/hostfiles/bin/dgxer"
	echo 'the installer of the image' >"$C/hostfiles/install.sh"
	: >"$C/images"
	: >"$C/ps"
	cat >"$C/path/docker" <<'STUB'
#!/bin/sh
D=${0%/path/docker}
echo "docker $*" >>"$D/log"
[ "${STUB_DOCKER:-up}" = up ] || [ "$STUB_DOCKER${IN_SG:-}" = group1 ] || { echo "permission denied while trying to connect to the Docker daemon socket" >&2; exit 1; }
for last; do :; done
case "$1 $2" in
"info --format")
	case "$3" in
	*ServerVersion*) echo 29.1.3 ;;
	*Runtimes*)
		if [ "${STUB_RUNTIMES:-}" = runc ]; then echo '{"runc":{"path":"runc"}}'
		else echo '{"nvidia":{"path":"nvidia-container-runtime"},"runc":{"path":"runc"}}'; fi ;;
	*DockerRootDir*) echo /var/lib/docker ;;
	esac ;;
"image inspect")
	grep -qxF "$last" "$D/images" || { echo "Error: No such image: $last" >&2; exit 1; }
	case "$*" in
	*dgxer.bin.dgxer.sha256*) echo "${STUB_LABEL_SHA:-$(sha256sum "$D/hostfiles/bin/dgxer" | awk '{ print $1 }')}" ;;
	*image.version*)
		if [ -n "${STUB_LABEL_VERSION:-}" ]; then echo "$STUB_LABEL_VERSION"
		else case "$last" in *@sha256:1*) echo v90.1 ;; *@sha256:2*) echo v90.2 ;; esac; fi ;;
	esac ;;
"pull "*)
	[ "${STUB_PULL:-}" != fail ] || { echo "Error response from daemon: manifest unknown" >&2; exit 1; }
	echo "$2" >>"$D/images" ;;
"tag "*) grep -qxF "$2" "$D/images" || exit 1; echo "$3" >>"$D/images" ;;
"ps "*) cat "$D/ps" ;;
"run "*)
	case "$*" in
	*nvidia-smi*) echo "${STUB_CTR_GPU:-NVIDIA GB10}" ;;
	*" tar "*)
		if [ -n "${STUB_SIGNAL:-}" ]; then
			tar -C "$D/hostfiles" -c . | head -c 700
			# Ctrl-C reaches the whole process group; HUP and TERM go to the script alone.
			if [ "$STUB_SIGNAL" = INT ]; then kill -INT 0; else kill -"$STUB_SIGNAL" "$PPID"; fi
			exit 0
		fi
		if [ "${STUB_TAR:-}" = cut ]; then tar -C "$D/hostfiles" -c . | head -c 700; echo "unexpected EOF" >&2; exit 1; fi
		tar -C "$D/hostfiles" -c . ;;
	esac ;;
esac
STUB
	chmod +x "$C/path/docker"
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
		set -- "$par" -c '/bin/sh "$0" "$@"; rc=$?; exit $rc' "${SCRIPT:-$INSTALL}" "$@"
	elif [ -n "${PIPE:-}" ]; then
		# As `curl ... | sh -s -- ARGS`: the script arrives on stdin.
		set -- /bin/sh -c 'cat "$0" | '"${RUN:-/bin/sh}"' -s -- "$@"' "${SCRIPT:-$INSTALL}" "$@"
	else
		# shellcheck disable=SC2086 # RUN may be "busybox ash"
		set -- ${RUN:-/bin/sh} "${SCRIPT:-$INSTALL}" "$@"
	fi
	if [ -n "${DOCKER_HAS:-}" ]; then echo "$DOCKER_HAS" >>"$C/images"; fi
	if [ -n "${DOCKER_PS:-}" ]; then echo "$DOCKER_PS" >>"$C/ps"; fi
	rc=0
	out=$(cd "$C" && env -i HOME="$C/home" PATH="$C/path" CUDA_HOME="$C/cuda" \
		DGXER_INSTALL_MEMINFO="$C/meminfo" DGXER_INSTALL_DATA="$C/data" STUB_LOG="$C/log" STUB_OS="${STUB_OS:-}" STUB_ARCH="${STUB_ARCH:-}" \
		STUB_GPU="${STUB_GPU:-}" STUB_DRIVER="${STUB_DRIVER:-}" STUB_NVCC="${STUB_NVCC:-}" \
		STUB_DOCKER="${STUB_DOCKER:-up}" STUB_RUNTIMES="${STUB_RUNTIMES:-}" \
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

# The plans of a source install. (Container installs: the section "Container installs" below.)
check dry-default 0 --dry-run --from-source
check dry-both-v1.1 0 --dry-run --from-source --model both --version v1.1
check dry-qwen38-prefix 0 --dry-run --from-source --model=qwen38 --prefix "$WORK/dry-qwen38-prefix/opt/dgxer/"
(RUN=/usr/bin/dash GOLD=dry-default check dry-default-dash 0 --dry-run --from-source)
# (busybox ash is not used: it runs its own df, awk and uname applets ahead of PATH, so the stubs do not apply.)
(RUN="/bin/bash --posix" GOLD=dry-default check dry-default-bash-posix 0 --dry-run --from-source)
(PIPE=1 GOLD=dry-default check dry-default-piped 0 --dry-run --from-source)
(PIPE=1 RUN=/bin/bash GOLD=dry-default check dry-default-piped-bash 0 --dry-run --from-source)
check help 0 --help
(NO_STUBS=cargo check dry-no-rust-yes 0 --dry-run --from-source --yes)
(NO_STUBS=cargo check dry-no-rust-ask 0 --dry-run --from-source)

# Preflight refusals: each names the missing requirement; none changes anything.
(STUB_ARCH=x86_64 check refuse-x86 1 --dry-run --from-source)
(STUB_OS=Darwin STUB_ARCH=arm64 check refuse-darwin 1 --dry-run --from-source)
(NO_STUBS=nvidia-smi check refuse-no-driver 1 --dry-run --from-source)
(STUB_GPU="NVIDIA H100 80GB HBM3" check refuse-not-gb10 1 --dry-run --from-source)
(STUB_DRIVER=575.51.03 check refuse-driver-low 1 --dry-run --from-source)
(STUB_NVCC=12.8 check refuse-nvcc-low 1 --dry-run --from-source)
(NO_STUBS=nvcc check refuse-no-nvcc 1 --dry-run --from-source)
(STUB_NVCC=13.1 check dry-nvcc-newer 0 --dry-run --from-source)
(STUB_DISK_KB=10485760 check refuse-disk-low 1 --dry-run --from-source)
(STUB_DISK_KB=23068672 check dry-disk-22g-one-model 0 --dry-run --from-source)
(STUB_DISK_KB=23068672 check refuse-disk-22g-both 1 --dry-run --from-source --model both)
(STUB_MEM_KB=67108864 check refuse-mem-low 1 --dry-run --from-source)
(NO_STUBS="git curl cc" check refuse-no-tools 1 --dry-run --from-source)
(STUB_ARCH=x86_64 NO_STUBS="nvidia-smi nvcc git" STUB_MEM_KB=8000000 STUB_DISK_KB=1000 check refuse-everything 1 --dry-run --from-source)

# Arguments and the pinned source.
check refuse-unknown-version 1 --dry-run --version v9.9.9
check refuse-bad-version 1 --dry-run --version 1.2
check refuse-bad-model 1 --dry-run --from-source --model qwen5
check refuse-model-list 1 --dry-run --from-source --model qwen4,,muse
check refuse-muse-early 1 --dry-run --from-source --model qwen4,muse --version v1.12.2
(GOLD=dry-both-v1.1 check dry-list-is-both 0 --dry-run --from-source --model qwen38,qwen4 --version v1.1)
(SCRIPT=$SCRIPT_C STUB_TAG_SHA=$C2 check dry-muse 0 --dry-run --from-source --model muse)
(SCRIPT=$SCRIPT_C STUB_TAG_SHA=$C2 STUB_DISK_KB=30408704 check refuse-disk-29g-three 1 --dry-run --from-source --model muse,qwen4,qwen38)
check refuse-relative-prefix 1 --dry-run --prefix opt
check refuse-unknown-option 1 --dry-run --force
check refuse-both-kinds 1 --dry-run --container --from-source
check refuse-kind-with-rollback 1 --dry-run --container --rollback
check refuse-no-container-release 1 --dry-run --version v1.9
(STUB_TAG_SHA=0000000000000000000000000000000000000000 check refuse-tag-moved 1 --dry-run --from-source)
(STUB_TAG_SHA=none check refuse-tag-missing 1 --dry-run --from-source)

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
check refuse-foreign-file 1 --dry-run --from-source

# Real runs (no --dry-run) in one scratch HOME, with a git that clones by writing a fake tree and a cargo that
# builds by writing a script that prints its name and DGX_MODEL. No network: curl, sudo and rustup must never be
# called. The real ~/.local/bin and ~/.local/share are snapshotted before and after.
real_stubs() {
	C=$1
	cat >"$C/path/git" <<'STUB'
#!/bin/sh
echo "git $*" >> "$STUB_LOG"
case "$1" in
-C) case "$3" in rev-parse) cat "$2/.git/HEAD_SHA" 2>/dev/null ;; status) cat "$2/.git/CHANGES" 2>/dev/null || : ;; esac ;;
clone)
	for a; do dest=$a; done
	tag=; prev=
	for a; do [ "$prev" = --branch ] && tag=$a; prev=$a; done
	case "$tag" in v1.13.1) s=950f1812d266f9917b336ae60906053269372f18 ;; v1.13) s=872874a33b16a939ed6f1af2df7f2e7de9518fed ;; v1.12.2) s=6cecea46b6487dceb9d446c4fbb67722d9c078b2 ;; v1.12.1) s=ed6f87728e5ca40cfb9e510db146a37ec164ef67 ;; v1.12) s=ae84916a1b45e6476e6b58bcddec8117182f6607 ;; v1.11) s=248c7682cd54588639f2f30bbb12e11ac7cd7003 ;; v1.10) s=592c99c1df42e41d05d31d5bf7f4e9dd5ff2583f ;; v1.9) s=5681f96f5155d06c219d7b0e48f93baf9984b213 ;; v1.8) s=b4c731ed8ca311820eebd375bbfc9ca8056fdb04 ;; v1.7) s=6a3cf90e53f48bcfb5ed610ef09803a38edbb7b1 ;; v1.6) s=9e86cfeb338d237b3b32907f4de5d382de1c3ece ;; v1.5) s=1c56acf3e7306bd2e6d2d492a0b13730a98c26c2 ;; v1.4) s=d8b9849974ac3b765f54d24f7421db54b3e03b9a ;; v1.3) s=8cadef71872322302236dd9384dade296c2fd7d6 ;; v1.2) s=aa77e41c8a2ed93b42b8e0eb3d4e6f3f28c98608 ;; v1.1.1) s=a491300bdb06bb209f59301f891763befed982a7 ;; v1.1) s=e3aeffeffb48cfc2a7e9b46fae9923489c6f9973 ;; *v90.2*) s=2222222222222222222222222222222222222222 ;; esac
	[ -z "${STUB_CLONE_CUT:-}" ] || { mkdir -p "$dest/.git"; echo "fatal: early EOF" >&2; exit 128; }
	mkdir -p "$dest/.git" && echo "${STUB_CLONE_SHA:-$s}" > "$dest/.git/HEAD_SHA" && echo "$tag" > "$dest/TAG"
	# A case can put files of a source tree beside the stubs.
	tree=$(dirname "$0")/../tree
	[ ! -d "$tree" ] || cp -r "$tree/." "$dest/" ;;
ls-remote)
	case "$3" in *v1.13.1*) s=950f1812d266f9917b336ae60906053269372f18 ;; *v1.13*) s=872874a33b16a939ed6f1af2df7f2e7de9518fed ;; *v1.12.2*) s=6cecea46b6487dceb9d446c4fbb67722d9c078b2 ;; *v1.12.1*) s=ed6f87728e5ca40cfb9e510db146a37ec164ef67 ;; *v1.12*) s=ae84916a1b45e6476e6b58bcddec8117182f6607 ;; *v1.11*) s=248c7682cd54588639f2f30bbb12e11ac7cd7003 ;; *v1.10*) s=592c99c1df42e41d05d31d5bf7f4e9dd5ff2583f ;; *v1.9*) s=5681f96f5155d06c219d7b0e48f93baf9984b213 ;; *v1.8*) s=b4c731ed8ca311820eebd375bbfc9ca8056fdb04 ;; *v1.7*) s=6a3cf90e53f48bcfb5ed610ef09803a38edbb7b1 ;; *v1.6*) s=9e86cfeb338d237b3b32907f4de5d382de1c3ece ;; *v1.5*) s=1c56acf3e7306bd2e6d2d492a0b13730a98c26c2 ;; *v1.4*) s=d8b9849974ac3b765f54d24f7421db54b3e03b9a ;; *v1.3*) s=8cadef71872322302236dd9384dade296c2fd7d6 ;; *v1.2*) s=aa77e41c8a2ed93b42b8e0eb3d4e6f3f28c98608 ;; *v1.1.1*) s=a491300bdb06bb209f59301f891763befed982a7 ;; *v1.1*) s=e3aeffeffb48cfc2a7e9b46fae9923489c6f9973 ;; *v90.2*) s=2222222222222222222222222222222222222222 ;; esac
	printf '%s\t%s\n' "$s" "$3" ;;
esac
STUB
	cat >"$C/path/cargo" <<'STUB'
#!/bin/sh
echo "cargo $* DGX_MODEL=$DGX_MODEL" >> "$STUB_LOG"
kind=; tgt=; prev=
for a; do case "$prev" in --bin) kind=bin tgt=$a ;; --example) kind=example tgt=$a ;; esac; prev=$a; done
[ "$tgt" != "${STUB_CARGO_FAIL:-}" ] || [ "$DGX_MODEL" != "${STUB_CARGO_FAIL_MODEL:-$DGX_MODEL}" ] || { echo "error: build of $tgt failed" >&2; exit 101; }
mkdir -p "$CARGO_TARGET_DIR" && : > "$CARGO_TARGET_DIR/CACHEDIR.TAG"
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
	# A shell cannot trap a signal that was ignored when it started, as in a background run of these tests.
	# shellcheck disable=SC2086 # RUN may be "/bin/bash --posix"
	out=$(cd "$R/home" && env -i --default-signal=HUP,INT,TERM SUDO_USER="${STUB_SUDO_USER:-}" STUB_SIGNAL="${STUB_SIGNAL:-}" \
		STUB_CLONE_CUT="${STUB_CLONE_CUT:-}" HOME="$R/home" PATH="$R/path" CUDA_HOME="$R/cuda" DGXER_INSTALL_MEMINFO="$R/meminfo" \
		DGXER_INSTALL_DATA="$R/data" DGXER_INSTALL_DOCKER_SOCK="$R/docker.sock" STUB_GROUPS="${STUB_GROUPS:-ada}" STUB_LOG="$R/log" STUB_CLONE_SHA="${STUB_CLONE_SHA:-}" STUB_CARGO_FAIL="${STUB_CARGO_FAIL:-}" \
		STUB_CARGO_FAIL_MODEL="${STUB_CARGO_FAIL_MODEL:-}" STUB_DOCKER="${STUB_DOCKER:-up}" STUB_PULL="${STUB_PULL:-}" \
		STUB_CTR_GPU="${STUB_CTR_GPU:-}" STUB_TAR="${STUB_TAR:-}" STUB_LABEL_SHA="${STUB_LABEL_SHA:-}" \
		STUB_LABEL_VERSION="${STUB_LABEL_VERSION:-}" "$SETSID" -w ${RUN:-/bin/sh} "${SCRIPT:-$INSTALL}" "$@" 2>&1) || rc=$?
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

if real real-fresh 0 --yes --from-source --version v1.1; then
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
# A file of somebody else in the place of a command: the rollback names it and changes nothing.
theirs=$B/dgx-serve-cuda-qwen4 link=$(readlink "$B/dgx-serve-cuda-qwen4")
rm "$theirs" && echo theirs >"$theirs"
links_before=$(snapshot "$B")
if real real-rollback-conflict 1 --rollback; then
	expect real-rollback-conflict-message grep -qF "were not installed by this script; move them away, then run again: $theirs" "$R/out"
	expect real-rollback-conflict-current is_link_to "$S/current" versions/v1.1
	expect real-rollback-conflict-previous is_link_to "$S/previous" versions/v1.1.1
	expect real-rollback-conflict-bin test "$(snapshot "$B")" = "$links_before"
fi
ln -sfn "$link" "$theirs"
bin_before=$(snapshot "$B")
if (STUB_CARGO_FAIL=dgx-serve-cuda STUB_CARGO_FAIL_MODEL=qwen38 real real-build-fails 1 --yes --version v1.1.1 --model both); then
	expect real-build-fails-current-unchanged is_link_to "$S/current" versions/v1.1
	expect real-build-fails-links-unchanged test "$(snapshot "$B")" = "$bin_before"
	expect real-build-fails-no-model no_dir "$S/versions/v1.1.1/qwen38"
	expect real-build-fails-no-stage no_dir "$S/versions/v1.1.1/.stage-qwen38"
	expect real-build-fails-message grep -q 'build of dgx-serve-cuda failed; the installed version is unchanged' "$R/out"
fi
if real real-uninstall-no-tty 1 --uninstall; then
	expect real-uninstall-no-tty-kept test -d "$S"
fi
# Somebody's own work among the versions stays, and the uninstall names it. What this script wrote goes.
V1=$(find "$S/versions" -mindepth 1 -maxdepth 1 -type d | head -n 1)
cp -a "$R/home/.local" "$WORK/local-before"
mkdir -p "$V1/src.old" "$V1/mine" "$S/versions/v0/src/.git"
touch "$V1/mine/weights.env"
echo " M README.md" >"$S/versions/v0/src/.git/CHANGES"
if real real-uninstall-own-work 0 --yes --uninstall; then
	for d in "$V1/src.old" "$V1/mine" "$S/versions/v0/src"; do expect "real-uninstall-own-work-names-${d##*/}" grep -qxF "$d" "$R/out"; done
	expect real-uninstall-own-work-stays test -f "$V1/mine/weights.env" -a -f "$S/versions/v0/src/.git/CHANGES" -a -d "$V1/src.old"
	expect real-uninstall-own-work-rest-gone test "$(find "$S" ! -type d | sort)" = "$(printf '%s\n' "$V1/mine/weights.env" "$S/versions/v0/src/.git/CHANGES" | sort)"
fi
# A program that somebody changed stays, also when the uninstall runs a second time.
rm -rf "$R/home/.local"
cp -a "$WORK/local-before" "$R/home/.local"
theirs=$(find "$S/versions" -path '*/bin/dgx-serve' -type f | sort | head -n 1)
expect real-uninstall-changed-has-one test -n "$theirs"
echo mine >>"$theirs"
changed_sum=$(sha256sum "$theirs")
for n in once twice; do
	if real "real-uninstall-changed-$n" 0 --yes --uninstall; then
		expect "real-uninstall-changed-$n-stays" test "$(sha256sum "$theirs" 2>/dev/null)" = "$changed_sum"
		expect "real-uninstall-changed-$n-rest-gone" test "$(find "$S" ! -type d ! -name INSTALLED.sha256)" = "$theirs"
		expect "real-uninstall-changed-$n-named" grep -qxF "${theirs%/bin/*}" "$R/out"
		expect "real-uninstall-changed-$n-not-the-list" test -z "$(grep "^$S.*INSTALLED.sha256" "$R/out")"
	fi
done
rm -rf "$R/home/.local"
mv "$WORK/local-before" "$R/home/.local"
if real real-uninstall 0 --yes --uninstall; then
	expect real-uninstall-share-gone no_dir "$S"
	expect real-uninstall-links-gone test -z "$(find "$B" -type l -lname "$S/*")"
	expect real-uninstall-keeps-foreign-link is_link_to "$B/someone-elses-tool" /usr/bin/true
	expect real-uninstall-keeps-file test -f "$B/a-regular-file"
fi
if (STUB_CLONE_SHA=1111111111111111111111111111111111111111 real real-clone-moved 1 --yes --from-source --version v1.1); then
	expect real-clone-moved-no-src no_dir "$S/versions/v1.1/src"
	expect real-clone-moved-no-tmp no_dir "$S/versions/v1.1/src.tmp"
	expect real-clone-moved-no-current no_dir "$S/current"
fi

if (STUB_CLONE_CUT=1 real real-clone-cut 128 --yes --from-source --version v1.1); then
	expect real-clone-cut-no-tmp no_dir "$S/versions/v1.1/src.tmp"
fi

# Installed again over a tree that somebody changed: the tree stays until the new clone is here, and then beside it.
real real-src-install 0 --yes --from-source --version v1.1 || :
src=$S/versions/v1.1/src
echo mine >"$src/mine"
echo 2222222222222222222222222222222222222222 >"$src/.git/HEAD_SHA"
if (STUB_CLONE_CUT=1 real real-src-cut 128 --yes --from-source --version v1.1); then
	expect real-src-cut-keeps-tree test "$(cat "$src/mine" 2>/dev/null)" = mine
	expect real-src-cut-no-tmp no_dir "$src.tmp"
fi
if real real-src-again 0 --yes --from-source --version v1.1; then
	expect real-src-again-new test ! -e "$src/mine" -a -f "$src/TAG"
	expect real-src-again-old test "$(cat "$src.old/mine" 2>/dev/null)" = mine
	expect real-src-again-names-it grep -qF "$src.old" "$R/out"
fi
# Uninstall: weights in the install's folder, weights beside it and the user's recipe stay.
mkdir -p "$S/weights/packed" "$R/home/.local/share/dgxer-weights-qwen4" "$R/home/.config/dgxer/recipes"
echo pack >"$S/weights/packed/w.dgxw"
echo MODEL_REV=x >"$S/weights/weights.env"
echo MODEL_REV=x >"$R/home/.local/share/dgxer-weights-qwen4/weights.env"
echo mine >"$R/home/.config/dgxer/recipes/mine.toml"
cp -a "$R/home/.local" "$WORK/local-before"
real real-uninstall-keeps-old-tree 0 --yes --uninstall && expect real-uninstall-keeps-old-tree-there test -f "$src.old/mine"
rm -rf "$R/home/.local"
mv "$WORK/local-before" "$R/home/.local"
rm -r "$src.old"
kept_before=$(snapshot "$S/weights"; snapshot "$R/home/.local/share/dgxer-weights-qwen4"; snapshot "$R/home/.config")
if real real-uninstall-weights 0 --yes --uninstall; then
	expect real-uninstall-weights-stay test "$(snapshot "$S/weights"; snapshot "$R/home/.local/share/dgxer-weights-qwen4"; snapshot "$R/home/.config")" = "$kept_before"
	expect real-uninstall-weights-rest-gone test "$(ls -A "$S")" = weights
	expect real-uninstall-weights-names-them grep -qxF "$S/weights" "$R/out"
	expect real-uninstall-weights-links-gone test -z "$(find "$B" -type l -lname "$S/*")"
fi
rm -rf "$S" "$R/home/.local/share/dgxer-weights-qwen4" "$R/home/.config"

# A source tree with this repository's lists of programs: Muse has a packer of its own, the Qwen models keep theirs.
mkdir -p "$R/tree/tools"
cp "$ROOT"/tools/install-bins*.txt "$R/tree/tools/"
if (SCRIPT=$SCRIPT_C real real-muse 0 --yes --from-source --version $T2 --model qwen4,muse); then
	expect real-muse-packer runs_as "$B/dgx-weights-muse" "muse_pack model=muse tag=$T2"
	expect real-muse-server runs_as "$B/dgx-serve-cuda-muse" "dgx-serve-cuda model=muse tag=$T2"
	expect real-muse-qwen4-packer runs_as "$B/dgx-weights-qwen4" "weights model=qwen4 tag=$T2"
	expect real-muse-builds test "$(grep -c 'DGX_MODEL=muse$' "$R/log")" = "$(grep -cE '^(bin|example) ' "$ROOT/tools/install-bins-muse.txt")"
	expect real-muse-no-leftovers no_leftovers
fi
# Installers before v1.13 read four words a line and take the rest of the line into the fourth.
expect bins-four-words test -z "$(awk '!/^#/ && NF && NF != 4' "$ROOT"/tools/install-bins*.txt)"
rm -rf "$S" "$R/tree"

# A dry run makes no stage directory, so it removes none. This one stops after build_model has named its stage (the
# prefix holds a space), and the stage of an earlier run stays.
kept="$R/a b/share/dgxer/versions/v1.1/.stage-qwen4"
mkdir -p "$kept"
if real real-dry-broken-off 1 --dry-run --from-source --version v1.1 --prefix "$R/a b"; then
	expect real-dry-broken-off-where grep -qF "contains whitespace" "$R/out"
	expect real-dry-broken-off-keeps-stage test -d "$kept"
fi
rm -rf "$R/a b"

# Container installs: the plan and the refusals (dry runs, against golden files), then real runs in one scratch HOME.
SCRIPT=$SCRIPT_C
IMG1=$REPO@$D1 IMG2=$REPO@$D2
check ctr-dry-default 0 --dry-run
(PIPE=1 GOLD=ctr-dry-default check ctr-dry-default-piped 0 --dry-run)
(PIPE=1 RUN=/bin/bash GOLD=ctr-dry-default check ctr-dry-default-piped-bash 0 --dry-run)
(RUN="/bin/bash --posix" GOLD=ctr-dry-default check ctr-dry-default-bash-posix 0 --dry-run)
(DOCKER_HAS=$IMG2 check ctr-dry-image-here 0 --dry-run)
check ctr-dry-model-note 0 --dry-run --model both
(NO_STUBS=docker check ctr-refuse-no-docker 1 --dry-run)
(STUB_DOCKER=down check ctr-refuse-no-daemon 1 --dry-run)
(STUB_RUNTIMES=runc check ctr-refuse-no-toolkit 1 --dry-run)
(STUB_DISK_KB=2097152 check ctr-refuse-disk-low 1 --dry-run)
(STUB_MEM_KB=67108864 check ctr-refuse-mem-low 1 --dry-run)
(STUB_DRIVER=575.51.03 check ctr-refuse-driver-low 1 --dry-run)
(NO_STUBS="curl tar sha256sum" check ctr-refuse-no-tools 1 --dry-run)
(STUB_ARCH=x86_64 NO_STUBS="nvidia-smi curl docker" STUB_MEM_KB=8000000 check ctr-refuse-everything 1 --dry-run)
# A source install stays one when nobody says otherwise, as when an older `dgxer update` calls this script.
(STUB_TAG_SHA=$C2 SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 check ctr-dry-source-stays 0 --dry-run --version $T2 --model qwen4)
(SEED_VERSIONS=v1.1 SEED_CURRENT=v1.1 check ctr-dry-source-to-container 0 --dry-run --container)
C=$WORK/ctr-refuse-foreign-file
mkdir -p "$C/home/.local/bin"
echo mine >"$C/home/.local/bin/dgxer"
check ctr-refuse-foreign-file 1 --dry-run

R=$WORK/ctr
C=$R
setup_stubs "$R"
real_stubs "$R"
S=$R/home/.local/share/dgxer
B=$R/home/.local/bin
V1=$S/versions/$T1-container V2=$S/versions/$T2-container
says() { grep -qF -- "$1" "$R/out"; }
silent() { ! grep -qF -- "$1" "$R/out"; }
called() { [ "$(grep -c "^docker $1" "$R/log")" = "$2" ]; }
before() { # the first line holding $1 stands before the first line holding $2
	a=$(grep -nF "$1" "$R/out" | head -n 1) b=$(grep -nF "$2" "$R/out" | head -n 1)
	[ -n "$a" ] && [ -n "$b" ] && [ "${a%%:*}" -lt "${b%%:*}" ]
}
# The whole state of the scratch install: a failed run must leave it as it was.
state() { snapshot "$S" 2>/dev/null; snapshot "$B" 2>/dev/null; }

# A root login, and a root shell from sudo, which is refused before anything is written. This id stand-in logs nothing.
as_uid() { printf '#!/bin/sh\n[ "$1" = -u ] && echo %s\n' "$1" >"$R/path/id" && chmod +x "$R/path/id"; }
as_uid 0
if (STUB_SUDO_USER=ada real ctr-sudo-refused 1); then
	expect ctr-sudo-refused-line says "do not run this with sudo: it would install into root's home. Run it as ada: curl -fsSL https://dgxer.com/install.sh | sh"
	expect ctr-sudo-refused-line-short silent "| sh -s"
	expect ctr-sudo-refused-nothing-written no_dir "$S"
	expect ctr-sudo-refused-nothing-called test -z "$(cat "$R/log")"
fi
if (STUB_SUDO_USER=ada real ctr-sudo-refused-options 1 --uninstall --prefix "$R/a b"); then
	expect ctr-sudo-refused-options-line says "Run it as ada: curl -fsSL https://dgxer.com/install.sh | sh -s -- --uninstall --prefix '$R/a b'"
fi
if real ctr-root-login 0 --dry-run; then expect ctr-root-login-goes-on says "Dry run finished"; fi
if (STUB_SUDO_USER=root real ctr-sudo-from-root 0 --dry-run); then expect ctr-sudo-from-root-goes-on says "Dry run finished"; fi
as_uid 1000
if (STUB_SUDO_USER=ada real ctr-sudo-to-user 0 --dry-run); then expect ctr-sudo-to-user-goes-on says "Dry run finished"; fi
rm "$R/path/id"

# The one download the script makes itself takes https and TLS 1.2 or newer only.
rm "$R/path/cargo"
if (SCRIPT=$INSTALL real curl-https-only 0 --dry-run --from-source --version v1.1); then
	expect curl-https-only-rustup says "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs"
fi
real_stubs "$R"
# Comments and the published one-line command, which stays short, are not calls.
plain_curl=$(grep -E 'curl +-' "$INSTALL" | grep -v '^[[:space:]]*#' | grep -vF 'curl -fsSL https://dgxer.com/install.sh' |
	grep -vF -- "--proto '=https' --tlsv1.2" || true)
expect curl-every-call test -z "$plain_curl"

if real ctr-fresh 0 --version $T1; then
	expect ctr-fresh-current is_link_to "$S/current" "versions/$T1-container"
	expect ctr-fresh-image test "$(cat "$V1/IMAGE")" = "$IMG1"
	expect ctr-fresh-kind test "$(cat "$V1/KIND")" = container
	expect ctr-fresh-complete test "$(cat "$V1/qwen4/COMPLETE")" = "$T1 $C1"
	expect ctr-fresh-host-files test -f "$V1/src/install.sh"
	expect ctr-fresh-no-tar no_dir "$V1/host.tar"
	expect ctr-fresh-runs runs_as "$B/dgxer" "dgxer from the image"
	expect ctr-fresh-one-link test "$(ls "$B")" = dgxer
	expect ctr-fresh-pull-by-digest called "pull $IMG1\$" 1
	expect ctr-fresh-release-tag grep -qxF "$REPO:$T1" "$R/images"
	expect ctr-fresh-plan-first before "This will: pull the image (under 1 GB)" "+ docker pull"
	expect ctr-fresh-plan-before-files before "This will:" "+ mkdir"
	expect ctr-fresh-plan-paths says "copy the dgxer command to $V1 and link it in $B."
	expect ctr-fresh-plan-no-sudo says "It uses no sudo. Models come later"
	expect ctr-fresh-notice-first before "By using the NVIDIA components, you agree to the" "+ docker pull"
	expect ctr-fresh-sources says "$REPO:$T1-sources"
	expect ctr-fresh-no-build cargo_calls 0
	expect ctr-fresh-no-git test -z "$(grep '^git ' "$R/log")"
	expect ctr-fresh-no-leftovers no_leftovers
fi
if real ctr-rerun 0 --version $T1; then
	expect ctr-rerun-no-pull called "pull " 0
	expect ctr-rerun-no-run-of-tar called "run .* tar " 0
fi
s0=$(state)
# Every step before the switch may fail; none of them changes the installed version or leaves files behind.
fails() { # NAME WANTED-MESSAGE
	expect "$1-message" says "$2"
	expect "$1-unchanged" test "$(state)" = "$s0"
}
if (STUB_PULL=fail real ctr-pull-fails 1); then fails ctr-pull-fails "could not pull $IMG2"; fi
if (STUB_CTR_GPU="Failed to initialize NVML" real ctr-no-gpu 1); then fails ctr-no-gpu "does not see the GPU"; fi
if (STUB_TAR=cut real ctr-copy-cut 1); then fails ctr-copy-cut "could not copy the host files"; fi
if (STUB_LABEL_SHA=0000 real ctr-wrong-sha 1); then fails ctr-wrong-sha "label states 0000"; fi
if (STUB_LABEL_VERSION=v90.9 real ctr-wrong-release 1); then fails ctr-wrong-release "the image is release v90.9, not $T2"; fi
# Broken off in the copy: the exit code names the signal, the stage is gone and the old version is current.
broken_off() { # NAME EXIT-CODE SIGNAL
	if (STUB_SIGNAL=$3 real "$1" "$2"); then
		expect "$1-no-stage" no_dir "$S/versions/.stage-$T2-container"
		expect "$1-unchanged" test "$(state)" = "$s0"
	fi
}
broken_off ctr-hup-in-copy 129 HUP
broken_off ctr-int-in-copy 130 INT
broken_off ctr-term-in-copy 143 TERM
(RUN="/bin/bash --posix" broken_off ctr-int-in-copy-bash-posix 130 INT)
(RUN="/bin/bash --posix" broken_off ctr-term-in-copy-bash-posix 143 TERM)
echo "$IMG1 dgxer-qwen4" >"$R/ps"
if real ctr-running 1; then fails ctr-running "container dgxer-qwen4: $IMG1"; fi
# Fetching goes on beside the running server, and installs nothing.
if real ctr-running-fetch 0 --fetch-only; then
	fails ctr-running-fetch "$T2 is fetched; nothing was installed"
	expect ctr-running-fetch-image grep -qxF "$IMG2" "$R/images"
fi
if (STUB_CTR_GPU="Failed to initialize NVML" real ctr-running-fetch-fails 1 --fetch-only); then fails ctr-running-fetch-fails "does not see the GPU"; fi
if real ctr-fetch-rollback 1 --fetch-only --rollback; then fails ctr-fetch-rollback "--fetch-only does not go with --rollback"; fi
if real ctr-running-rollback 1 --rollback; then fails ctr-running-rollback "stop the dgxer servers of this install first"; fi
if real ctr-running-uninstall 1 --yes --uninstall; then fails ctr-running-uninstall "stop the dgxer servers of this install first"; fi
# A container of another install's image does not stop anything.
echo "$REPO@sha256:3333 dgxer-qwen38" >"$R/ps"
# The runs that failed after their pull left the new image on the machine; without it the upgrade must pull.
grep -vxF "$IMG2" "$R/images" >"$R/images.new" || :
mv "$R/images.new" "$R/images"
if real ctr-upgrade 0; then
	expect ctr-upgrade-current is_link_to "$S/current" "versions/$T2-container"
	expect ctr-upgrade-previous is_link_to "$S/previous" "versions/$T1-container"
	expect ctr-upgrade-pull called "pull $IMG2\$" 1
fi
: >"$R/ps"
if real ctr-rollback 0 --rollback; then
	expect ctr-rollback-current is_link_to "$S/current" "versions/$T1-container"
	expect ctr-rollback-no-pull called "pull " 0
	expect ctr-rollback-runs runs_as "$B/dgxer" "dgxer from the image"
	expect ctr-rollback-says says "Rolled back to $T1 (container) (from $T2 (container))."
fi
# The previous version's image is gone: pulled again by the digest the install recorded, not one from the pin table.
grep -vF "$D2" "$R/images" >"$R/images.new" || true
mv "$R/images.new" "$R/images"
s0=$(state)
if (STUB_PULL=fail real ctr-rollback-pull-fails 1 --rollback); then fails ctr-rollback-pull-fails "could not pull $IMG2"; fi
if (SCRIPT=$INSTALL real ctr-rollback-repull 0 --rollback); then
	expect ctr-rollback-repull-pulls called "pull $IMG2\$" 1
	expect ctr-rollback-repull-current is_link_to "$S/current" "versions/$T2-container"
fi
rm "$V1/qwen4/COMPLETE"
s0=$(state)
if real ctr-rollback-incomplete 1 --rollback; then fails ctr-rollback-incomplete "is not complete"; fi
# Prepared weights at both default places, one of them unfinished, and a folder of that name that holds none.
WH=$R/home/.local/share/dgxer-weights-qwen4 WD=$R/data/dgxer-weights
mkdir -p "$WH/packed" "$WD/prepare" "$R/data/dgxer-weights-empty"
head -c 3000000 /dev/zero >"$WH/packed/w.dgxw"
echo MODEL_REV=x >"$WH/weights.env"
w0=$(snapshot "$WH"; snapshot "$R/data")
if real ctr-uninstall 0 --yes --uninstall; then
	expect ctr-uninstall-keeps-weights test "$(snapshot "$WH"; snapshot "$R/data")" = "$w0"
	expect ctr-uninstall-lists-home-weights grep -Eq "^(2\.9|3\.0)M $WH\$" "$R/out"
	expect ctr-uninstall-lists-data-weights grep -Eq "^[0-9.]+K? $WD\$" "$R/out"
	expect ctr-uninstall-lists-no-empty-folder silent dgxer-weights-empty
	expect ctr-uninstall-gone no_dir "$S"
	expect ctr-uninstall-link-gone no_dir "$B/dgxer"
	expect ctr-uninstall-lists-1 says "$IMG1"
	expect ctr-uninstall-lists-2 says "$IMG2"
	expect ctr-uninstall-removes-no-image test -z "$(grep -E '^docker (image rm|rmi|image prune|system)' "$R/log")"
fi

# The hand-over to dgxer setup. The image's stand-in for dgxer prints what setup was called with.
if real ctr-setup-no-tty 0; then
	expect ctr-setup-no-tty-not-started silent "setup got:"
	expect ctr-setup-no-tty-last-line test "$(tail -n 1 "$R/out")" = "This run set up no model and started no server. Next, on a terminal: dgxer setup"
	expect ctr-setup-no-tty-says-next grep -qx "  dgxer setup --yes --recipe qwen4-nvfp4" "$R/out"
fi
# The next steps name the default recipe as the installed release knows it: the new names came with v1.11.
sed '$d' "$INSTALL" >"$WORK/functions.sh"
next_recipe() { # VERSION-DIRECTORY WANTED-NAME
	# shellcheck source=/dev/null
	[ "$(. "$WORK/functions.sh"; SHARE=/x BIN=/x DRY_RUN=0 IMAGE=x; has_setup() { :; }; next_steps "$1" container | sed -n 's/^  dgxer setup --yes --recipe //p')" = "$2" ]
}
expect next-recipe-v1.10 next_recipe v1.10-container qwen4
expect next-recipe-v1.11 next_recipe v1.11-container qwen4-nvfp4
expect next-recipe-v1.11-source next_recipe v1.11 qwen4-nvfp4
if real ctr-setup-yes-alone 0 --yes; then expect ctr-setup-yes-alone-not-started silent "setup got:"; fi
if real ctr-setup-yes-recipe 0 --yes --recipe qwen4 --recipe=qwen38; then
	expect ctr-setup-yes-recipe-args says "setup got: setup --yes --recipe qwen4 --recipe qwen38 group="
fi
if real ctr-setup-bad-recipe 1 --yes --recipe 'a;b'; then expect ctr-setup-bad-recipe-says says "--recipe takes a recipe's name"; fi
if real ctr-setup-recipe-no-setup 1 --recipe qwen4 --no-setup; then expect ctr-setup-recipe-no-setup-says says "--no-setup leaves that out"; fi
# A server of the release that is current already does not stop a second run; its files stay as they are.
echo "$IMG2 dgxer-qwen4" >"$R/ps"
s0=$(state)
if real ctr-again-beside-server 0; then expect ctr-again-beside-server-unchanged test "$(state)" = "$s0"; fi
: >"$R/ps"

# The same with a terminal, from script(1), which types $ANSWERS. sudo is a stand-in that records its call.
tty_run() { # NAME WANT_RC ARGS...
	name=$1 want=$2
	shift 2
	: >"$R/log"
	cat >"$R/run.sh" <<EOF
cd "$R/home" && exec env -i HOME="$R/home" PATH="$R/path" DGXER_INSTALL_MEMINFO="$R/meminfo" DGXER_INSTALL_DATA="$R/data" \
	DGXER_INSTALL_DOCKER_SOCK="$R/docker.sock" STUB_LOG="$R/log" STUB_DOCKER="${STUB_DOCKER:-up}" STUB_GROUPS="${STUB_GROUPS:-ada}" \
	/bin/sh "$SCRIPT" $*
EOF
	rc=0
	out=$(printf "${ANSWERS:-}" | script -qec "/bin/sh $R/run.sh" /dev/null 2>&1) || rc=$?
	printf '%s\n' "$out" | tr -d '\r' >"$R/out"
	[ "$rc" = "$want" ] || { bad "$name" "exit $rc, want $want"; sed 's/^/     | /' "$R/out" | tail -15; return 1; }
}
sudo_calls() { [ "$(grep -c '^sudo ' "$R/log")" = "$1" ]; }
CHANGES=$R/home/.local/state/dgxer/system-changes.jsonl
if ! command -v script >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
	bad ctr-tty "script(1) and python3 are needed for the cases with a terminal"
else
	if tty_run ctr-tty-setup 0; then expect ctr-tty-setup-started says "setup got: setup group="; fi
	if tty_run ctr-tty-no-setup 0 --no-setup; then expect ctr-tty-no-setup-not-started silent "setup got:"; fi
	if tty_run ctr-tty-recipe 0 --recipe qwen38; then expect ctr-tty-recipe-args says "setup got: setup --recipe qwen38 group="; fi
	# Docker runs, and only its group keeps it from answering: a socket that this user cannot write to.
	python3 -I -c 'import socket, sys; socket.socket(socket.AF_UNIX).bind(sys.argv[1])' "$R/docker.sock"
	chmod 000 "$R/docker.sock"
	printf '#!/bin/sh\necho docker\n' >"$R/path/stat"
	printf '#!/bin/sh\ncase "$1" in -un) echo ada ;; *) echo "$STUB_GROUPS" ;; esac\n' >"$R/path/id"
	printf '#!/bin/sh\necho "sg $*" >>"$STUB_LOG"\n[ "$1 $2" = "docker -c" ] || exit 9\nIN_SG=1 exec sh -c "$3"\n' >"$R/path/sg"
	chmod +x "$R/path/stat" "$R/path/id" "$R/path/sg"
	if (STUB_DOCKER=group ANSWERS='\n' tty_run ctr-group-enter-is-no 1); then
		expect ctr-group-enter-is-no-shows says "sudo usermod -aG docker ada"
		expect ctr-group-enter-is-no-warns says "can become root on this machine"
		expect ctr-group-enter-is-no-sudo sudo_calls 0
		expect ctr-group-enter-is-no-record no_dir "$CHANGES"
	fi
	if (STUB_DOCKER=group ANSWERS='y\n' tty_run ctr-group-yes-option 1 --yes); then expect ctr-group-yes-option-sudo sudo_calls 0; fi
	if (STUB_DOCKER=group real ctr-group-no-tty 1); then expect ctr-group-no-tty-says says "does not answer without sudo"; fi
	if (STUB_DOCKER=group ANSWERS='y\n' tty_run ctr-group-agreed 0); then
		expect ctr-group-agreed-sudo grep -qx "sudo usermod -aG docker ada" "$R/log"
		expect ctr-group-agreed-one-sudo sudo_calls 1
		expect ctr-group-agreed-record grep -Eqx '\{"time":[0-9]+,"change":"docker-group","user":"ada"\}' "$CHANGES"
		expect ctr-group-agreed-setup says "setup got: setup group=1"
		expect ctr-group-agreed-plan says "Nothing more needs sudo. Models come later"
		expect ctr-group-agreed-plan-not-no-sudo silent "It uses no sudo."
	fi
	if (STUB_DOCKER=group STUB_GROUPS="ada docker" tty_run ctr-group-joined-before 0 --recipe qwen4); then
		expect ctr-group-joined-before-sudo sudo_calls 0
		expect ctr-group-joined-before-setup says "setup got: setup --recipe qwen4 group=1"
	fi
	# A shell from before the user joined the group must still see the servers that run.
	echo "$IMG2 dgxer-qwen4" >"$R/ps"
	s0=$(state)
	if (STUB_DOCKER=group STUB_GROUPS="ada docker" real ctr-group-running-uninstall 1 --yes --uninstall); then
		fails ctr-group-running-uninstall "container dgxer-qwen4: $IMG2"
	fi
	if (STUB_DOCKER=group STUB_GROUPS="ada docker" real ctr-group-running-other-release 1 --version $T1); then
		fails ctr-group-running-other-release "container dgxer-qwen4: $IMG2"
	fi
	if (STUB_DOCKER=group ANSWERS='y\n' tty_run ctr-group-agreed-running 1 --version $T1); then
		fails ctr-group-agreed-running "container dgxer-qwen4: $IMG2"
	fi
	: >"$R/ps"
	rm -f "$R/path/stat" "$R/path/id" "$R/path/sg"
	rm -rf "$R/docker.sock" "$R/home/.local/state"
fi
if real ctr-setup-uninstall 0 --yes --uninstall; then expect ctr-setup-uninstall-gone no_dir "$S"; fi

# Both kinds under one prefix, and v1.9's own script on it (tools/tests/install-v1.9.sh, the script v1.9 was published
# with): a user may still run that one.
if real mix-source 0 --yes --from-source --version v1.1 --model both; then
	expect mix-source-link test -L "$B/dgx-serve-cuda-qwen38"
fi
if real mix-to-container 0 --container --version $T1; then
	expect mix-to-container-current is_link_to "$S/current" "versions/$T1-container"
	expect mix-to-container-previous is_link_to "$S/previous" versions/v1.1
	expect mix-to-container-one-link test "$(ls "$B")" = dgxer
fi
if real mix-stays-container 0; then
	expect mix-stays-container-current is_link_to "$S/current" "versions/$T2-container"
	expect mix-stays-container-no-build cargo_calls 0
fi
if real mix-back-to-source 0 --yes --from-source --version v1.1.1 --model qwen38; then
	expect mix-back-to-source-current is_link_to "$S/current" versions/v1.1.1
	expect mix-back-to-source-previous is_link_to "$S/previous" "versions/$T2-container"
	expect mix-back-to-source-no-dgxer no_dir "$B/dgxer"
fi
OLD=$ROOT/tools/tests/install-v1.9.sh
expect mix-v1.9-script test "$(sha256sum "$OLD" | awk '{ print $1 }')" = eadb59f945da259e13a00a163eb726665f5afc16fbfae806aa2488af963c903a
if (SCRIPT=$OLD real mix-v1.9-rollback-to-container 0 --rollback); then
	expect mix-v1.9-rollback-to-container-current is_link_to "$S/current" "versions/$T2-container"
	expect mix-v1.9-rollback-to-container-runs runs_as "$B/dgxer" "dgxer from the image"
	expect mix-v1.9-rollback-to-container-no-dangling test -z "$(find "$B" -xtype l)"
fi
if (SCRIPT=$OLD real mix-v1.9-rollback-to-source 0 --rollback); then
	expect mix-v1.9-rollback-to-source-current is_link_to "$S/current" versions/v1.1.1
	expect mix-v1.9-rollback-to-source-runs runs_as "$B/dgx-serve-cuda" "dgx-serve-cuda model=qwen38 tag=v1.1.1"
fi
SCRIPT=
# Uninstall, item by item: what goes is shown to be the installer's, all else stays and is named. Source trees here are
# real clones, read by the real git.
SCRIPT=$SCRIPT_C
R=$WORK/uni
C=$R
setup_stubs "$R"
ln -sf "$(command -v git)" "$R/path/git"
S=$R/home/.local/share/dgxer
B=$R/home/.local/bin
V1=$S/versions/v1.1 VC=$S/versions/$T1-container
mkdir -p "$V1/qwen4/bin" "$V1/muse/bin" "$B"
g() { (cd "$R" && env -i HOME="$R/home" PATH="$PATH" git -c user.name=t -c user.email=t@example.com "$@") >/dev/null 2>&1; }
mkdir "$R/origin"
printf 'target/\ntarget-*/\n' >"$R/origin/.gitignore"
echo one >"$R/origin/README.md"
g init -q "$R/origin" && g -C "$R/origin" add . && g -C "$R/origin" commit -qm one && g -C "$R/origin" tag v1.1
g clone --depth 1 --branch v1.1 "file://$R/origin" "$V1/src"
REL=$(git -C "$V1/src" rev-parse HEAD)
for m in qwen4 muse; do
	for n in dgx-serve dgx-serve-cuda dgx-weights dgxer; do echo "$n" >"$V1/$m/bin/$n"; done
	echo "v1.1 $REL" >"$V1/$m/COMPLETE"
done
ln -s versions/v1.1 "$S/current"
ln -s "$S/current/qwen4/bin/dgxer" "$B/dgxer"
real uni-container 0 --container --version $T1 || :
expect uni-container-has-a-list grep -q '  ./src/install.sh$' "$VC/INSTALLED.sha256"
cp -a "$R/home/.local" "$WORK/uni-before"
again() { rm -rf "$R/home/.local" && cp -a "$WORK/uni-before" "$R/home/.local"; }
named() { grep -qxF "$1" "$R/out"; }

if real uni-all-gone 0 --yes --uninstall; then expect uni-all-gone-share no_dir "$S"; expect uni-all-gone-link test ! -L "$B/dgxer"; fi
# Build output in the tree goes with it.
again
mkdir -p "$V1/src/target/release" "$V1/src/target-muse" "$V1/.target-qwen4"
for d in src/target src/target-muse .target-qwen4; do echo x >"$V1/$d/CACHEDIR.TAG"; done
if real uni-build-output 0 --yes --uninstall; then expect uni-build-output-gone no_dir "$S"; fi

# Each way to have something of one's own in the tree keeps it, and the rest goes.
keeps() { # NAME COMMAND...: the change, made in the tree
	what=uni-keeps-$1
	shift
	again
	(cd "$V1/src" && "$@") || bad "$what" "the change failed: $*"
	kept=$(snapshot "$V1/src" | grep -v '^\./\.git/')
	if real "$what" 0 --yes --uninstall; then
		expect "$what-stays" test "$(snapshot "$V1/src" 2>/dev/null | grep -v '^\./\.git/')" = "$kept"
		expect "$what-named" named "$V1/src"
		expect "$what-rest-gone" test "$(ls -A "$S" "$S/versions" "$V1" | tr '\n' ' ')" = "$S: versions  $S/versions: v1.1  $V1: src "
	fi
}
changed() { echo two >README.md; }
untracked() { echo mine >notes; }
ignored() { echo notes >>.git/info/exclude; echo mine >notes; }
overlooked() { git update-index --assume-unchanged README.md; echo two >README.md; }
skipped() { git update-index --skip-worktree README.md; echo two >README.md; }
staged() { echo two >README.md; g -C "$V1/src" add README.md; g -C "$V1/src" stash; }
branched() { g -C "$V1/src" branch mine; }
committed() { echo two >README.md; g -C "$V1/src" commit -qam two; g -C "$V1/src" checkout -q v1.1; }
moved() { echo two >README.md; g -C "$V1/src" commit -qam two; }
weights() { mkdir -p target/w; echo x >target/CACHEDIR.TAG; echo w >target/w/my.dgxw; }
unmarked() { mkdir target; echo mine >target/notes; }
worktree() { g -C "$V1/src" worktree add --detach "$R/beside"; }
no_git() { rm -rf .git; }
keeps change changed
keeps untracked-file untracked
keeps ignored-file ignored
keeps assume-unchanged overlooked
keeps skip-worktree skipped
keeps stash staged
keeps branch branched
keeps earlier-commit committed
keeps commit moved
keeps weights-in-target weights
keeps target-of-ones-own unmarked
keeps worktree worktree
keeps tree-without-git no_git

# What git is told in the environment does not point it elsewhere, and looking writes nothing into the tree.
again
touch -d '2001-01-01' "$V1/src/README.md"
index=$(sha256sum "$V1/src/.git/index")
if real uni-dry 0 --dry-run --uninstall; then
	expect uni-dry-index test "$(sha256sum "$V1/src/.git/index")" = "$index"
	expect uni-dry-says grep -qxF "would run: rm -rf $V1/src" "$R/out"
	expect uni-dry-nothing-named test -z "$(grep 'stays: it holds' "$R/out")"
fi
git -C "$V1/src" status >/dev/null
expect uni-dry-control test "$(sha256sum "$V1/src/.git/index")" != "$index"

# The files of a container install: an unchanged one goes by its sum, a changed or foreign one stays, and nothing goes
# through a link that somebody put in the place of a folder.
again
echo mine >>"$VC/src/install.sh"
echo mine >"$VC/src/notes"
mkdir "$VC/prepare" && echo w >"$VC/prepare/w.dgxw"
mkdir "$R/elsewhere" && cp "$VC/src/bin/dgxer" "$R/elsewhere/dgxer" && rm -r "$VC/src/bin" && ln -s "$R/elsewhere" "$VC/src/bin"
if real uni-list 0 --yes --uninstall; then
	expect uni-list-left test "$(cd "$S" && find . ! -type d | sort | tr '\n' ' ')" = "./versions/$T1-container/INSTALLED.sha256 ./versions/$T1-container/prepare/w.dgxw ./versions/$T1-container/src/bin ./versions/$T1-container/src/install.sh ./versions/$T1-container/src/notes "
	expect uni-list-not-through-a-link test -f "$R/elsewhere/dgxer"
	expect uni-list-names-src named "$VC/src"
	expect uni-list-names-prepare named "$VC/prepare"
	expect uni-list-no-word-on-old silent "kept no list"
fi
# A changed command stays, also the second time. The list names it, so the rule for installs without one does not count.
again
echo mine >>"$VC/qwen4/bin/dgxer"
for n in once twice; do
	if real "uni-changed-command-$n" 0 --yes --uninstall; then
		expect "uni-changed-command-$n-stays" test "$(tail -n 1 "$VC/qwen4/bin/dgxer" 2>/dev/null)" = mine
		expect "uni-changed-command-$n-rest-gone" test "$(cd "$S" && find . ! -type d | sort | tr '\n' ' ')" = "./versions/$T1-container/INSTALLED.sha256 ./versions/$T1-container/qwen4/bin/dgxer "
		expect "uni-changed-command-$n-named" named "$VC/qwen4"
	fi
done
# Folders that are no install: another name, or a release's name without anything that an install leaves.
again
mkdir -p "$S/versions/archive" "$S/versions/v1.2/qwen4/bin" "$S/versions/v1.1-mine" && cp -a "$V1/qwen4" "$S/versions/archive/" && cp -a "$V1/qwen4" "$S/versions/v1.1-mine/"
echo mine >"$S/versions/v1.2/qwen4/bin/dgxer"
others=$(cd "$S/versions" && find archive v1.2 v1.1-mine ! -type d | sort)
if real uni-no-install 0 --yes --uninstall; then
	expect uni-no-install-stays test "$(cd "$S/versions" && find . ! -type d | sed 's#^\./##' | sort)" = "$others"
	for d in archive v1.2 v1.1-mine; do expect "uni-no-install-names-$d" named "$S/versions/$d/qwen4"; done
fi
# A copy under a name that this script does not give stays whole. Its own second name for a folder moved aside goes.
again
for d in "$VC.old-archive" "$VC.old-1" "$VC.old-2"; do cp -a "$VC" "$d"; done
cp -a "$V1/src" "$V1/src.old-archive"
if real uni-copies 0 --yes --uninstall; then
	for d in "$VC.old-archive" "$VC.old-1"; do expect "uni-copies-stay-${d##*.}" test -f "$d/INSTALLED.sha256" -a -f "$d/qwen4/bin/dgxer" -a -f "$d/src/install.sh"; done
	expect uni-copies-tree-stays test -f "$V1/src.old-archive/README.md"
	expect uni-copies-own-name-gone no_dir "$VC.old-2"
	expect uni-copies-named named "$VC.old-archive/INSTALLED.sha256"
fi
# In the folder of an install that kept no list, a model's folder without the mark of a finished build is somebody's own.
again
mkdir -p "$V1/qwen4.old/bin" && echo mine >"$V1/qwen4.old/bin/dgxer"
if real uni-unfinished-model 0 --yes --uninstall; then
	expect uni-unfinished-model-stays test "$(cat "$V1/qwen4.old/bin/dgxer" 2>/dev/null)" = mine
	expect uni-unfinished-model-named named "$V1/qwen4.old"
	expect uni-unfinished-model-rest-gone test "$(find "$S" ! -type d)" = "$V1/qwen4.old/bin/dgxer"
fi
# A container install was never built here, so what looks like build output in it is somebody's own.
again
mkdir "$VC/.target-archive" && echo x >"$VC/.target-archive/CACHEDIR.TAG" && echo mine >"$VC/.target-archive/notes"
cp -a "$VC/.target-archive" "$V1/.target-archive"
if real uni-container-target 0 --yes --uninstall; then
	for d in "$VC" "$V1"; do
		expect "uni-container-target-stays-${d##*/}" test "$(cat "$d/.target-archive/notes" 2>/dev/null)" = mine
		expect "uni-container-target-named-${d##*/}" named "$d/.target-archive"
	done
fi
# A folder that nobody may look into: what is in it is not known to be gone, so the list stays until it is.
if [ "$(id -u)" != 0 ]; then
	again
	echo mine >>"$VC/qwen4/bin/dgxer"
	chmod 600 "$VC/qwen4/bin"
	if real uni-closed-folder 0 --yes --uninstall; then
		expect uni-closed-folder-keeps-the-list test -f "$VC/INSTALLED.sha256"
		expect uni-closed-folder-named named "$VC/qwen4"
	fi
	chmod 755 "$VC/qwen4/bin"
	if real uni-closed-folder-opened 0 --yes --uninstall; then
		expect uni-closed-folder-opened-stays test "$(tail -n 1 "$VC/qwen4/bin/dgxer" 2>/dev/null)" = mine
	fi
	# The same in a source install, where a second list still marks the version as an install.
	again
	for m in qwen4 muse; do
		(cd "$V1/$m" && find . -type f -exec sha256sum {} + >"$WORK/list" && mv "$WORK/list" INSTALLED.sha256)
		echo mine >>"$V1/$m/bin/dgx-serve"
	done
	chmod 600 "$V1/qwen4/bin"
	real uni-closed-model 0 --yes --uninstall || :
	chmod 755 "$V1/qwen4/bin"
	if real uni-closed-model-opened 0 --yes --uninstall; then
		for m in qwen4 muse; do expect "uni-closed-model-opened-stays-$m" test "$(tail -n 1 "$V1/$m/bin/dgx-serve" 2>/dev/null)" = mine; done
	fi
	again
	chmod 000 "$VC/src"
	if real uni-closed-tree 0 --yes --uninstall; then expect uni-closed-tree-named named "$VC/src"; fi
	chmod 755 "$VC/src" 2>/dev/null || :
fi
# A mark that is a pipe or a link is none, and nobody waits for it.
again
mkdir -p "$S/versions/v1.2/.stage-notes" "$S/versions/v1.3/qwen4/bin" && mkfifo "$S/versions/v1.2/.stage-notes/COMPLETE" "$S/versions/v1.2/KIND" "$S/versions/v1.2/IMAGE"
echo mine >"$S/versions/v1.3/qwen4/bin/dgxer" && echo "v1.3 x" >"$R/mark" && ln -s "$R/mark" "$S/versions/v1.3/qwen4/COMPLETE"
if (RUN="$(command -v timeout) 20 /bin/sh" real uni-odd-marks 0 --yes --uninstall); then
	expect uni-odd-marks-stay test -p "$S/versions/v1.2/.stage-notes/COMPLETE" -a -f "$S/versions/v1.3/qwen4/bin/dgxer"
	expect uni-odd-marks-rest-gone test ! -e "$V1" -a ! -e "$VC"
fi
# A file with the list's name that lies outside an install is named like any other.
again
mkdir "$S/versions/archive" && echo mine >"$S/versions/archive/INSTALLED.sha256"
if real uni-foreign-list 0 --yes --uninstall; then
	expect uni-foreign-list-named named "$S/versions/archive/INSTALLED.sha256"
	expect uni-foreign-list-stays test "$(find "$S" ! -type d)" = "$S/versions/archive/INSTALLED.sha256"
fi
# Nothing goes through a link to a folder whose name differs from the right one by a line break at its end.
again
beside="$VC/src/bin
"
mv "$VC/src/bin" "$beside" && ln -s "$beside" "$VC/src/bin"
if real uni-link-line-break 0 --yes --uninstall; then expect uni-link-line-break-stays test -f "$beside/dgxer"; fi
# A "current" or "previous" that this script did not make is never replaced. What it points at stays as it was.
for f in current previous; do
	again
	ln -sfn versions/v1.1 "$S/current"
	rm -f "$S/$f" && echo mine >"$S/$f"
	if real "uni-foreign-$f" 1 --container --version $T1; then
		expect "uni-foreign-$f-stays" test "$(cat "$S/$f")" = mine
		expect "uni-foreign-$f-says" says "$S/$f was not made by this script; move it away, then run again"
	fi
done
again
rm "$S/current" && echo mine >"$S/current"
if real uni-foreign-rollback 1 --rollback; then
	expect uni-foreign-rollback-stays test "$(cat "$S/current")" = mine
	expect uni-foreign-rollback-previous is_link_to "$S/previous" versions/v1.1
	expect uni-foreign-rollback-says says "$S/current was not made by this script"
fi
# A name with a line break in it ends too, and is shown on one line.
again
long=$(printf 'b%.0s' $(seq 200))
echo mine >"$VC/src/a
$long"
if (RUN="$(command -v timeout) 20 /bin/sh" real uni-line-break 0 --yes --uninstall); then
	expect uni-line-break-stays test -f "$VC/src/a
$long"
	expect uni-line-break-named named "$VC/src"
fi
echo mine >"$S/a
$long"
if (RUN="$(command -v timeout) 20 /bin/sh" real uni-line-break-above 0 --yes --uninstall); then expect uni-line-break-above-named named "$S/a?$long"; fi
# An install of an earlier release has no list: its src stays, its command goes.
again
rm -f "$VC/INSTALLED.sha256"
if real uni-no-list 0 --yes --uninstall; then
	expect uni-no-list-src test -f "$VC/src/install.sh"
	expect uni-no-list-named named "$VC/src"
	expect uni-no-list-why says "kept no list"
	expect uni-no-list-rest-gone test "$(ls -A "$VC")" = src
fi
# The folder of the install is a link to another disk.
again
mv "$S" "$R/disk" && ln -s "$R/disk" "$S" && echo mine >"$S/versions/v1.1/mine"
if real uni-link 0 --yes --uninstall; then
	expect uni-link-named named "$V1/mine"
	expect uni-link-left test "$(find "$R/disk" ! -type d)" = "$R/disk/versions/v1.1/mine"
fi
# A change made while the question stands counts.
if command -v script >/dev/null 2>&1; then
	again
	(
		i=0
		until grep -q '\[y/N\]' "$R/asked" 2>/dev/null || [ "$i" -ge 100 ]; do sleep 0.1; i=$((i + 1)); done
		echo mine >"$V1/src/notes"
		echo y
		sleep 1
	) | env -i HOME="$R/home" PATH="$R/path" STUB_LOG="$R/log" STUB_DOCKER=up "$(command -v script)" -qfec "/bin/sh $SCRIPT_C --uninstall" "$R/asked" >/dev/null 2>&1 || :
	expect uni-late-change test "$(cat "$V1/src/notes" 2>/dev/null)" = mine -a ! -e "$V1/qwen4"
fi
# Installed again over an incomplete version: that folder is moved aside, never deleted.
again
rm "$VC/qwen4/COMPLETE"
echo mine >"$VC/mine"
if real uni-incomplete 0 --container --version $T1; then
	expect uni-incomplete-kept test "$(cat "$VC.old/mine" 2>/dev/null)" = mine
	expect uni-incomplete-says says "$VC.old"
	expect uni-incomplete-new test -f "$VC/qwen4/COMPLETE" -a ! -e "$VC/mine"
fi
if real uni-incomplete-gone 0 --yes --uninstall; then expect uni-incomplete-gone-left test "$(find "$S" ! -type d)" = "$VC.old/mine"; fi
SCRIPT=

claims=$(grep -lE 'is installed in|^Next: |^Uninstalled|^Rolled back' "$GOLDEN"/ctr-dry-*.out || true)
if [ -z "$claims" ]; then pass ctr-dry-claims-nothing; else bad ctr-dry-claims-nothing "a dry run speaks as if it had installed: $claims"; fi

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

# The whole file parses in every shell that people pipe it into. Bash counts too, and without --posix: only then does
# bash refuse a single apostrophe in "${x:-...}". The control is that line.
parses() { "$1" -n "$2" 2>/dev/null; }
printf '%s\n' 'x=' 'echo "${x:-Docker'"'"'s directory}"' >"$WORK/apostrophe.sh"
for s in /bin/sh /usr/bin/dash /bin/bash; do
	if parses "$s" "$INSTALL"; then pass "parses-$s"; else bad "parses-$s" "$("$s" -n "$INSTALL" 2>&1 | head -2)"; fi
done
if parses /bin/bash "$WORK/apostrophe.sh"; then bad parses-control "bash accepted the planted line"; else pass parses-control; fi

# Optional: the real tags on the public repo still point to the pinned commits.
if [ "$LIVE" = 1 ]; then
	for v in v1.13.1 v1.13 v1.12.2 v1.12.1 v1.12 v1.11 v1.10 v1.9 v1.8 v1.7 v1.6 v1.5 v1.4 v1.3 v1.2 v1.1.1 v1.1; do
		(LIVE_GIT=1 check "live-ls-remote-$v" 0 --dry-run --from-source --version "$v")
	done
fi

PASS=$(grep -c pass "$RESULTS" || true)
FAIL=$(grep -c fail "$RESULTS" || true)
echo "test_install: $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
