#!/bin/sh
# Clean-container build check of install.sh.
#
#   tools/tests/install-container/run.sh MIRROR
#
# MIRROR: a local bare git repository holding the public repo's tag v1.1.1 at a491300b (made once, outside this
# script, by one approved fetch of the public repo; this script never touches the network).
#
# Steps:
#   1. (no step: it is a full kernel compile, so run it only when the host allows a build of that size)
#   2. build the image dgxer-install-check:<sha of the Dockerfile> (network: apt and rustup, image build only);
#   3. copy the host's ~/.cargo/registry (235 MB) to a scratch directory, so cargo builds offline;
#   4. run install.sh inside the container with --network none, --runtime runc, NVIDIA_VISIBLE_DEVICES=void,
#      --cpus 2, --memory 24g, CARGO_BUILD_JOBS=2, nice 19, DGXER_REPO_URL=file:///mirror, and a stub
#      nvidia-smi that reports a GB10 (the container has no GPU; everything else in preflight is real);
#   5. check: exit 0; COMPLETE written; dgx-serve, dgx-serve-cuda and dgx-weights are aarch64 ELF executables
#      reached through ~/.local/bin; dgx-serve-cuda carries sm_121a SASS (cuobjdump --list-elf);
#   6. remove the container (--rm), the image (docker rmi) and the scratch directory, whatever the result.
set -eu
MIRROR=${1:?usage: run.sh MIRROR (a bare repo with tag v1.1.1)}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
HERE=$ROOT/tools/tests/install-container
SCRATCH=${TMPDIR:-/tmp}/dgxer-install-container.$$
TAG=dgxer-install-check:$(sha256sum "$HERE/Dockerfile" | cut -c1-12)
PASSED=0

if ! git -C "$MIRROR" rev-parse -q --verify 'refs/tags/v1.1.1^{commit}' >/dev/null 2>&1; then
	echo "run.sh: $MIRROR has no tag v1.1.1" >&2
	exit 2
fi

# shellcheck disable=SC2317 # called by the EXIT trap
cleanup() {
	docker rmi "$TAG" >/dev/null 2>&1 || true
	# The base image (about 8 GB) is pulled only for this check: remove it after a pass, keep it for a retry.
	if [ "$PASSED" = 1 ]; then
		docker rmi "$(sed -n 's/^FROM //p' "$HERE/Dockerfile")" >/dev/null 2>&1 || true
	fi
	rm -rf "$SCRATCH"
}
trap cleanup EXIT

mkdir -p "$SCRATCH/stub"
cp -r "$HOME/.cargo/registry" "$SCRATCH/registry"
cat >"$SCRATCH/stub/nvidia-smi" <<'EOF'
#!/bin/sh
case "$*" in *name*) echo "NVIDIA GB10" ;; *driver_version*) echo "580.196.07" ;; esac
EOF
chmod 755 "$SCRATCH/stub/nvidia-smi"

# BuildKit runs the RUN steps with its own runc, not the default nvidia runtime; they need no GPU.
nice -n 19 docker build -t "$TAG" "$HERE"
echo "image $TAG: $(docker image inspect -f '{{.Size}}' "$TAG" | awk '{ printf "%.1f GB", $1 / 1e9 }')"

rc=0
docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void --network none --cpus 2 --memory 24g \
	-e CARGO_BUILD_JOBS=2 -e CARGO_NET_OFFLINE=true -e DGXER_REPO_URL=file:///mirror \
	-v "$MIRROR:/mirror:ro" -v "$ROOT/install.sh:/in/install.sh:ro" -v "$HERE/check-sass.sh:/in/check-sass.sh:ro" \
	-v "$SCRATCH/stub:/stub:ro" \
	-v "$SCRATCH/registry:/home/ubuntu/.cargo/registry" \
	"$TAG" sh -c '
		set -e
		PATH=/stub:$PATH nice -n 19 sh /in/install.sh --yes --version v1.1.1 --model qwen4
		S=$HOME/.local/share/dgxer
		test -f "$S/versions/v1.1.1/qwen4/COMPLETE"
		for n in dgx-serve dgx-serve-cuda dgx-weights; do
			f=$(readlink -f "$HOME/.local/bin/$n")
			head -c 20 "$f" | od -An -tx1 | grep -q "7f 45 4c 46" || { echo "not ELF: $f"; exit 1; }
			echo "ok $n -> $f"
		done
		sh /in/check-sass.sh "$(readlink -f "$HOME/.local/bin/dgx-serve-cuda")"
	' || rc=$?
[ "$rc" = 0 ] && PASSED=1
echo "install-container: rc=$rc"
exit "$rc"
