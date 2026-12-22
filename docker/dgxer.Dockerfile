# The dgxer release image dgxer:<release> (v1.5 on): one image for every model dgxer builds.
#
#   /opt/dgxer/<model>/{dgx-serve-cuda, dgx-weights, dgx-serve}   per model (qwen4, qwen38): the GPU server, the packer
#                                                                 `dgxer prepare` runs, and the plain API server
#   /opt/dgxer/bin/dgxer                                          the CLI with its built-in recipes
#   /opt/dgxer/tools/                                             the weight-preparation scripts (python3, NumPy)
#   /opt/dgxer/{pins.tsv, packages.tsv, build-info.json, USAGE, LICENSE, NOTICE, THIRD_PARTY_NOTICES.md, licenses/,
#               seccomp-io-uring.json}
#
# Built by tools/build-image.sh, from a context that holds only those files; every binary comes from
# `dgxer build --image-binaries` (with its path maps), and pins.tsv lists their sha256. Python ships for
# `dgxer prepare` only: the servers never run it. `dgxer start` runs the server with --read-only, --cap-drop ALL,
# --security-opt no-new-privileges and the caller's uid:gid. The CUDA driver (libcuda.so.1) comes from the NVIDIA
# container runtime (--gpus all) and is loaded at run time, so no CUDA base image is needed.
FROM ubuntu@sha256:68ee22004a9109b44973313b02ff7b1de250f1de0f5ecb628d73f579aaff33ac
# The Ubuntu archive at one snapshot.ubuntu.com moment, so a rebuild gets the same packages and `apt-get source` at the
# same moment fetches their sources. docker/apt-snapshot.sh points every source at https://snapshot.ubuntu.com/ubuntu/
# <SNAPSHOT>/, fails the build if apt fetched anything from elsewhere, and writes packages.tsv (line 1: the snapshot URI;
# then name, version, architecture and the sha256 of each .deb as fetched, "base" for the base image's packages).
# Both mounts last for this step only, so neither the script nor the CA bundle is in any layer: the bundle (a BuildKit
# secret, tools/build-image.sh passes the host's) only lets apt verify snapshot.ubuntu.com's TLS certificate, and
# the image checks scan every layer for it. The secret is world-readable (mode=0444; the default 0400 is root's only)
# because apt fetches as its unprivileged _apt user (0400 fails with "Could not load certificates").
ARG SNAPSHOT
RUN --mount=type=bind,source=apt-snapshot.sh,target=/run/dgxer-build/apt-snapshot.sh \
    --mount=type=secret,id=apt-ca,required=true,mode=0444 \
    test -n "$SNAPSHOT" && SNAPSHOT="$SNAPSHOT" sh /run/dgxer-build/apt-snapshot.sh /run/secrets/apt-ca
COPY opt /opt/dgxer
# The decoder's round-trip tests run against this image's NumPy (Ubuntu's, not the one they were written on).
RUN python3 -I /opt/dgxer/tools/tests/test_csf_decode.py
# No server is the default: the entrypoint prints how to run the image and exits 64. It reads no arguments and selects
# no binary; `dgxer start --backend container` names the server with --entrypoint.
ENTRYPOINT ["/bin/sh", "-c", "cat /opt/dgxer/USAGE >&2; exit 64"]
