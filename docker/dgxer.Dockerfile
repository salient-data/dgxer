# The dgxer release image dgxer:<release>, one image for every model dgxer builds, and its sources image.
#
#   /opt/dgxer/<model>/{dgx-serve-cuda, dgx-weights, dgx-serve}   per model (qwen4, qwen38, muse): the GPU server, the packer
#                                                                 `dgxer prepare` runs, and the plain API server
#   /opt/dgxer/bin/dgxer                                          the CLI with its built-in recipes
#   /opt/dgxer/tools/                                             the weight-preparation scripts
#   /opt/dgxer/python/                                            the Python and NumPy those scripts run on
#   /opt/dgxer/host/                                              what the host needs to use the image: the CLI and the
#                                                                 preparation script, laid out like a source tree (links)
#   /opt/dgxer/{pins.tsv, packages.tsv, build-info.json, USAGE, SOURCES, LICENSE, NOTICE, THIRD_PARTY_NOTICES.md,
#               licenses/, seccomp-io-uring.json}
#
# Built by tools/build-image.sh, from a context that holds only those files; every binary comes from
# `dgxer build --image-binaries` (with its path maps), and pins.tsv lists their sha256. Python ships for
# `dgxer prepare` only: the servers never run it. `dgxer start` runs the server with --read-only, --cap-drop ALL,
# --security-opt no-new-privileges and the caller's uid:gid. The CUDA driver (libcuda.so.1) is the host's: the NVIDIA
# container runtime (--gpus all) adds it when the container starts.
#
# The base image is kept whole: no package is added, changed or removed, and every file of dgxer is under /opt/dgxer.
FROM nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:56d9d8183e2181a20be6b0d3801d1f056a0e75c17706df939ba207b126e1cb9c AS image
COPY opt /opt/dgxer
ENV PATH=/opt/dgxer/python/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
# packages.tsv: after the lines the build wrote for Python and NumPy, the name, version and architecture of each of the
# base image's packages, and "base".
RUN --network=none dpkg-query -W -f '${Package}\t${Version}\t${Architecture}\tbase\n' >> /opt/dgxer/packages.tsv
# No test runs here, because it would leave files in a layer: tools/build-image.sh tests the finished image.
# No server is the default: the entrypoint prints how to run the image and exits 64. It reads no arguments and selects
# no binary; `dgxer start --backend container` names the server with --entrypoint.
ENTRYPOINT ["/bin/sh", "-c", "cat /opt/dgxer/USAGE >&2; exit 64"]

# The sources image dgxer:<release>-sources (tools/build-sources-image.sh): files only, nothing in it runs.
#   docker create --name src dgxer:<release>-sources none && docker cp src:/ dgxer-sources && docker rm src
FROM scratch AS sources
COPY . /
