# The dgxer engine server image: dgx-serve (mock engine, the entrypoint) and
# dgx-serve-cuda (the GPU engine; tools/serve-engine.sh selects it with
# --entrypoint for ENGINE=cuda) on Ubuntu 24.04 (the host's glibc).
# The CUDA driver (libcuda.so.1) comes from the NVIDIA container runtime
# (--gpus all); the engine loads it at run time, so no CUDA base image is needed.
# Built by tools/build-engine-image.sh from a context holding only the binaries,
# the license files and the io_uring seccomp profile. Weight preparation is in a
# separate image (docker/prep.Dockerfile), so this one carries no Python.
FROM ubuntu@sha256:68ee22004a9109b44973313b02ff7b1de250f1de0f5ecb628d73f579aaff33ac
COPY dgx-serve /usr/local/bin/dgx-serve
COPY dgx-serve-cuda /usr/local/bin/dgx-serve-cuda
COPY build-info.json /opt/dgxer/build-info.json
COPY LICENSE NOTICE THIRD_PARTY_NOTICES.md seccomp-io-uring.json /opt/dgxer/
COPY licenses /opt/dgxer/licenses
ENTRYPOINT ["/usr/local/bin/dgx-serve"]
