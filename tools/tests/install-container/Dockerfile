# Clean-container build check: a CPU-only image with the CUDA 13.0 toolkit (nvcc compiles the sm_121a
# kernels without a GPU), git, curl, a C toolchain and Rust 1.95.0 (rust-toolchain.toml), as on a fresh DGX Spark.
# tools/tests/install-container/run.sh builds it, runs install.sh in it with no network, checks the result and
# removes the image. The base image and rustup-init are pinned below.
#
# Expected size (estimate, not measured): about 8-10 GB uncompressed (the CUDA devel base is most of it; Rust's
# minimal profile adds about 0.6 GB). run.sh prints the measured size.

# nvidia/cuda:13.0.2-devel-ubuntu24.04, linux/arm64 manifest (the list is sha256:5dc1bca2...; read with
# docker buildx imagetools inspect). The host has nvcc 13.0.88.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:450d11555d20ac8ebbbc13ebf17589c2bd42869171a90179ce7098b4a5e64c6a

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates build-essential \
 && rm -rf /var/lib/apt/lists/*

# A non-root user, as install.sh never uses sudo: everything goes under its ~/.local and ~/.cargo. The Ubuntu
# 24.04 base already has `ubuntu` at UID 1000 (useradd -u 1000 fails there).
USER ubuntu
WORKDIR /home/ubuntu
ENV PATH=/home/ubuntu/.cargo/bin:/usr/local/cuda/bin:$PATH

# Rust pinned to rust-toolchain.toml's channel, installed by rustup-init 1.29.4 checked against its published sha256.
ARG RUSTUP_VERSION=1.29.4
ARG RUSTUP_SHA256=62688ed6e38d7331725d3d7d6029811188350be85d74f07f6edf22929a8a9125
RUN curl --proto '=https' --tlsv1.2 -fsSo /tmp/rustup-init \
      "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/aarch64-unknown-linux-gnu/rustup-init" \
 && echo "${RUSTUP_SHA256}  /tmp/rustup-init" | sha256sum -c - \
 && chmod +x /tmp/rustup-init \
 && /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain 1.95.0 \
 && rm /tmp/rustup-init \
 && cargo --version
