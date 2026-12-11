# The dgxer weight-preparation image, used only by tools/prepare-weights.sh: the
# CSF decoder (tools/csf_decode.py), the PLE row repacker
# (tools/ple_repack_nvfp4.py) and the pack tool dgx-weights (the dgx-loader
# example `weights`, which loads the checkpoint onto the GPU and writes the .dgxw
# file the server boots from). Same base image as the server image
# (docker/engine.Dockerfile), so dgx-weights runs on the glibc it was built for;
# the CUDA driver again comes from the NVIDIA container runtime (--gpus all).
# Built by tools/build-engine-image.sh with PREP=1, from the same commit as the
# server image, because the server only reads packed files whose layout version
# matches its own.
FROM ubuntu@sha256:68ee22004a9109b44973313b02ff7b1de250f1de0f5ecb628d73f579aaff33ac
# python3 and python3-numpy come from Ubuntu's live archive, not pinned: the archive keeps only the newest version, so
# an exact pin would stop installing after the next update. dgxer v1 was built and verified with python3
# 3.12.3-0ubuntu2.1 and python3-numpy 1:1.26.4+ds-6ubuntu1. The image records what it got in
# /opt/dgxer/packages.tsv, and tools/prepare-weights.sh logs those two lines. Its pinned output hashes
# (tools/weights/*.manifest) catch a NumPy that changes the outputs.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-numpy \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /opt/dgxer \
 && dpkg-query -W -f '${Package}\t${Version}\n' > /opt/dgxer/packages.tsv \
 && grep -E '^python3(-numpy)?	' /opt/dgxer/packages.tsv
COPY dgx-weights /usr/local/bin/dgx-weights
COPY tools /opt/dgxer/tools
COPY build-info.json LICENSE NOTICE THIRD_PARTY_NOTICES.md seccomp-io-uring.json /opt/dgxer/
COPY licenses /opt/dgxer/licenses
# The decoder's round-trip tests run against this image's NumPy (Ubuntu's, not the one they were written on).
RUN python3 -I /opt/dgxer/tools/tests/test_csf_decode.py
CMD ["python3", "/opt/dgxer/tools/csf_decode.py", "--help"]
