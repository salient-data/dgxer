#!/usr/bin/env bash
# Retired in v1.5. Releases up to v1.4 built two images per model here: the server image dgxer-engine:<tag> and the
# preparation image dgxer-prep:<tag>. From v1.5 one image holds every model: tools/build-image.sh builds
# dgxer:<release> (README, "Build"). This stub stays so that an old command line stops with that pointer instead of
# "No such file".
echo "build-engine-image.sh: retired in v1.5. Build the one release image with tools/build-image.sh (dgxer:<release>," >&2
echo "  every model), or run dgxer build --backend container. See README.md, Build." >&2
exit 2
