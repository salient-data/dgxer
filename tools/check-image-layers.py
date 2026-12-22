#!/usr/bin/env python3
"""Fails if any layer of an image holds a file it must not: the CA bundle the image's apt step used, or the build's
apt script (tools/build-image.sh step 5).

    docker save dgxer:v1.5 | python3 -I tools/check-image-layers.py BUNDLE [SCRIPT]

Reads the `docker save` archive from stdin as a stream (nothing is written to disk). A layer file fails when its base
name is the bundle's or the script's, or when its size and sha256 equal either file's (a renamed copy). Layers may be
plain or compressed tars (docker's classic or OCI layout). Prints the layers and files scanned; zero layers scanned
is a failure, never a pass.
"""
import hashlib
import os
import sys
import tarfile

NAMES = {"ca-certificates.crt", "apt-ca", "apt-snapshot.sh"}


def sha256(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1 << 20), b""):
        h.update(b)
    return h.hexdigest()


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    banned = {}
    for p in sys.argv[1:]:
        with open(p, "rb") as f:
            banned[(os.path.getsize(p), sha256(f))] = p
    sizes = {s for s, _ in banned}
    layers = files = 0
    bad = []
    outer = tarfile.open(fileobj=sys.stdin.buffer, mode="r|")
    for m in outer:
        if not m.isfile():
            continue
        f = outer.extractfile(m)
        try:
            inner = tarfile.open(fileobj=f, mode="r|*")
            first = inner.next()
        except tarfile.TarError:
            # manifest.json, config blobs, index.json: small and not layers. A large blob that is no tar this reads
            # (a zstd layer) would go unscanned: that fails.
            if m.size > 1 << 20:
                bad.append(f"{m.name}: {m.size} bytes that are no readable tar (unscanned layer?)")
            continue
        layers += 1
        e = first
        while e is not None:
            if e.isfile():
                files += 1
                base = os.path.basename(e.name)
                if base in NAMES:
                    bad.append(f"{m.name}: {e.name} (named like a banned file)")
                elif e.size in sizes:
                    h = sha256(inner.extractfile(e))
                    if (e.size, h) in banned:
                        bad.append(f"{m.name}: {e.name} (same bytes as {banned[(e.size, h)]})")
            e = inner.next()
    print(f"check-image-layers: {layers} layers, {files} files scanned")
    if layers == 0:
        sys.exit("check-image-layers: FAIL no layer found in the archive")
    if bad:
        print("\n".join(f"check-image-layers: FAIL {b}" for b in bad), file=sys.stderr)
        sys.exit(1)
    print("check-image-layers: no banned file in any layer")


if __name__ == "__main__":
    main()
