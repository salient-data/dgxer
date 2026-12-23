#!/usr/bin/env python3
"""Checks the layers of a dgxer image against its base image (tools/build-image.sh step 5).

    docker save dgxer:v1.9 | python3 -I tools/check-image-layers.py BASE_DIFF_IDS

BASE_DIFF_IDS is a file with the base image's layer ids (docker image inspect -f '{{json .RootFS.Layers}}'). Reads the
`docker save` archive from stdin as a stream; nothing is written to disk. It fails when
- a layer of the base is missing from the image (the base is kept whole);
- a layer added to it holds a file outside /opt/dgxer, or deletes a file (a whiteout);
- an added layer holds what the image must not carry: model weights, packs or a tokenizer file, a CUDA or driver
  library, a compiler, a CA bundle, a Python cache, a set-user-ID file, or a file open for writing by everyone.
Prints the layers and files scanned; an archive without an added layer is a failure, never a pass.
"""
import gzip
import hashlib
import json
import re
import stat
import sys
import tarfile

ROOT = "opt/dgxer"
BANNED = [
    (re.compile(p), why) for p, why in (
        (r"\.(safetensors|dgxw|gguf|rows|bin|pt|npz)$", "model weights or a pack"),
        (r"(^|/)(tokenizer[^/]*\.json|tiktoken\.model|vocab\.json|merges\.txt|chat_template\.jinja)$", "a tokenizer file"),
        (r"(^|/)lib(cuda|cudart|nvidia|nv|cu[a-z]+)[^/]*\.(so|a)(\.|$)", "a CUDA or driver library"),
        (r"(^|/)(nvcc|ptxas|cicc|gcc|g\+\+|cc1|cc|c\+\+|clang|rustc|cargo|ld)$", "a compiler"),
        (r"(^|/)(ca-certificates\.crt|cacert\.pem|apt-ca)$", "a CA bundle"),
        (r"(^|/)__pycache__(/|$)|\.pyc$", "a Python cache"),
    )
]


class Hashed:
    """A read-only stream that hashes what passes through it."""

    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        return b

    def digest(self):
        while self.read(1 << 20):
            pass
        return "sha256:" + self.h.hexdigest()


def check(name, mode, is_file):
    """The reasons one path of an added layer is refused."""
    name = name.removeprefix("./").rstrip("/")
    if name in ("", "opt", ROOT):
        return []
    out = []
    if name.rsplit("/", 1)[-1].startswith(".wh."):
        out.append("deletes a file")
    if not name.startswith(ROOT + "/"):
        out.append("outside /opt/dgxer")
    out += [why for p, why in BANNED if p.search(name)]
    if is_file and mode & (stat.S_ISUID | stat.S_ISGID):
        out.append("set-user-ID or set-group-ID")
    if is_file and mode & stat.S_IWOTH:
        out.append("open for writing by everyone")
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        base = json.load(f)
    seen, added, files, bad = set(), 0, 0, []
    outer = tarfile.open(fileobj=sys.stdin.buffer, mode="r|")
    for m in outer:
        if not m.isfile():
            continue
        f = outer.extractfile(m)
        h = Hashed(gzip.GzipFile(fileobj=f) if f.peek(2)[:2] == b"\x1f\x8b" else f)
        entries = []
        try:
            with tarfile.open(fileobj=h, mode="r|") as inner:
                for e in inner:
                    entries.append((e.name, e.mode, e.isfile()))
        except tarfile.TarError:
            # manifest.json, config blobs, index.json: small and not layers. A large blob that is no tar this reads
            # (a zstd layer) would go unscanned: that fails.
            if m.size > 1 << 20:
                bad.append(f"{m.name}: {m.size} bytes that are no readable tar (unscanned layer?)")
            continue
        d = h.digest()
        if d in base:
            seen.add(d)
            continue
        if not entries:
            continue
        added += 1
        for name, mode, is_file in entries:
            files += is_file
            bad += [f"{d[:19]}: {name}: {why}" for why in check(name, mode, is_file)]
    bad += [f"the base layer {d[:19]} is not in the image" for d in base if d not in seen]
    print(f"check-image-layers: {len(seen)} of {len(base)} base layers, {added} added layers, {files} added files scanned")
    if not base:
        sys.exit("check-image-layers: FAIL the base has no layer")
    if added == 0:
        sys.exit("check-image-layers: FAIL no added layer in the archive")
    if bad:
        print("\n".join(f"check-image-layers: FAIL {b}" for b in bad[:40]), file=sys.stderr)
        sys.exit(1)
    print("check-image-layers: the base is whole; every added file is under /opt/dgxer and none is a banned one")


if __name__ == "__main__":
    main()
