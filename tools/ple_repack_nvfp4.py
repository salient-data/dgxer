#!/usr/bin/env python3
"""Repacks an NVFP4 PLE n-gram table (nvidia/Qwen3.8-Flash-Next-FP4-Local) into
the flat row file the engine reads (dgx_ple::table, NVFP4 format).

The checkpoint stores each of its 128 shards as two tensors: `shard_i.weight`
[rows][80] (E2M1 codes, two per byte, low nibble first) and
`shard_i.weight_scale` [rows][10] (E4M3 scales, one per 16 values), plus one
global `ngram_embedding.weight_scale_2`. One engine row read must fetch a whole
row, so the output interleaves them: row r of the table (shard r / rows_per_shard)
is 96 bytes at offset 96 r, codes then scales then 6 zero bytes. 64 zero bytes
follow the last row, because the reader copies 160 bytes per row.

A JSON sidecar (OUT.json) records the layout, weight_scale_2 and the source.

Usage (NumPy through uv; run it at low CPU and I/O priority on the shared box):
  nice -n19 ionice -c3 uv run --with numpy python3 tools/ple_repack_nvfp4.py SNAPSHOT_DIR OUT.rows
"""
import json
import os
import struct
import sys

import numpy as np

PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
ROW, CODES, SCALES, TAIL = 96, 80, 10, 64
CHUNK = 1 << 18  # rows per read


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def main(snap, out):
    wm = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
    shards = sorted({int(k[len(PREFIX) + 6:].split(".")[0]) for k in wm if k.startswith(PREFIX + "shard_")})
    assert shards == list(range(len(shards))), "shard numbers are not 0..N-1"
    loc = {}
    for name in [PREFIX + "weight_scale_2"] + [PREFIX + f"shard_{i}.{s}" for i in shards for s in ("weight", "weight_scale")]:
        path = os.path.join(snap, wm[name])
        base, h = header(path)
        loc[name] = (path, base + h[name]["data_offsets"][0], h[name]["shape"], h[name]["dtype"])
    p, off, shape, dtype = loc[PREFIX + "weight_scale_2"]
    assert dtype == "F32" and shape in ([1], []), (shape, dtype)
    with open(p, "rb") as f:
        f.seek(off)
        scale2 = struct.unpack("<f", f.read(4))[0]
    rows_per_shard = loc[PREFIX + "shard_0.weight"][2][0]
    total = 0
    tmp = out + ".partial"
    with open(tmp, "wb") as o:
        for i in shards:
            wp, woff, wshape, wdt = loc[PREFIX + f"shard_{i}.weight"]
            sp, soff, sshape, sdt = loc[PREFIX + f"shard_{i}.weight_scale"]
            assert wdt == "U8" and wshape[1] == CODES and sdt == "F8_E4M3" and sshape == [wshape[0], SCALES], (i, wshape, sshape)
            assert wshape[0] == rows_per_shard or i == shards[-1], (i, wshape)
            n = wshape[0]
            with open(wp, "rb") as fw, open(sp, "rb") as fs:
                for r0 in range(0, n, CHUNK):
                    m = min(CHUNK, n - r0)
                    buf = np.zeros((m, ROW), np.uint8)
                    buf[:, :CODES] = _read(fw, woff + r0 * CODES, m * CODES).reshape(m, CODES)
                    buf[:, CODES:CODES + SCALES] = _read(fs, soff + r0 * SCALES, m * SCALES).reshape(m, SCALES)
                    o.write(buf.tobytes())
            total += n
            print(f"shard {i}: {n} rows", flush=True)
        o.write(bytes(TAIL))
    os.replace(tmp, out)
    meta = {
        "format": "nvfp4-ple-rows",
        "row_bytes": ROW,
        "codes_bytes": CODES,
        "scales_bytes": SCALES,
        "tail_bytes": TAIL,
        "shards": len(shards),
        "rows_per_shard": rows_per_shard,
        "rows": total,
        "weight_scale_2": scale2,
        "source": os.path.realpath(snap),
    }
    json.dump(meta, open(out + ".json", "w"), indent=1)
    print(json.dumps(meta))


def _read(f, offset, n):
    f.seek(offset)
    b = f.read(n)
    assert len(b) == n, (offset, n, len(b))
    return np.frombuffer(b, np.uint8)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
