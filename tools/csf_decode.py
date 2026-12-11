#!/usr/bin/env python3
"""Expand CSF-compressed NVFP4 block-scale matrices into plain F8_E4M3 tensors.

Some FP4 checkpoints store each block-scale matrix ``B`` as two tensors in the
same safetensors shard:

* ``B.nvfp4_csf_fixed``      U8  [S, W]  S slabs of W bytes, one slab per 16 rows
* ``B.nvfp4_csf_exceptions`` U32 [K]     K little-endian words

The expanded matrix has R = 16*S rows and C = 2*(W//16 - 1) byte columns. A slab
starts with 16 row bases (each at most 240). The rest of the slab holds the 16
rows' 4-bit codes, C/2 bytes per row; byte j of a row carries column 2j in its
low nibble and column 2j+1 in its high nibble. A cell decodes to base + code.
An exception word overrides one cell: bits 0..23 give the row-major position,
bits 24..31 the byte. Exceptions must be listed in strictly increasing position
order and must sit on cells whose code is 0; a shard with any matrix that breaks
either rule is refused rather than written.

The output shard lists its tensors in the sorted order of the input keys (an
expanded matrix takes the slot of its ``.nvfp4_csf_fixed`` key), packs the data
contiguously and writes a compact, space-padded JSON header. Every byte is
deterministic, so outputs can be checked against pinned sha256 sums.

Usage:
  csf_decode.py SNAP OUT [--expect E] [--sums-out P]
      Convert a whole snapshot directory. Shards come from
      SNAP/model.safetensors.index.json and land in OUT under their basenames.
      The index and config.json are rewritten; other top-level files are copied.
      --expect E    sha256sum-style list the shard outputs must match.
      --sums-out P  write the shard sums to P; P.partial records progress so an
                    interrupted run can resume.
  csf_decode.py --verify DIR S [--jobs J]
      Check the files named in the sums list S against DIR (J hashing workers,
      default 4). Exit 0 only if every file matches.
  csf_decode.py --one SRC DST
      Convert a single shard.

Exit status: 0 on success, 1 on any failure, 2 on a usage error.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import sys

FIXED_SUFFIX = ".nvfp4_csf_fixed"
EXCEPTIONS_SUFFIX = ".nvfp4_csf_exceptions"
CSF_MARK = ".nvfp4_csf_"
METADATA_KEY = "__metadata__"
INDEX_NAME = "model.safetensors.index.json"
CONFIG_NAME = "config.json"

MAX_BASE = 240
POSITION_MASK = 0xFFFFFF
COPY_CHUNK = 16 << 20      # bytes per read when copying a tensor verbatim
HASH_CHUNK = 4 << 20       # bytes per read when hashing a file
MAX_HEADER = 1 << 30       # refuse absurd header lengths


class CsfError(Exception):
    """A failure that ends the run with exit status 1."""


# --------------------------------------------------------------------------
# Matrix kernel
# --------------------------------------------------------------------------

def decoded_shape(slabs, width):
    """Return (rows, cols) of the expanded matrix, or raise for a bad width."""
    if width < 16 or width % 16 != 0:
        raise CsfError("slab width %d is not 16 + 16k" % width)
    return 16 * slabs, 2 * (width // 16 - 1)


def decode_csf_matrix(fixed, slabs, width, exceptions):
    """Expand one CSF matrix.

    ``fixed`` holds slabs*width bytes and ``exceptions`` 4*K bytes. Returns
    ``(data, canonical)``: ``data`` is a buffer of rows*cols bytes in row-major
    order, ``canonical`` is False when the exception list breaks the ordering
    or zero-code rule. Raises CsfError for a base above 240 or a position past
    the end of the matrix.
    """
    import numpy as np

    rows, cols = decoded_shape(slabs, width)
    total = rows * cols
    half = cols // 2

    if len(fixed) != slabs * width or len(exceptions) % 4:
        raise CsfError("CSF tensor sizes do not match their shapes")
    if slabs:
        slab_bytes = np.frombuffer(fixed, dtype=np.uint8).reshape(slabs, width)
    else:
        slab_bytes = np.zeros((0, width), dtype=np.uint8)
    bases = slab_bytes[:, :16]
    if slabs and int(bases.max()) > MAX_BASE:
        raise CsfError("row base %d exceeds %d" % (int(bases.max()), MAX_BASE))

    if len(exceptions):
        words = np.frombuffer(exceptions, dtype="<u4")
    else:
        words = np.zeros(0, dtype="<u4")
    positions = (words & POSITION_MASK).astype(np.intp)
    values = (words >> 24).astype(np.uint8)
    if words.size and int(positions.max()) >= total:
        raise CsfError("exception position %d is outside a %dx%d matrix"
                       % (int(positions.max()), rows, cols))

    packed = slab_bytes[:, 16:].reshape(slabs, 16, half)
    out = np.empty((slabs, 16, cols), dtype=np.uint8)
    np.bitwise_and(packed, 0x0F, out=out[:, :, 0::2])
    np.right_shift(packed, 4, out=out[:, :, 1::2])
    flat = out.reshape(total)

    # The canonical-form rules are judged on the raw codes, before the bases
    # are added and the exception bytes are stored.
    canonical = True
    if words.size:
        if words.size > 1 and not bool(np.all(positions[1:] > positions[:-1])):
            canonical = False
        if bool(np.any(flat[positions] != 0)):
            canonical = False

    np.add(out, bases[:, :, None], out=out)
    flat[positions] = values
    return flat, canonical


# --------------------------------------------------------------------------
# Safetensors header handling
# --------------------------------------------------------------------------

def read_header(handle, path):
    """Read a safetensors header; return (header dict, data region start)."""
    prefix = handle.read(8)
    if len(prefix) != 8:
        raise CsfError("%s: too short for a safetensors file" % path)
    (length,) = struct.unpack("<Q", prefix)
    if length > MAX_HEADER:
        raise CsfError("%s: header length %d is implausible" % (path, length))
    raw = handle.read(length)
    if len(raw) != length:
        raise CsfError("%s: header is truncated" % path)
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise CsfError("%s: header is not valid JSON (%s)" % (path, exc))
    if not isinstance(header, dict):
        raise CsfError("%s: header is not a JSON object" % path)
    return header, 8 + length


def tensor_names(path):
    """Names of the tensors in a safetensors file, metadata excluded."""
    with open(path, "rb") as handle:
        header, _ = read_header(handle, path)
    return [name for name in header if name != METADATA_KEY]


def byte_range(name, info, data_size, path):
    """Validated (begin, end) of a tensor inside the data region."""
    try:
        begin, end = info["data_offsets"]
        begin, end = int(begin), int(end)
    except (KeyError, TypeError, ValueError):
        raise CsfError("%s: tensor %s has no usable data_offsets" % (path, name))
    if begin < 0 or end < begin or end > data_size:
        raise CsfError("%s: tensor %s has offsets [%d, %d) outside the data "
                       "region of %d bytes" % (path, name, begin, end, data_size))
    return begin, end


def pair_csf_keys(keys, path):
    """Map each CSF base name to its (fixed key, exceptions key)."""
    groups = {}
    for key in keys:
        if key.endswith(FIXED_SUFFIX) or key.endswith(EXCEPTIONS_SUFFIX):
            base = key[:key.rindex(CSF_MARK)]
            groups.setdefault(base, []).append(key)
    unpaired = sorted(base for base, members in groups.items() if len(members) != 2)
    if unpaired:
        raise CsfError("%s: unpaired CSF tensors for %s"
                       % (path, ", ".join(unpaired)))
    return {base: (base + FIXED_SUFFIX, base + EXCEPTIONS_SUFFIX) for base in groups}


def plan_shard(header, data_size, path):
    """Build the ordered output entries for one shard.

    Each entry is a dict with ``name``, ``dtype``, ``shape``, ``size`` and
    either ``copy`` = (begin, end) or ``csf`` = (fixed range, exceptions range,
    slabs, width).
    """
    keys = sorted(key for key in header if key != METADATA_KEY)
    pairs = pair_csf_keys(keys, path)
    entries = []
    seen = set()
    for key in keys:
        info = header[key]
        if not isinstance(info, dict):
            raise CsfError("%s: tensor %s is not described by an object" % (path, key))
        if key.endswith(EXCEPTIONS_SUFFIX):
            continue
        if key.endswith(FIXED_SUFFIX):
            name = key[:key.rindex(CSF_MARK)]
            shape = info.get("shape")
            if not isinstance(shape, list) or len(shape) != 2:
                raise CsfError("%s: %s is not 2-D" % (path, key))
            slabs, width = int(shape[0]), int(shape[1])
            if slabs < 0:
                raise CsfError("%s: %s has a negative dimension" % (path, key))
            try:
                rows, cols = decoded_shape(slabs, width)
            except CsfError as exc:
                raise CsfError("%s: %s: %s" % (path, key, exc))
            fixed_range = byte_range(key, info, data_size, path)
            if fixed_range[1] - fixed_range[0] != slabs * width:
                raise CsfError("%s: %s holds %d bytes, expected %d"
                               % (path, key, fixed_range[1] - fixed_range[0],
                                  slabs * width))
            exc_key = pairs[name][1]
            exc_range = byte_range(exc_key, header[exc_key], data_size, path)
            if (exc_range[1] - exc_range[0]) % 4:
                raise CsfError("%s: %s is not a whole number of 32-bit words"
                               % (path, exc_key))
            entry = {"name": name, "dtype": "F8_E4M3", "shape": [rows, cols],
                     "size": rows * cols,
                     "csf": (fixed_range, exc_range, slabs, width)}
        else:
            name = key
            begin, end = byte_range(key, info, data_size, path)
            entry = {"name": name, "dtype": info.get("dtype"),
                     "shape": info.get("shape"), "size": end - begin,
                     "copy": (begin, end)}
        if name in seen:
            raise CsfError("%s: output tensor name %s occurs twice" % (path, name))
        seen.add(name)
        entries.append(entry)
    return entries


def build_header(entries, metadata, has_metadata):
    """Serialise the output header, padded with spaces to a multiple of 8."""
    header = {}
    offset = 0
    for entry in entries:
        header[entry["name"]] = {
            "dtype": entry["dtype"],
            "shape": entry["shape"],
            "data_offsets": [offset, offset + entry["size"]],
        }
        offset += entry["size"]
    if has_metadata:
        header[METADATA_KEY] = metadata
    text = json.dumps(header, separators=(",", ":")).encode("ascii")
    return text + b" " * (-len(text) % 8)


# --------------------------------------------------------------------------
# Shard conversion
# --------------------------------------------------------------------------

class HashingWriter:
    """File writer that hashes every byte it writes."""

    def __init__(self, handle):
        self.handle = handle
        self.digest = hashlib.sha256()

    def write(self, data):
        self.digest.update(data)
        self.handle.write(data)


def read_exact(handle, start, count, path):
    handle.seek(start)
    data = handle.read(count)
    if len(data) != count:
        raise CsfError("%s: unexpected end of file" % path)
    return data


def copy_range(handle, start, count, writer, path):
    """Copy count bytes from start to writer in bounded chunks."""
    buffer = bytearray(min(COPY_CHUNK, count) or 1)
    view = memoryview(buffer)
    handle.seek(start)
    remaining = count
    while remaining:
        want = min(remaining, len(buffer))
        got = handle.readinto(view[:want])
        if not got:
            raise CsfError("%s: unexpected end of file" % path)
        writer.write(view[:got])
        remaining -= got


def convert_shard(src, dst, expected=None):
    """Convert one shard; return (matrix count, output tensor names, sha256)."""
    partial = dst + ".partial"
    with open(src, "rb") as source:
        header, data_start = read_header(source, src)
        data_size = os.fstat(source.fileno()).st_size - data_start
        if data_size < 0:
            raise CsfError("%s: file ends inside the header" % src)
        metadata = header.get(METADATA_KEY)
        entries = plan_shard(header, data_size, src)
        header_bytes = build_header(entries, metadata, METADATA_KEY in header)

        matrices = 0
        refused = 0
        with open(partial, "wb") as sink:
            writer = HashingWriter(sink)
            writer.write(struct.pack("<Q", len(header_bytes)))
            writer.write(header_bytes)
            for entry in entries:
                if "copy" in entry:
                    begin, end = entry["copy"]
                    copy_range(source, data_start + begin, end - begin, writer, src)
                    continue
                fixed_range, exc_range, slabs, width = entry["csf"]
                fixed = read_exact(source, data_start + fixed_range[0],
                                   fixed_range[1] - fixed_range[0], src)
                exceptions = read_exact(source, data_start + exc_range[0],
                                        exc_range[1] - exc_range[0], src)
                try:
                    data, canonical = decode_csf_matrix(fixed, slabs, width, exceptions)
                except CsfError as exc:
                    raise CsfError("%s: %s: %s" % (src, entry["name"], exc))
                del fixed, exceptions
                writer.write(data)
                del data
                matrices += 1
                if not canonical:
                    refused += 1
        digest = writer.digest.hexdigest()

    if refused:
        os.unlink(partial)
        raise CsfError("%s: refused, %d CSF matrices are not in canonical form "
                       "and would not round-trip" % (src, refused))
    if expected is not None and digest != expected:
        raise CsfError("%s: sha256 %s does not match the expected %s; kept %s"
                       % (src, digest, expected, partial))
    os.replace(partial, dst)
    return matrices, [entry["name"] for entry in entries], digest


# --------------------------------------------------------------------------
# Sums lists and hashing
# --------------------------------------------------------------------------

def parse_sums(path):
    """Read a sha256sum-style list into {name: lowercase hash}."""
    with open(path, "r", encoding="utf-8", errors="surrogateescape",
              newline=None) as handle:
        text = handle.read()
    sums = {}
    for number, line in enumerate(text.split("\n"), 1):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        name = parts[1] if len(parts) == 2 else ""
        if name.startswith("*"):
            name = name[1:]
        if not name:
            raise CsfError("%s:%d: line has no file name" % (path, number))
        sums[name] = parts[0].lower()
    return sums


def format_sums(sums):
    return "".join("%s  %s\n" % (sums[name], name) for name in sorted(sums))


def sha256_file(path):
    digest = hashlib.sha256()
    buffer = bytearray(HASH_CHUNK)
    view = memoryview(buffer)
    with open(path, "rb", buffering=0) as handle:
        while True:
            got = handle.readinto(buffer)
            if not got:
                break
            digest.update(view[:got])
    return digest.hexdigest()


def emit(line, stream=None):
    stream = stream or sys.stdout
    stream.write(line + "\n")
    stream.flush()


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------

def run_verify(directory, sums_path, jobs):
    listed = parse_sums(sums_path)
    names = sorted(listed)

    def check(name):
        path = directory + "/" + name
        if not os.path.isfile(path):
            return "MISSING", None
        try:
            actual = sha256_file(path)
        except OSError as exc:
            return "FAILED", "unreadable: %s" % exc.strerror
        return ("OK", None) if actual == listed[name] else ("FAILED", actual)

    good = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = [pool.submit(check, name) for name in names]
        for name, future in zip(names, futures):
            status, detail = future.result()
            if status == "OK":
                good += 1
                emit("%s: OK" % name)
            elif status == "MISSING":
                emit("%s: MISSING" % name)
            else:
                emit("%s: FAILED computed %s listed %s" % (name, detail, listed[name]))
    emit("%d/%d OK against %s" % (good, len(names), sums_path))
    return 0 if good == len(names) else 1


def load_json(path):
    try:
        with open(path, "rb") as handle:
            return json.loads(handle.read().decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise CsfError("%s: not valid JSON (%s)" % (path, exc))


def write_text(path, text):
    with open(path, "wb") as handle:
        handle.write(text.encode("ascii"))


def snapshot_shards(snapshot):
    index = load_json(os.path.join(snapshot, INDEX_NAME))
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict):
        raise CsfError("%s: no weight_map object" % os.path.join(snapshot, INDEX_NAME))
    shards = sorted(set(weight_map.values()))
    owners = {}
    for rel in shards:
        base = os.path.basename(rel)
        if base in owners:
            raise CsfError("shards %s and %s share the output name %s"
                           % (owners[base], rel, base))
        owners[base] = rel
    return index, shards


def strip_scale_encoding(config, path):
    quant = config.get("quantization_config") if isinstance(config, dict) else None
    layers = quant.get("quantized_layers") if isinstance(quant, dict) else None
    if layers is None:
        raise CsfError("%s: no quantization_config.quantized_layers" % path)
    values = layers.values() if isinstance(layers, dict) else layers
    stripped = 0
    for layer in values:
        if isinstance(layer, dict) and "weight_scale_encoding" in layer:
            del layer["weight_scale_encoding"]
            stripped += 1
    return stripped


def copy_other_files(snapshot, out):
    copied = 0
    for name in sorted(os.listdir(snapshot)):
        if name in (CONFIG_NAME, INDEX_NAME):
            continue
        src = os.path.join(snapshot, name)
        dst = os.path.join(out, name)
        if not os.path.isfile(src) or os.path.lexists(dst):
            continue
        staging = dst + ".partial"
        shutil.copyfile(src, staging)
        shutil.copymode(src, staging)
        os.replace(staging, dst)
        copied += 1
    return copied


def run_snapshot(snapshot, out, expect_path, sums_out):
    os.makedirs(out, exist_ok=True)
    index, shards = snapshot_shards(snapshot)
    bases = [os.path.basename(rel) for rel in shards]

    expected = parse_sums(expect_path) if expect_path else {}
    if expected:
        missing = [base for base in bases if base not in expected]
        if missing:
            raise CsfError("%s has no entry for: %s" % (expect_path, ", ".join(missing)))

    progress = sums_out + ".partial" if sums_out else None
    hashes = {}
    if progress and os.path.exists(progress):
        hashes.update(parse_sums(progress))

    names_by_shard = []
    total_matrices = 0
    for rel, base in zip(shards, bases):
        dst = os.path.join(out, base)
        if os.path.exists(dst):
            names_by_shard.append((base, tensor_names(dst)))
            emit("skip %s (already present)" % base)
            continue
        matrices, names, digest = convert_shard(
            os.path.join(snapshot, rel), dst, expected.get(base) if expected else None)
        hashes[base] = digest
        if progress:
            with open(progress, "a", encoding="utf-8", errors="surrogateescape") as log:
                log.write("%s  %s\n" % (digest, base))
                log.flush()
                os.fsync(log.fileno())
        names_by_shard.append((base, names))
        total_matrices += matrices
        emit("%s: %d CSF matrices expanded, sha256 %s" % (base, matrices, digest))

    weight_map = {}
    for base, names in names_by_shard:
        for name in names:
            weight_map[name] = base
    metadata = index.get("metadata", {})
    write_text(os.path.join(out, INDEX_NAME), json.dumps(
        {"metadata": metadata,
         "weight_map": {name: weight_map[name] for name in sorted(weight_map)}}))

    config_path = os.path.join(snapshot, CONFIG_NAME)
    config = load_json(config_path)
    stripped = strip_scale_encoding(config, config_path)
    write_text(os.path.join(out, CONFIG_NAME), json.dumps(config, indent=2))

    copied = copy_other_files(snapshot, out)
    emit("done: %d shards, %d CSF matrices expanded, %d scale encodings removed, "
         "%d files copied" % (len(shards), total_matrices, stripped, copied))

    if sums_out or expected:
        for base in bases:
            if base not in hashes:
                hashes[base] = sha256_file(os.path.join(out, base))
                emit("hashed %s: %s" % (base, hashes[base]))

    if sums_out:
        staging = sums_out + ".tmp"
        with open(staging, "w", encoding="utf-8", errors="surrogateescape") as handle:
            handle.write(format_sums({base: hashes[base] for base in bases}))
        os.replace(staging, sums_out)
        if os.path.exists(progress):
            os.unlink(progress)

    if expected:
        wrong = [base for base in bases if hashes[base] != expected[base]]
        if wrong:
            raise CsfError("shards not matching %s: %s" % (expect_path, ", ".join(wrong)))
    return 0


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        prog="csf_decode.py",
        description="Expand CSF-compressed NVFP4 scale matrices in a safetensors "
                    "snapshot, or verify files against a sha256 list.",
        usage="%(prog)s SNAP OUT [--expect E] [--sums-out P]\n"
              "       %(prog)s --verify DIR S [--jobs J]\n"
              "       %(prog)s --one SRC DST")
    parser.add_argument("paths", nargs="*", metavar="PATH",
                        help="SNAP OUT, or DIR S with --verify")
    parser.add_argument("--one", nargs=2, metavar=("SRC", "DST"),
                        help="convert a single shard")
    parser.add_argument("--verify", action="store_true",
                        help="check the files listed in S under DIR")
    parser.add_argument("--jobs", type=int, default=4, metavar="J",
                        help="files hashed at once in verify mode (default 4)")
    parser.add_argument("--expect", metavar="E",
                        help="sums list the converted shards must match")
    parser.add_argument("--sums-out", metavar="P",
                        help="write shard sums to P (progress kept in P.partial)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_intermixed_args(argv)
    try:
        if args.one:
            src, dst = args.one
            matrices, _, digest = convert_shard(src, dst)
            emit("%d CSF matrices expanded, sha256 %s" % (matrices, digest))
            return 0
        if len(args.paths) != 2:
            parser.error("expected exactly two paths")
        first, second = args.paths
        if args.verify:
            return run_verify(first, second, args.jobs)
        return run_snapshot(first, second, args.expect, args.sums_out)
    except CsfError as exc:
        emit("csf_decode: error: %s" % exc, sys.stderr)
        return 1
    except OSError as exc:
        emit("csf_decode: error: %s" % exc, sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
