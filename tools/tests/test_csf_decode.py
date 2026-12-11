#!/usr/bin/env python3
"""Tests for csf_decode.py.

Runs with ``python3 -I tools/tests/test_csf_decode.py`` (unittest only). The
decoder is loaded from ``../csf_decode.py`` relative to this file. Every test
works in a temporary directory and needs neither a network, a GPU nor a real
checkpoint.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import random
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_decoder():
    for candidate in (os.path.join(HERE, "..", "csf_decode.py"),
                      os.path.join(HERE, "csf_decode.py")):
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise RuntimeError("csf_decode.py not found next to or above %s" % HERE)


DECODER_PATH = _find_decoder()
_spec = importlib.util.spec_from_file_location("csf_decode_under_test", DECODER_PATH)
csf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(csf)


# --------------------------------------------------------------------------
# Test vector V1: one slab, W = 48, so a 16 x 4 matrix.
# --------------------------------------------------------------------------

V1_FIXED = bytes.fromhex(
    "f00032333435363738393a3b3c3d3e3f"
    "0f0310203254436554766587769887a9"
    "98baa9cbbadccbeddcfeed0ffe100f01")
V1_WORDS = [0x22000001, 0xF0000003, 0xFF000004, 0x07000006, 0x0000003F]
V1_DECODED = bytes.fromhex("".join([
    "ff22f3f0", "ff010702", "34353637", "36373839",
    "38393a3b", "3a3b3c3d", "3c3d3e3f", "3e3f4041",
    "40414243", "42434445", "44454647", "46474849",
    "48494a4b", "4a4b4c3d", "4c4d3e3f", "4e3f4000"]))


def words_bytes(words):
    return struct.pack("<%dI" % len(words), *words)


V1_EXCEPTIONS = words_bytes(V1_WORDS)


# --------------------------------------------------------------------------
# Independent pure-Python model of the format, used as a differential oracle.
# --------------------------------------------------------------------------

def reference_decode(fixed, slabs, width, exceptions):
    """Decode one CSF matrix byte by byte. Returns (bytes, canonical)."""
    if width < 16 or width % 16:
        raise csf.CsfError("bad width")
    rows, cols = 16 * slabs, 2 * (width // 16 - 1)
    half = cols // 2
    codes = bytearray(rows * cols)
    out = bytearray(rows * cols)
    for s in range(slabs):
        slab = fixed[s * width:(s + 1) * width]
        for i in range(16):
            if slab[i] > 240:
                raise csf.CsfError("base above 240")
    for s in range(slabs):
        slab = fixed[s * width:(s + 1) * width]
        for i in range(16):
            row = 16 * s + i
            for j in range(half):
                packed = slab[16 + i * half + j]
                for col, code in ((2 * j, packed & 0x0F), (2 * j + 1, packed >> 4)):
                    codes[row * cols + col] = code
                    out[row * cols + col] = slab[i] + code
    count = len(exceptions) // 4
    words = struct.unpack("<%dI" % count, exceptions)
    for word in words:
        if word & 0xFFFFFF >= rows * cols:
            raise csf.CsfError("position out of range")
    canonical = True
    previous = -1
    for word in words:
        position = word & 0xFFFFFF
        if position <= previous or codes[position] != 0:
            canonical = False
        previous = position
        out[position] = word >> 24
    return bytes(out), canonical


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def write_safetensors(path, tensors, metadata=None, reverse_data=True):
    """Write a safetensors file.

    ``tensors`` is a list of (name, dtype, shape, data). With reverse_data the
    data region holds the tensors in reverse list order, so offsets are not
    in key order. The metadata, if any, is the first header key.
    """
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    order = list(reversed(tensors)) if reverse_data else list(tensors)
    offsets = {}
    position = 0
    for name, _, _, data in order:
        offsets[name] = (position, position + len(data))
        position += len(data)
    for name, dtype, shape, _ in tensors:
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": list(offsets[name])}
    text = json.dumps(header).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(text)))
        handle.write(text)
        for _, _, _, data in order:
            handle.write(data)


def read_safetensors(path):
    """Return (header length, header text, {name: (info, bytes)}, metadata)."""
    with open(path, "rb") as handle:
        blob = handle.read()
    (length,) = struct.unpack("<Q", blob[:8])
    text = blob[8:8 + length].decode("ascii")
    header = json.loads(text)
    data = blob[8 + length:]
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        tensors[name] = (info, data[begin:end])
    return length, text, tensors, header.get("__metadata__")


def csf_tensors(name, fixed, slabs, width, exceptions):
    return [(name + ".nvfp4_csf_fixed", "U8", [slabs, width], fixed),
            (name + ".nvfp4_csf_exceptions", "U32", [len(exceptions) // 4], exceptions)]


def sha256_of(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def read_text(path):
    with open(path, "rb") as handle:
        return handle.read().decode("ascii")


def run_main(argv):
    """Run the decoder in-process. Returns (exit status, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = csf.main(argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, out.getvalue(), err.getvalue()


def run_script(argv, cwd):
    return subprocess.run([sys.executable, "-I", DECODER_PATH] + argv, cwd=cwd,
                          capture_output=True, text=True, timeout=120)


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="csf-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)


# --------------------------------------------------------------------------
# The matrix kernel
# --------------------------------------------------------------------------

class KernelTest(TempDirCase):
    def decode(self, fixed, slabs, width, exceptions):
        data, canonical = csf.decode_csf_matrix(fixed, slabs, width, exceptions)
        return bytes(memoryview(data).cast("B")), canonical

    def test_reference_reproduces_v1(self):
        self.assertEqual(reference_decode(V1_FIXED, 1, 48, V1_EXCEPTIONS),
                         (V1_DECODED, True))

    def test_v1(self):
        self.assertEqual(self.decode(V1_FIXED, 1, 48, V1_EXCEPTIONS), (V1_DECODED, True))

    def test_no_exceptions(self):
        data, canonical = self.decode(V1_FIXED, 1, 48, b"")
        self.assertTrue(canonical)
        self.assertEqual(data, reference_decode(V1_FIXED, 1, 48, b"")[0])
        self.assertEqual(data[:4], bytes([0xFF, 0xF0, 0xF3, 0xF0]))

    def test_base_above_240_is_fatal(self):
        bad = b"\xf1" + V1_FIXED[1:]
        with self.assertRaises(csf.CsfError):
            csf.decode_csf_matrix(bad, 1, 48, V1_EXCEPTIONS)

    def test_position_past_end_is_fatal(self):
        with self.assertRaises(csf.CsfError):
            csf.decode_csf_matrix(V1_FIXED, 1, 48, words_bytes(V1_WORDS + [0x07000040]))

    def test_bad_width_is_fatal(self):
        for width in (8, 40, 50):
            with self.assertRaises(csf.CsfError):
                csf.decode_csf_matrix(bytes(width), 1, width, b"")

    def test_non_canonical_inputs_still_decode(self):
        cases = {
            "reversed": words_bytes(list(reversed(V1_WORDS))),
            "duplicate": words_bytes(V1_WORDS[:4] + [0x07000006] + V1_WORDS[4:]),
        }
        for label, exceptions in cases.items():
            with self.subTest(label):
                self.assertFalse(self.decode(V1_FIXED, 1, 48, exceptions)[1])
        nonzero = bytearray(V1_FIXED)
        nonzero[16] = 0x1F
        self.assertFalse(self.decode(bytes(nonzero), 1, 48, V1_EXCEPTIONS)[1])

    def test_in_window_exception_is_canonical(self):
        # Row 1 has base 0; position 6 (row 1, column 2) has code 0 and the
        # exception stores 0x07, which lies inside the window 0..15.
        data, canonical = self.decode(V1_FIXED, 1, 48, words_bytes([0x07000006]))
        self.assertTrue(canonical)
        self.assertEqual(data[6], 0x07)

    def test_real_data_slice(self):
        # First slab of a [160, 336] matrix: bases and row 0 codes from the
        # checkpoint, the other rows' codes zero. W = 336 gives C = 40.
        width = 336
        fixed = bytearray(width)
        fixed[0:16] = bytes.fromhex("5f615e5e5d5e5d5c5e5e5e60615f5f5f")
        fixed[16:36] = bytes.fromhex("bbaf887c9a6a6a8aaafda5c79afb99cd9a4cbaaa")
        words = [0x6F0000E4, 0x720000EC, 0x70000155]
        data, canonical = self.decode(bytes(fixed), 1, width, words_bytes(words))
        self.assertTrue(canonical)
        self.assertEqual(len(data), 16 * 40)
        self.assertEqual(data[:40], bytes.fromhex(
            "6a6a6e6967676b66696869656965696769696c6e"
            "6469666b69686a6e68686c6b69686b63696a6969"))
        for word in words:
            self.assertEqual(data[word & 0xFFFFFF], word >> 24)

    def test_random_matrices_match_reference(self):
        rng = random.Random(20261122)
        for trial in range(40):
            slabs = rng.randint(1, 3)
            cols = rng.choice([2, 4, 6, 10, 40])
            width = 16 + 8 * cols
            fixed = bytearray(rng.getrandbits(8) for _ in range(slabs * width))
            for s in range(slabs):
                for i in range(16):
                    fixed[s * width + i] = rng.randint(0, 240)
            zero_cells = [q for q in range(16 * slabs * cols)
                          if self._code_at(fixed, width, cols, q) == 0]
            chosen = sorted(rng.sample(zero_cells, min(len(zero_cells), rng.randint(0, 12))))
            words = [(rng.getrandbits(8) << 24) | q for q in chosen]
            variants = [words]
            if len(words) > 1:
                variants.append(list(reversed(words)))
            if rng.random() < 0.5:
                variants.append(sorted(words + [rng.randrange(16 * slabs * cols)]))
            for exceptions in map(words_bytes, variants):
                with self.subTest(trial=trial, words=len(exceptions) // 4):
                    self.assertEqual(
                        self.decode(bytes(fixed), slabs, width, exceptions),
                        reference_decode(bytes(fixed), slabs, width, exceptions))

    @staticmethod
    def _code_at(fixed, width, cols, q):
        row, col = divmod(q, cols)
        slab, i = divmod(row, 16)
        packed = fixed[slab * width + 16 + i * (cols // 2) + col // 2]
        return packed >> 4 if col % 2 else packed & 0x0F


# --------------------------------------------------------------------------
# One-shard conversion (--one)
# --------------------------------------------------------------------------

LAYOUT_HEADER = (
    '{"a.w\\u00e9":{"dtype":"F8_E4M3","shape":[3],"data_offsets":[0,3]},'
    '"x.scale-z":{"dtype":"BF16","shape":[2],"data_offsets":[3,7]},'
    '"x.scale":{"dtype":"F8_E4M3","shape":[16,4],"data_offsets":[7,71]},'
    '"__metadata__":{"format":"pt","note":"caf\\u00e9"}}   ')


class OneShardTest(TempDirCase):
    def v1_shard(self, fixed=V1_FIXED, words=None, extra=(), drop_exceptions=False):
        exceptions = words_bytes(V1_WORDS if words is None else words)
        tensors = list(extra) + csf_tensors("m.scale", fixed, 1, 48, exceptions)
        if drop_exceptions:
            tensors = [t for t in tensors if not t[0].endswith("_exceptions")]
        src = self.path("in.safetensors")
        write_safetensors(src, tensors, metadata={"format": "pt"})
        return src, self.path("out.safetensors")

    def assert_no_output(self, dst, partial_allowed):
        self.assertFalse(os.path.exists(dst))
        if not partial_allowed:
            self.assertFalse(os.path.exists(dst + ".partial"))

    def test_layout_and_header_bytes(self):
        src, dst = self.path("in.safetensors"), self.path("out.safetensors")
        tensors = [("x.scale-z", "BF16", [2], b"\x01\x02\x03\x04"),
                   ("a.wé", "F8_E4M3", [3], b"\xaa\xbb\xcc")]
        tensors += csf_tensors("x.scale", V1_FIXED, 1, 48, V1_EXCEPTIONS)
        write_safetensors(src, tensors, metadata={"format": "pt", "note": "café"})
        code, out, err = run_main(["--one", src, dst])
        self.assertEqual(code, 0, err)
        with open(dst, "rb") as handle:
            blob = handle.read()
        self.assertEqual(blob[:8], struct.pack("<Q", 248))
        self.assertEqual(blob[8:256].decode("ascii"), LAYOUT_HEADER)
        self.assertEqual(blob[256:], b"\xaa\xbb\xcc" + b"\x01\x02\x03\x04" + V1_DECODED)
        digest = hashlib.sha256(blob).hexdigest()
        self.assertIn(digest, out)
        self.assertIn("1", out)
        self.assertFalse(os.path.exists(dst + ".partial"))

    def test_header_without_metadata_and_csf_only(self):
        src, dst = self.path("in.safetensors"), self.path("out.safetensors")
        write_safetensors(src, csf_tensors("s", V1_FIXED, 1, 48, b""))
        code, _, err = run_main(["--one", src, dst])
        self.assertEqual(code, 0, err)
        length, text, tensors, metadata = read_safetensors(dst)
        self.assertEqual(text, '{"s":{"dtype":"F8_E4M3","shape":[16,4],'
                               '"data_offsets":[0,64]}}  ')
        self.assertEqual(length % 8, 0)
        self.assertIsNone(metadata)
        self.assertEqual(tensors["s"][1], reference_decode(V1_FIXED, 1, 48, b"")[0])

    def test_two_matrices_and_copies_in_sorted_key_order(self):
        src, dst = self.path("in.safetensors"), self.path("out.safetensors")
        other = bytearray(V1_FIXED)
        other[0] = 0x10
        tensors = [("z.bias", "F32", [1], b"\x00\x00\x80\x3f")]
        tensors += csf_tensors("b.scale", bytes(other), 1, 48, b"")
        tensors += csf_tensors("a.scale", V1_FIXED, 1, 48, V1_EXCEPTIONS)
        tensors += [("a.scale_2", "F32", [], b"\x00\x00\x00\x40")]
        write_safetensors(src, tensors)
        code, out, err = run_main(["--one", src, dst])
        self.assertEqual(code, 0, err)
        _, text, decoded, _ = read_safetensors(dst)
        header = json.loads(text)
        self.assertEqual(list(header), ["a.scale", "a.scale_2", "b.scale", "z.bias"])
        self.assertEqual([header[k]["data_offsets"] for k in header],
                         [[0, 64], [64, 68], [68, 132], [132, 136]])
        self.assertEqual(header["a.scale_2"]["shape"], [])
        self.assertEqual(decoded["a.scale"][1], V1_DECODED)
        self.assertEqual(decoded["b.scale"][1], reference_decode(bytes(other), 1, 48, b"")[0])
        self.assertEqual(decoded["z.bias"][1], b"\x00\x00\x80\x3f")
        self.assertIn("2", out)

    def test_multi_slab_matrix(self):
        rng = random.Random(7)
        slabs, width = 3, 16 + 8 * 6
        fixed = bytearray(rng.getrandbits(8) for _ in range(slabs * width))
        for s in range(slabs):
            for i in range(16):
                fixed[s * width + i] = rng.randint(0, 240)
        src, dst = self.path("in.safetensors"), self.path("out.safetensors")
        write_safetensors(src, csf_tensors("w", bytes(fixed), slabs, width, b""))
        code, _, err = run_main(["--one", src, dst])
        self.assertEqual(code, 0, err)
        _, _, tensors, _ = read_safetensors(dst)
        info, data = tensors["w"]
        self.assertEqual(info["shape"], [48, 6])
        self.assertEqual(data, reference_decode(bytes(fixed), slabs, width, b"")[0])

    def test_existing_partial_is_overwritten(self):
        src, dst = self.v1_shard()
        with open(dst + ".partial", "wb") as handle:
            handle.write(b"stale" * 1000)
        code, _, err = run_main(["--one", src, dst])
        self.assertEqual(code, 0, err)
        self.assertEqual(read_safetensors(dst)[2]["m.scale"][1], V1_DECODED)
        self.assertFalse(os.path.exists(dst + ".partial"))

    def test_positional_arguments_are_ignored(self):
        src, dst = self.v1_shard()
        code, _, err = run_main(["--one", src, dst, "ignored-a", "ignored-b"])
        self.assertEqual(code, 0, err)
        self.assertTrue(os.path.isfile(dst))

    def test_f1_base_above_240(self):
        src, dst = self.v1_shard(fixed=b"\xf1" + V1_FIXED[1:])
        code, _, err = run_main(["--one", src, dst])
        self.assertEqual(code, 1)
        self.assertTrue(err)
        self.assert_no_output(dst, partial_allowed=True)

    def test_f2_position_out_of_range(self):
        src, dst = self.v1_shard(words=V1_WORDS + [0x07000040])
        code, _, err = run_main(["--one", src, dst])
        self.assertEqual(code, 1)
        self.assertTrue(err)
        self.assert_no_output(dst, partial_allowed=True)

    def test_f3_reversed_exceptions_refused(self):
        src, dst = self.v1_shard(words=list(reversed(V1_WORDS)))
        code, _, err = run_main(["--one", src, dst])
        self.assertEqual(code, 1)
        self.assertIn(src, err)
        self.assertIn("1", err.replace(src, ""))
        self.assert_no_output(dst, partial_allowed=False)

    def test_f4_duplicate_position_refused(self):
        src, dst = self.v1_shard(words=V1_WORDS[:4] + [0x07000006] + V1_WORDS[4:])
        code, _, _ = run_main(["--one", src, dst])
        self.assertEqual(code, 1)
        self.assert_no_output(dst, partial_allowed=False)

    def test_f5_nonzero_code_under_exception_refused(self):
        fixed = bytearray(V1_FIXED)
        fixed[16] = 0x1F
        src, dst = self.v1_shard(fixed=bytes(fixed))
        code, _, _ = run_main(["--one", src, dst])
        self.assertEqual(code, 1)
        self.assert_no_output(dst, partial_allowed=False)

    def test_refusal_counts_every_bad_matrix(self):
        src, dst = self.path("in.safetensors"), self.path("out.safetensors")
        bad = words_bytes(list(reversed(V1_WORDS)))
        tensors = (csf_tensors("a", V1_FIXED, 1, 48, bad)
                   + csf_tensors("b", V1_FIXED, 1, 48, V1_EXCEPTIONS)
                   + csf_tensors("c", V1_FIXED, 1, 48, bad))
        write_safetensors(src, tensors)
        code, _, err = run_main(["--one", src, dst])
        self.assertEqual(code, 1)
        self.assertIn("2", err.replace(src, ""))
        self.assert_no_output(dst, partial_allowed=False)

    def test_f6_unpaired_fixed(self):
        src, dst = self.v1_shard(drop_exceptions=True)
        code, _, err = run_main(["--one", src, dst])
        self.assertEqual(code, 1)
        self.assertIn("unpaired", err)
        self.assert_no_output(dst, partial_allowed=False)

    def test_unpaired_exceptions(self):
        src, dst = self.path("in.safetensors"), self.path("out.safetensors")
        write_safetensors(src, [("m.nvfp4_csf_exceptions", "U32", [1], b"\0\0\0\0"),
                                ("w", "U8", [1], b"\x01")])
        code, _, err = run_main(["--one", src, dst])
        self.assertEqual(code, 1)
        self.assertIn("unpaired", err)
        self.assert_no_output(dst, partial_allowed=False)

    def test_malformed_width(self):
        for width in (40, 8, 24):
            with self.subTest(width=width):
                src, dst = self.path("in.safetensors"), self.path("out.safetensors")
                write_safetensors(src, csf_tensors("m", bytes(width), 1, width, b""))
                code, _, err = run_main(["--one", src, dst])
                self.assertEqual(code, 1)
                self.assertTrue(err)
                self.assertFalse(os.path.exists(dst))

    def test_fixed_must_be_two_dimensional(self):
        src, dst = self.path("in.safetensors"), self.path("out.safetensors")
        write_safetensors(src, [("m.nvfp4_csf_fixed", "U8", [48], V1_FIXED),
                                ("m.nvfp4_csf_exceptions", "U32", [0], b"")])
        code, _, _ = run_main(["--one", src, dst])
        self.assertEqual(code, 1)
        self.assertFalse(os.path.exists(dst))

    def test_declared_dtypes_are_not_checked(self):
        src, dst = self.path("in.safetensors"), self.path("out.safetensors")
        write_safetensors(src, [("m.nvfp4_csf_fixed", "I8", [1, 48], V1_FIXED),
                                ("m.nvfp4_csf_exceptions", "U8", [20], V1_EXCEPTIONS)])
        code, _, err = run_main(["--one", src, dst])
        self.assertEqual(code, 0, err)
        self.assertEqual(read_safetensors(dst)[2]["m"][1], V1_DECODED)

    def test_runs_isolated_from_another_directory(self):
        src, dst = self.v1_shard()
        elsewhere = self.path("cwd")
        os.mkdir(elsewhere)
        result = run_script(["--one", src, dst], cwd=elsewhere)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(sha256_of(dst), result.stdout)


# --------------------------------------------------------------------------
# Sums lists
# --------------------------------------------------------------------------

H1 = "1" * 64
H2 = "ab" * 32


class SumsListTest(TempDirCase):
    def parse(self, raw):
        path = self.path("list.sha256")
        with open(path, "wb") as handle:
            handle.write(raw)
        return csf.parse_sums(path)

    def test_line_ends_comments_and_blanks(self):
        raw = ("# header\r\n\r\n   \n  # indented comment\r%s  a.bin\r%s  b.bin\n"
               "%s\tc.bin\r\n" % (H1, H2, H1)).encode()
        self.assertEqual(self.parse(raw), {"a.bin": H1, "b.bin": H2, "c.bin": H1})

    def test_binary_marker_case_and_trailing_spaces(self):
        raw = ("%s *bin.dat\n%s  name with spaces  \n" % (H2.upper(), H1)).encode()
        self.assertEqual(self.parse(raw),
                         {"bin.dat": H2, "name with spaces  ": H1})

    def test_later_line_wins(self):
        raw = ("%s  x\n%s  x\n" % (H1, H2)).encode()
        self.assertEqual(self.parse(raw), {"x": H2})

    def test_empty_list(self):
        self.assertEqual(self.parse(b"# nothing\n\n"), {})

    def test_line_without_name_is_fatal(self):
        for raw in (H1.encode() + b"\n", H1.encode() + b"   \n"):
            with self.subTest(raw=raw):
                with self.assertRaises(csf.CsfError):
                    self.parse(raw)


# --------------------------------------------------------------------------
# Verify mode
# --------------------------------------------------------------------------

class VerifyTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.root = self.path("tree")
        os.mkdir(self.root)
        os.mkdir(os.path.join(self.root, "c.dir"))
        with open(os.path.join(self.root, "a.bin"), "wb") as handle:
            handle.write(b"alpha")
        with open(os.path.join(self.root, "b.bin"), "wb") as handle:
            handle.write(b"beta")
        os.symlink("a.bin", os.path.join(self.root, "e.link"))
        self.ha = hashlib.sha256(b"alpha").hexdigest()
        self.hb = hashlib.sha256(b"beta").hexdigest()

    def sums(self, text):
        path = self.path("list.sha256")
        with open(path, "w", newline="") as handle:
            handle.write(text)
        return path

    def test_mixed_results(self):
        listed = self.sums("# list\r\n%s *e.link\r\n%s  d.bin\r\n%s  c.dir\r\n"
                           "%s  b.bin\r\n%s  a.bin\r\n"
                           % (self.ha, H1, H1, H2, self.ha.upper()))
        code, out, _ = run_main(["--verify", self.root, listed])
        self.assertEqual(code, 1)
        lines = out.splitlines()
        self.assertEqual(lines[0], "a.bin: OK")
        self.assertTrue(lines[1].startswith("b.bin: FAILED"))
        self.assertIn(self.hb, lines[1])
        self.assertIn(H2, lines[1])
        self.assertEqual(lines[2:5], ["c.dir: MISSING", "d.bin: MISSING", "e.link: OK"])
        self.assertEqual(len(lines), 6)
        self.assertIn("2", lines[5])
        self.assertIn(listed, lines[5])

    def test_all_ok(self):
        listed = self.sums("%s  a.bin\n%s  b.bin\n" % (self.ha, self.hb))
        code, out, _ = run_main(["--verify", self.root, listed, "--jobs", "2"])
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[:2], ["a.bin: OK", "b.bin: OK"])

    def test_empty_list_passes(self):
        listed = self.sums("# nothing listed\n")
        code, out, _ = run_main(["--verify", self.root, listed])
        self.assertEqual(code, 0)
        self.assertEqual(len(out.splitlines()), 1)

    def test_output_independent_of_jobs(self):
        names = ["f%02d" % i for i in range(20)]
        lines = []
        for i, name in enumerate(names):
            with open(os.path.join(self.root, name), "wb") as handle:
                handle.write(name.encode() * (i + 1))
            digest = hashlib.sha256(name.encode() * (i + 1)).hexdigest()
            lines.append("%s  %s\n" % (H1 if i % 7 == 3 else digest, name))
        listed = self.sums("".join(reversed(lines)))
        outputs = {jobs: run_main(["--verify", self.root, listed, "--jobs", str(jobs)])
                   for jobs in ("0", "1", "8")}
        self.assertEqual(len(set(outputs.values())), 1)
        self.assertEqual(outputs["1"][0], 1)

    def test_script_under_isolation(self):
        listed = self.sums("%s  a.bin\n%s  missing\n" % (self.ha, H1))
        result = run_script(["--verify", self.root, listed, "--jobs", "3"], cwd=self.tmp)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.splitlines()[:2], ["a.bin: OK", "missing: MISSING"])


# --------------------------------------------------------------------------
# Snapshot conversion
# --------------------------------------------------------------------------

SHARD1 = "model-00001-of-00002.safetensors"
SHARD2 = "model-00002-of-00002.safetensors"

CONFIG_IN = (
    '{"architectures": ["X"], "rms_norm_eps": 1e-06, "name": "café", '
    '"empty": {}, "list": [], "quantization_config": {"quant_method": "fp4", '
    '"quantized_layers": {"layer.a": {"group_size": 16, '
    '"weight_scale_encoding": "csf", "format": "nvfp4"}, '
    '"layer.b": {"format": "nvfp4"}}}}')

CONFIG_OUT = """{
  "architectures": [
    "X"
  ],
  "rms_norm_eps": 1e-06,
  "name": "caf\\u00e9",
  "empty": {},
  "list": [],
  "quantization_config": {
    "quant_method": "fp4",
    "quantized_layers": {
      "layer.a": {
        "group_size": 16,
        "format": "nvfp4"
      },
      "layer.b": {
        "format": "nvfp4"
      }
    }
  }
}"""

INDEX_OUT = ('{"metadata": {"total_size": 999, "note": "\\u00fc"}, "weight_map": '
             '{"a.weight": "%s", "b.weight": "%s", "dup": "%s", "m.scale": "%s"}}'
             % (SHARD2, SHARD1, SHARD2, SHARD1))


class SnapshotTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.snap = self.path("snap")
        os.makedirs(os.path.join(self.snap, "tensors"))
        os.makedirs(os.path.join(self.snap, "sub"))
        write_safetensors(os.path.join(self.snap, "tensors", SHARD1),
                          [("b.weight", "BF16", [2], b"\x01\x02\x03\x04"),
                           ("dup", "U8", [1], b"\x01")]
                          + csf_tensors("m.scale", V1_FIXED, 1, 48, V1_EXCEPTIONS),
                          metadata={"format": "pt"})
        write_safetensors(os.path.join(self.snap, "tensors", SHARD2),
                          [("a.weight", "BF16", [1], b"\x05\x06"),
                           ("dup", "U8", [1], b"\x02")])
        weight_map = {"a.weight": "tensors/" + SHARD2,
                      "dup": "tensors/" + SHARD2,
                      "m.scale.nvfp4_csf_fixed": "tensors/" + SHARD1,
                      "m.scale.nvfp4_csf_exceptions": "tensors/" + SHARD1,
                      "b.weight": "tensors/" + SHARD1}
        self.write(os.path.join(self.snap, "model.safetensors.index.json"),
                   json.dumps({"metadata": {"total_size": 999, "note": "ü"},
                               "weight_map": weight_map}).encode())
        self.write(os.path.join(self.snap, "config.json"), CONFIG_IN.encode("utf-8"))
        self.write(os.path.join(self.snap, ".gitattributes"), b"*.safetensors lfs\n")
        self.write(os.path.join(self.snap, "README.md"), b"readme\n", 0o640)
        self.write(os.path.join(self.snap, "run.sh"), b"#!/bin/sh\n", 0o755)
        self.write(os.path.join(self.snap, "sub", "inner.txt"), b"inner\n")
        os.symlink("README.md", os.path.join(self.snap, "link.md"))
        self.out = self.path("out", "snapshots", "rev")

    @staticmethod
    def write(path, data, mode=0o644):
        with open(path, "wb") as handle:
            handle.write(data)
        os.chmod(path, mode)

    def convert(self, *extra, out=None):
        return run_main([self.snap, out or self.out] + list(extra))

    def reference_hashes(self):
        """Shard hashes from a clean conversion in a separate directory."""
        other = self.path("reference-out")
        code, _, err = self.convert(out=other)
        self.assertEqual(code, 0, err)
        return {name: sha256_of(os.path.join(other, name)) for name in (SHARD1, SHARD2)}

    def sums_file(self, name, entries):
        path = self.path(name)
        with open(path, "w") as handle:
            handle.write("".join("%s  %s\n" % (h, n) for n, h in entries.items()))
        return path

    def test_full_conversion(self):
        sums = self.path("SHA256SUMS.decoded")
        code, _, err = self.convert("--sums-out", sums)
        self.assertEqual(code, 0, err)
        out = self.out
        self.assertEqual(sorted(os.listdir(out)),
                         sorted([".gitattributes", "README.md", "config.json",
                                 "link.md", "model.safetensors.index.json", "run.sh",
                                 SHARD1, SHARD2]))
        _, text, tensors, metadata = read_safetensors(os.path.join(out, SHARD1))
        self.assertEqual(list(json.loads(text)), ["b.weight", "dup", "m.scale",
                                                  "__metadata__"])
        self.assertEqual(tensors["m.scale"][1], V1_DECODED)
        self.assertEqual(metadata, {"format": "pt"})
        self.assertEqual(read_text(os.path.join(out, "model.safetensors.index.json")),
                         INDEX_OUT)
        self.assertEqual(read_text(os.path.join(out, "config.json")), CONFIG_OUT)
        for name, mode in ((".gitattributes", 0o644), ("README.md", 0o640),
                           ("run.sh", 0o755), ("link.md", 0o640)):
            path = os.path.join(out, name)
            self.assertFalse(os.path.islink(path))
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), mode, name)
        with open(os.path.join(out, "link.md"), "rb") as handle:
            self.assertEqual(handle.read(), b"readme\n")
        expected = "%s  %s\n%s  %s\n" % (sha256_of(os.path.join(out, SHARD1)), SHARD1,
                                         sha256_of(os.path.join(out, SHARD2)), SHARD2)
        self.assertEqual(read_text(sums), expected)
        self.assertFalse(os.path.exists(sums + ".partial"))
        self.assertFalse(os.path.exists(sums + ".tmp"))

    def test_index_metadata_defaults_to_empty(self):
        self.write(os.path.join(self.snap, "model.safetensors.index.json"),
                   json.dumps({"weight_map": {"x": "tensors/" + SHARD2}}).encode())
        code, _, err = self.convert()
        self.assertEqual(code, 0, err)
        self.assertEqual(read_text(os.path.join(self.out, "model.safetensors.index.json")),
                         '{"metadata": {}, "weight_map": {"a.weight": "%s", "dup": "%s"}}'
                         % (SHARD2, SHARD2))
        self.assertFalse(os.path.exists(os.path.join(self.out, SHARD1)))

    def test_rerun_keeps_existing_files_and_rewrites_index(self):
        os.makedirs(self.out)
        self.write(os.path.join(self.out, "README.md"), b"kept\n")
        self.write(os.path.join(self.out, "model.safetensors.index.json"), b"junk")
        self.write(os.path.join(self.out, "config.json"), b"junk")
        code, _, err = self.convert()
        self.assertEqual(code, 0, err)
        with open(os.path.join(self.out, "README.md"), "rb") as handle:
            self.assertEqual(handle.read(), b"kept\n")
        self.assertEqual(read_text(os.path.join(self.out, "model.safetensors.index.json")),
                         INDEX_OUT)
        self.assertEqual(read_text(os.path.join(self.out, "config.json")), CONFIG_OUT)

    def test_expect_matching(self):
        hashes = self.reference_hashes()
        expect = self.sums_file("expect.sha256", hashes)
        code, _, err = self.convert("--expect", expect)
        self.assertEqual(code, 0, err)

    def test_expect_missing_entry_stops_before_converting(self):
        hashes = self.reference_hashes()
        expect = self.sums_file("expect.sha256", {SHARD1: hashes[SHARD1]})
        code, _, err = self.convert("--expect", expect)
        self.assertEqual(code, 1)
        self.assertIn(SHARD2, err)
        self.assertEqual(os.listdir(self.out), [])

    def test_expect_with_no_entries_is_ignored(self):
        expect = self.path("expect.sha256")
        self.write(expect, b"# no entries\n\n")
        code, _, err = self.convert("--expect", expect)
        self.assertEqual(code, 0, err)

    def test_f7_wrong_expected_hash_keeps_partial(self):
        hashes = self.reference_hashes()
        hashes[SHARD1] = H1
        expect = self.sums_file("expect.sha256", hashes)
        code, _, err = self.convert("--expect", expect)
        self.assertEqual(code, 1)
        self.assertIn(H1, err)
        shard = os.path.join(self.out, SHARD1)
        self.assertFalse(os.path.exists(shard))
        self.assertTrue(os.path.isfile(shard + ".partial"))
        self.assertIn(shard + ".partial", err)

    def test_resume_trusts_progress_file(self):
        hashes = self.reference_hashes()
        os.makedirs(self.out)
        shutil.copy(os.path.join(self.path("reference-out"), SHARD1),
                    os.path.join(self.out, SHARD1))
        before = os.stat(os.path.join(self.out, SHARD1))
        sums = self.path("SHA256SUMS.decoded")
        with open(sums + ".partial", "w") as handle:
            handle.write("%s  %s\n" % (H2, SHARD1))
        code, _, err = self.convert("--sums-out", sums)
        self.assertEqual(code, 0, err)
        after = os.stat(os.path.join(self.out, SHARD1))
        self.assertEqual((before.st_ino, before.st_mtime_ns),
                         (after.st_ino, after.st_mtime_ns))
        # The progress entry is trusted as is, not recomputed.
        self.assertEqual(read_text(sums), "%s  %s\n%s  %s\n"
                         % (H2, SHARD1, hashes[SHARD2], SHARD2))
        self.assertFalse(os.path.exists(sums + ".partial"))

    def test_progress_file_grows_per_shard(self):
        # A refused second shard stops the run after the first was recorded.
        write_safetensors(os.path.join(self.snap, "tensors", SHARD2),
                          csf_tensors("bad", V1_FIXED, 1, 48,
                                      words_bytes(list(reversed(V1_WORDS)))))
        sums = self.path("SHA256SUMS.decoded")
        code, _, _ = self.convert("--sums-out", sums)
        self.assertEqual(code, 1)
        self.assertEqual(read_text(sums + ".partial"), "%s  %s\n"
                         % (sha256_of(os.path.join(self.out, SHARD1)), SHARD1))
        self.assertFalse(os.path.exists(sums))
        self.assertFalse(os.path.exists(os.path.join(self.out, SHARD2)))

    def foreign_shard(self):
        """Place a different valid shard where SHARD2's output belongs."""
        os.makedirs(self.out, exist_ok=True)
        path = os.path.join(self.out, SHARD2)
        write_safetensors(path, [("zzz", "U8", [1], b"\x09")], metadata={"k": "v"})
        return path

    def test_skipped_shard_is_hashed_and_indexed_from_disk(self):
        foreign = self.foreign_shard()
        sums = self.path("SHA256SUMS.decoded")
        code, _, err = self.convert("--sums-out", sums)
        self.assertEqual(code, 0, err)
        index = json.loads(read_text(os.path.join(self.out, "model.safetensors.index.json")))
        self.assertEqual(index["weight_map"], {"b.weight": SHARD1, "dup": SHARD1,
                                               "m.scale": SHARD1, "zzz": SHARD2})
        self.assertIn("%s  %s\n" % (sha256_of(foreign), SHARD2), read_text(sums))

    def test_expect_checked_after_outputs_for_skipped_shard(self):
        hashes = self.reference_hashes()
        expect = self.sums_file("expect.sha256", hashes)
        self.foreign_shard()
        sums = self.path("SHA256SUMS.decoded")
        with open(sums + ".partial", "w") as handle:
            handle.write("")
        code, _, err = self.convert("--expect", expect, "--sums-out", sums)
        self.assertEqual(code, 1)
        self.assertIn(SHARD2, err)
        self.assertNotIn(SHARD1, err)
        for name in ("model.safetensors.index.json", "config.json", "README.md"):
            self.assertTrue(os.path.isfile(os.path.join(self.out, name)), name)
        self.assertTrue(os.path.isfile(sums))
        self.assertFalse(os.path.exists(sums + ".partial"))

    def test_expect_alone_hashes_skipped_shard(self):
        hashes = self.reference_hashes()
        expect = self.sums_file("expect.sha256", hashes)
        self.foreign_shard()
        code, _, err = self.convert("--expect", expect)
        self.assertEqual(code, 1)
        self.assertIn(SHARD2, err)
        self.assertTrue(os.path.isfile(os.path.join(self.out, "config.json")))
        os.unlink(os.path.join(self.out, SHARD2))
        shutil.copy(os.path.join(self.path("reference-out"), SHARD2),
                    os.path.join(self.out, SHARD2))
        code, _, err = self.convert("--expect", expect)
        self.assertEqual(code, 0, err)

    def test_jobs_is_ignored_when_converting(self):
        code, _, err = self.convert("--jobs", "1")
        self.assertEqual(code, 0, err)
        self.assertEqual(read_text(os.path.join(self.out, "config.json")), CONFIG_OUT)

    def test_missing_quantized_layers_is_fatal(self):
        self.write(os.path.join(self.snap, "config.json"),
                   b'{"quantization_config": {"quant_method": "fp4"}}')
        code, _, err = self.convert()
        self.assertEqual(code, 1)
        self.assertTrue(err)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

class CommandLineTest(TempDirCase):
    def test_help(self):
        result = run_script(["--help"], cwd=self.tmp)
        self.assertEqual(result.returncode, 0)
        self.assertIn("--verify", result.stdout)

    def test_usage_errors(self):
        for argv in ([], ["only-one"], ["a", "b", "c"], ["--verify", "dir"],
                     ["--bogus", "a", "b"], ["--verify", "a", "b", "--jobs", "x"]):
            with self.subTest(argv=argv):
                self.assertEqual(run_main(argv)[0], 2)

    def test_usage_error_from_script(self):
        self.assertEqual(run_script(["a"], cwd=self.tmp).returncode, 2)

    def test_missing_snapshot_index_is_failure(self):
        code, _, err = run_main([self.path("absent"), self.path("out")])
        self.assertEqual(code, 1)
        self.assertTrue(err)


if __name__ == "__main__":
    unittest.main()
