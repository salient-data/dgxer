#!/usr/bin/env python3
"""tools/check-image-layers.py on small archives like those of `docker save`: a good image passes, each fault fails."""
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest

TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "check-image-layers.py")


def layer(files):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w") as t:
        for name, mode in files:
            i = tarfile.TarInfo(name)
            i.mode, i.size = mode, 3
            t.addfile(i, io.BytesIO(b"abc"))
    return b.getvalue()


BASE = [layer([("usr/bin/x", 0o755)]), layer([("NGC-DL-CONTAINER-LICENSE", 0o644), ("usr/lib/libcudart.so.13", 0o644)])]
GOOD = layer([("opt/dgxer/bin/dgxer", 0o755), ("opt/dgxer/python/lib/python3.12/ast.py", 0o644)])


def run(layers, base=BASE):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as t:
        for n, data in [("manifest.json", b"[]")] + [(f"blobs/sha256/{i}", d) for i, d in enumerate(layers)]:
            i = tarfile.TarInfo(n)
            i.size = len(data)
            t.addfile(i, io.BytesIO(data))
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(["sha256:" + hashlib.sha256(b).hexdigest() for b in base], f)
        f.flush()
        p = subprocess.run([sys.executable, "-I", TOOL, f.name], input=out.getvalue(), capture_output=True)
    return p.returncode, (p.stdout + p.stderr).decode()


class Layers(unittest.TestCase):
    def test_a_good_image_passes(self):
        for layers in (BASE + [GOOD], [gzip.compress(x) for x in BASE + [GOOD]]):
            rc, out = run(layers)
            self.assertEqual(rc, 0, out)
            self.assertIn("2 of 2 base layers, 1 added layers, 2 added files", out)

    def test_a_missing_base_layer_fails(self):
        rc, out = run([BASE[0], GOOD])
        self.assertEqual(rc, 1, out)
        self.assertIn("is not in the image", out)

    def test_an_image_without_an_added_layer_fails(self):
        self.assertNotEqual(run(BASE)[0], 0)

    def test_an_archive_that_is_no_layer_fails(self):
        rc, out = run(BASE + [GOOD, os.urandom((1 << 20) + 1)])
        self.assertEqual(rc, 1, out)
        self.assertIn("no readable tar", out)

    def test_each_banned_file_fails(self):
        for name, mode, why in [
            ("etc/passwd", 0o644, "outside /opt/dgxer"),
            ("var/lib/dpkg/.wh.status", 0o644, "deletes a file"),
            ("opt/dgxer/a.safetensors", 0o644, "model weights"),
            ("opt/dgxer/packed/qwen4.dgxw", 0o644, "model weights"),
            ("opt/dgxer/tokenizer/tokenizer.json", 0o644, "a tokenizer file"),
            ("opt/dgxer/lib/libcudart.so.13.0.96", 0o644, "a CUDA or driver library"),
            ("opt/dgxer/lib/libnvidia-ptxjitcompiler.so.1", 0o644, "a CUDA or driver library"),
            ("opt/dgxer/lib/libcuda.so", 0o644, "a CUDA or driver library"),
            ("opt/dgxer/bin/nvcc", 0o755, "a compiler"),
            ("opt/dgxer/ca-certificates.crt", 0o644, "a CA bundle"),
            ("opt/dgxer/python/lib/__pycache__/ast.cpython-312.pyc", 0o644, "a Python cache"),
            ("opt/dgxer/bin/tool", 0o4755, "set-user-ID"),
            ("opt/dgxer/x", 0o666, "open for writing"),
        ]:
            rc, out = run(BASE + [GOOD, layer([(name, mode)])])
            self.assertEqual(rc, 1, name)
            self.assertIn(why, out, name)


if __name__ == "__main__":
    unittest.main()
