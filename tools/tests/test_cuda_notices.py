#!/usr/bin/env python3
"""The notices of the CUDA Toolkit's headers, in the kernels' comments and in THIRD_PARTY_NOTICES.md, are the headers' own words.

  tools/tests/test_cuda_notices.py          # needs the CUDA Toolkit at CUDA_HOME (default /usr/local/cuda)

Each header's Disclaimer and U.S. Government End Users Notice are compared line by line, without the comment marks: every wording that a header has
must stand in kernels/common.cuh and in THIRD_PARTY_NOTICES.md, every kernel file that names a CUDA header must have the notices, and no notice may
differ from the headers'.
"""
import glob
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INCLUDE = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "include")
HEADERS = ["cuda.h", "cuda_runtime.h", "cuda_bf16.h", "cuda_bf16.hpp", "cuda_fp16.h", "cuda_fp16.hpp", "cuda_fp8.h", "cuda_fp8.hpp", "cuda_fp4.h",
           "cuda_fp4.hpp", "sm_20_intrinsics.hpp", "sm_30_intrinsics.hpp", "sm_32_intrinsics.hpp", "device_atomic_functions.hpp",
           "sm_32_atomic_functions.hpp", "crt/sm_70_rt.hpp", "crt/math_functions.hpp"]
PARTS = {"disclaimer": ("NOTWITHSTANDING ANY TERMS OR CONDITIONS", "OF THESE LICENSED DELIVERABLES."),
         "government": ("U.S. Government End Users.", "only those rights set forth herein.")}


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def notices(path):
    """{part: [each occurrence's text]} of one file, without the marks before each line (" * " or "> ")."""
    lines = [re.sub(r"^\s*[*>]? ?", "", s).rstrip() for s in read(path).splitlines()]
    out = {}
    for part, (first, last) in PARTS.items():
        found, cur = [], None
        for s in lines:
            if cur is None and s.startswith(first):
                cur = []
            if cur is not None:
                cur.append(s)
                if s == last:
                    found.append("\n".join(cur))
                    cur = None
        out[part] = found + (["(no end)"] if cur is not None else [])
    return out


@unittest.skipUnless(os.path.isfile(os.path.join(INCLUDE, "cuda.h")), "no CUDA Toolkit")
class CudaNotices(unittest.TestCase):
    def setUp(self):
        self.want = {part: set() for part in PARTS}
        for h in HEADERS:
            n = notices(os.path.join(INCLUDE, h))
            for part in PARTS:
                self.assertEqual(len(n[part]), 1, f"{h}: {part}")
                self.want[part].update(n[part])

    def test_every_wording_is_in_the_documentation_and_in_the_code(self):
        self.assertEqual(len(self.want["government"]), 2)
        for f in ["THIRD_PARTY_NOTICES.md", "kernels/common.cuh"]:
            n = notices(os.path.join(ROOT, f))
            for part in PARTS:
                self.assertEqual(set(n[part]), self.want[part], f"{f}: {part}")

    def test_kernel_files_that_name_a_cuda_header_carry_the_notices(self):
        seen = 0
        for p in sorted(filter(os.path.isfile, glob.glob(os.path.join(ROOT, "kernels", "**"), recursive=True))):
            n = notices(p)
            for part in PARTS:
                self.assertLessEqual(set(n[part]), self.want[part], f"{p}: {part}")
            if re.search(r"^#include\s*<cuda", read(p), re.M):
                seen += 1
                self.assertTrue(all(n.values()), f"{p} has no notices")
        self.assertGreater(seen, 10)


if __name__ == "__main__":
    unittest.main()
