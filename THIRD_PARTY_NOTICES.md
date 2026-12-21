# Third-party notices

Salient Data licenses its contributions to dgxer under the Apache License 2.0 (see `LICENSE` and `NOTICE`). dgxer
links or includes the third-party components below, each under its own license. Images built
with `tools/build-engine-image.sh` carry this file, `LICENSE`, `NOTICE` and the license texts in `/opt/dgxer/`:

| Image | dgxer code it ships | Third-party code it ships |
|---|---|---|
| server (`dgxer-engine`) | `dgx-serve`, `dgx-serve-cuda` (Rust, with the CUDA kernels compiled into them) | the Rust crates below, compiled in; device code compiled from CUDA Toolkit headers; the Ubuntu 24.04 base |
| prep (`dgxer-prep`) | `dgx-weights`, `tools/csf_decode.py`, `tools/ple_repack_nvfp4.py` | the Rust crates below, compiled in; the Ubuntu 24.04 base plus Ubuntu's `python3` and `python3-numpy` |

## Rust crates

`tools/collect-licenses.py` lists the crates.io crates in the Cargo.lock closure of `dgx-server`, `dgx-serving`,
`dgx-loader` and `dgx-cli` (the `dgxer` command): 153 crates on 2026-12-20, including build-time-only crates such as
`syn`, `cc` and the derive macros.
Each image build copies their license files into `/opt/dgxer/licenses/<crate>-<version>/`, with an index in
`/opt/dgxer/licenses/INDEX.tsv`.

| Declared license | Crates |
|---|---|
| MIT OR Apache-2.0 (and the same pair written `MIT/Apache-2.0`, `Apache-2.0 OR MIT`, `Apache-2.0 / MIT`) | 98, among them `anyhow`, `clap`, `cudarc`, `io-uring`, `libc`, `memmap2`, `rayon`, `regex`, `serde`, `serde_json`, `thiserror`, `toml` |
| MIT | 32, among them `axum`, `winnow`, `hyper`, `tokio`, `tower`, and `llguidance`, `toktrie` and `derivre` (Copyright (c) Microsoft Corporation) |
| Apache-2.0 | 7: `tokenizers`, `safetensors`, `spm_precompiled` (Hugging Face), `minijinja`, `minijinja-contrib`, `esaxx-rs`, `sync_wrapper` |
| Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | 3: `rustix`, `linux-raw-sys`, `wit-bindgen` |
| Zlib OR Apache-2.0 OR MIT | 4: `bytemuck`, `bytemuck_derive`, `macro_rules_attribute`, `macro_rules_attribute-proc_macro` |
| Unlicense OR MIT | 2: `aho-corasick`, `memchr` |
| BSD-2-Clause OR Apache-2.0 OR MIT | `zerocopy` (`zerocopy-derive` is in Cargo.lock but not built for this target) |
| Apache-2.0 OR BSL-1.0 | `ryu` |
| (MIT OR Apache-2.0) AND Unicode-3.0 | `unicode-ident` |
| MIT AND BSD-3-Clause | `matchit` (includes code from httprouter, BSD-3-Clause, Copyright (c) 2013 Julien Schmidt) |
| ISC | `libloading` |
| Zlib | `foldhash` |

`onig_sys` (MIT) compiles the bundled Oniguruma C library into the binaries, under BSD-2-Clause (Copyright (c)
2002-2021 K.Kosako); its `COPYING` file is copied too. Where a crate offers a choice of licenses, Salient Data takes it
under MIT, or Apache-2.0 where MIT is not among the choices.

## CUDA

dgxer's kernels in `kernels/` are compiled by the NVIDIA CUDA Toolkit's compiler into a fatbin, which is embedded
in every binary that runs on the GPU. The kernels include these CUDA Toolkit headers: `cuda.h`, `cuda_runtime.h`,
`cuda_bf16.h`, `cuda_fp16.h`, `cuda_fp8.h` and `cuda_fp4.h`. This repository contains no NVIDIA header or library.
You install the CUDA Toolkit yourself, under NVIDIA's license, and build dgxer with it. The release was built and
tested with CUDA Toolkit 13.0.3.

Salient Data licenses its contributions to dgxer under Apache License 2.0. NVIDIA retains its rights in
incorporated CUDA Toolkit material. A binary you build from dgxer contains device code compiled from those headers,
which may include NVIDIA implementation code; that material is NVIDIA's, under the CUDA Toolkit End User License
Agreement, not under Apache-2.0.

The headers' license requires the following Disclaimer and U.S. Government End Users Notice in user documentation
and in internal comments to the code. They are reproduced verbatim from the CUDA Toolkit 13.0.3 headers. Each
kernel source file that includes a CUDA header carries the same text in a closing comment.

> NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
> LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
> SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE.  IT IS
> PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
> NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
> DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
> NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
> NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
> LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
> SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
> DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
> WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
> ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
> OF THESE LICENSED DELIVERABLES.
>
> U.S. Government End Users.  These Licensed Deliverables are a
> "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
> 1995), consisting of "commercial computer software" and "commercial
> computer software documentation" as such terms are used in 48
> C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government
> only as a commercial end item.  Consistent with 48 C.F.R.12.212 and
> 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
> U.S. Government End Users acquire the Licensed Deliverables with
> only those rights set forth herein.

## Base image and system packages

Both images start from Ubuntu 24.04 (`ubuntu@sha256:68ee22004a9109b44973313b02ff7b1de250f1de0f5ecb628d73f579aaff33ac`).
Each Ubuntu package's license is in its `/usr/share/doc/<package>/copyright` file in the image. The prep image adds
Ubuntu's `python3` (PSF-2.0) and `python3-numpy` (BSD-3-Clause) and their dependencies; `/opt/dgxer/packages.tsv`
lists every package and version in it.

## Model weights (not shipped)

Neither image contains model weights. The operator downloads `nvidia/Qwen3.8-Flash-Next-FP4-Local` from the Hugging
Face Hub. Its model card gives the license as `nvidia-open-model-agreement`. `tools/prepare-weights.sh` derives three
files from it on the operator's machine: the decoded snapshot, the PLE row table and the `.dgxw` pack. They are
covered by the same agreement; do not redistribute them except as it allows.

## License texts needed

Every license text in the tables above has to travel with the images:

- Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, ISC, Zlib and Unicode-3.0. The crates' own files supply them in
  `/opt/dgxer/licenses/`.
- PSF-2.0 and Ubuntu's package licenses, in `/usr/share/doc/` (prep image).
- BSL-1.0, Unlicense, the LLVM exception and LGPL-2.1-or-later are only alternatives in the crates' license
  choices. They are not elected, so their texts are not needed.
