# Third-party notices

Salient Data licenses its contributions to dgxer under the Apache License 2.0 (see `LICENSE` and `NOTICE`). dgxer
links or includes the third-party components below, each under its own license.

## What a release is

A dgxer release is a source tag and, for some releases, a container image with its sources image.

- **The source tag** contains Salient Data's source code, scripts, documentation and metadata. It contains no compiled
  binary, no CUDA Toolkit file, no model weights, no tokenizer files and no outputs derived from a checkpoint. Two source files
  hold parts of prompt templates (see [Prompt templates](#prompt-templates)).
  `install.sh` and `dgxer build` compile the binaries on your machine, with the CUDA Toolkit you install yourself under
  NVIDIA's license.
- **The container image** `ghcr.io/salient-data/dgxer:<release>` adds dgxer's binaries, its preparation scripts, and
  Python with NumPy to an unchanged NVIDIA CUDA base image. `tools/build-image.sh` builds the same kind of image on your
  machine. It contains no model weights and no tokenizer files. What is in it, and under which terms, is under [The container
  image](#the-container-image).
- **The sources image** `ghcr.io/salient-data/dgxer:<release>-sources` holds the source code of what is in the container
  image. It has files only; nothing in it runs.

The executables a build produces, per model (`tools/install-bins.txt`, and `tools/install-bins-muse.txt` for Muse Glimmer):

| Executable | What it is | CUDA content |
|---|---|---|
| `dgx-serve-cuda` | the GPU inference server | one embedded sm_121a fatbin: device code compiled by the CUDA Toolkit's compiler from dgxer's kernels in `kernels/` and the CUDA Toolkit headers they include (see [CUDA](#cuda)); it loads the fatbin through the CUDA driver API at run time |
| `dgx-weights` | the weight packer (`tools/prepare-weights.sh` runs it) | the same embedded fatbin as `dgx-serve-cuda`. Packing a Qwen model runs GPU kernels; the packer of Muse Glimmer does not use the GPU |
| `dgx-serve` | the mock server: the HTTP API with a deterministic stand-in for the model, for tests; it never uses the GPU | none |
| `dgxer` | the command-line front end (install, start, prepare, update) | none |

The other programs under `crates/*/src/bin/` are development and benchmark tools that the install does not build.
Any of them that links `dgx-kernels` embeds the same fatbin.

The container image carries this file, `LICENSE`, `NOTICE` and the license texts in `/opt/dgxer/`.

## Rust crates

`tools/collect-licenses.py` lists the crates.io crates the executables are built from: the closure of the normal and
build dependencies of `dgx-server`, `dgx-serving`, `dgx-loader` and `dgx-cli` (the `dgxer` command) in Cargo's resolve
graph for aarch64-unknown-linux-gnu. That is 177 crates on 2026-12-25, including build-time-only crates such as `syn`,
`cc` and the derive macros. The graph also lists `zlib-rs`, an optional backend of `flate2` that dgxer does not
compile. The same crates' closure through Cargo.lock alone has 182; the collector names the five it
leaves out, and why, in `RECONCILE.txt`: `bumpalo`, `web-time` and `wit-bindgen` (WebAssembly only), `encode_unicode`
(Windows only) and `zerocopy-derive` (a feature dgxer does not enable). It stops with an error on any crate it cannot
account for, any license it does not know, or any license text it cannot find. The container image carries the files
in `/opt/dgxer/licenses/<crate>-<version>/`, with `/opt/dgxer/licenses/INDEX.tsv` listing each crate's declared and
elected license.

Image input decodes with `png`, `zune-jpeg`, `image-webp` and `gif`, all taken under MIT. The build holds two
versions of `miniz_oxide`, 0.8.9 and 0.9.1, each declared MIT OR Zlib OR Apache-2.0 and taken under MIT; the image
carries each one's license text, in `/opt/dgxer/licenses/miniz_oxide-0.8.9/` and `.../miniz_oxide-0.9.1/`. There are
two because `png` 0.18.1 needs `miniz_oxide` ^0.8 and `flate2` 1.1.11, which `png` uses, needs ^0.9. `flate2` 1.1.9
would allow one version, but it is an older release, and it would be pinned only for that.

| Declared license | Crates |
|---|---|
| MIT OR Apache-2.0 (and the same pair written `MIT/Apache-2.0`, `Apache-2.0 OR MIT`, `Apache-2.0 / MIT`) | 110, among them `anyhow`, `clap`, `cudarc`, `gif`, `image-webp`, `io-uring`, `libc`, `memmap2`, `png`, `rayon`, `regex`, `serde`, `serde_json`, `thiserror`, `toml` |
| MIT | 39, among them `axum`, `cliclack`, `console`, `indicatif`, `winnow`, `hyper`, `tokio`, `tower`, and `llguidance`, `toktrie` and `derivre` (Copyright (c) Microsoft Corporation) |
| Apache-2.0 | 7: `tokenizers`, `safetensors`, `spm_precompiled` (Hugging Face), `minijinja`, `minijinja-contrib`, `esaxx-rs`, `sync_wrapper` |
| Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | 2: `rustix`, `linux-raw-sys` |
| Zlib OR Apache-2.0 OR MIT (and the same three in another order) | 8: `bytemuck`, `bytemuck_derive`, `macro_rules_attribute`, `macro_rules_attribute-proc_macro`, `miniz_oxide` (two versions), `zune-core`, `zune-jpeg` |
| Unlicense OR MIT | 3: `aho-corasick`, `byteorder-lite`, `memchr` |
| 0BSD OR MIT OR Apache-2.0 | `adler2` |
| BSD-2-Clause OR Apache-2.0 OR MIT | `zerocopy` |
| Apache-2.0 OR BSL-1.0 | `ryu` |
| (MIT OR Apache-2.0) AND Unicode-3.0 | `unicode-ident` |
| MIT AND BSD-3-Clause | `matchit` (includes code from httprouter, BSD-3-Clause, Copyright (c) 2013 Julien Schmidt) |
| ISC | `libloading` |
| Zlib | 2: `foldhash`, `zlib-rs` |

Where a crate offers a choice of licenses, Salient Data takes it under MIT, or Apache-2.0 where MIT is not among the
choices, and keeps every condition joined by AND: `unicode-ident` is taken under MIT AND Unicode-3.0, and `matchit`
under MIT AND BSD-3-Clause.

Three crates contain material under terms their declared license does not state, and those terms apply too:

- `onig_sys` (MIT) compiles the bundled Oniguruma C library into the binaries, under BSD-2-Clause (Copyright (c)
  2002-2021 K.Kosako); its `oniguruma/COPYING` and `AUTHORS` files are copied.
- `regex-syntax` (MIT OR Apache-2.0) contains Unicode data tables under the Unicode license
  (`src/unicode_tables/LICENSE-UNICODE`, Unicode-DFS-2016).
- `minijinja` (Apache-2.0) vendors `self_cell` under Apache-2.0 (`src/vendor/self_cell/LICENSE`).

## Rust standard library

Every executable links the Rust standard library of the pinned toolchain (Rust 1.95.0, `rust-toolchain.toml`). It
is licensed under Apache-2.0 OR MIT, which Salient Data takes under MIT; `core`'s Unicode data
(`library/core/src/unicode/unicode_data.rs`) is under Unicode-3.0. The toolchain's `share/doc/rust/COPYRIGHT-library.html`
lists the third-party crates the standard library is built from, with their notices. The container image carries that
file and the toolchain's license texts in `/opt/dgxer/licenses/rust-std-1.95.0/`.

## Docker seccomp profile

`docker/seccomp-io-uring.json` is Docker's default seccomp profile from the Go module `github.com/moby/profiles/seccomp`
v0.2.3 (Apache-2.0), as vendored by Docker 29.6.2. Salient Data added one rule to it,
which allows `io_uring_setup`, `io_uring_enter` and `io_uring_register`; the rule's `comment` field says so. The rest
of the file is unmodified. The module's license is Apache-2.0, the same text as `LICENSE`.

## CUDA

dgxer's kernels in `kernels/` are compiled by the NVIDIA CUDA Toolkit's compiler into a fatbin, which is embedded
in every binary that runs on the GPU. The kernels include these CUDA Toolkit headers: `cuda.h`, `cuda_runtime.h`,
`cuda_bf16.h`, `cuda_fp16.h`, `cuda_fp8.h` and `cuda_fp4.h`. With `cuda_runtime.h`, the compiler includes more of the
Toolkit's headers; the kernels use short inline functions of `sm_20_intrinsics.hpp`, `sm_30_intrinsics.hpp`,
`sm_32_intrinsics.hpp`, `device_atomic_functions.hpp`, `sm_32_atomic_functions.hpp`, `crt/sm_70_rt.hpp` and
`crt/math_functions.hpp`. This repository and the container image contain no NVIDIA header of these.
To build dgxer, you install the CUDA Toolkit yourself, under NVIDIA's license. The release was built and
tested with CUDA Toolkit 13.0.3.

Salient Data licenses its contributions to dgxer under Apache License 2.0. NVIDIA retains its rights in
incorporated CUDA Toolkit material. `dgx-serve-cuda` and `dgx-weights`, in the container image or built by you, contain device code compiled from those headers,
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

`sm_32_atomic_functions.hpp` has the same Disclaimer and this wording of the second notice:

> U.S. Government End Users.  These Licensed Deliverables are a
> "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
> 1995), consisting of "commercial computer software" and "commercial
> computer software documentation" as such terms are used in 48
> C.F.R. 35.235 (SEPT 1995) and is provided to the U.S. Government
> only as a commercial end item.  Consistent with 48 C.F.R.35.235 and
> 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
> U.S. Government End Users acquire the Licensed Deliverables with
> only those rights set forth herein.

## The container image

This section applies to `ghcr.io/salient-data/dgxer:<release>` and to an image you build with `tools/build-image.sh`.

Salient Data licenses its DGXER contributions under Apache-2.0. By using the NVIDIA components, you agree to the
[NVIDIA container license](https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf)
and applicable [CUDA terms](https://docs.nvidia.com/cuda/archive/13.0.3/eula/index.html). Run NVIDIA proprietary
software only on systems with NVIDIA GPUs. Other components retain their own licenses.

| Part of the image | Where | License |
|---|---|---|
| The base image `nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:56d9d8183e2181a20be6b0d3801d1f056a0e75c17706df939ba207b126e1cb9c`, unchanged | everything outside `/opt/dgxer` | NVIDIA's container license, `/NGC-DL-CONTAINER-LICENSE` in the image, for NVIDIA's parts: `cuda-cudart-13-0`, `cuda-compat-13-0`, `cuda-keyring` and the `cuda-toolkit-*-config-common` packages |
| The Ubuntu 24.04 packages in the base image | listed in `/opt/dgxer/packages.tsv` | each package's own, in `/usr/share/doc/<package>/copyright` |
| dgxer's executables, scripts and metadata | `/opt/dgxer` | Apache-2.0 for Salient Data's contributions; the crates, the Rust standard library and CUDA as above |
| CPython 3.12.16, from the `python-build-standalone` build 20261215, with a smaller standard library | `/opt/dgxer/python` | PSF-2.0 (`Python-2.0`) and CNRI-Python |
| OpenSSL 3.5.10, libffi 3.8.3 and zlib 1.4, linked into that CPython | `/opt/dgxer/python` | Apache-2.0, MIT and Zlib |
| NumPy 1.26.4, built from its source without a BLAS library | `/opt/dgxer/python` | BSD-3-Clause, and the licenses of the parts it bundles |

The texts for Python, its libraries and NumPy are in `/opt/dgxer/licenses/`, with one line each in `INDEX.tsv`.

**Source code.** `/opt/dgxer/SOURCES` in the image names every source file with its sha256 and address, and the sources
image by its digest. The sources image holds dgxer's source and build scripts, the Rust crates, the sources of CPython,
its libraries and NumPy, and the source packages of every Ubuntu package in the base image. NVIDIA's packages have no
public source. To copy the files out:

```bash
docker create --name dgxer-src ghcr.io/salient-data/dgxer:<release>-sources none
docker cp dgxer-src:/ dgxer-sources && docker rm dgxer-src
```

The system's shared libraries are ordinary files in the image, so you can replace one with a compatible version of your
own, in a container or in an image you build from this one.

## Prompt templates

A model expects its instructions in the words that it was trained with. The encoders of two models therefore hold the
fixed sentences of the model's own template, word for word. dgxer's own code puts them together with the request. The
source tag has them in the files below. Muse Glimmer's executables have the first file compiled in, and those of both
Qwen models the second.

| dgxer's file | Taken from | License | What |
|---|---|---|---|
| `crates/server/src/encoder_muse.rs` | `chat_template.jinja` of `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, revision `10be8b0abc62ea899ac715f7d9ad29517b203604` | Apache-2.0 (the model card and the `LICENSE` file; neither names a copyright holder, and the template has no header) | 15 sentences, their headings, the form of a tool call and two example calls, unchanged |
| `crates/server/src/encoder_qwen4.rs` | `encoding_qwen4.py` of `nvidia/Qwen4-35B-A3B-NVFP4`, revision `00b1f612ea8c24739c2fc38d010d92ce54349e22` | Apache-2.0, "Copyright 2026 Alibaba Cloud" (from the `LICENSE` file beside it; the file itself has no header) | 4 sentences, one heading and the form of a tool call, unchanged |

The control tokens and field names of each model's format are in the source too. For Qwen3.8, dgxer holds no sentence of
the template: the server reads `chat_template.jinja` from the checkpoint that you downloaded.

## Model checkpoints (not shipped)

dgxer contains no model weights and no tokenizer files. You download a checkpoint from the Hugging Face Hub yourself, under the
checkpoint's own terms, and `tools/prepare-weights.sh` derives the prepared files from it on your machine. Those files
stay under the checkpoint's terms; do not redistribute them except as those terms allow. dgxer supports these
checkpoints:

| Checkpoint (Hugging Face Hub) | Revision | License, as its model card gives it |
|---|---|---|
| `nvidia/Qwen4-35B-A3B-NVFP4` (the Hub redirects the earlier name `nvidia/Qwen4-35B-NVFP4` to it) | `00b1f612ea8c24739c2fc38d010d92ce54349e22`, and the earlier `8e5a3e908c39c939720386f56dccabdcc4da79d1` | Apache-2.0 |
| `nvidia/Qwen4-35B-A3B-FP4-Local` | `fffdb878884da620f04712f9f7c787ef8c5cd546` | Apache-2.0 |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | `3c1a551a78413644741ed0057952b51e4d9df940`, and the earlier `b9ce18a6887e18c089fdea8509a33e63429a3300` | NVIDIA Open Model Agreement |
| `nvidia/Qwen3.8-Flash-Next-NVFP4`, Built on NVIDIA Cosmos | `fc694b54fb0174e0913e6adf86691ef85a4ead47` | NVIDIA Open Model License |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `10be8b0abc62ea899ac715f7d9ad29517b203604` | Apache-2.0 |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (its drafter) | `29586efd3008f8df8f0c6fd573ec283e3cd85e43` | Apache-2.0 |

The model cards of both Qwen3.8 checkpoints also reference the Qwen Community License 1.0 of the base model
(`Qwen/Qwen3.8-Flash-Next`). Read the base model's terms as well as NVIDIA's before you use either checkpoint.

## License texts needed

Every license text in the tables above has to travel with the container image, also with one you build:

- Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, Unicode-3.0 and Unicode-DFS-2016. The crates' own files
  and the Rust toolchain's texts supply them in `/opt/dgxer/licenses/`.
- PSF-2.0, CNRI-Python and the texts of OpenSSL, libffi, zlib and NumPy, in `/opt/dgxer/licenses/`.
- NVIDIA's container license, in `/NGC-DL-CONTAINER-LICENSE`, and Ubuntu's package licenses, in `/usr/share/doc/`.
- 0BSD, BSL-1.0, Unlicense, the LLVM exception and LGPL-2.1-or-later are only alternatives in the crates' license
  choices. They are not elected, so their texts are not needed.
