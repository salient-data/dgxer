# Third-party notices

Salient Data licenses its contributions to dgxer under the Apache License 2.0 (see `LICENSE` and `NOTICE`). dgxer
links or includes the third-party components below, each under its own license.

## What a source release is

A dgxer release is a source tag. It contains Salient Data's source code, scripts, documentation and metadata. It
contains no compiled binary, no container image, no CUDA Toolkit file and no model material (weights, tokenizer files
or outputs derived from a checkpoint). `install.sh` and `dgxer build` compile the binaries on your machine, with the
CUDA Toolkit you install yourself under NVIDIA's license. `tools/build-image.sh` builds an image on your machine, from
the binaries you built; dgxer publishes no image.

The executables a build produces, per model (`tools/install-bins.txt`):

| Executable | What it is | CUDA content |
|---|---|---|
| `dgx-serve-cuda` | the GPU inference server | one embedded sm_121a fatbin: device code compiled by the CUDA Toolkit's compiler from dgxer's kernels in `kernels/` and the CUDA Toolkit headers they include (see [CUDA](#cuda)); it loads the fatbin through the CUDA driver API at run time |
| `dgx-weights` | the weight packer (`tools/prepare-weights.sh` runs it) | the same embedded fatbin as `dgx-serve-cuda`: packing runs GPU kernels |
| `dgx-serve` | the mock server: the HTTP API with a deterministic stand-in for the model, for tests; it never uses the GPU | none |
| `dgxer` | the command-line front end (install, start, prepare, update) | none |

The other programs under `crates/*/src/bin/` are development and benchmark tools that the install does not build.
Any of them that links `dgx-kernels` embeds the same fatbin.

If you build the image yourself (`tools/build-image.sh`), it carries this file, `LICENSE`, `NOTICE` and the license
texts in `/opt/dgxer/`. Its contents are listed under [Base image and system packages](#base-image-and-system-packages).

## Rust crates

`tools/collect-licenses.py` lists the crates.io crates the executables are built from: the closure of the normal and
build dependencies of `dgx-server`, `dgx-serving`, `dgx-loader` and `dgx-cli` (the `dgxer` command) in Cargo's resolve
graph for aarch64-unknown-linux-gnu. That is 151 crates on 2026-12-21, including build-time-only crates such as `syn`,
`cc` and the derive macros. The same crates' closure through Cargo.lock alone has 153; the collector names the two it
leaves out, and why, in `RECONCILE.txt`: `wit-bindgen` (WebAssembly only) and `zerocopy-derive` (a feature dgxer does not
enable). It stops with an error on any crate it cannot account for, any license it does not know, or any license text
it cannot find. An image you build carries the files in `/opt/dgxer/licenses/<crate>-<version>/`, with
`/opt/dgxer/licenses/INDEX.tsv` listing each crate's declared and elected license.

| Declared license | Crates |
|---|---|
| MIT OR Apache-2.0 (and the same pair written `MIT/Apache-2.0`, `Apache-2.0 OR MIT`, `Apache-2.0 / MIT`) | 98, among them `anyhow`, `clap`, `cudarc`, `io-uring`, `libc`, `memmap2`, `rayon`, `regex`, `serde`, `serde_json`, `thiserror`, `toml` |
| MIT | 32, among them `axum`, `winnow`, `hyper`, `tokio`, `tower`, and `llguidance`, `toktrie` and `derivre` (Copyright (c) Microsoft Corporation) |
| Apache-2.0 | 7: `tokenizers`, `safetensors`, `spm_precompiled` (Hugging Face), `minijinja`, `minijinja-contrib`, `esaxx-rs`, `sync_wrapper` |
| Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | 2: `rustix`, `linux-raw-sys` |
| Zlib OR Apache-2.0 OR MIT | 4: `bytemuck`, `bytemuck_derive`, `macro_rules_attribute`, `macro_rules_attribute-proc_macro` |
| Unlicense OR MIT | 2: `aho-corasick`, `memchr` |
| BSD-2-Clause OR Apache-2.0 OR MIT | `zerocopy` |
| Apache-2.0 OR BSL-1.0 | `ryu` |
| (MIT OR Apache-2.0) AND Unicode-3.0 | `unicode-ident` |
| MIT AND BSD-3-Clause | `matchit` (includes code from httprouter, BSD-3-Clause, Copyright (c) 2013 Julien Schmidt) |
| ISC | `libloading` |
| Zlib | `foldhash` |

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
lists the third-party crates the standard library is built from, with their notices. An image you build carries that
file and the toolchain's license texts in `/opt/dgxer/licenses/rust-std-1.95.0/`.

## Docker seccomp profile

`docker/seccomp-io-uring.json` is Docker's default seccomp profile from the Go module `github.com/moby/profiles/seccomp`
v0.2.3 (Apache-2.0), as vendored by Docker 29.6.2. Salient Data added one rule to it,
which allows `io_uring_setup`, `io_uring_enter` and `io_uring_register`; the rule's `comment` field says so. The rest
of the file is unmodified. The module's license is Apache-2.0, the same text as `LICENSE`.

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

This section applies only to an image you build yourself with `tools/build-image.sh`. The image starts from Ubuntu 24.04 (`ubuntu@sha256:68ee22004a9109b44973313b02ff7b1de250f1de0f5ecb628d73f579aaff33ac`).
Each Ubuntu package's license is in its `/usr/share/doc/<package>/copyright` file in the image. The image adds
Ubuntu's `python3` (PSF-2.0) and `python3-numpy` (BSD-3-Clause) and their dependencies, installed from
snapshot.ubuntu.com; `/opt/dgxer/packages.tsv` lists every package and version in it, with the sha256 of each package
file installed from the snapshot.

## Model checkpoints (not shipped)

dgxer contains no model material. You download a checkpoint from the Hugging Face Hub yourself, under the
checkpoint's own terms, and `tools/prepare-weights.sh` derives the prepared files from it on your machine. Those files
stay under the checkpoint's terms; do not redistribute them except as those terms allow. dgxer supports these
checkpoints:

| Checkpoint (Hugging Face Hub) | Revision | License, as its model card gives it |
|---|---|---|
| `nvidia/Qwen4-35B-A3B-NVFP4` (the Hub redirects the earlier name `nvidia/Qwen4-35B-NVFP4` to it) | `00b1f612ea8c24739c2fc38d010d92ce54349e22`, and the earlier `8e5a3e908c39c939720386f56dccabdcc4da79d1` | Apache-2.0 |
| `nvidia/Qwen4-35B-A3B-FP4-Local` | `fffdb878884da620f04712f9f7c787ef8c5cd546` | Apache-2.0 |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | `3c1a551a78413644741ed0057952b51e4d9df940`, and the earlier `b9ce18a6887e18c089fdea8509a33e63429a3300` | NVIDIA Open Model Agreement |
| `nvidia/Qwen3.8-Flash-Next-NVFP4`, Built on NVIDIA Cosmos | `fc694b54fb0174e0913e6adf86691ef85a4ead47` | NVIDIA Open Model License |

The model cards of both Qwen3.8 checkpoints also reference the Qwen Community License 1.0 of the base model
(`Qwen/Qwen3.8-Flash-Next`). Read the base model's terms as well as NVIDIA's before you use either checkpoint.

## License texts needed

Every license text in the tables above has to travel with an image you build:

- Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, Unicode-3.0 and Unicode-DFS-2016. The crates' own files
  and the Rust toolchain's texts supply them in `/opt/dgxer/licenses/`.
- PSF-2.0 and Ubuntu's package licenses, in `/usr/share/doc/`.
- BSL-1.0, Unlicense, the LLVM exception and LGPL-2.1-or-later are only alternatives in the crates' license
  choices. They are not elected, so their texts are not needed.
