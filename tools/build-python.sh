#!/usr/bin/env bash
# Builds the Python that the release image carries for `dgxer prepare` (/opt/dgxer/python): a standalone CPython with
# only the parts the preparation scripts need, and NumPy built from its source without BLAS.
#
#   tools/build-python.sh OUT_DIR LICENSE_DIR
#
# OUT_DIR gets bin/python3 and lib/python3.12; LICENSE_DIR gets one directory of license texts per component and
# INDEX.tsv (component, version, declared license, elected license, files). Neither may exist, and OUT_DIR keeps no
# path of this machine.
#
# Every input is named in docker/python/inputs.tsv with its size, sha256 and URL. The files are downloaded once into
# CACHE (default ~/.cache/dgxer/image-inputs) and their hashes are checked on every run. NumPy is built without network,
# with this machine's C and C++ compiler (cc, c++), under the fixed path /mnt/dgxer-python in a mount namespace
# (bubblewrap), so the result names no path of this machine.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
die() { echo "build-python: $*" >&2; exit 1; }
[[ $# == 2 ]] || die "usage: tools/build-python.sh OUT_DIR LICENSE_DIR"
for d in "$1" "$2"; do [[ ! -e "$d" ]] || die "$d exists; name a new directory"; done
mkdir -p "$1" "$2"; OUT="$(cd "$1" && pwd)"; LIC="$(cd "$2" && pwd)"
CACHE="${CACHE:-$HOME/.cache/dgxer/image-inputs}"
INPUTS="$ROOT/docker/python/inputs.tsv"
for t in cc c++ bwrap curl; do command -v "$t" >/dev/null || die "$t is not installed (sudo apt install build-essential bubblewrap curl)"; done
W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT

# 1. The inputs, by hash.
bash "$ROOT/tools/fetch-inputs.sh" "$INPUTS" "$CACHE" python recipe numpy tool
field() { awk -F'\t' -v r="$1" -v f="$2" '$1 == r { print $f }' "$INPUTS"; }
mkdir "$W/python-full" "$W/recipe" "$W/src" "$W/wheels" "$W/tools"
tar xzf "$CACHE/$(field python 4)" -C "$W/python-full" --strip-components=1
tar xzf "$CACHE/$(field recipe 4)" -C "$W/recipe" --strip-components=1
tar xzf "$CACHE/$(field numpy 4)" -C "$W/src" --strip-components=1
while read -r f; do cp "$CACHE/$f" "$W/tools/"; done < <(field tool 4)

# 2. NumPy, from source: no BLAS and no LAPACK library (its own C code stands in; the scripts use whole numbers only).
cat > "$W/numpy.sh" <<'EOF'
set -euo pipefail
B=/mnt/dgxer-python; cd "$B"
export HOME="$B" SOURCE_DATE_EPOCH=1707182400 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 CC=cc CXX=c++
M="-ffile-prefix-map=$B=/build"; export CFLAGS="$M" CXXFLAGS="$M" LDFLAGS="-Wl,--build-id=none"
python-full/bin/python3.12 -m venv venv
venv/bin/pip install -q --no-index --no-deps tools/*.whl
export PATH="$B/venv/bin:$PATH"
cd src
pip wheel . -q --no-index --no-build-isolation --no-deps -w "$B/wheels" -Cbuilddir="$B/build" -Cinstall-args=--strip \
  -Csetup-args=-Dblas=none -Csetup-args=-Dlapack=none -Csetup-args=-Dallow-noblas=true -Csetup-args=-Dbuildtype=release \
  -Ccompile-args="-j${JOBS:-8}"
EOF
mkdir "$W/build"
bwrap --unshare-net --dev-bind / / --tmpfs /mnt --bind "$W" /mnt/dgxer-python bash /mnt/dgxer-python/numpy.sh > "$W/numpy.log" 2>&1 \
  || { tail -40 "$W/numpy.log" >&2; die "NumPy did not build"; }

# 3. CPython without the parts no preparation script imports: the modules that bring a further library (Berkeley DB,
# SQLite, Tcl/Tk and X11, ncurses, libedit, bzip2, liblzma, expat, mpdecimal, libuuid, libcrypt), the shared libpython
# (bin/python3.12 holds the interpreter), headers, pip, IDLE and the test packages.
P="$W/python-full"; L="$P/lib/python3.12"; D="$L/lib-dynload"
mkdir -p "$OUT/bin" "$OUT/lib"
for m in _bz2 _crypt _ctypes_test _curses _curses_panel _dbm _decimal _elementtree _lzma _sqlite3 _tkinter _uuid _xxtestfuzz \
  audioop nis ossaudiodev pyexpat readline spwd xxlimited xxlimited_35 xxsubtype; do rm -f "$D/$m".cpython-312-*.so; done
rm -f "$D"/_test*.so "$D/.empty"
rm -rf "$L"/{test,tests,idlelib,tkinter,turtledemo,turtle.py,ensurepip,venv,lib2to3,pydoc_data,site-packages,curses,dbm,sqlite3} \
  "$L"/config-3.12-* "$L"/ctypes/test "$L"/unittest/test "$L"/distutils/tests
find "$L" -name __pycache__ -type d -prune -exec rm -rf {} +
cp -p "$P/bin/python3.12" "$OUT/bin/"; ln -s python3.12 "$OUT/bin/python3"
cp -rp "$L" "$OUT/lib/"
mkdir "$OUT/lib/python3.12/site-packages"
"$P/bin/python3.12" -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$W"/wheels/numpy-*.whl "$OUT/lib/python3.12/site-packages"
find "$OUT/lib/python3.12/site-packages" -name tests -type d -prune -exec rm -rf {} +
rm -rf "$OUT/lib/python3.12/site-packages"/bin
# Meson writes a random name for the missing BLAS into numpy/__config__.py. A fixed one keeps two builds equal; RECORD,
# pip's list of the installed files, no longer fits and goes.
sed -i -E 's/"dep[0-9]{6,}"/"none"/' "$OUT/lib/python3.12/site-packages/numpy/__config__.py"
rm "$OUT"/lib/python3.12/site-packages/numpy-*.dist-info/RECORD

# 4. The license texts: CPython's and those of the libraries still linked into it (from the builder's own release), and
# every one in NumPy's source that covers compiled or installed code.
row() { printf '%s\t%s\t%s\t%s\t%s\n' "$@" >> "$LIC/INDEX.tsv"; }
src_version() { awk -F'\t' -v n="$1" '$1 == "source" && $2 == n { print $3 }' "$INPUTS"; }
add() { # component, version, license, file in the builder's release
  mkdir -p "$LIC/$1-$2"; cp "$W/recipe/$4" "$LIC/$1-$2/"; row "$1" "$2" "$3" "$3" "$4"; }
add cpython "$(src_version cpython)" "Python-2.0 AND CNRI-Python" LICENSE.cpython.txt
add openssl "$(src_version openssl)" Apache-2.0 LICENSE.openssl-3.txt
add libffi "$(src_version libffi)" MIT LICENSE.libffi.txt
add zlib "$(src_version zlib)" Zlib LICENSE.zlib.txt
N="numpy-$(field numpy 3)"; mkdir "$LIC/$N"; files=()
while read -r f; do cp "$W/src/$f" "$LIC/$N/${f//\//_}"; files+=("$f"); done \
  < <(cd "$W/src" && { ls LICENSE.txt LICENSES_bundled.txt; find numpy \( -iname 'LICENSE*' -o -iname 'COPYING*' \) -type f | grep -v x86-simd-sort | sort; })
printf -v list '%s, ' "${files[@]}"
row numpy "$(field numpy 3)" "BSD-3-Clause, with bundled parts" "BSD-3-Clause and the bundled parts' own licenses" "${list%, }"

# 5. Checks: every shared object needs only the C library, libm and libgcc_s; every module the scripts import loads; no
# path of this machine is in a file.
bad=0
while read -r f; do
  n="$(readelf -d "$f" 2>/dev/null | sed -nE 's/.*\(NEEDED\).*\[(.*)\]/\1/p' | grep -vxE 'lib(c|m|pthread|dl|util|rt)\.so\.[0-9]|libgcc_s\.so\.1|ld-linux-aarch64\.so\.1' | tr '\n' ' ' || true)"
  [[ -z "$n" ]] || { echo "build-python: $f needs $n" >&2; bad=1; }
done < <(find "$OUT" -type f \( -name '*.so' -o -name python3.12 \))
if grep -rlF -e "$W" -e "$HOME/" "$OUT" >&2; then echo "build-python: the files above name a path of this machine" >&2; bad=1; fi
"$OUT/bin/python3" -I -B - <<'EOF' || bad=1
import argparse, ast, base64, concurrent.futures, contextlib, ctypes, hashlib, io, json, multiprocessing, os, pathlib, random, shutil
import struct, subprocess, sys, tempfile, unittest, zlib
import numpy as np
assert sys.version_info[:3] == (3, 12, 16) and np.__version__ == "1.26.4", (sys.version, np.__version__)
a = np.frombuffer(bytes(range(256)), np.uint8).astype(np.uint32)
assert int(((a << 3) & 0xff).sum()) == sum((i << 3) & 255 for i in range(256))
for m in ("_dbm", "_tkinter", "_sqlite3", "readline", "_curses", "_bz2", "_lzma", "_decimal", "_crypt"):
    try:
        __import__(m)
    except ImportError:
        continue
    raise SystemExit(f"build-python: {m} is still there")
EOF
(( bad == 0 )) || die "the checks failed"
echo "python   $("$OUT/bin/python3" -I -B -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)') $(du -sm "$OUT" | cut -f1) MB"
