#!/usr/bin/env python3
"""Collects the license files of every crates.io dependency linked into dgxer's executables (dgx-serve-cuda,
dgx-serve, dgx-weights and dgxer), and the Rust standard library's attribution, into one directory: the license
bundle of an image built with tools/build-image.sh (/opt/dgxer/licenses/), which runs it on every image build.

  tools/collect-licenses.py OUT_DIR

THE SHIPPED SET is the closure, in `cargo metadata --filter-platform aarch64-unknown-linux-gnu` (the resolve graph
for this target and the enabled features), of the normal and build dependencies of the workspace crates dgx-server,
dgx-serving, dgx-loader and dgx-cli. Feature unification is workspace-wide there, so the set can only be larger than
what is linked, never smaller. RECONCILIATION: the closure of the same crates through Cargo.lock alone (every target,
every optional dependency) is compared with it; each crate in Cargo.lock's closure and not shipped must be named in
EXCLUDED with the reason, and every reason is written to OUT_DIR/RECONCILE.txt. An unexplained difference is an error.

For each shipped crate, every LICENSE*, LICENCE*, COPYING*, NOTICE*, AUTHORS* and COPYRIGHT* file in its registry
source, at any depth outside tests/, benches/, examples/ and fuzz/ (nested: oniguruma in onig_sys, regex-syntax's
Unicode tables, minijinja's vendored self_cell), is copied into OUT_DIR/<crate>-<version>/. The declared license is
parsed as an SPDX expression. Salient Data elects MIT in each OR choice, or Apache-2.0 where MIT is not offered; every
AND term is kept, and NESTED adds the terms of nested material the declaration does not state. The elected
expression goes in OUT_DIR/INDEX.tsv. The Rust standard library: the pinned toolchain's COPYRIGHT-library.html and
its license texts are copied into OUT_DIR/rust-std-<version>/.

Exit 2, with every reason on stderr, if: the registry directory is missing; a shipped crate is not in the registry;
a license identifier is not in KNOWN; an OR choice offers neither MIT nor Apache-2.0; an elected license's text is
not in the crate's files or the toolchain's texts; a crate has no license file; a crate in Cargo.lock's closure is
neither shipped nor in EXCLUDED; a bundled C library's license file is missing; or the toolchain is not the pinned
one or lacks its attribution file.
"""
import glob, json, os, re, shutil, subprocess, sys, tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOTS = ["dgx-server", "dgx-serving", "dgx-loader", "dgx-cli"]
TARGET = "aarch64-unknown-linux-gnu"
LICENSE_FILE = re.compile(r"(?i)^(licen[sc]e|copying|notice|authors|copyright)")
SKIP_DIRS = {"tests", "benches", "examples", "fuzz", "target", ".github", ".git"}
# C libraries a crate compiles in; their license files must be present.
BUNDLED = {"onig_sys": ["oniguruma/COPYING"]}
# Nested material whose terms the crate's declared license does not state: added as AND terms.
NESTED = {
    "onig_sys": ("BSD-2-Clause", "oniguruma/COPYING: the bundled Oniguruma C library"),
    "regex-syntax": ("Unicode-DFS-2016", "src/unicode_tables/LICENSE-UNICODE: the Unicode data tables"),
    "minijinja": ("Apache-2.0", "src/vendor/self_cell/LICENSE: the vendored self_cell"),
}
# Crates in Cargo.lock's closure that the target build does not compile.
EXCLUDED = {
    "bumpalo": "WebAssembly only (a dependency of wasm-bindgen's macros); not in the aarch64-unknown-linux-gnu resolve graph",
    "encode_unicode": "Windows only (a dependency of console); not in the aarch64-unknown-linux-gnu resolve graph",
    "web-time": "WebAssembly only (a dependency of indicatif); not in the aarch64-unknown-linux-gnu resolve graph",
    "wit-bindgen": "WebAssembly only (a dependency of wasi crates); not in the aarch64-unknown-linux-gnu resolve graph",
    "zerocopy-derive": "zerocopy's derive feature is not enabled; not in the aarch64-unknown-linux-gnu resolve graph",
}
# Lock-closure crates for other targets, left out by name.
TARGET_ONLY = re.compile(r"^(windows|winapi|wasi|wasm|js-sys|web-sys|hermit|redox|r-efi)")
KNOWN = {"MIT", "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib",
         "Unlicense", "BSL-1.0", "Unicode-3.0", "Unicode-DFS-2016"}
# File-name patterns that hold an identifier's text in a crate's own files.
TEXT_FILE = {"MIT": r"mit", "Apache-2.0": r"apache", "BSD-2-Clause": r"bsd|httprouter", "BSD-3-Clause": r"bsd|httprouter",
             "ISC": r"isc", "Zlib": r"zlib", "Unicode-3.0": r"unicode", "Unicode-DFS-2016": r"unicode"}
# The toolchain's texts (share/doc/rust/licenses/<id>.txt) stand in where a crate ships no file of its own.


def norm(expr):
    """Cargo's legacy separators ('/') as OR."""
    return re.sub(r"\s*/\s*", " OR ", expr.strip())


def parse(expr):
    """SPDX expression -> list of AND terms, each a list of OR alternatives (one level of parentheses)."""
    expr = norm(expr)
    terms, depth, cur = [], 0, ""
    for tok in re.split(r"(\(|\)|\s+AND\s+)", expr):
        if tok is None or tok == "":
            continue
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
        elif re.fullmatch(r"\s+AND\s+", tok) and depth == 0:
            terms.append(cur)
            cur = ""
            continue
        cur += tok
    terms.append(cur)
    out = []
    for t in terms:
        t = t.strip().strip("()").strip()
        out.append([a.strip() for a in re.split(r"\s+OR\s+", t)])
    return out


def elect(terms):
    """MIT in each OR choice, else Apache-2.0; every AND term kept. Returns (ids, error or None)."""
    ids = []
    for alts in terms:
        if len(alts) == 1:
            ids.append(alts[0])
        elif "MIT" in alts:
            ids.append("MIT")
        elif "Apache-2.0" in alts:
            ids.append("Apache-2.0")
        else:
            return ids, f"no MIT or Apache-2.0 among {' OR '.join(alts)}"
    return list(dict.fromkeys(ids)), None


def lock_closure():
    """Every crate reachable through Cargo.lock from ROOTS' normal and build dependencies, any target."""
    lock = tomllib.load(open(os.path.join(ROOT, "Cargo.lock"), "rb"))
    pk = {}
    for p in lock["package"]:
        pk.setdefault(p["name"], []).append(p)
    members = {}
    for f in glob.glob(os.path.join(ROOT, "crates", "*", "Cargo.toml")):
        t = tomllib.load(open(f, "rb"))
        members[t["package"]["name"]] = t
    seen_m, seen, stack = set(), {}, []

    def lookup(name, version=None):
        c = pk[name]
        if version:
            c = [x for x in c if x["version"] == version]
        return c[0] if len(c) == 1 or version else max(c, key=lambda x: [int(v) if v.isdigit() else 0 for v in re.split(r"[.+-]", x["version"])])

    def member(n):
        if n in seen_m:
            return
        seen_m.add(n)
        t = members[n]
        deps = t.get("dependencies", {}) | t.get("build-dependencies", {})
        for d, spec in deps.items():
            real = spec.get("package", d) if isinstance(spec, dict) else d
            if real in members:
                member(real)
            else:
                mine = next(p for p in pk[n] if p.get("source") is None)
                ver = next((e.split(" ")[1] for e in mine.get("dependencies", []) if e.split(" ")[0] == real and " " in e), None)
                stack.append(lookup(real, ver))

    for r in ROOTS:
        member(r)
    while stack:
        p = stack.pop()
        k = (p["name"], p["version"])
        if k in seen:
            continue
        seen[k] = p
        for e in p.get("dependencies", []):
            parts = e.split(" ")
            q = lookup(parts[0], parts[1] if len(parts) > 1 else None)
            if q.get("source") is None:
                member(q["name"])
            else:
                stack.append(q)
    return {k for k in seen if not TARGET_ONLY.match(k[0])}


def shipped_closure():
    """{(name, version): manifest dir} from cargo metadata's resolve graph for TARGET."""
    r = subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked", "--offline", "--filter-platform", TARGET],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"collect-licenses: cargo metadata failed (rc {r.returncode}): {r.stderr.strip()[-400:]}")
    m = json.loads(r.stdout)
    pk = {p["id"]: p for p in m["packages"]}
    nodes = {n["id"]: n for n in m["resolve"]["nodes"]}
    roots = [i for i, p in pk.items() if p["name"] in ROOTS and p["source"] is None]
    if len(roots) != len(ROOTS):
        raise SystemExit(f"collect-licenses: cargo metadata names {len(roots)} of the {len(ROOTS)} root crates")
    seen, st = set(), list(roots)
    while st:
        i = st.pop()
        if i in seen:
            continue
        seen.add(i)
        for d in nodes[i]["deps"]:
            if any(k["kind"] in (None, "build") for k in d["dep_kinds"]):
                st.append(d["pkg"])
    return {(pk[i]["name"], pk[i]["version"]): pk[i] for i in seen if pk[i]["source"]}


def license_files(src):
    out = []
    for r, ds, fs in os.walk(src):
        ds[:] = sorted(d for d in ds if d not in SKIP_DIRS)
        for f in sorted(fs):
            if LICENSE_FILE.match(f):
                out.append(os.path.relpath(os.path.join(r, f), src))
    return out


def rust_std(out, errs):
    """The pinned toolchain's attribution for the standard library linked into every executable."""
    want = tomllib.load(open(os.path.join(ROOT, "rust-toolchain.toml"), "rb"))["toolchain"]["channel"]
    v = subprocess.run(["rustc", "-V"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    sysroot = subprocess.run(["rustc", "--print", "sysroot"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if len(v) < 2 or v[1] != want:
        errs.append(f"rustc is {' '.join(v) or 'missing'}, not the pinned {want} (rust-toolchain.toml)")
        return None, {}
    doc = os.path.join(sysroot, "share", "doc", "rust")
    attr = os.path.join(doc, "COPYRIGHT-library.html")
    if not os.path.isfile(attr):
        errs.append(f"the toolchain has no {attr}")
        return None, {}
    dst = os.path.join(out, f"rust-std-{want}")
    os.makedirs(dst, exist_ok=True)
    shutil.copy(attr, dst)
    texts = {}
    for f in sorted(glob.glob(os.path.join(doc, "licenses", "*.txt"))):
        shutil.copy(f, dst)
        texts[os.path.basename(f)[:-4]] = f"rust-std-{want}/{os.path.basename(f)}"
    # In-tree terms of the standard library (COPYRIGHT-library.html): Apache-2.0 OR MIT, and Unicode-3.0 for core's
    # Unicode data; its out-of-tree crates are listed, with their notices, in the copied file.
    return ("rust-std", want, "Apache-2.0 OR MIT; core/src/unicode/unicode_data.rs Unicode-3.0", "MIT AND Unicode-3.0",
            "COPYRIGHT-library.html, licenses/*.txt"), texts


def main(out):
    errs = []
    cargo_home = os.environ.get("CARGO_HOME", os.path.expanduser("~/.cargo"))
    regs = glob.glob(os.path.join(cargo_home, "registry", "src", "*"))
    if not regs:
        print(f"collect-licenses: no Cargo registry source under {cargo_home}/registry/src (fetch the crates first)", file=sys.stderr)
        return 2
    shipped = shipped_closure()
    locked = lock_closure()
    os.makedirs(out, exist_ok=True)
    std_row, std_texts = rust_std(out, errs)

    rec = [f"Cargo.lock closure of {', '.join(ROOTS)} (other-target crates left out by name): {len(locked)} crates",
           f"shipped ({TARGET} resolve graph): {len(shipped)} crates"]
    for name, ver in sorted(locked - set(shipped)):
        if name in EXCLUDED:
            rec.append(f"excluded: {name} {ver}: {EXCLUDED[name]}")
        else:
            errs.append(f"{name} {ver} is in Cargo.lock's closure but not shipped, and EXCLUDED does not explain it")
    for name, ver in sorted(set(shipped) - locked):
        errs.append(f"{name} {ver} is shipped but not in Cargo.lock's closure")
    for name in EXCLUDED:
        if any(n == name for n, _ in shipped):
            errs.append(f"{name} is in EXCLUDED but shipped")

    rows = []
    for (name, ver) in sorted(shipped):
        src = next((os.path.join(r, f"{name}-{ver}") for r in regs if os.path.isdir(os.path.join(r, f"{name}-{ver}"))), None)
        if src is None:
            errs.append(f"{name} {ver} is shipped but not in the registry")
            continue
        declared = shipped[(name, ver)].get("license") or ""
        if not declared:
            errs.append(f"{name} {ver} declares no SPDX license (license-file only)")
            continue
        terms = parse(declared)
        bad = sorted({a for alts in terms for a in alts if a not in KNOWN})
        if bad:
            errs.append(f"{name} {ver}: unknown license identifier(s) {', '.join(bad)} in '{declared}'")
            continue
        ids, why = elect(terms)
        if why:
            errs.append(f"{name} {ver}: {why}")
            continue
        if name in NESTED:
            ids = list(dict.fromkeys(ids + [NESTED[name][0]]))
        files = license_files(src)
        for f in BUNDLED.get(name, []):
            if f not in files:
                errs.append(f"{name} {ver}: the bundled library's {f} is missing")
        if name in NESTED and NESTED[name][1].split(":")[0] not in files:
            errs.append(f"{name} {ver}: the nested {NESTED[name][1].split(':')[0]} is missing")
        if not files:
            errs.append(f"{name} {ver}: no license file")
            continue
        dst = os.path.join(out, f"{name}-{ver}")
        os.makedirs(dst, exist_ok=True)
        for f in files:
            shutil.copy(os.path.join(src, f), os.path.join(dst, f.replace("/", "_")))
        lic_files = [f for f in files if re.match(r"(?i)^(licen[sc]e|copying)", os.path.basename(f))]
        for i in ids:
            pat = TEXT_FILE.get(i.split(" WITH ")[0])
            own = [f for f in lic_files if pat and re.search(pat, f, re.I)]
            if own or (len(ids) == 1 and len(lic_files) == 1) or i in std_texts:
                continue
            errs.append(f"{name} {ver}: no text for the elected {i} (files: {', '.join(lic_files) or 'none'})")
        rows.append((name, ver, declared, " AND ".join(ids), ", ".join(files)))

    with open(os.path.join(out, "INDEX.tsv"), "w") as f:
        f.write("# crate\tversion\tdeclared license\telected license (AND terms kept)\tfiles copied\n")
        for r in rows + ([std_row] if std_row else []):
            f.write("\t".join(r) + "\n")
    with open(os.path.join(out, "RECONCILE.txt"), "w") as f:
        f.write("\n".join(rec) + "\n")
    print(f"collect-licenses: {len(rows)} crates shipped of {len(locked)} in Cargo.lock's closure "
          f"({len(locked) - len(shipped)} excluded, each named in RECONCILE.txt), plus the Rust standard library -> {out}")
    if errs:
        for e in errs:
            print(f"collect-licenses: ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
