#!/usr/bin/env python3
"""Collects the license files of every crates.io dependency linked into dgxer's shipped binaries (dgx-serve and
dgx-serve-cuda in the release image, dgx-weights in the prep image) into one directory, for the images'
/opt/dgxer/licenses/. tools/build-engine-image.sh runs it on every image build.

  tools/collect-licenses.py OUT_DIR

The dependency set is the closure, through Cargo.lock, of the [dependencies] and [build-dependencies] of the
workspace crates dgx-server, dgx-serving, dgx-loader and dgx-cli (dev-dependencies excluded). Cargo.lock does not record
which target or feature pulled a crate in, so the set can only be larger than what is linked, never smaller;
Windows-, WASI-, WASM-, Redox- and UEFI-only crates are left out. Each crate's LICENSE*, LICENCE*, COPYING*, NOTICE*,
AUTHORS* and COPYRIGHT* files are copied from the Cargo registry source ($CARGO_HOME/registry/src), plus the
license files of C sources a crate bundles (oniguruma in onig_sys), into OUT_DIR/<crate>-<version>/.
OUT_DIR/INDEX.tsv lists crate, version, declared license and the files copied. A crate the registry does not hold
was never downloaded, so Cargo did not build it for this target; it is listed as such. Exit 1 if a crate in the
registry has no license file, unless it is listed in NO_FILE_OK with the reason.
"""
import glob, os, re, shutil, sys, tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOTS = ["dgx-server", "dgx-serving", "dgx-loader", "dgx-cli"]
TARGET_ONLY = re.compile(r"^(windows|winapi|wasi|wasm|js-sys|web-sys|hermit|redox|r-efi)")
LICENSE_FILE = re.compile(r"(?i)^(licen[sc]e|copying|notice|authors|copyright)")
BUNDLED = {"onig_sys": ["oniguruma/COPYING", "oniguruma/AUTHORS"]}
# Crates whose registry source ships no license file; the declared license applies and its standard text is in
# OUT_DIR/../THIRD_PARTY_NOTICES.md's license list.
NO_FILE_OK = {}


def closure():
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
        for d in list(t.get("dependencies", {})) + list(t.get("build-dependencies", {})):
            spec = (t.get("dependencies", {}) | t.get("build-dependencies", {}))[d]
            real = spec.get("package", d) if isinstance(spec, dict) else d
            if real in members:
                member(real)
            else:
                # The lock entry of a workspace member lists the exact version it resolved.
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
    return sorted(k for k in seen if not TARGET_ONLY.match(k[0])), sorted(seen_m)


def main(out):
    cargo_home = os.environ.get("CARGO_HOME", os.path.expanduser("~/.cargo"))
    regs = glob.glob(os.path.join(cargo_home, "registry", "src", "*"))
    crates, members = closure()
    os.makedirs(out, exist_ok=True)
    rows, bad = [], []
    for name, ver in crates:
        src = next((os.path.join(r, f"{name}-{ver}") for r in regs if os.path.isdir(os.path.join(r, f"{name}-{ver}"))), None)
        if src is None:
            # Not downloaded: Cargo never needed it to build for this target (an unused optional or target dependency).
            rows.append((name, ver, "?", "(not in the registry: not built for this target)"))
            continue
        lic = tomllib.load(open(os.path.join(src, "Cargo.toml"), "rb"))["package"].get("license", "(license-file)")
        files = [f for f in sorted(os.listdir(src)) if LICENSE_FILE.match(f) and os.path.isfile(os.path.join(src, f))]
        files += [f for f in BUNDLED.get(name, []) if os.path.isfile(os.path.join(src, f))]
        dst = os.path.join(out, f"{name}-{ver}")
        os.makedirs(dst, exist_ok=True)
        for f in files:
            shutil.copy(os.path.join(src, f), os.path.join(dst, f.replace("/", "_")))
        if not files and name not in NO_FILE_OK:
            bad.append(f"{name} {ver}")
        rows.append((name, ver, lic, ", ".join(files) or NO_FILE_OK.get(name, "(none)")))
    with open(os.path.join(out, "INDEX.tsv"), "w") as f:
        f.write("# crate\tversion\tdeclared license\tfiles copied\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    print(f"collect-licenses: {len(rows)} crates for {', '.join(members)} -> {out}")
    if bad:
        print("collect-licenses: no license file for: " + "; ".join(bad), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
