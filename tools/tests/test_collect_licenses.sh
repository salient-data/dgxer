#!/usr/bin/env bash
# tools/collect-licenses.py: the real run passes and reconciles; each refusal exits 2 with its reason (no network,
# no build: cargo metadata --offline reads Cargo.lock and the local registry).
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
pass=0; fail=0
ok()  { pass=$((pass + 1)); echo "ok   $1"; }
bad() { fail=$((fail + 1)); echo "FAIL $1"; }

# 1. The real run: rc 0, 161 shipped of 166, all five exclusions named, the AND terms after an OR election kept.
out=$(python3 -I "$ROOT/tools/collect-licenses.py" "$T/real" 2>&1); rc=$?
[[ $rc == 0 ]] && ok "real run rc 0" || bad "real run rc $rc: $out"
grep -q '^shipped (aarch64-unknown-linux-gnu resolve graph): 161 crates$' "$T/real/RECONCILE.txt" && ok "161 shipped" || bad "shipped count: $(cat "$T/real/RECONCILE.txt")"
[[ $(grep -c '^excluded: ' "$T/real/RECONCILE.txt") == 5 ]] && ok "5 exclusions named" || bad "exclusions: $(grep excluded "$T/real/RECONCILE.txt")"
idx() { awk -F'\t' -v c="$1" '$1 == c {print $4}' "$T/real/INDEX.tsv"; }
[[ $(idx unicode-ident) == "MIT AND Unicode-3.0" ]] && ok "unicode-ident keeps AND Unicode-3.0" || bad "unicode-ident: $(idx unicode-ident)"
[[ $(idx regex-syntax) == "MIT AND Unicode-DFS-2016" ]] && ok "regex-syntax: nested Unicode tables" || bad "regex-syntax: $(idx regex-syntax)"
[[ $(idx onig_sys) == "MIT AND BSD-2-Clause" ]] && ok "onig_sys: bundled Oniguruma" || bad "onig_sys: $(idx onig_sys)"
[[ $(idx matchit) == "MIT AND BSD-3-Clause" ]] && ok "matchit: httprouter" || bad "matchit: $(idx matchit)"
[[ $(idx rust-std) == "MIT AND Unicode-3.0" && -f $(ls -d "$T"/real/rust-std-*)/COPYRIGHT-library.html ]] && ok "rust-std attribution" || bad "rust-std: $(idx rust-std)"
[[ -f $T/real/minijinja-3.0.1/src_vendor_self_cell_LICENSE ]] && ok "nested files copied" || bad "minijinja's nested LICENSE not copied"

# 2. Refusals, each with its reason; the module is loaded and one table changed per case.
refuse() { # name, expected stderr text, python statements run before main
  local name=$1 want=$2 pre=$3 got rc
  got=$(python3 -I - "$ROOT/tools/collect-licenses.py" "$T/$name" <<EOF 2>&1
import importlib.util, sys
spec = importlib.util.spec_from_file_location("cl", sys.argv[1]); cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)
$pre
sys.exit(cl.main(sys.argv[2]))
EOF
); rc=$?
  if [[ $rc == 2 && $got == *"$want"* ]]; then ok "$name"; else bad "$name: rc $rc, want 2 and '$want'; got: ${got: -300}"; fi
}
refuse no-registry    "no Cargo registry source"                     'import os; os.environ["CARGO_HOME"] = "/nonexistent-cargo-home"'
refuse unknown-id     "unknown license identifier(s) Zlib"           'cl.KNOWN.discard("Zlib")'
refuse unexplained    "EXCLUDED does not explain it"                 'cl.EXCLUDED.pop("wit-bindgen")'
refuse excluded-ship  "is in EXCLUDED but shipped"                   'cl.EXCLUDED["serde"] = "x"'
refuse bundled-miss   "the bundled library's oniguruma/NOPE"         'cl.BUNDLED["onig_sys"] = ["oniguruma/NOPE"]'
refuse nested-miss    "the nested src/NOPE is missing"               'cl.NESTED["regex-syntax"] = ("Unicode-DFS-2016", "src/NOPE: x")'
refuse no-text        "no text for the elected Unicode-DFS-2016"     'cl.TEXT_FILE["Unicode-DFS-2016"] = "nomatch"'
refuse toolchain      "not the pinned"                               'import subprocess; r = subprocess.run; subprocess.run = lambda a, **k: (type("R", (), {"stdout": "rustc 0.0.0 (x)", "returncode": 0, "stderr": ""})() if a[:2] == ["rustc", "-V"] else r(a, **k))'

# 3. The election rule.
got=$(python3 -I - "$ROOT/tools/collect-licenses.py" <<'EOF'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("cl", sys.argv[1]); cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)
for e in ["MIT/Apache-2.0", "(MIT OR Apache-2.0) AND Unicode-3.0", "Apache-2.0 OR BSL-1.0", "Zlib OR Apache-2.0 OR MIT",
          "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT", "MIT AND BSD-3-Clause", "Unlicense OR BSL-1.0"]:
    ids, why = cl.elect(cl.parse(e))
    print(" AND ".join(ids) if not why else "ERR")
EOF
)
want=$'MIT\nMIT AND Unicode-3.0\nApache-2.0\nMIT\nMIT\nMIT AND BSD-3-Clause\nERR'
[[ $got == "$want" ]] && ok "election rule (7 cases)" || bad "election: got $(echo $got)"

echo "$pass passed, $fail failed"
(( fail == 0 ))
