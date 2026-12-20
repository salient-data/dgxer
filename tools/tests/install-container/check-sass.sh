#!/bin/sh
# check-sass.sh BINARY [CUOBJDUMP]: PASS when the first fatbin embedded in BINARY holds sm_121a SASS, FAIL otherwise.
#
# dgxer embeds its kernels as raw fatbin bytes (include_bytes!), not as an ELF fatbin section, so cuobjdump cannot
# read the executable itself. This cuts the fatbin out at its magic (bytes 50 ed 55 ba), using the header's own size
# fields (u16 header size at +6, u64 body size at +8), and lists it with cuobjdump. Exit 0 on PASS, 1 on FAIL.
set -eu
f=${1:?usage: check-sass.sh BINARY [CUOBJDUMP]}
cuobjdump=${2:-/usr/local/cuda/bin/cuobjdump}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

fail() {
	echo "FAIL sm_121a SASS: $*"
	exit 1
}

off=$(LC_ALL=C grep -obUaP '\x50\xed\x55\xba' "$f" | head -1 | cut -d: -f1) || true
[ -n "$off" ] || fail "no fatbin magic in $f"
hdr=$(od -An -tu2 -j $((off + 6)) -N2 "$f" | tr -d ' ')
body=$(od -An -tu8 -j $((off + 8)) -N8 "$f" | tr -d ' ')
tail -c +$((off + 1)) "$f" | head -c $((hdr + body)) >"$tmp/k.fatbin"
"$cuobjdump" --list-elf "$tmp/k.fatbin" >"$tmp/list" 2>&1 || true
sed 's/^/  /' "$tmp/list"
grep -q 'sm_121a' "$tmp/list" || fail "the fatbin at offset $off ($((hdr + body)) bytes) has no sm_121a cubin"
echo "PASS sm_121a SASS: $((hdr + body)) byte fatbin at offset $off"
