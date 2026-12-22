#!/bin/sh
# Installs python3 and python3-numpy from the Ubuntu archive at one snapshot.ubuntu.com moment, and proves it: the
# image's apt step (docker/dgxer.Dockerfile runs this script from a bind mount, so it is in no layer).
#
#   SNAPSHOT=YYYYMMDDTHHMMSSZ sh apt-snapshot.sh /path/to/ca-bundle
#
# Why not apt's own APT::Snapshot: apt 2.8 maps archive.ubuntu.com and security.ubuntu.com to snapshot.ubuntu.com, but
# not ports.ubuntu.com, which the arm64 base image's sources name; the option was then silently ignored (live
# packages under a snapshot label), and the install that followed found no lists at all (exit 100).
# snapshot.ubuntu.com serves no ubuntu-ports tree (401), but its ubuntu tree carries the arm64 indexes and pool, so
# the sources here name https://snapshot.ubuntu.com/ubuntu/<moment>/ for every suite.
#
# The CA bundle (argument 1) only lets apt verify snapshot.ubuntu.com's TLS certificate (it redirects http to
# https; the base image has no CA certificates). Integrity rests on the archive's signed InRelease files
# (Signed-By: the base image's ubuntu-archive-keyring.gpg) and the hashes they list. The bundle is never copied: the
# Dockerfile mounts it as a BuildKit secret for this step only.
#
# Writes /opt/dgxer/packages.tsv: line 1 names the snapshot URI; then one line per installed package: name, version,
# architecture, and the sha256 of the .deb as fetched ("base" for a package that came with the base image).
# Fails if any list file, or any URI in apt's logs, is outside the snapshot URI.
set -eu
CA="$1"
test -s "$CA"
# apt fetches as its unprivileged _apt user: a bundle only root can read fails every fetch (a 0400 build secret, for one).
[ $(( $(stat -L -c '0%a' "$CA") & 4 )) -ne 0 ] || { echo "apt-snapshot: $CA is not world-readable; apt fetches as _apt" >&2; exit 1; }
case "${SNAPSHOT:-}" in [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9]Z) ;; *) echo "apt-snapshot: SNAPSHOT '${SNAPSHOT:-}' is not YYYYMMDDTHHMMSSZ" >&2; exit 2;; esac
U="https://snapshot.ubuntu.com/ubuntu/$SNAPSHOT/"
SRC=/etc/apt/sources.list.d/ubuntu.sources
sed -i "s#^URIs:.*#URIs: $U#" "$SRC"
n=$(grep -c '^URIs:' "$SRC"); m=$(grep -c "^URIs: $U\$" "$SRC")
[ "$n" -gt 0 ] && [ "$n" = "$m" ] || { echo "apt-snapshot: $SRC has URIs other than $U" >&2; exit 1; }
[ ! -s /etc/apt/sources.list ] || ! grep -q '^deb' /etc/apt/sources.list || { echo "apt-snapshot: /etc/apt/sources.list names sources" >&2; exit 1; }
A="-o Acquire::https::CAInfo=$CA -o Acquire::Retries=3"
L=/tmp/apt-logs; mkdir -p "$L"
run() { name=$1; shift; if ! "$@" > "$L/$name.log" 2>&1; then cat "$L/$name.log" >&2; echo "apt-snapshot: $name failed" >&2; exit 1; fi; }
# shellcheck disable=SC2086
run update apt-get $A update
# The .debs are downloaded first and hashed, before the base image's docker-clean hook deletes them after the install.
# shellcheck disable=SC2086
run download apt-get $A install -y --no-install-recommends --download-only python3 python3-numpy
mkdir -p /opt/dgxer
( cd /var/cache/apt/archives && sha256sum ./*.deb | sed 's# \./# #' ) > /tmp/debs.sha256
# shellcheck disable=SC2086
run install apt-get $A install -y --no-install-recommends python3 python3-numpy
# The host gate: every list apt fetched, and every URI in its logs, is the snapshot's.
P="snapshot.ubuntu.com_ubuntu_${SNAPSHOT}_"
bad=$(ls /var/lib/apt/lists | grep -v -e '^lock$' -e '^partial$' -e '^auxfiles$' | grep -v "^$P" || true)
[ -z "$bad" ] || { echo "apt-snapshot: list files outside $U:" >&2; echo "$bad" >&2; exit 1; }
ls /var/lib/apt/lists | grep -q "^${P}dists_noble_InRelease" || { echo "apt-snapshot: no noble InRelease from $U" >&2; exit 1; }
bad=$(grep -ohE '(https?|ftp)://[^ ]+' "$L"/*.log | grep -v "^https://snapshot.ubuntu.com/ubuntu/${SNAPSHOT}/" | grep -v "^https://snapshot.ubuntu.com/ubuntu/${SNAPSHOT}\$" || true)
[ -z "$bad" ] || { echo "apt-snapshot: URIs outside $U in apt's logs:" >&2; echo "$bad" >&2; exit 1; }
gets=$(grep -chE '^(Get|Hit):' "$L/update.log" "$L/download.log" | awk '{ s += $1 } END { print s + 0 }')
[ "$gets" -gt 0 ] || { echo "apt-snapshot: apt logged no fetch at all" >&2; exit 1; }
# Readline goes: GPL-3.0, and nothing in the image uses it (python3 imports it only interactively).
dpkg --purge --force-depends libreadline8t64 readline-common
rm -f /usr/lib/python3.12/lib-dynload/readline.cpython-312-*.so
{ printf '# %s\n' "$U"
  dpkg-query -W -f '${Package}\t${Version}\t${Architecture}\n' | while IFS="$(printf '\t')" read -r p v a; do
    f="$(printf '%s_%s_%s.deb' "$p" "$(printf '%s' "$v" | sed 's/:/%3a/')" "$a")"
    s="$(awk -v f="$f" '$2 == f { print $1 }' /tmp/debs.sha256)"
    printf '%s\t%s\t%s\t%s\n' "$p" "$v" "$a" "${s:-base}"
  done; } > /opt/dgxer/packages.tsv
# Every downloaded .deb but readline's is an installed package's (none is left unrecorded), python3 and NumPy are in,
# readline is out.
nd=$(grep -cvE ' (libreadline8t64|readline-common)_' /tmp/debs.sha256 || true); nr=$(awk -F '\t' 'NR > 1 && $4 != "base"' /opt/dgxer/packages.tsv | wc -l)
[ "$nd" -gt 0 ] && [ "$nd" = "$nr" ] || { echo "apt-snapshot: $nd .debs downloaded, $nr recorded in packages.tsv" >&2; exit 1; }
grep -qE '^python3	' /opt/dgxer/packages.tsv || { echo "apt-snapshot: python3 is not installed" >&2; exit 1; }
grep -qE '^python3-numpy	' /opt/dgxer/packages.tsv || { echo "apt-snapshot: python3-numpy is not installed" >&2; exit 1; }
if grep -qE '^(libreadline8t64|readline-common)	' /opt/dgxer/packages.tsv; then echo "apt-snapshot: readline is still installed" >&2; exit 1; fi
if python3 -I -c 'import readline' 2>/dev/null; then echo "apt-snapshot: python3 still imports readline" >&2; exit 1; fi
rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*.deb /tmp/debs.sha256 "$L"
echo "apt-snapshot: $nd packages from $U ($gets fetches, all from the snapshot)"
