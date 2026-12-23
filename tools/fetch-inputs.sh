#!/usr/bin/env bash
# Downloads the files a list names into a cache directory and checks each one's sha256: the inputs of the release image
# and of its sources image.
#
#   tools/fetch-inputs.sh LIST CACHE [ROLE...]
#
# LIST is a table with tabs: docker/python/inputs.tsv (role, name, version, file, bytes, sha256, url; ROLE picks rows) or
# docker/ubuntu-sources.tsv (source, version, file, bytes, sha256, url). A file already in CACHE is not downloaded again,
# but its hash is checked. A file with another hash is an error and is not replaced.
set -euo pipefail
[[ $# -ge 2 ]] || { echo "usage: tools/fetch-inputs.sh LIST CACHE [ROLE...]" >&2; exit 2; }
LIST="$1" CACHE="$2"; shift 2; ROLES=" $* "
mkdir -p "$CACHE"
one() { # file, bytes, sha256, url
  local f="$CACHE/$1" t
  if [[ ! -e "$f" ]]; then
    t="$(mktemp "$CACHE/.part.XXXXXX")"
    curl -fsSL --retry 3 --max-time 900 -o "$t" "$4" || { rm -f "$t"; echo "fetch-inputs: no download of $4" >&2; return 1; }
    mv "$t" "$f"
  fi
  [[ "$(stat -Lc %s "$f")" == "$2" && "$(sha256sum "$f" | cut -c1-64)" == "$3" ]] || { echo "fetch-inputs: $f is not the pinned file ($3)" >&2; return 1; }
}
n=0 rc=0 pids=()
while IFS=$'\t' read -r -a r; do
  case "${#r[@]}" in
    7) [[ "$ROLES" == "  " || "$ROLES" == *" ${r[0]} "* ]] || continue; r=("${r[@]:1}");;
    6) ;;
    *) echo "fetch-inputs: $LIST: a row with ${#r[@]} fields" >&2; exit 2;;
  esac
  one "${r[2]}" "${r[3]}" "${r[4]}" "${r[5]}" & pids+=($!); n=$((n + 1))
  if (( ${#pids[@]} == 8 )); then for p in "${pids[@]}"; do wait "$p" || rc=1; done; pids=(); fi
done < <(grep -vE $'^(#|source\tversion\t)' "$LIST")
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
(( n > 0 )) || { echo "fetch-inputs: $LIST names no file for:$ROLES" >&2; exit 2; }
(( rc == 0 )) || exit 1
echo "inputs   $n files of $(basename "$LIST") in $CACHE, hashes checked"
