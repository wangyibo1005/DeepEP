#!/usr/bin/env bash
# Copy the four merged Timer traces from one experiment in a single scp call.
set -euo pipefail
dest=root@10.83.40.120:/home/wyb00939310/
if [[ $# -gt 1 || ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: bash $0 [results/w8a8-ep8-XXXXXXXX]"
    echo "Default: latest EP8 overlap run. Destination: $dest"
    if [[ $# -gt 1 ]]; then exit 2; fi
    exit 0
fi

if [[ $# == 1 ]]; then
    out=$(cd "$1" && pwd -P)
else
    root=$(cd "$(dirname "$0")/../../.." && pwd -P)
    out=
    for run in "$root"/results/w8a8-ep8-*; do
        [[ -d "$run/baseline" ]] || continue
        if [[ -z $out || $run -nt $out ]]; then out=$run; fi
    done
    [[ -n $out ]] || { echo "No EP8 overlap run in $root/results" >&2; exit 1; }
fi

# Fail before connecting if this run is incomplete. Never mix different runs.
echo "Source: $out"
stage=$(mktemp -d "${TMPDIR:-/tmp}/ep8-traces-XXXXXXXX")
trap 'rm -f "$stage"/*.json; rmdir "$stage"' EXIT
files=()
for group in baseline overlap; do
    for phase in forward backward; do
        src="$out/$group/traces/all_rank_${phase}_trace.json"
        [[ -f $src && -s $src ]] || { echo "Missing or empty: $src" >&2; exit 1; }
        # Give the two groups distinct basenames without copying large files locally.
        file="$stage/${out##*/}_${group}_${phase}.json"
        ln -s "$src" "$file"
        files+=("$file")
    done
done
scp "${files[@]}" "$dest"
echo "Copied four traces to $dest"
