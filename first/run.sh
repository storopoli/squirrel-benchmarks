#!/usr/bin/env bash
# The first benchmark, with our own NUTS: four chains of 10,000 draws per posterior, cut into 40 blocks of 1,000. Needs
# the BridgeStan libraries from stan/build.sh. Writes to <work>/first/data; compare with data/{main,hard,holdout,...}.tsv.
# An interrupted run continues where it stopped. Exits with 1 if anything on the list failed.
# usage: first/run.sh [work] [workers] [index.tsv]
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd); work=$(realpath "${1:-work}"); n=${2:-6}; idx=$(realpath "${3:-$here/posteriors.tsv}")
out="$work/first"; mkdir -p "$out"/{draws,data,index}; cp "$work"/data/*.json "$work/bridgestan/"
if command -v flock >/dev/null; then exec 9>"$out/running"; flock -n 9 || { echo "another run is using $out" >&2; exit 1; }; fi
stop_workers() { # a worker that does not react within 5 seconds is killed; results are only moved into place when complete
  local i; [ ${#pids[@]} != 0 ] && kill "${pids[@]}" 2>/dev/null || return 0
  for i in 1 2 3 4 5; do kill -0 "${pids[@]}" 2>/dev/null || return 0; sleep 1; done; kill -9 "${pids[@]}" 2>/dev/null
}
pids=(); trap 'stop_workers || true' EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
stop() { grep -h '^FAIL ' "$out"/log.* | sort -u >&2 || true; echo "$1, see $out/log.*" >&2; exit 1; }
all() { local i p; for i in $(seq "$n"); do "$@" >>"$out/log.$i" 2>&1 & pids+=($!); done; for p in "${pids[@]}"; do wait "$p" || stop "a worker failed"; done; pids=(); }

# Remove the claims of jobs that a stopped run did not finish.
for l in "$out"/draws/*.lock; do [ -d "$l" ] || continue; [ -f "${l%.lock}" ] || rmdir "$l"; done
for l in "$out"/res*/*.lock; do [ -d "$l" ] || continue; [ -f "${l%.lock}.tsv" ] || rmdir "$l"; done
rm -f "${out:?}"/log.*

awk -F'\t' '$3 != "new" { print $1 "\t" $2 }' "$idx" >"$out/index/all.tsv"; for g in main hard holdout; do awk -F'\t' -v g=$g '$3 == g { print $1 "\t" $2 }' "$idx" >"$out/index/$g.tsv"; done
all julia -t1 "$here/first/worker.jl" "$work/bridgestan" "$out/draws" 10000 "$out/index/all.tsv"
while IFS=$'\t' read -r name _ || [ -n "$name" ]; do for c in 1 2 3 4; do [ -f "$out/draws/$name.$c.jls" ] || stop "chain $c of $name is missing"; done; done <"$out/index/all.tsv"
estimates() { # <folder> <draws per block> <group>
  mkdir -p "$out/$1"; all julia -t1 "$here/estimator/est_worker.jl" "$out/draws" "$out/$1" "$2" 10 "$out/index/$3.tsv" 4
  while IFS=$'\t' read -r name _ || [ -n "$name" ]; do [ -f "$out/$1/$name.tsv" ] || stop "the estimates of $name are missing"; done <"$out/index/$3.tsv"
}
for g in main hard holdout; do estimates "res.$g" 1000 $g; julia "$here/first/ess.jl" "$out/draws" "$out/index/$g.tsv" >"$out/ess.$g.tsv"; done
estimates res200.main 200 main
python3 "$here/first/combine.py" "$out" "$out/data"
