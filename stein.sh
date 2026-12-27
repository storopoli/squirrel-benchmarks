#!/usr/bin/env bash
# Stein reweighting and thinning on the chains of a finished `./run.sh stan <work>`, and exact answers for two posteriors
# (heldout_exact.jl). Writes heldout_exact.tsv and the stein_* files of data/ to <work>/paper. An interrupted run continues where it stopped.
# usage: ./stein.sh [work] [workers]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=$(realpath "${1:-work}"); n=${2:-6}; est="$here/estimator"; out="$work/paper"; S="$work/stan"; index="$here/posteriors.tsv"
[ -f "$S/data/stan_by_posterior.tsv" ] && [ "$(wc -l <"$S/data/stan_by_posterior.tsv")" = "$(wc -l <"$here/data/stan_by_posterior.tsv")" ] ||
  { echo "$S/data has no complete run: start ./run.sh stan with all posteriors and 40 chains first" >&2; exit 1; }
pids=(); trap '[ ${#pids[@]} = 0 ] || kill "${pids[@]}" 2>/dev/null || true' EXIT
finish() { local bad=0 p; for p in "${pids[@]}"; do wait "$p" || bad=1; done; pids=(); [ $bad = 0 ] || { echo "a step failed" >&2; exit 1; }; }
mkdir -p "$out" "$S/stein"
julia --project="$here/turing" "$est/heldout_exact.jl" "$S" "$work/data" "$out/heldout_exact.tsv"

# Workers claim posteriors by creating <posterior>.lock directories.
for l in "$S"/stein/*.lock; do [ -d "$l" ] || continue; [ -f "${l%.lock}.jls" ] || rmdir "$l"; done
for i in $(seq "$n"); do julia -t1 "$est/stein_worker.jl" "$S/draws" "$S/dump" "$S/stein" "$index" 40 >"$S/stein/log.$i" 2>&1 & pids+=($!); done; finish
while IFS=$'\t' read -r l _; do [ -f "$S/stein/$l.jls" ] || { echo "no Stein results for $l, see $S/stein/log.*" >&2; exit 1; }; done <"$index"
awk -F'\t' '$3 != "new"' "$index" >"$S/stein/dev.tsv"; awk -F'\t' '$3 == "new"' "$index" >"$S/stein/new.tsv"
julia --project="$here/turing" "$est/stein_summary.jl" "$here/data/families.tsv" "$out" \
  dev "$S" "$work/data" "$S/stein" "$S/stein/dev.tsv" new "$S" "$work/data" "$S/stein" "$S/stein/new.tsv"
