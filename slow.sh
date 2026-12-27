#!/usr/bin/env bash
# Two posteriors that were too slow for the benchmark (heldout/PROTOCOL.md), with 40 chains each: heldout/slow.tsv. Writes
# <work>/slow/stan/data, and slow_*.tsv to <work>/paper.
# usage: CMDSTAN=... ./slow.sh [work] [workers]      (about 70 minutes with 4 workers)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=$(realpath "${1:-work}"); n=${2:-4}; S="$work/slow"; est="$here/estimator"; idx="$here/heldout/slow.tsv"; out="$work/paper"
mkdir -p "$S" "$out"; ls "$S"/models/*.stan >/dev/null 2>&1 || { python3 "$here/fetch.py" "$S" "$idx"; "$here/stan/build.sh" "$S" 2; }
FAMILIES="$here/heldout/slow_families.tsv" "$here/run.sh" stan "$S" "$n" 40 "$idx"
D="$S/stan/data"; x="$S/diagnostic"; rm -f "$x".*; pids=()
for i in 0 1; do julia -t1 "$est/diagnostic.jl" "$S/stan/draws" "$S/stan/dump" "$idx" "$x.$i" 40 "$i" 2 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || { echo "a step failed" >&2; exit 1; }; done
julia "$est/diagnostic_summary.jl" "$x" "$D/stan_by_posterior.tsv" "$out/slow_rules.tsv" "$S/rules_numbers.toml"
for f in all by_posterior check quantiles; do cp "$D/stan_$f.tsv" "$out/slow_$f.tsv"; done
echo "wrote $out/slow_*"
