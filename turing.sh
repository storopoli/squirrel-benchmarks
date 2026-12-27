#!/usr/bin/env bash
# Turing against Stan, known answers with Turing, and rules for when to correct a chain, from finished runs of both. Adds the turing_* files of data/ and
# compare_numbers.toml to <work>/paper.
# usage: ./turing.sh [work] [workers]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=$(realpath "${1:-work}"); n=${2:-4}; out="$work/paper"; est="$here/estimator"; T="$work/turing"
f="$T/data/turing_by_posterior.tsv"; [ -f "$f" ] && [ "$(wc -l <"$f")" = "$(wc -l <"$here/data/turing_by_posterior.tsv")" ] ||
  { echo "$T/data has no complete run: start ./run.sh turing with all posteriors and 40 chains first" >&2; exit 1; }
mkdir -p "$out"; cp "$T"/data/* "$here/data/turing_port_check.txt" "$out/"
julia --project="$here/turing" "$est/exact.jl" "$T/dump" "$T/inv" "$work/data" "$here/posteriors.tsv" "$out/turing_exact.tsv" "$out/turing_exact_numbers.toml"
julia --project="$here/turing" "$est/compare.jl" "$work/stan/data/stan_by_posterior.tsv" "$out/turing_by_posterior.tsv" "$work/data" "$T/dump" "$work/stan/dump" "$T/draws" "$out/compare_numbers.toml"
x="$work/turing.parts"; mkdir -p "$x"; rm -f "${x:?}"/*; pids=()
for i in $(seq "$n"); do julia -t1 "$est/diagnostic.jl" "$T/draws" "$T/dump" "$here/posteriors.tsv" "$x/diagnostic.$i" 40 $((i - 1)) "$n" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || { echo "a step failed" >&2; exit 1; }; done
julia "$est/diagnostic_summary.jl" "$x/diagnostic" "$out/turing_by_posterior.tsv" "$out/turing_rules.tsv" "$out/turing_rules_numbers.toml"
echo "wrote $out/turing_*"
