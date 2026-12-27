#!/usr/bin/env bash
# The remaining files in data/, from a finished Stan run with all posteriors and 40 chains: known answers, bias of the fit, parts of
# the method switched off, finer grid, short runs, other parameters and levels, effects of the groups in non-centred
# models, a normal approximation, error bars of the end points, rules for when to correct, growing data, timing, and the figures. Writes to <work>/paper, together with the
# results of the run, so that `diff -r data <work>/paper` compares everything.
# usage: ./paper.sh [work] [workers]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=$(realpath "${1:-work}"); n=${2:-4}; out="$work/paper"; x="$work/paper.parts"; est="$here/estimator"; idx="$here/posteriors.tsv"; S="$work/stan"
f="$S/data/stan_by_posterior.tsv"; [ -f "$f" ] && [ "$(wc -l <"$f")" = "$(wc -l <"$here/data/stan_by_posterior.tsv")" ] ||     # as many posteriors as in the published results
  { echo "$S/data has no complete run: start ./run.sh stan with all posteriors and 40 chains first" >&2; exit 1; }
mkdir -p "$out" "$x"; rm -f "${x:?}"/* "${out:?}"/*; cp "$S"/data/* "$out/"
# Inputs from data/ that are not recomputed here: the first benchmark, the types of model and the trial chains.
cp "$here"/data/{main,hard,holdout,main_200draws,by_posterior,families,heldout_families,heldout_pilot}.tsv "$out/"
jl() { julia -t1 "$@"; }; finish() { local bad=0 p; for p in "${pids[@]}"; do wait "$p" || bad=1; done; pids=(); [ $bad = 0 ] || { echo "a step failed" >&2; exit 1; }; }; pids=()
jl "$est/figdata.jl" "$S/inv" "$out/stan_by_posterior.tsv" "$out/fig_typical.tsv" "$out/fig_hard.tsv"
jl --project="$here/turing" "$est/exact.jl" "$S/dump" "$S/inv" "$work/data" "$idx" "$out/stan_exact.tsv" "$out/stan_exact_numbers.toml"
parts() { local i; for i in $(seq "$n"); do jl "$est/$1.jl" "$S/draws" "$S/dump" "$2" "$x/$1.$i" 40 $((i - 1)) "$n" & pids+=($!); done; finish; }
parts bias "$out/stan_by_posterior.tsv"; parts ablation "$out/stan_by_posterior.tsv"; parts grid "$out/stan_exact.tsv"; jl "$est/extra.jl" "$x" "$out"
parts draws "$out/stan_by_posterior.tsv"; { printf 'posterior\tcoordinate\tlevel\tdraws\tplain_sd\tcorrected_sd\trule_sd\n'; LC_ALL=C sort -k1,1 -k2,2n -k3,3 -k4,4n "$x"/draws.*; } >"$out/stan_draws.tsv"
parts targets "$out/stan_by_posterior.tsv"; { printf 'kind\tposterior\tcoordinate\tlevel\tvar_plain\tvar_corrected\tgain\n'; LC_ALL=C sort -k1,1 -k2,2 -k3,3n -k4,4 "$x"/targets.*; } >"$out/stan_targets.tsv"
parts quantile_error "$out/stan_by_posterior.tsv"; { printf 'posterior\tgroup\tcoordinate\tlevel\tratio_plain\tratio_corrected\tmissed_plain\tmissed_corrected\tmissed_four\n'; LC_ALL=C sort -k1,1 -k3,3n -k4,4 "$x"/quantile_error.*; } >"$out/stan_end_errors.tsv"
jl "$est/effects.jl" "$S/draws" "$out/stan_effects.tsv" 40 & pids+=($!); jl --project="$here/turing" "$est/normal.jl" "$S/dump" "$out/stan_by_posterior.tsv" "$out/stan_normal.tsv" & pids+=($!); finish
parts diagnostic "$idx"; jl "$est/diagnostic_summary.jl" "$x/diagnostic" "$out/stan_by_posterior.tsv" "$out/stan_rules.tsv" "$out/stan_rules_numbers.toml"
G="$work/scaling"; mkdir -p "$G"/{data,draws}; jl "$est/scaling.jl" data "$G/data" "$G/index.tsv"
for l in "$G"/draws/*.lock; do [ -d "$l" ] && rmdir "$l"; done                     # sample again, which gives the same chains
for i in $(seq "$n"); do jl "$here/stan/worker.jl" "$work/models" "$G/data" "$G/draws" 40 "$G/index.tsv" & pids+=($!); done; finish
jl "$est/scaling.jl" "$G/draws" "$G/index.tsv" "$out/scaling.tsv" 40
jl --project="$here/turing" "$est/limits.jl" "$work/data" "$out/limits.tsv"
jl "$est/illustration.jl" "$S/draws" "$S/dump" "$out"
{ echo "cpu = \"$(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo | head -n 1)\""; echo "ghz = \"$(awk '/^cpu MHz/ { printf "%.1f", $4 / 1000; exit }' /proc/cpuinfo)\""
  echo "gcc = \"$(g++ -dumpfullversion)\""; julia -e 'println("julia = \"", VERSION, "\"")'; } >"$out/machine.toml"
jl "$est/interval_time.jl" "$S/draws" "$out/stan_by_posterior.tsv" "$out/interval_time.toml"     # alone, because it measures time
echo "wrote $out"
