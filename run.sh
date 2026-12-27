#!/usr/bin/env bash
# Sample with Stan or Turing and analyse the draws. The results go to <work>/<kind>/data, or <work>/<kind>-<chains>/data
# if the number of chains is not 40, and never to the published data/. An interrupted run continues where it stopped.
# Exits with 1 if a posterior on the list could not be analysed, except for those that have no Turing port.
# FAMILIES names the file with the type of model of each posterior, if it is not data/families.tsv.
# usage: [FAMILIES=...] ./run.sh stan|turing [work] [workers] [chains] [index.tsv]
set -euo pipefail
usage() { echo "usage: ./run.sh stan|turing [work] [workers] [chains, at least 2] [index.tsv]" >&2; exit 1; }
here=$(cd "$(dirname "$0")" && pwd); kind=${1:-}; n=${3:-6}; chains=${4:-40}
[ "$kind" = stan ] || [ "$kind" = turing ] || usage
[[ $n =~ ^[1-9][0-9]*$ && $chains =~ ^[1-9][0-9]*$ ]] && [ "$chains" -ge 2 ] || usage
work=$(realpath "${2:-work}"); idx=$(realpath "${5:-$here/posteriors.tsv}")
out="$work/$kind"; [ "$chains" = 40 ] || out="$out-$chains"; est="$here/estimator"; mkdir -p "$out"/{draws,res,res8,dump,inv,data} "$work/refunc"
if command -v flock >/dev/null; then exec 9>"$out/running"; flock -n 9 || { echo "another run is using $out" >&2; exit 1; }; fi

stop_workers() { # a worker that does not react within 5 seconds is killed; results are only moved into place when complete
  local i; [ ${#pids[@]} != 0 ] && kill "${pids[@]}" 2>/dev/null || return 0
  for i in 1 2 3 4 5; do kill -0 "${pids[@]}" 2>/dev/null || return 0; sleep 1; done; kill -9 "${pids[@]}" 2>/dev/null
}
pids=(); trap 'stop_workers || true' EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
finish() { local bad=0 p; for p in "${pids[@]}"; do wait "$p" || bad=1; done; pids=(); [ $bad = 0 ] || { echo "a worker failed, see $out/log.*" >&2; exit 1; }; }
all() { local i; for i in $(seq "$n"); do "$@" >>"$out/log.$i" 2>&1 & pids+=($!); done; finish; }
failures() { grep -hE '^FAIL |: [0-9]+ of [0-9]+ chains$' "$out"/log.* | sort -u || true; }

# Workers claim jobs by creating <job>.lock directories. Remove the claims of jobs that a stopped run did not finish.
complete() { local c; for c in $(seq "$2" $(($2 + 9 < chains ? $2 + 9 : chains))); do [ -f "$out/draws/$1.$c.jls" ] || return 1; done; }
for l in "$out"/draws/*.lock; do [ -d "$l" ] || continue; j=$(basename "$l" .lock); b=${j##*.}; { [[ $b =~ ^[0-9]+$ ]] && complete "${j%.*}" "$b"; } || rmdir "$l"; done
rm -f "${out:?}"/log.*

if [ "$kind" = stan ]; then all julia -t1 "$here/stan/worker.jl" "$work/models" "$work/data" "$out/draws" "$chains" "$idx"
else all julia -t1 --project="$here/turing" "$here/turing/worker.jl" "$idx" "$work/data" "$out/draws" "$chains"; fi
echo "$(find "$out/draws/" -name '*.jls' | wc -l) chains"; failures

# Remove estimates that were not finished, or that an earlier run made from fewer chains than there are now.
for l in "$out"/res*/*.lock; do [ -d "$l" ] || continue; [ -f "${l%.lock}.tsv" ] || rmdir "$l"; done
for t in "$out"/res*/*.tsv; do
  [ -f "$t" ] || continue; j=$(basename "$t" .tsv); have=$(find "$out/draws/" -name "$j.*.jls" | wc -l)
  [ "$(head -n 1 "$t" | cut -f3)" = "$have" ] || { rm -f "$t"; rmdir "${t%.tsv}.lock"; }
done
all julia -t1 "$est/est_worker.jl" "$out/draws" "$out/res" 1000 10 "$idx" "$chains" "$out/dump"
[ "$kind" = turing ] || all julia -t1 "$est/est_worker.jl" "$out/draws" "$out/res8" 1000 10 "$idx" "$chains" - 8
analysed() { [ -f "$out/res/$1.tsv" ] && { [ "$kind" = turing ] || [ -f "$out/res8/$1.tsv" ]; }; }
lost=(); found=0
while IFS=$'\t' read -r name _ || [ -n "$name" ]; do
  if analysed "$name"; then found=1; elif ! grep -qxF "NOPORT $name" "$out"/log.*; then lost+=("$name"); rm -f "${out:?}/dump/$name.jls"; fi
done <"$idx"
[ $found = 1 ] || { failures; echo "nothing to analyse, see $out/log.*" >&2; exit 1; }

rm -f "${out:?}"/inv/inv.* "${out:?}"/data/"${kind:?}"_*
if ls "$work"/bridgestan/*.so >/dev/null 2>&1; then
  cut -f1,2 "$idx" >"$out/index.tsv"
  julia "$here/stan/gradcheck.jl" "$out/index.tsv" "$out/draws" "$work/data" "$work/bridgestan" >"$out/data/${kind}_gradient_check.txt"; tail -n 1 "$out/data/${kind}_gradient_check.txt"
  cp "$work"/data/*.json "$work/bridgestan/"; julia "$est/refdraws.jl" "$work/reference" "$work/bridgestan" "$out/index.tsv" "$work/refunc" >>"$work/refunc.log"
fi
for i in $(seq "$n"); do julia -t1 "$est/invert.jl" "$out/draws" "$out/dump" "$idx" "$out/inv/inv.$i" "$chains" $((i - 1)) "$n" >>"$out/log.$i" 2>&1 & pids+=($!); done; finish
julia "$est/check.jl" "$out/draws" "$out/dump" "$work/refunc" "$idx" "$out/data/${kind}_check.tsv" "$chains"
r8=-; [ "$kind" = turing ] || r8="$out/res8"
julia "$est/summary.jl" "$out/res" "$out/data/${kind}_check.tsv" "$idx" "$out/data" "$kind" "$chains" "$r8" "$out/inv" "${FAMILIES:-$here/data/families.tsv}"
echo "wrote $out/data/${kind}_*"
[ ${#lost[@]} = 0 ] || { failures; echo "INCOMPLETE, not analysed: ${lost[*]} (see $out/log.*)" >&2; exit 1; }
