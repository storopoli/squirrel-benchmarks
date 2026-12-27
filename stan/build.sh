#!/usr/bin/env bash
# Compile every Stan program in <work>/models with CmdStan and, if BRIDGESTAN is set, with BridgeStan (used only to
# check gradients and to convert the reference draws).
# The Stan programs are compiled with all of CmdStan's documented optimizations, for the processor of this computer: STAN_CPP_OPTIMS (more
# compiler flags and link-time optimization), no range checks, stanc's --O1, and -march=native. Another processor or compiler gives other
# instructions and so other rounding errors and other chains. The options also hold for CmdStan itself, so use a copy of CmdStan
# that has not been built with other options, or run `make clean-all` in it first. BridgeStan keeps its own options.
# usage: CMDSTAN=/path/to/cmdstan-2.40.0 [BRIDGESTAN=/path/to/bridgestan-2.9.0] stan/build.sh [work] [jobs]
set -euo pipefail
stop() { echo "$1" >&2; exit 1; }
work=$(realpath "${1:-work}"); jobs=${2:-4}
[[ $work != *[[:space:]]* ]] || stop "make cannot build in a path with spaces: $work"
[ -f "${CMDSTAN:-}/makefile" ] || stop "set CMDSTAN to the folder of CmdStan 2.40.0"
[ -z "${BRIDGESTAN:-}" ] || [ -f "$BRIDGESTAN/Makefile" ] || stop "BRIDGESTAN is not the folder of BridgeStan 2.9.0"
cp -n "$(dirname "$0")/logistic.stan" "$work/models/" 2>/dev/null || true                 # for the table of growing data, see paper.sh
ls "$work"/models/*.stan >/dev/null 2>&1 || stop "no Stan programs in $work/models, run fetch.py first"
mkdir -p "$work/bridgestan"; trap 'echo "the build failed, see $work/build.log" >&2' ERR
options=(STAN_CPP_OPTIMS=true STAN_NO_RANGE_CHECKS=true STANCFLAGS=--O1 "CXXFLAGS=-march=native -mtune=native")
make -C "$CMDSTAN" "${options[@]}" -j"$jobs" build >"$work/build.log" 2>&1
models=$(basename -s .stan "$work"/models/*.stan)
for m in $models; do echo "$work/models/$m"; done | xargs make -C "$CMDSTAN" "${options[@]}" -j"$jobs" >>"$work/build.log" 2>&1
if [ -n "${BRIDGESTAN:-}" ]; then
  cp "$work"/models/*.stan "$work/bridgestan/"
  for m in $models; do echo "$work/bridgestan/${m}_model.so"; done | xargs make -C "$BRIDGESTAN" -j"$jobs" >>"$work/build.log" 2>&1
fi
echo "built $(echo "$models" | wc -w) models"
