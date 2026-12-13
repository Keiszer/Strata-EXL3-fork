#!/bin/bash
set -e
source ~/strata-exl3-env.sh
v=$(dirname "$(realpath "$0")")
export TOKENS=$(cat "$v/../kl/inputs/creative1.ids") SPEC=6 MAX_NEW=64
export ENGINE=${ENGINE:-$PWD/build-hip/strata} STRATA_EXL3_ENGINE="$v/wrapper.sh"
for label; do
 export STEM=$v/$label
 echo "$(date +%T) $label"
 flock ~/strata-bench.lock bash examples/qwen38-pruned-pinned.sh >"$STEM.log" 2>&1
 sed -n "s/^output  : //p" "$STEM.log" > "$STEM.ids"
 head -2 "$STEM.hash"
 grep -E '^speculation |^decode ' "$STEM.log"
done
