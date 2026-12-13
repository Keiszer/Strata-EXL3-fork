#!/bin/bash
set -e
source ~/strata-exl3-env.sh
v=$(dirname "$(realpath "$0")")
for trial in a b;do
 order="0 1"
 [[ $trial == b ]] && order="1 0"
 for kind in code database;do
 for on in $order; do
  label="$v/$kind-$on$trial"
  echo "$(date +%T) $label"
  STRATA_EXL3_TOKEN_DEVICE=$on flock ~/strata-bench.lock bash "$v/../follow.sh" "$kind" > "$label.log" 2>&1
  grep -E '^speculation |^decode |^prefill |follow.*differ' "$label.log"|cut -c1-140
 done
 done
done
