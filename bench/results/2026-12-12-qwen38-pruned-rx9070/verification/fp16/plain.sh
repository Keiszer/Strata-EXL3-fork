#!/bin/bash
set -e
source ~/strata-exl3-env.sh
here=$(dirname "$(realpath "$0")")
unset TOKENS
if [[ $# == 0 ]]; then set -- 0a 1a 1b 0b 1c 0c 0d 1d; fi
for trial; do
    log="$here/plain-$trial.log"
    SPEC=0 MAX_NEW=256 STRATA_EXL3_Q8_FP16=${trial:0:1} flock ~/strata-bench.lock bash examples/qwen38-pruned-pinned.sh >"$log" 2>&1
    grep -E '^decode |^prefill ' "$log"
done
