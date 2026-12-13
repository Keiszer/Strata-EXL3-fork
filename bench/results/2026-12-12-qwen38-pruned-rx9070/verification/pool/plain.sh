#!/bin/bash
set -e
source ~/strata-exl3-env.sh
here=$(dirname "$(realpath "$0")")
unset TOKENS STRATA_EXL3_Q8_FP16 STRATA_EXL3_EARLY_DMA
for label; do
    export STEM="$here/$label"
    export STRATA_EXL3_POOL_TRACE="$STEM.layers.csv"
    echo "$(date +%T) $label"
    SPEC=0 MAX_NEW=256 STRATA_EXL3_TOKEN_DEVICE=1 flock ~/strata-bench.lock python3 "$here/watch.py" bash examples/qwen38-pruned-pinned.sh >"$STEM.log" 2>&1
    grep '^decode ' "$STEM.log"
    diff <(grep '^output  :' "$STEM.log") "$here/plain.expected"
done
