#!/bin/bash
set -e
source ~/strata-exl3-env.sh
here=$(dirname "$(realpath "$0")")
export ENGINE=${ENGINE:-$PWD/build-hip/strata} STRATA_EXL3_ENGINE="$here/../wrapper.sh"
export SPEC=6 MAX_NEW=128 FAST_DECODE=1 STRATA_EXL3_VERIFY_DEVICE=1 STRATA_EXL3_TOKEN_DEVICE=1 DF2_FORMAT=exl3 DF2_SHORTLIST=1 TUNE_IO=1
unset DRAFT_CONF STRATA_EXL3_Q8_FP16
export TOKENS=$(cat "$here/../../kl/inputs/${INPUT:-code1}.ids")
for name;do
    export STEM="$here/$name"
    echo "$(date +%T) $name"
    (
        case "$name" in
          trace*) export STRATA_EXL3_POOL_TRACE="$STEM.layers.csv" ;;
          prof) export STRATA_EXL3_PROF=1 ;;
          events) export STRATA_EXL3_TIME=1 ;;
          stats) export STRATA_EXL3_CACHE_STATS=1 ;;
        esac
        flock ~/strata-bench.lock python3 "$here/watch.py" bash examples/qwen38-pruned-pinned.sh >"$STEM.log" 2>&1
    )
    cmp "$STEM.hash" "$here/../repeat/${INPUT:-code1}-1-1.hash"
    grep -E '^decode ' "$STEM.log"
done
