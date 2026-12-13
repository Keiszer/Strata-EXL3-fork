#!/bin/bash
# Recheck the creative loop with no draft and a fixed six-row window.
set -e
source ~/strata-exl3-env.sh
here=$(dirname "$(realpath "$0")")
export TOKENS=$(cat "$here/../../kl/inputs/creative1.ids")
export MAX_NEW=128 FAST_DECODE=1 STRATA_EXL3_VERIFY_DEVICE=1 DF2_FORMAT=exl3 DF2_SHORTLIST=1 TUNE_IO=1
export STRATA_DF2_CONFIDENCE_WINDOW=0 STRATA_EXL3_TOKEN_DEVICE=1
unset DRAFT_CONF STRATA_EXL3_Q8_FP16
export ENGINE=$PWD/build-hip/strata
for run in plain1 fixed1 fixed2 plain2; do
    export STEM="$here/$run"
    [[ -s $STEM.ids ]] && continue
    if [[ $run == plain* ]]; then
        export SPEC=0 STRATA_EXL3_ENGINE=$ENGINE
    else
        export SPEC=6 STRATA_EXL3_ENGINE="$here/../wrapper.sh"
    fi
    echo "$(date +%T) $run"
    flock ~/strata-bench.lock bash examples/qwen38-pruned-pinned.sh >"$STEM.log" 2>&1
    sed -n 's/^output  : //p' "$STEM.log" >"$STEM.ids"
    test -s "$STEM.ids"
done
