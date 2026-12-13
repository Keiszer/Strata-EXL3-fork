#!/bin/bash
set -e
source ~/strata-exl3-env.sh
here=$(dirname "$(realpath "$0")")
export ENGINE=$PWD/build-hip/strata STRATA_EXL3_ENGINE="$here/../wrapper.sh"
export SPEC=6 MAX_NEW=128 FAST_DECODE=1 STRATA_EXL3_VERIFY_DEVICE=1 DF2_FORMAT=exl3 DF2_SHORTLIST=1 TUNE_IO=1
unset DRAFT_CONF STRATA_EXL3_Q8_FP16
for trial in 1 2 3; do
    i=$trial
    for name in code1 math1 science1 prose1 creative1 chat; do
        if [[ $name == chat ]]; then unset TOKENS; else export TOKENS=$(cat "$here/../../kl/inputs/$name.ids"); fi
        for offset in 0 1; do
            export STRATA_EXL3_TOKEN_DEVICE=$(((i+offset)%2))
            export STEM="$here/$name-$STRATA_EXL3_TOKEN_DEVICE-$trial"
            [[ -s $STEM.ids ]] && continue
            echo "$(date +%T) ${STEM##*/}"
            flock ~/strata-bench.lock bash examples/qwen38-pruned-pinned.sh >"$STEM.log" 2>&1
            test -s "$STEM.hash"
            sed -n 's/^output  : //p' "$STEM.log" >"$STEM.ids"
            test -s "$STEM.ids"
        done
        i=$((i+1))
    done
done
