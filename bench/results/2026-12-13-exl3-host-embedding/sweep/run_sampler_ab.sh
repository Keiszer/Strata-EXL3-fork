#!/usr/bin/env bash
# Does the greedy decode rate transfer to sampled decode?  Same window settings, same
# prompts, same reps - only the sampler changes.
#
#   ./run_sampler_ab.sh [outdir]
#
# Arm A: greedy (temperature 0).
# Arm B: the user's chat sampler - temperature 0.85, top-k 20, top-p 0.95, fixed seed.
#
# Why this is not a foregone conclusion: a draft that greedy accepts matches the target's
# argmax, so acceptance is 1 by construction; under sampling the same draft is kept only when
# the target's own draw equals it (probability = that token's mass under the sampler), so
# acceptance should fall while the per-window cost stays the same - unless top-k 20 has
# concentrated enough mass to win most of it back.  Measure, do not assume.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
out="${1:-$here/sampler}"
prompts="$root/bench/results/2026-12-13-exl3-host-embedding/prompts"
export STRATA_EXL3_EMB=host STRATA_EXL3_TIME=1
SPEC_VAL=8 CONF_VAL=0.50 MAX_NEW="${MAX_NEW:-512}"

run() {  # arm prompt rep sampler-args...
    local arm="$1" p="$2" rep="$3"; shift 3
    local dir="$out/$arm" log
    mkdir -p "$dir"
    log="$dir/$p-s8-c0.50-r$rep.log"
    SPEC=$SPEC_VAL DRAFT_CONF=$CONF_VAL MAX_NEW=$MAX_NEW TOKENS="$(cat "$prompts/$p.ids")" \
        flock "$HOME/strata-bench.lock" bash "$root/examples/qwen38-pruned-pinned.sh" "$@" >"$log" 2>&1
}

for rep in 1 2 3; do
    for p in code report prose; do
        run greedy   "$p" "$rep"
        run sampled  "$p" "$rep" --temperature 0.85 --top-k 20 --top-p 0.95 --seed 12345
    done
done

for arm in greedy sampled; do
    echo "########## $arm"
    "$here/analyze.py" "$out/$arm" | tee "$out/$arm/summary.md"
done
