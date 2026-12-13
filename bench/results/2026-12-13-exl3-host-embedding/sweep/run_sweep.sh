#!/usr/bin/env bash
# Decode sweep that survives scrutiny: structured prompts, 3 reps per cell, a repetition
# guard, and every raw log kept so the numbers can be re-derived.
#
#   ./run_sweep.sh [outdir]
#
# Cells: 3 prompts x 3 --draft-conf values at SPEC=8, plus a SPEC=6 / conf 0.50 control.
# Replication: 3 fresh processes per cell (the machine has a documented slow/fast regime).
# Prompts are task instructions with ids on disk (pinned in bench/.../prompts/) rather than
# mid-text KL passages: bare passages degenerate into loops under greedy decode, and a
# repeated token makes the drafter trivially ~100% right, which is what wrecked the first
# sweep (two arms emitted ONE distinct token 512 times).
#
# The GPU must be free: stop the server first, start it again afterwards.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
out="${1:-$here/logs}"
prompts="$root/bench/results/2026-12-13-exl3-host-embedding/prompts"
mkdir -p "$out"

export STRATA_EXL3_EMB=host STRATA_EXL3_TIME=1
MAX_NEW="${MAX_NEW:-512}"

run() {  # spec conf prompt rep
    local spec="$1" conf="$2" p="$3" rep="$4"
    local log="$out/$p-s$spec-c$conf-r$rep.log"
    SPEC="$spec" DRAFT_CONF="$conf" MAX_NEW="$MAX_NEW" TOKENS="$(cat "$prompts/$p.ids")" \
        flock "$HOME/strata-bench.lock" bash "$root/examples/qwen38-pruned-pinned.sh" >"$log" 2>&1
    printf '%s\n' "$log"
}

for rep in 1 2 3; do
    for p in code report prose; do
        for conf in 0.30 0.50 0.70; do
            run 8 "$conf" "$p" "$rep"
        done
        run 6 0.50 "$p" "$rep"          # control: the depth the serve config uses today
    done
done

echo "== ${MAX_NEW}-token arms done; analysing"
"$here/analyze.py" "$out" | tee "$out/summary.md"
