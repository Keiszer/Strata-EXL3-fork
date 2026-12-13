#!/usr/bin/env bash
# From the repository root, after sourcing the local ROCm environment.
set -euo pipefail
suite=$(dirname "$(dirname "$(realpath "$0")")")
run=$(realpath -m "${1:?pass a new output directory}")
bash "$suite/dump.sh" "$run/logits"
python3 "$suite/rescore.py" --reference pruned --target "$run/logits" --output "$run/positions.csv"
python3 "$suite/summarize.py" "$run/positions.csv" | tee "$run/summary.md"
