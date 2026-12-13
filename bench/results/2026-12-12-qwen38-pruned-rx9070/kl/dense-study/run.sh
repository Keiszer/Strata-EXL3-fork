#!/bin/bash
set -eu
M=$(dirname "$(realpath "$0")")
K=$(dirname "$M")
out=${1:?pass a fresh directory}
for fmt in q8 mx8 mx4;do
  d=$out/$fmt
  mkdir -p "$d"
  echo "$(date +%T) $fmt"
  build-hip/df8/py "$M/simulate.py" "$fmt" /run/media/system/NVMe/HuggingFace/Qwen3.8-Flash-Next-BF16 ../models/qwen38-flash-next-coder-pruned-bf16 "$d" >"$d/forward.log" 2>&1
  python3 "$K/rescore.py" --reference pruned --target "$d" --suffix .bf16 --output "$d/kld.csv"
  python3 "$K/summarize.py" "$d/kld.csv" |tee "$d/summary.md"
done
