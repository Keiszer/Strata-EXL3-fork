#!/bin/bash
set -e
# Requires the archived early-DMA patch and a rebuild.
grep -q STRATA_EXL3_EARLY_DMA src/kernels/cuda/exl3_experts.cu || { echo "Apply the benchmark patch and rebuild first" >&2; exit 2; }
here=$(dirname "$(realpath "$0")")
for trial in a b c d; do
    case "$trial" in
        a) order="0 1 64" ;;
        b|d) order="1 64 0" ;;
        c) order="64 0 1" ;;
    esac
    for n in $order; do
        STRATA_EXL3_EARLY_DMA=$n bash "$here/run.sh" "dma$n$trial"
    done
done
