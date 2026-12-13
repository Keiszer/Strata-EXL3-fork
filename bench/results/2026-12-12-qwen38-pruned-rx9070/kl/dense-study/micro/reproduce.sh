#!/bin/bash
# Run from the repo root with build-hip already built for gfx1201.
set -eu
src=$(dirname "$(realpath "$0")")
tmp=$(mktemp -d "$PWD/build-hip/df8/dense.XXXXXXXX")
cp "$src"/{prep.py,build,bench.hip,make.py,repeat,stats.py} "$tmp/"
echo "$tmp"
export PYTHONPATH="$PWD/build-hip/df8/lib"
py="$(realpath ../venvs/w6nl/bin)/python"
source ~/strata-exl3-env.sh
cd "$tmp"
OPENBLAS_NUM_THREADS=4 "$py" prep.py > prep.log
bash build
flock ~/strata-bench.lock bash repeat
python3 stats.py > timings.csv
