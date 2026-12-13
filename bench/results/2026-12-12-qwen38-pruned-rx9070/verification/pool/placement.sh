#!/bin/bash
set -e
here=$(dirname "$(realpath "$0")")
for trial in a b c d; do
    order="first last"
    if [[ $trial == b || $trial == d ]]; then order="last first"; fi
    for core in $order; do
        STRATA_HOST_CORE=$core bash "$here/run.sh" "$core$trial"
    done
done
