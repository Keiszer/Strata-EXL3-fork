#!/bin/bash
set -e
here=$(dirname "$(realpath "$0")")
for trial in 1a 0a 0b 1b; do
    STRATA_EXL3_SKIP_EMPTY_STAGE=${trial:0:1} bash "$here/plain.sh" "plainEmpty$trial"
done
