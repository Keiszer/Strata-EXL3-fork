#!/bin/bash
set -eu
args=()
for arg in "$@";do
 if [[ "$arg" != --native-moe-combine ]];then args+=("$arg");fi
done
[[ ${#args[@]} -eq $(($# - 1)) ]] || exit 1
exec ./build-hip/strata "${args[@]}"
