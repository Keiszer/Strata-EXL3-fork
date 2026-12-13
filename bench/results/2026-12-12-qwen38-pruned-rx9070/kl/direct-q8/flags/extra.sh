#!/bin/bash
# Run from the repo root after configuring HIP. Pass an empty output directory.
set -euo pipefail
suite=bench/results/2026-12-12-qwen38-pruned-rx9070/kl
out=$(realpath -m "$1")
mkdir -p "$out"
export STRATA_EXL3_ENGINE="$out/extra"
cat >"$STRATA_EXL3_ENGINE" <<'WRAPPER'
#!/bin/bash
set -eu
cmd=()
if [[ "$REMOVE" == no-* ]]; then cmd+=("--$REMOVE");fi
for arg in "$@";do
    if [[ "$arg" == "--$REMOVE" ]];then continue;fi
    cmd+=("$arg")
done
exec ./build-hip/strata "${cmd[@]}" --dump-logits "$DUMP"
WRAPPER
chmod +x "$STRATA_EXL3_ENGINE"
export SPEC=0 MAX_NEW=1
shift
for REMOVE in "$@";do
 export REMOVE
 extra=()
 case $REMOVE in
    native-bf16) extra=(STRATA_EXL3_NATIVE_BF16=0);;
    cache) extra=(STRATA_EXL3_BALANCE=0 STRATA_EXL3_TOKEN_DEVICE=0 STRATA_EXL3_K25_UNPACK=0);;
    rdna) extra=(STRATA_EXL3_RDNA_NATIVE=0);;
 esac
 for sample in ${SAMPLES:-creative1};do
   path="$out/$REMOVE-$sample"
   export DUMP="$path.target"
   export TOKENS=$(cat "$suite/inputs/$sample.ids")
   echo "$(date +%T) $path"
   env "${extra[@]}" flock ~/strata-bench.lock bash examples/qwen38-pruned-pinned.sh >"$path.log" 2>&1 || { tail -3 "$path.log";continue; }
   test "$(stat -c %s "$DUMP")" = 95354888
 done
done
