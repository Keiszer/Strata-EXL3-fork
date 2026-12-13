#!/usr/bin/env bash
# Run from the repository root after configuring the HIP environment.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
out=$(realpath -m "${1:?pass a scratch directory for logits}")
mkdir -p "$out"
if [[ -e "$out/engine" || -n "$(find "$out" -mindepth 1 -print -quit)" ]]; then echo "Use an empty scratch directory" >&2; exit 1; fi
export BENCH_ENGINE="${STRATA_EXL3_ENGINE:-$PWD/build-hip/strata}"
export STRATA_EXL3_ENGINE="$out/engine"
cat > "$out/engine" <<'WRAPPER'
#!/usr/bin/env bash
exec "$BENCH_ENGINE" "$@" --dump-logits "$DUMP"
WRAPPER
chmod +x "$out/engine"
for file in "$here"/inputs/*.ids; do
    name=$(basename "$file" .ids)
    cp "$file" "$out/"
    export DUMP="$out/$name.target"
    echo "$name"
    SPEC=0 MAX_NEW=1 TOKENS=$(cat "$file") bash examples/qwen38-pruned-pinned.sh >"$out/$name.log" 2>&1
    test "$(stat -c %s "$DUMP")" = 95354888
done
