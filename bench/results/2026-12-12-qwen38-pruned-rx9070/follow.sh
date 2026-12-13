#!/usr/bin/env bash
# Replay a fixed continuation with DFlash2. Use TUNE_IO=0 for the cache and confidence control.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../.." && pwd)
case "${1:-code}" in
    code) unset TOKENS; export FOLLOW_IDS="$here/follow.ids" ;;
    database) export TOKENS="$(cat "$here/database.ids")" FOLLOW_IDS="$here/database-follow.ids" ;;
    *) echo "Usage: $0 [code|database]" >&2; exit 2 ;;
esac
export FOLLOW_ENGINE="${STRATA_EXL3_ENGINE:-$root/build-hip/strata}"
# Keep the wrapper next to the binary so the launcher can find the ROCm SDK.
wrapper=$(mktemp "$(dirname "$FOLLOW_ENGINE")/qwen-follow.XXXXXX")
trap 'rm -f "$wrapper"' EXIT
cat > "$wrapper" <<'SH'
#!/usr/bin/env bash
exec "$FOLLOW_ENGINE" "$@" --spec-follow "$FOLLOW_IDS"
SH
chmod +x "$wrapper"
SPEC=6 STRATA_EXL3_ENGINE="$wrapper" "$root/examples/qwen38-pruned-pinned.sh"
