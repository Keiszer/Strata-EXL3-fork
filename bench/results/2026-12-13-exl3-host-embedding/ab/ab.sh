#!/usr/bin/env bash
# A/B for STRATA_EXL3_EMB (token embedding in VRAM vs pinned host RAM) on the pinned
# Qwen3.8-Flash-Next Coder-pruned EXL3 preset. See README.md in this directory.
#
#   ./ab.sh           5 fresh server processes per arm, ABBA-interleaved, one flock
#   ./ab.sh --dry-run print the exact per-run commands and the template diff; launch nothing
#
# Invoke WITHOUT an outer flock: this script holds ~/strata-bench.lock itself for the
# whole run (CONTINUE.md: "Scripts with their own flock must be invoked without a
# second outer lock"). No other lock is taken.
#
# Arms: identical except env.STRATA_EXL3_EMB (vram|host) and the per-run
# engine log path; both inherit qwen38-pruned.json's "args" exactly as they
# are (the user's tuning; --draft dflash2/--spec 6 asserted, never rewritten).
# STRATA_EXL3_PROF=1 is set in BOTH arms: it is the instrumentation that prints the
# hit-rate and callback lines, not the treatment. It may perturb timing; the CSV
# rows are therefore PROF-on numbers for both arms equally.
#
# Parse patterns (verbatim shapes; see README.md for the searched files):
#   engine log:  "EXL3 expert cache auto: 9.16 GiB free -> 121 slots/layer"
#                "EXL3 expert stream ready (121 slots/layer, 8.51 GiB device; ...)"
#                "decode                   256 tokens in 3259.0 ms  ->  78.55 tok/s"
#                "speculation              90 rounds of 6, drafts accepted 165 of 334 (0.494), 2.83 tokens per round"
#   serve mode equivalents (same engine paths, printed per request):
#                "strata serve: prompt %lld tokens = ... %lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld"
#                "strata serve: decode expert cache hit rate: %.1f%% (%lld hits / %lld lookups)"
#                "strata EXL3 request profile: ...; callback %.3f ms = launch %.3f + ..."
set -u -o pipefail

AB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$AB_DIR/../../../.." && pwd)"
CSV="$AB_DIR/results.csv"
PORT="${AB_PORT:-8085}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
TOKENS_OUT=256
PROMPT='Explain how a database index speeds up a query, in a few sentences.'
BASE_URL="http://127.0.0.1:$PORT"

DRY_RUN=0
case "${1:-}" in
    "") ;;
    --dry-run) DRY_RUN=1 ;;
    *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

SERVER_PID=""
WORK="$(mktemp -d "${TMPDIR:-/tmp}/strata-ab.XXXXXX")"
cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
        SERVER_PID=""
    fi
    [[ -n "${WORK:-}" && -d "$WORK" ]] && rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

# --- templates -------------------------------------------------------------
# Copy qwen38-pruned.json, taking its "args" exactly as they are (the user's
# tuning; DFlash2/--spec 6 asserted, not rewritten), set PROF in both arms
# and EMB per arm. Assert exe/cwd/tokenizer/log stay inside THIS copy (never the
# original Strata-EXL3-clean tree) and that the two templates differ only in
# env.STRATA_EXL3_EMB and log. Prints the unified diff either way.
make_templates() {  # $1 = output dir for {vram,host}.json
    python3 - "$ROOT" "$AB_DIR" "$1" <<'PY'
import copy, difflib, hashlib, json, sys
from pathlib import Path

root, ab_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
base = json.loads((root / "qwen38-pruned.json").read_text())

def build(arm):
    cfg = copy.deepcopy(base)
    args = cfg["args"]  # inherited exactly as-is; never rewritten
    assert args.count("--draft") == 1 and args[args.index("--draft") + 1] == "dflash2", "DFlash2 must be on"
    assert args.count("--spec") == 1 and args[args.index("--spec") + 1] == "6", "--spec must be 6"
    cfg["env"]["STRATA_EXL3_PROF"] = "1"          # both arms: instrumentation, not treatment
    cfg["env"]["STRATA_EXL3_EMB"] = arm           # the ONE treatment variable
    cfg["log"] = str(ab_dir / f"{arm}.engine.log")  # placeholder; per-run copy overrides
    for k in ("exe", "cwd", "tokenizer"):
        assert cfg[k] == str(root) or cfg[k].startswith(str(root) + "/"), (k, cfg[k])
    assert cfg["log"].startswith(str(root) + "/")
    assert "Strata-EXL3-clean" not in json.dumps(cfg), "template points at the original tree"
    return cfg

templates = {}
for arm in ("vram", "host"):
    templates[arm] = build(arm)
    (out / f"{arm}.json").write_text(json.dumps(templates[arm], indent=2) + "\n")

def stripped(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["env"].pop("STRATA_EXL3_EMB", None)
    cfg.pop("log", None)
    return cfg

assert stripped(templates["vram"]) == stripped(templates["host"]), \
    "templates differ outside env.STRATA_EXL3_EMB and log"
diff_text = "".join(difflib.unified_diff(
    json.dumps(templates["vram"], indent=2).splitlines(keepends=True),
    json.dumps(templates["host"], indent=2).splitlines(keepends=True),
    fromfile="vram.json", tofile="host.json"))
print(diff_text, end="")
(out / "template-diff.sha256").write_text(hashlib.sha256(diff_text.encode()).hexdigest() + "\n")
print("[ab] template-diff assertion passed: only env.STRATA_EXL3_EMB and log differ")
PY
}

# Per-run config: arm template with only the log path changed.
make_run_config() {  # $1 template $2 arm $3 run-n $4 out
    python3 - "$1" "$2" "$AB_DIR/$2-$3.engine.log" "$4" <<'PY'
import json, sys
src, arm, log, out = sys.argv[1:5]
cfg = json.load(open(src))
assert cfg["env"]["STRATA_EXL3_EMB"] == arm
assert cfg["env"]["STRATA_EXL3_PROF"] == "1"
cfg["log"] = log
assert "Strata-EXL3-clean" not in json.dumps(cfg)
json.dump(cfg, open(out, "w"), indent=2)
open(out, "a").write("\n")
PY
}

# --- run sequence: ABBA ABBA AB (arms interleaved against the slow/fast regime) --
SEQ=(vram host host vram vram host host vram vram host)

if (( DRY_RUN )); then
    TPL_DIR="$WORK/templates"; mkdir -p "$TPL_DIR"
    make_templates "$TPL_DIR" || exit 1
    echo "[ab] inherited args (qwen38-pruned.json, unchanged): $(python3 -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["args"]))' "$TPL_DIR/vram.json")"
    echo
    echo "[ab] --dry-run: nothing launched, no lock taken, no results.csv written"
    n_vram=0; n_host=0
    for arm in "${SEQ[@]}"; do
        if [[ "$arm" == vram ]]; then n_vram=$((n_vram + 1)); n="$n_vram"; else n_host=$((n_host + 1)); n="$n_host"; fi
        cfg="$WORK/$arm-$n.json"; req="$WORK/$arm-$n.request.json"; resp="$AB_DIR/$arm-$n.response.json"
        echo "--- run $n arm=$arm ---"
        echo "  python3: copy $TPL_DIR/$arm.json -> $cfg (only log=$AB_DIR/$arm-$n.engine.log changes)"
        echo "  STRATA_CONFIG=$cfg STRATA_REGEN=0 HOST=127.0.0.1 PORT=$PORT $ROOT/examples/qwen38-pruned-config.sh >$AB_DIR/$arm-$n.serve.log 2>&1 &"
        echo "  poll $BASE_URL/health until '\"loaded\": true' (timeout ${READY_TIMEOUT_S}s)"
        echo "  request json: {\"model\":<model_name from config>,\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":$TOKENS_OUT,\"temperature\":0,\"stream\":false} (written to $req)"
        echo "  curl -fsS --max-time 1800 -X POST $BASE_URL/v1/chat/completions -H 'Content-Type: application/json' -d @$req -o $resp"
        echo "  kill <server-pid>; wait; parse $AB_DIR/$arm-$n.engine.log (+ .serve.log) into one results.csv row"
    done
    exit 0
fi

# --- real run ---------------------------------------------------------------
# Move an existing file aside to <name>.prev-<timestamp> instead of overwriting/removing it.
archive_prev() {  # $1 file
    [[ -e "$1" ]] || return 0
    local dest="$1.prev-$(date +%Y%m%d%H%M%S)"
    mv "$1" "$dest"
    echo "[ab] archived previous $1 -> $dest"
}

echo "[ab] taking ~/strata-bench.lock for the whole script (invoke without an outer flock)"
exec 9>"$HOME/strata-bench.lock"
flock 9

TPL_DIR="$WORK/templates"; mkdir -p "$TPL_DIR"
make_templates "$TPL_DIR" || exit 1
TEMPLATE_DIFF_SHA="$(cat "$TPL_DIR/template-diff.sha256")"
archive_prev "$AB_DIR/vram.json"
archive_prev "$AB_DIR/host.json"
cp "$TPL_DIR/vram.json" "$TPL_DIR/host.json" "$AB_DIR/"   # archived arm templates
MODEL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_name"])' "$TPL_DIR/vram.json")"

archive_prev "$CSV"
printf 'run,arm,decode_tok_s,slots_per_layer,vram_free_gib,hit_rate_pct,callback_ms,accepted_per_token,text_sha256,template_diff_sha256,exit\n' >"$CSV"

stop_server() {
    [[ -n "$SERVER_PID" ]] || return 0
    kill "$SERVER_PID" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
    SERVER_PID=""
}

# Last match of a sed -nE capture (group 1, or "1 2") in a file; empty if none.
extract() { sed -nE "$1" "$2" 2>/dev/null | tail -n 1; }

all_ok=1
n_vram=0; n_host=0
for arm in "${SEQ[@]}"; do
    if [[ "$arm" == vram ]]; then n_vram=$((n_vram + 1)); n="$n_vram"; else n_host=$((n_host + 1)); n="$n_host"; fi
    cfg="$WORK/$arm-$n.json"; req="$WORK/$arm-$n.request.json"
    serve_log="$AB_DIR/$arm-$n.serve.log"; engine_log="$AB_DIR/$arm-$n.engine.log"; resp="$AB_DIR/$arm-$n.response.json"
    if ! make_run_config "$TPL_DIR/$arm.json" "$arm" "$n" "$cfg"; then
        echo "[ab] config build failed for $arm-$n" >&2
        printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
            "$n" "$arm" "" "" "" "" "" "" "" "$TEMPLATE_DIFF_SHA" 1 >>"$CSV"
        all_ok=0
        continue
    fi
    python3 - "$req" "$MODEL" "$PROMPT" "$TOKENS_OUT" <<'PY'
import json, sys
path, model, prompt, max_tokens = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
json.dump({"model": model, "messages": [{"role": "user", "content": prompt}],
           "max_tokens": max_tokens, "temperature": 0, "stream": False}, open(path, "w"), indent=2)
PY
    archive_prev "$serve_log"
    archive_prev "$engine_log"
    archive_prev "$resp"
    rm -f "$serve_log" "$engine_log" "$resp"
    echo "[ab] run $n arm=$arm: launching fresh server (config $cfg)"
    STRATA_CONFIG="$cfg" STRATA_REGEN=0 HOST=127.0.0.1 PORT="$PORT" \
        "$ROOT/examples/qwen38-pruned-config.sh" >"$serve_log" 2>&1 &
    SERVER_PID=$!

    run_exit=0
    ready=0
    for ((i = 0; i < READY_TIMEOUT_S / 5; i++)); do
        kill -0 "$SERVER_PID" 2>/dev/null || break
        if curl -fsS --max-time 5 "$BASE_URL/health" 2>/dev/null | grep -q '"loaded": true'; then ready=1; break; fi
        sleep 5
    done
    (( ready )) || { echo "[ab] run $n arm=$arm: server never became ready" >&2; run_exit=1; }

    if (( ready )); then
        curl -fsS --max-time 1800 -X POST "$BASE_URL/v1/chat/completions" \
            -H 'Content-Type: application/json' -d @"$req" -o "$resp" \
            || { echo "[ab] run $n arm=$arm: request failed" >&2; run_exit=1; }
    fi
    stop_server

    # --- parse (patterns quoted in the header) ---
    read -r vram_free slots <<<"$(extract 's/.*EXL3 expert cache auto: ([0-9.]+) GiB free -> ([0-9]+) slots\/layer.*/\1 \2/p' "$engine_log")"
    slots_ready="$(extract 's/.*EXL3 expert stream ready \(([0-9]+) slots\/layer,.*/\1/p' "$engine_log")"
    decode="$(extract 's/^decode[[:space:]]+256 tokens in [0-9.]+ ms[[:space:]]*->[[:space:]]*([0-9.]+) tok\/s.*/\1/p' "$engine_log")"
    accepted="$(extract 's/^speculation[[:space:]]+[0-9]+ rounds of [0-9]+, drafts accepted ([0-9]+) of [0-9]+.*/\1/p' "$engine_log")"
    if [[ -z "$decode" ]]; then  # serve mode prints the per-request line instead
        read -r decode accepted_srv <<<"$(extract 's/.*generated in [0-9.]+ ms \(([0-9.]+) tok\/s\), drafts accepted ([0-9]+) of [0-9]+.*/\1 \2/p' "$engine_log")"
        [[ -z "$accepted" ]] && accepted="${accepted_srv:-}"
    fi
    # Hit rate / callback: searched in the serve log first. The engine's stderr (where
    # serve/server.py:809 sends it, via the config "log") is the fallback — and in
    # practice the usual place those lines land.
    hit="$(extract 's/.*decode expert cache hit rate: ([0-9.]+)%.*/\1/p' "$serve_log")"
    [[ -z "$hit" ]] && hit="$(extract 's/.*decode expert cache hit rate: ([0-9.]+)%.*/\1/p' "$engine_log")"
    callback="$(extract 's/.*strata EXL3 request profile:.*callback ([0-9.]+) ms = launch.*/\1/p' "$serve_log")"
    [[ -z "$callback" ]] && callback="$(extract 's/.*strata EXL3 request profile:.*callback ([0-9.]+) ms = launch.*/\1/p' "$engine_log")"
    accepted_per_token=""
    [[ -n "$accepted" ]] && accepted_per_token="$(awk -v a="$accepted" -v t="$TOKENS_OUT" 'BEGIN{printf "%.4f", a/t}')"
    text_sha=""
    produced_tokens=""
    if [[ -s "$resp" ]]; then
        text_sha="$(python3 - "$resp" <<'PY'
import hashlib, json, sys
try:
    txt = json.load(open(sys.argv[1]))["choices"][0]["message"]["content"]
except Exception:
    txt = ""
print(hashlib.sha256(txt.encode()).hexdigest() if txt else "")
PY
)"
        produced_tokens="$(python3 - "$resp" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1]))["usage"]["completion_tokens"])
except Exception:
    print("")
PY
)"
    fi

    # A run counts only with the request done and every metric parsed, slots corroborated.
    if [[ -z "$decode" || -z "$slots" || -z "$vram_free" || -z "$hit" || -z "$callback" \
       || -z "$accepted_per_token" || -z "$text_sha" || -z "$slots_ready" || "$slots_ready" != "$slots" \
       || "$produced_tokens" != "$TOKENS_OUT" ]]; then
        run_exit=1
        echo "[ab] run $n arm=$arm: parse incomplete (decode='$decode' slots='$slots' free='$vram_free' hit='$hit' callback='$callback' accepted='$accepted' text_sha='${text_sha:0:12}' slots_ready='$slots_ready' produced_tokens='$produced_tokens')" >&2
    fi
    # Both arms must produce exactly the configured output tokens; anything
    # else (e.g. an early EOS via the serve-mode fallback) is a failed row
    # with empty metrics, not a row whose accepted_per_token divides by 256.
    if [[ "$produced_tokens" != "$TOKENS_OUT" ]]; then
        echo "[ab] run $n arm=$arm: produced_tokens='$produced_tokens', expected $TOKENS_OUT; failing row with empty metrics" >&2
        decode=""; slots=""; vram_free=""; hit=""; callback=""; accepted_per_token=""; text_sha=""
        run_exit=1
    fi
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$n" "$arm" "$decode" "$slots" "$vram_free" "$hit" "$callback" \
        "$accepted_per_token" "$text_sha" "$TEMPLATE_DIFF_SHA" "$run_exit" >>"$CSV"
    (( run_exit == 0 )) || all_ok=0
    echo "[ab] run $n arm=$arm done: decode=$decode tok/s slots=$slots/layer free=${vram_free}GiB hit=${hit}% callback=${callback}ms exit=$run_exit"
done

python3 - "$CSV" <<'PY'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
print("[ab] results.csv medians over exit=0 rows:")
for arm in ("vram", "host"):
    good = [r for r in rows if r["arm"] == arm and r["exit"] == "0"]
    if not good:
        print(f"  {arm}: no successful runs ({sum(r['arm']==arm for r in rows)} attempted)")
        continue
    def med(k):
        return statistics.median(float(r[k]) for r in good)
    print(f"  {arm}: n={len(good)} decode={med('decode_tok_s'):.2f} tok/s "
          f"slots={med('slots_per_layer'):.0f}/layer hit={med('hit_rate_pct'):.1f}% "
          f"callback={med('callback_ms'):.3f} ms accepted/token={med('accepted_per_token'):.4f}")
PY

(( all_ok )) || { echo "[ab] completed with failed runs; see results.csv exit column" >&2; exit 1; }
echo "[ab] done: $CSV"
