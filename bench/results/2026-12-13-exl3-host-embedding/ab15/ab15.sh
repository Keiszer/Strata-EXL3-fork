#!/usr/bin/env bash
# 15-prompt A/B for STRATA_EXL3_EMB (token embedding in VRAM vs pinned host RAM),
# driven through the CLI runner, not the serve path. See README.md in this directory.
#
#   ./ab15.sh           15 prompts x 2 arms x REPS (default --reps 1), fresh
#                       process per run, one flock
#   ./ab15.sh --reps 3  same with 3 reps: 90 runs (order balancing below)
#   ./ab15.sh --dry-run [--reps N]  print the commands and every parse
#                       pattern; launch nothing, take no lock, write nothing
#
# Invoke WITHOUT an outer flock: this script holds ~/strata-bench.lock itself for the
# whole run (CONTINUE.md: scripts with their own flock are invoked without an outer lock).
#
# Why the CLI runner: the 15 inputs are token-id sequences (96 ids each, in
# bench/results/2026-12-12-qwen38-pruned-rx9070/kl/inputs/). The serve path takes text
# and would retokenize them; examples/qwen38-pruned-pinned.sh passes TOKENS=<ids>
# straight to the engine's --tokens, which is also the launcher the existing
# fp16/database generation logs were produced with. It execs build-hip/strata and
# passes the environment through, so the arm's STRATA_EXL3_EMB reaches the engine.
#
# Arms differ only in STRATA_EXL3_EMB (vram|host). Both arms also get
# STRATA_DECODE_TIMING=1 and STRATA_EXL3_PROF=1: instrumentation, not treatment.
# ABBA is interleaved WITHIN each prompt and balanced across reps: in rep r
# a prompt runs vram,host when (r + prompt index) is even and host,vram when
# it is odd (prompt index 1-based). At --reps 1 that is prompt 1: vram,host;
# prompt 2: host,vram (30 runs). At --reps 3 an odd prompt runs vram,host /
# host,vram / vram,host and an even prompt the mirror image, so neither arm
# is always first within a prompt (90 runs). See README.md for why.
#
# Per run, in a fresh process:
#   STRATA_EXL3_EMB=<arm> STRATA_DECODE_TIMING=1 STRATA_EXL3_PROF=1 \
#   TOKENS="$(cat <ids file>)" MAX_NEW=128 SPEC=6 \
#   bash examples/qwen38-pruned-pinned.sh > <per-run log> 2>&1
#
# Arm check (src/program/generate.cpp:4337): the host arm must print
#   "strata generate: EXL3 token embedding <N> MiB in pinned host RAM (freed for the
#    expert cache); STRATA_EXL3_EMB=vram keeps it in VRAM"
# and the vram arm must print no EXL3 token embedding line at all (the block at
# generate.cpp:4283 is skipped when the value is "vram"). A run whose arm cannot be
# confirmed from its log is a failed row; an unverified A/B is worthless.
#
# Parse patterns (verbatim from the engine source; print_patterns below repeats them
# for --dry-run). NOTE the source finding documented in README.md: the decode-timing
# line (generate.cpp:16590) and the EXL3 request profile line (generate.cpp:1207,
# called only at :16586) sit inside the `if (o.serve)` block (:9934-:16974), so the
# CLI generate path does not print them. The CLI equivalents are the --stats lines
# (speculation :17808, verify window :17836, dispatch :17849, adaptive tier :17853)
# and the destructor's EXL3 callback profile (:1230, gated on STRATA_EXL3_PROF).
# The parser takes the named line first and the CLI equivalent second, and records
# which one supplied each group (timing_source / profile_source columns, plus the
# raw lines). A row needs one breakdown source (decode-timing or CLI stats);
# with neither, the row fails. No callback profile is required in CLI mode:
# neither the request-profile nor the callback-profile line is printed by
# the CLI generate path on this card (verified on the prose1 vram/host logs
# of 2026-12-13), so profile_source=none with empty callback columns is a
# complete row. The per-window 'exl3 prof ... host elapsed plan/prep/join'
# lines (exl3_experts.cu:5385) are captured separately (median per window);
# they are not the per-request callback column. The --stats per-token host
# phases line (generate.cpp:17989; embed is the per-token table read) is
# parsed into per_token_ms/phase_*_ms and required when the CLI stats
# breakdown is the source. A dispatch line that prints all zeros is
# flagged dispatch_printed_zero=1: a printed zero, not a measurement.
set -u -o pipefail

AB15_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$AB15_DIR/../../../.." && pwd)"
CSV="$AB15_DIR/results.csv"
SUMMARY="$AB15_DIR/summary.md"
INPUTS_DIR="$ROOT/bench/results/2026-12-12-qwen38-pruned-rx9070/kl/inputs"
LAUNCHER="$ROOT/examples/qwen38-pruned-pinned.sh"
MAX_NEW=128
SPEC=6

DOMAINS=(prose math science creative code)

DRY_RUN=0
REPS=1
while (( $# )); do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --reps)
            [[ $# -ge 2 ]] || { echo "usage: $0 [--dry-run] [--reps N]" >&2; exit 2; }
            REPS="$2"; shift 2 ;;
        --reps=*) REPS="${1#--reps=}"; shift ;;
        *) echo "usage: $0 [--dry-run] [--reps N]" >&2; exit 2 ;;
    esac
done
[[ "$REPS" =~ ^[0-9]+$ ]] && (( REPS >= 1 )) || { echo "[ab15] --reps needs a positive integer (got '$REPS')" >&2; exit 2; }

# Prompt list: <domain><n> for n=1..3 per domain, 15 total. Arm order inside
# a (prompt, rep) pair: vram first iff (rep + prompt index) is even, where
# both are 1-based. Odd prompts at reps 1,2,3: vram,host / host,vram /
# vram,host; even prompts mirror that. At --reps 1 this is exactly the
# original ABBA-within-prompt alternation.
PROMPTS=()
for d in "${DOMAINS[@]}"; do
    for n in 1 2 3; do PROMPTS+=("$d$n"); done
done

arms_for_prompt() {  # $1 = 1-based prompt index, $2 = rep; prints "vram host" or "host vram"
    if (( ($1 + $2) % 2 == 0 )); then echo "vram host"; else echo "host vram"; fi
}

domain_of() {  # $1 = prompt name, e.g. prose1 -> prose
    local p="$1"
    while [[ "$p" == *[0-9] ]]; do p="${p%[0-9]}"; done
    echo "$p"
}

ids_file_for() { echo "$INPUTS_DIR/$1.ids"; }
log_file_for() { echo "$AB15_DIR/$1-$2-r$3.log"; }  # $1 prompt, $2 arm, $3 rep

preflight() {
    local missing=0 p
    [[ -f "$LAUNCHER" ]] || { echo "[ab15] launcher not found: $LAUNCHER" >&2; missing=1; }
    for p in "${PROMPTS[@]}"; do
        [[ -f "$(ids_file_for "$p")" ]] || { echo "[ab15] inputs file not found: $(ids_file_for "$p")" >&2; missing=1; }
    done
    return $missing
}

print_patterns() {
    cat <<'EOF'
[ab15] parse patterns (last match wins; verbatim shapes from the engine source):

  arm (host), generate.cpp:4337:
    strata generate: EXL3 token embedding <num> MiB in pinned host RAM (freed for the expert cache); STRATA_EXL3_EMB=vram keeps it in VRAM
    regex: strata generate: EXL3 token embedding [0-9.]+ MiB in pinned host RAM \(freed for the expert cache\); STRATA_EXL3_EMB=vram keeps it in VRAM
  arm (vram), generate.cpp:4283-4284: no "EXL3 token embedding ... MiB in" line anywhere in the log

  required core:
    decode tok/s      stdout stats, generate.cpp:17929:  ^decode\s+(\d+) tokens in [0-9.]+ ms\s*->\s*([0-9.]+) tok/s
    prompt + tok/s    stdout stats, generate.cpp:17932:  ^prefill\s+(\d+) tokens in [0-9.]+ ms\s*->\s*([0-9.]+) tok/s\s*\(time to first token ([0-9.]+) ms\)
                      (tokens here is n_prompt-1 as printed; 95 for a 96-id prompt)
    prompt fallback   stderr, generate.cpp:17118:        strata generate: prefill (\d+) tokens in \d+ chunks, [0-9.]+ ms \(([0-9.]+) tok/s\)
    slots + free      exl3_experts.cu:2148:              EXL3 expert cache auto: ([0-9.]+) GiB free -> (\d+) slots/layer
    output ids        stdout, generate.cpp:17925-17926: ^output\s*:\s*(.*)$   (sha256 of the captured id list, as printed)

  breakdown, named line (serve block only in this source), generate.cpp:16590-16599:
    strata decode timing: <w> windows, avg T <t>, <x> tokens/window, <y> ms/window = verify <v> (GPU-reach wait <w2> + per-layer host <h> [plan <p> actq <a> jobs <j> CPU <c>] + stage <s>) + commit/emit <ce> + draft <d>; per layer-window: CPU experts <cpu> (<e> entries), VRAM hits <vh>, PCIe <pc>; adapt wait <aw> join <aj>, <sw> swaps/window
  breakdown, CLI equivalent (--stats), generate.cpp:17836-17841 and :17849-17851:
    ^verify window\s+wait for rings ([0-9.]+)\s+pool ([0-9.]+)\s+host ([0-9.]+)\s+commit ([0-9.]+) ms/round; CPU experts ([0-9.]+) distinct / ([0-9.]+) routed per layer
    ^dispatch\s+plan ([0-9.]+)\s+activation quantize ([0-9.]+)\s+jobs ([0-9.]+)\s+run ([0-9.]+) ms/round
    ^adaptive tier\s+(\d+) experts swapped into the VRAM tier \(every \d+ rounds, ([0-9.]+) ms/round\)   (optional)
  per token + host phases (CLI --stats; required when timing_source=cli_stats), generate.cpp:17982/17989:
    ^\s*per token\s+([0-9.]+) ms/token
    ^\s*token host phases\s+PLE ([0-9.]+)\s+embed ([0-9.]+)\s+LAYERS ([0-9.]+)\s+head ([0-9.]+)\s+readback ([0-9.]+)\s+sample ([0-9.]+)\s+\(sum [0-9.]+ of [0-9.]+ ms\)
                      (embed is the per-token table read this A/B is about)
  optional (never fail the row):
    token graph, generate.cpp:18043:  ^\s*token graph\s+wait for rings ([0-9.]+)\s+pool ([0-9.]+) ms/token\s+\((\d+) flushes over (\d+) positions\)
    ple io raw line, generate.cpp:17995: ^\s*ple io:.*$
    layer balance, exl3_experts.cu:1568: exl3 layer balance: (\d+) slot moves, final range (\d+)\.\.(\d+), total (\d+) slots
  dispatch printed-zero flag: dispatch line present and plan/activation quantize/jobs/run all 0.000 -> dispatch_printed_zero=1 (printed zero, not a measurement)

  callback (recorded when present; NOT required in CLI mode -- neither line
  prints on the CLI path, so profile_source=none and empty callback columns
  are a complete row):
  callback, named line (serve block only in this source), generate.cpp:1207-1215:
    strata EXL3 request profile: <c> callbacks, <pc> primary calls, <r> routes, <pr> peer routes (<pct>%); callback <cb> ms = launch <l> + primary <p> + finish <f> + other <o> ms/call (inclusive host spans)
  callback, CLI equivalent (destructor), generate.cpp:1230-1237:
    strata generate: EXL3 callback profile (<n> layer-calls): host elapsed per call callback <cb> ms = peer launch <l> + primary service <p> (<pc> calls) + peer finish <f> + other <o> (...)

  optional (recorded when present, never fail the row):
    hit rate, serve generate.cpp:16837:        decode expert cache hit rate: ([0-9.]+)%
    hit rate, CLI generate.cpp:18029-18031:   R4 expert-cache hits\s+\d+ of \d+ = ([0-9.]+)   (fraction; column value is percent)
    stream ready, generate.cpp:7954/7960:     EXL3 expert stream ready \((\d+) slots/layer,
    spec, generate.cpp:17808:                  ^speculation\s+(\d+) rounds of \d+, drafts accepted (\d+) of (\d+)
    exl3 prof, exl3_experts.cu:5385-5401: host elapsed plan ([0-9.]+) prep ([0-9.]+) join ([0-9.]+) ms
                      (per window, one per spec round; recorded as count + mean and median per window
                       in exl3prof_* columns, never merged into the per-request callback_ms)
EOF
}

if (( DRY_RUN )); then
    preflight || exit 2
    echo "[ab15] --dry-run: launcher=$LAUNCHER"
    echo "[ab15] --dry-run: nothing launched, no lock taken, nothing written"
    echo "[ab15] --dry-run: reps=$REPS (15 prompts x 2 arms x $REPS reps = $((15 * 2 * REPS)) commands; arm order per (rep + prompt index) parity)"
    echo
    run=0
    for i in "${!PROMPTS[@]}"; do
        p="${PROMPTS[$i]}"
        for rep in $(seq 1 "$REPS"); do
            for arm in $(arms_for_prompt $((i + 1)) "$rep"); do
                run=$((run + 1))
                echo "--- run $run prompt=$p domain=$(domain_of "$p") rep=$rep arm=$arm ---"
                echo "  STRATA_EXL3_EMB=$arm STRATA_DECODE_TIMING=1 STRATA_EXL3_PROF=1 TOKENS=\"\$(cat $(ids_file_for "$p"))\" MAX_NEW=$MAX_NEW SPEC=$SPEC bash $LAUNCHER >$(log_file_for "$p" "$arm" "$rep") 2>&1"
            done
        done
    done
    echo "[ab15] --dry-run: $run commands"
    echo
    print_patterns
    exit 0
fi

# --- real run ---------------------------------------------------------------
preflight || exit 2

ARCHIVE_TS="$(date +%Y%m%d%H%M%S)"
# Move an existing file aside to <name>.prev-<timestamp> instead of overwriting it.
archive_prev() {  # $1 file
    [[ -e "$1" ]] || return 0
    local dest="$1.prev-$ARCHIVE_TS" n=1
    while [[ -e "$dest" ]]; do dest="$1.prev-$ARCHIVE_TS-$n"; n=$((n + 1)); done
    mv "$1" "$dest"
    echo "[ab15] archived previous $1 -> $dest"
}

echo "[ab15] taking ~/strata-bench.lock for the whole script (invoke without an outer flock)"
exec 9>"$HOME/strata-bench.lock"
flock 9

archive_prev "$CSV"
archive_prev "$SUMMARY"
# Archive existing outputs ONCE here, before any rep runs (not per rep).
# Both the pre-reps log naming (<prompt>-<arm>.log) and the per-rep naming
# (<prompt>-<arm>-r<rep>.log for reps 1..REPS) are moved aside.
for p in "${PROMPTS[@]}"; do
    for arm in vram host; do
        archive_prev "$AB15_DIR/$p-$arm.log"
        for rep in $(seq 1 "$REPS"); do archive_prev "$(log_file_for "$p" "$arm" "$rep")"; done
    done
done

HEADER='run,rep,prompt,domain,arm,spec,decode_tok_s,prompt_tokens,prompt_tok_s,ttft_ms,slots_per_layer,vram_free_gib,hit_rate_pct,callback_ms,verify_ms,wait_ms,host_ms,plan_ms,actq_ms,jobs_ms,cpu_ms,stage_ms,commit_ms,draft_ms,adapt_wait_ms,adapt_join_ms,swaps_per_window,cpu_experts_ms,vram_hits_ms,pcie_ms,output_sha256,arm_confirmed,raw_timing,exit,timing_source,profile_source,callback_launch_ms,callback_primary_ms,callback_finish_ms,callback_other_ms,raw_profile,raw_dispatch,cli_wait_ms,cli_pool_ms,cli_host_ms,cli_commit_ms,cli_plan_ms,cli_actq_ms,cli_jobs_ms,cli_run_ms,cli_cpu_experts_distinct,cli_cpu_experts_routed,cli_swaps_total,cli_adapt_ms_per_round,spec_rounds,spec_accepted,spec_drafts,stream_slots_per_layer,exl3prof_count,exl3prof_plan_ms_window_median,exl3prof_prep_ms_window_median,exl3prof_join_ms_window_median,per_token_ms,phase_ple_ms,phase_embed_ms,phase_layers_ms,phase_head_ms,phase_readback_ms,phase_sample_ms,raw_phases,tgraph_wait_ms,tgraph_pool_ms,tgraph_flushes,tgraph_positions,ple_io,layer_balance_moves,layer_balance_min,layer_balance_max,layer_balance_total_slots,dispatch_printed_zero,exl3prof_plan_ms_window_mean,exl3prof_prep_ms_window_mean,exl3prof_join_ms_window_mean'
printf '%s\n' "$HEADER" >"$CSV"

# Parse one run log and append its CSV row. $1 csv $2 log $3 run $4 prompt $5 domain
# $6 arm $7 spec $8 engine exit code $9 rep. Prints one status line; exits 0 iff the
# row is good.
parse_and_append() {
    python3 - "$@" <<'PY'
import csv, hashlib, re, statistics, sys

csv_path, log_path, run, prompt, domain, arm, spec, engine_exit, rep = sys.argv[1:10]
engine_exit = int(engine_exit)
try:
    log = open(log_path, errors="replace").read()
except OSError:
    log = ""

def last(pat, flags=0):
    m = None
    for m in re.finditer(pat, log, flags):
        pass
    return m

def full_line(pat, flags=0):
    m = last(pat, flags)
    return m.group(0).strip() if m else ""

# --- arm confirmation (generate.cpp:4337 host line; :4283 vram prints nothing) ---
emb_line = full_line(r"strata generate: EXL3 token embedding [^\n]*")
if arm == "host":
    arm_confirmed = bool(re.search(
        r"strata generate: EXL3 token embedding [0-9.]+ MiB in pinned host RAM "
        r"\(freed for the expert cache\); STRATA_EXL3_EMB=vram keeps it in VRAM", log))
else:
    arm_confirmed = "EXL3 token embedding" not in log

# --- required core ---
decode_tok_s = prompt_tokens = prompt_tok_s = ttft_ms = ""
m = last(r"^decode\s+\d+ tokens in [0-9.]+ ms\s*->\s*([0-9.]+) tok/s", re.M)
if m:
    decode_tok_s = m.group(1)
m = last(r"^prefill\s+(\d+) tokens in [0-9.]+ ms\s*->\s*([0-9.]+) tok/s\s*\(time to first token ([0-9.]+) ms\)", re.M)
if m:
    prompt_tokens, prompt_tok_s, ttft_ms = m.group(1), m.group(2), m.group(3)
else:
    m = last(r"strata generate: prefill (\d+) tokens in \d+ chunks, [0-9.]+ ms \(([0-9.]+) tok/s\)")
    if m:
        prompt_tokens, prompt_tok_s = m.group(1), m.group(2)

slots_per_layer = vram_free_gib = ""
m = last(r"EXL3 expert cache auto: ([0-9.]+) GiB free -> (\d+) slots/layer")
if m:
    vram_free_gib, slots_per_layer = m.group(1), m.group(2)

output_sha256 = ""
m = last(r"^output\s*:\s*(.*)$", re.M)
if m and m.group(1).strip():
    output_sha256 = hashlib.sha256(m.group(1).strip().encode()).hexdigest()

# --- breakdown: named decode-timing line first, CLI --stats lines second ---
timing_source = ""
raw_timing = raw_dispatch = ""
bk = dict(verify_ms="", wait_ms="", host_ms="", plan_ms="", actq_ms="", jobs_ms="",
          cpu_ms="", stage_ms="", commit_ms="", draft_ms="", adapt_wait_ms="",
          adapt_join_ms="", swaps_per_window="", cpu_experts_ms="", vram_hits_ms="",
          pcie_ms="")
timing_pat = (r"^strata decode timing: \d+ windows, avg T [0-9.]+, [0-9.]+ tokens/window, "
              r"[0-9.]+ ms/window = verify ([0-9.]+) \(GPU-reach wait ([0-9.]+) \+ "
              r"per-layer host ([0-9.]+) \[plan ([0-9.]+) actq ([0-9.]+) jobs ([0-9.]+) "
              r"CPU ([0-9.]+)\] \+ stage ([0-9.]+)\) \+ commit/emit ([0-9.]+) \+ draft "
              r"([0-9.]+); per layer-window: CPU experts ([0-9.]+) \([0-9.]+ entries\), "
              r"VRAM hits ([0-9.]+), PCIe ([0-9.]+); adapt wait ([0-9.]+) join ([0-9.]+), "
              r"([0-9.]+) swaps/window$")
m = last(timing_pat, re.M)
if m:
    timing_source = "decode_timing"
    raw_timing = m.group(0).strip()
    (bk["verify_ms"], bk["wait_ms"], bk["host_ms"], bk["plan_ms"], bk["actq_ms"],
     bk["jobs_ms"], bk["cpu_ms"], bk["stage_ms"], bk["commit_ms"], bk["draft_ms"],
     bk["cpu_experts_ms"], bk["vram_hits_ms"], bk["pcie_ms"], bk["adapt_wait_ms"],
     bk["adapt_join_ms"], bk["swaps_per_window"]) = m.groups()

cli = dict(cli_wait_ms="", cli_pool_ms="", cli_host_ms="", cli_commit_ms="",
           cli_plan_ms="", cli_actq_ms="", cli_jobs_ms="", cli_run_ms="",
           cli_cpu_experts_distinct="", cli_cpu_experts_routed="",
           cli_swaps_total="", cli_adapt_ms_per_round="")
m = last(r"^verify window\s+wait for rings ([0-9.]+)\s+pool ([0-9.]+)\s+host ([0-9.]+)\s+commit ([0-9.]+) ms/round; CPU experts ([0-9.]+) distinct / ([0-9.]+) routed per layer", re.M)
if m:
    (cli["cli_wait_ms"], cli["cli_pool_ms"], cli["cli_host_ms"], cli["cli_commit_ms"],
     cli["cli_cpu_experts_distinct"], cli["cli_cpu_experts_routed"]) = m.groups()
    if not timing_source:
        timing_source = "cli_stats"
        raw_timing = m.group(0).strip()
dispatch_printed_zero = ""
m = last(r"^dispatch\s+plan ([0-9.]+)\s+activation quantize ([0-9.]+)\s+jobs ([0-9.]+)\s+run ([0-9.]+) ms/round", re.M)
if m:
    (cli["cli_plan_ms"], cli["cli_actq_ms"], cli["cli_jobs_ms"], cli["cli_run_ms"]) = m.groups()
    # All four printed as 0.000 is a printed zero (counters not populated on
    # this path), not a measurement that dispatch costs nothing.
    dispatch_printed_zero = "1" if all(float(cli[k]) == 0.0 for k in
                                       ("cli_plan_ms", "cli_actq_ms", "cli_jobs_ms", "cli_run_ms")) else "0"
    raw_dispatch = m.group(0).strip()
    if not timing_source:
        timing_source = "cli_stats"
        raw_timing = raw_dispatch
m = last(r"^adaptive tier\s+(\d+) experts swapped into the VRAM tier \(every \d+ rounds, ([0-9.]+) ms/round\)", re.M)
if m:
    cli["cli_swaps_total"], cli["cli_adapt_ms_per_round"] = m.group(1), m.group(2)

# --- callback: named request-profile line first, CLI callback-profile line second ---
profile_source = "none"
raw_profile = ""
callback_ms = callback_launch_ms = callback_primary_ms = callback_finish_ms = callback_other_ms = ""
m = last(r"^strata EXL3 request profile: \d+ callbacks, \d+ primary calls, \d+ routes, \d+ peer routes \([0-9.]+%\); callback ([0-9.]+) ms = launch ([0-9.]+) \+ primary ([0-9.]+) \+ finish ([0-9.]+) \+ other ([0-9.]+) ms/call", re.M)
if m:
    profile_source = "request_profile"
    raw_profile = m.group(0).strip()
    (callback_ms, callback_launch_ms, callback_primary_ms,
     callback_finish_ms, callback_other_ms) = m.groups()
else:
    m = last(r"^strata generate: EXL3 callback profile \(\d+ layer-calls\): host elapsed per call callback ([0-9.]+) ms = peer launch ([0-9.]+) \+ primary service ([0-9.]+) \(\d+ calls\) \+ peer finish ([0-9.]+) \+ other ([0-9.]+)", re.M)
    if m:
        profile_source = "callback_profile"
        raw_profile = m.group(0).strip()
        (callback_ms, callback_launch_ms, callback_primary_ms,
         callback_finish_ms, callback_other_ms) = m.groups()

# --- optional fields (never fail the row) ---
hit_rate_pct = ""
m = last(r"decode expert cache hit rate: ([0-9.]+)%")
if m:
    hit_rate_pct = m.group(1)
else:
    m = last(r"R4 expert-cache hits\s+\d+ of \d+ = ([0-9.]+)")
    if m:
        hit_rate_pct = f"{float(m.group(1)) * 100:.2f}"

stream_slots = ""
m = last(r"EXL3 expert stream ready \((\d+) slots/layer,")
if m:
    stream_slots = m.group(1)

spec_rounds = spec_accepted = spec_drafts = ""
m = last(r"^speculation\s+(\d+) rounds of \d+, drafts accepted (\d+) of (\d+)", re.M)
if m:
    spec_rounds, spec_accepted, spec_drafts = m.groups()

# Per-window exl3 prof lines (exl3_experts.cu:5385: the window's totals over
# its per-layer calls; one per spec round). Median per window, labelled as
# such; never merged into the per-request callback_ms column.
exl3prof_count = exl3prof_plan = exl3prof_prep = exl3prof_join = ""
exl3prof_plan_mean = exl3prof_prep_mean = exl3prof_join_mean = ""
prof_hits = re.findall(r"host elapsed plan ([0-9.]+) prep ([0-9.]+) join ([0-9.]+) ms", log)
if prof_hits:
    exl3prof_count = str(len(prof_hits))
    exl3prof_plan = f"{statistics.median(float(h[0]) for h in prof_hits):.4f}"
    exl3prof_prep = f"{statistics.median(float(h[1]) for h in prof_hits):.4f}"
    exl3prof_join = f"{statistics.median(float(h[2]) for h in prof_hits):.4f}"
    exl3prof_plan_mean = f"{statistics.mean(float(h[0]) for h in prof_hits):.4f}"
    exl3prof_prep_mean = f"{statistics.mean(float(h[1]) for h in prof_hits):.4f}"
    exl3prof_join_mean = f"{statistics.mean(float(h[2]) for h in prof_hits):.4f}"

# Per-token wall clock and host phases (--stats, generate.cpp:17982/17989).
# embed is the phase this A/B is about (the per-token table read). Required
# when timing_source is cli_stats (see breakdown_ok below); optional for a
# decode_timing row, which comes from the serve path that prints no stats.
per_token_ms = phase_ple_ms = phase_embed_ms = phase_layers_ms = ""
phase_head_ms = phase_readback_ms = phase_sample_ms = raw_phases = ""
m = last(r"^\s*per token\s+([0-9.]+) ms/token", re.M)
if m:
    per_token_ms = m.group(1)
m = last(r"^\s*token host phases\s+PLE ([0-9.]+)\s+embed ([0-9.]+)\s+LAYERS ([0-9.]+)\s+head ([0-9.]+)\s+readback ([0-9.]+)\s+sample ([0-9.]+)\s+\(sum [0-9.]+ of [0-9.]+ ms\)", re.M)
if m:
    (phase_ple_ms, phase_embed_ms, phase_layers_ms, phase_head_ms,
     phase_readback_ms, phase_sample_ms) = m.groups()
    raw_phases = m.group(0).strip()
phases_ok = bool(per_token_ms and phase_ple_ms and phase_embed_ms and phase_layers_ms
                 and phase_head_ms and phase_readback_ms and phase_sample_ms)

# Optional captures (never fail the row): token graph, ple io raw line,
# layer balance totals.
tgraph_wait_ms = tgraph_pool_ms = tgraph_flushes = tgraph_positions = ""
m = last(r"^\s*token graph\s+wait for rings ([0-9.]+)\s+pool ([0-9.]+) ms/token\s+\((\d+) flushes over (\d+) positions\)", re.M)
if m:
    tgraph_wait_ms, tgraph_pool_ms, tgraph_flushes, tgraph_positions = m.groups()
ple_io = ""
m = last(r"^\s*ple io:.*$", re.M)
if m:
    ple_io = m.group(0).strip()
layer_balance_moves = layer_balance_min = layer_balance_max = layer_balance_total_slots = ""
m = last(r"exl3 layer balance: (\d+) slot moves, final range (\d+)\.\.(\d+), total (\d+) slots")
if m:
    (layer_balance_moves, layer_balance_min, layer_balance_max,
     layer_balance_total_slots) = m.groups()

# --- verdict ---
# No callback source is required: in CLI mode neither callback line prints
# (verified on the prose1 vram/host logs, 2026-12-13), so callback_ms may be
# empty with profile_source=none on a complete row. A timing source is
# required -- the breakdown is the point of the run.
core_ok = bool(decode_tok_s and prompt_tokens and prompt_tok_s and slots_per_layer
               and vram_free_gib and output_sha256)
breakdown_ok = bool(timing_source) and (
    all(bk.values()) if timing_source == "decode_timing"
    else phases_ok and all(cli[k] for k in ("cli_wait_ms", "cli_pool_ms", "cli_host_ms", "cli_commit_ms",
                              "cli_plan_ms", "cli_actq_ms", "cli_jobs_ms", "cli_run_ms")))
good = (engine_exit == 0 and arm_confirmed and core_ok and breakdown_ok)
exit_col = engine_exit if engine_exit != 0 else (0 if good else 1)

row = dict(run=run, rep=rep, prompt=prompt, domain=domain, arm=arm, spec=spec,
           decode_tok_s=decode_tok_s, prompt_tokens=prompt_tokens,
           prompt_tok_s=prompt_tok_s, ttft_ms=ttft_ms,
           slots_per_layer=slots_per_layer, vram_free_gib=vram_free_gib,
           hit_rate_pct=hit_rate_pct, callback_ms=callback_ms,
           output_sha256=output_sha256, arm_confirmed=1 if arm_confirmed else 0,
           raw_timing=raw_timing, exit=exit_col, timing_source=timing_source,
           profile_source=profile_source, callback_launch_ms=callback_launch_ms,
           callback_primary_ms=callback_primary_ms,
           callback_finish_ms=callback_finish_ms, callback_other_ms=callback_other_ms,
           raw_profile=raw_profile, raw_dispatch=raw_dispatch,
           spec_rounds=spec_rounds, spec_accepted=spec_accepted,
           spec_drafts=spec_drafts, stream_slots_per_layer=stream_slots,
           exl3prof_count=exl3prof_count,
           exl3prof_plan_ms_window_median=exl3prof_plan,
           exl3prof_prep_ms_window_median=exl3prof_prep,
           exl3prof_join_ms_window_median=exl3prof_join,
           per_token_ms=per_token_ms, phase_ple_ms=phase_ple_ms,
           phase_embed_ms=phase_embed_ms, phase_layers_ms=phase_layers_ms,
           phase_head_ms=phase_head_ms, phase_readback_ms=phase_readback_ms,
           phase_sample_ms=phase_sample_ms, raw_phases=raw_phases,
           tgraph_wait_ms=tgraph_wait_ms, tgraph_pool_ms=tgraph_pool_ms,
           tgraph_flushes=tgraph_flushes, tgraph_positions=tgraph_positions,
           ple_io=ple_io, layer_balance_moves=layer_balance_moves,
           layer_balance_min=layer_balance_min, layer_balance_max=layer_balance_max,
           layer_balance_total_slots=layer_balance_total_slots,
           dispatch_printed_zero=dispatch_printed_zero,
           exl3prof_plan_ms_window_mean=exl3prof_plan_mean,
           exl3prof_prep_ms_window_mean=exl3prof_prep_mean,
           exl3prof_join_ms_window_mean=exl3prof_join_mean)
row.update(bk)
row.update(cli)

if not good:
    # A failed run writes a row with exit != 0 and empty metrics. Provenance and
    # the raw lines stay, so the failure can be diagnosed from the CSV alone.
    for k in ("decode_tok_s", "prompt_tokens", "prompt_tok_s", "ttft_ms",
              "slots_per_layer", "vram_free_gib", "hit_rate_pct", "callback_ms",
              "output_sha256", "callback_launch_ms", "callback_primary_ms",
              "callback_finish_ms", "callback_other_ms", "spec_rounds",
              "spec_accepted", "spec_drafts", "stream_slots_per_layer",
              "exl3prof_count", "exl3prof_plan_ms_window_median",
              "exl3prof_prep_ms_window_median", "exl3prof_join_ms_window_median",
              "per_token_ms", "phase_ple_ms", "phase_embed_ms", "phase_layers_ms",
              "phase_head_ms", "phase_readback_ms", "phase_sample_ms",
              "tgraph_wait_ms", "tgraph_pool_ms", "tgraph_flushes", "tgraph_positions",
              "layer_balance_moves", "layer_balance_min", "layer_balance_max",
              "layer_balance_total_slots", "exl3prof_plan_ms_window_mean",
              "exl3prof_prep_ms_window_mean", "exl3prof_join_ms_window_mean"):
        row[k] = ""
    for k in bk:
        row[k] = ""
    for k in cli:
        row[k] = ""
    why = (f"engine_exit={engine_exit} arm_confirmed={int(arm_confirmed)} "
           f"core_ok={int(core_ok)} breakdown_ok={int(breakdown_ok)} "
           f"timing_source={timing_source or 'none'} profile_source={profile_source or 'none'}")
    print(f"[ab15] run {run} rep={rep} prompt={prompt} arm={arm} FAILED ({why}); log kept at {log_path}", file=sys.stderr)

fields = ("run,rep,prompt,domain,arm,spec,decode_tok_s,prompt_tokens,prompt_tok_s,ttft_ms,"
          "slots_per_layer,vram_free_gib,hit_rate_pct,callback_ms,verify_ms,wait_ms,host_ms,"
          "plan_ms,actq_ms,jobs_ms,cpu_ms,stage_ms,commit_ms,draft_ms,adapt_wait_ms,"
          "adapt_join_ms,swaps_per_window,cpu_experts_ms,vram_hits_ms,pcie_ms,output_sha256,"
          "arm_confirmed,raw_timing,exit,timing_source,profile_source,callback_launch_ms,"
          "callback_primary_ms,callback_finish_ms,callback_other_ms,raw_profile,raw_dispatch,"
          "cli_wait_ms,cli_pool_ms,cli_host_ms,cli_commit_ms,cli_plan_ms,cli_actq_ms,cli_jobs_ms,"
          "cli_run_ms,cli_cpu_experts_distinct,cli_cpu_experts_routed,cli_swaps_total,"
          "cli_adapt_ms_per_round,spec_rounds,spec_accepted,spec_drafts,stream_slots_per_layer,"
          "exl3prof_count,exl3prof_plan_ms_window_median,exl3prof_prep_ms_window_median,"
          "exl3prof_join_ms_window_median,per_token_ms,phase_ple_ms,phase_embed_ms,"
          "phase_layers_ms,phase_head_ms,phase_readback_ms,phase_sample_ms,raw_phases,"
          "tgraph_wait_ms,tgraph_pool_ms,tgraph_flushes,tgraph_positions,ple_io,"
          "layer_balance_moves,layer_balance_min,layer_balance_max,layer_balance_total_slots,"
          "dispatch_printed_zero,exl3prof_plan_ms_window_mean,"
          "exl3prof_prep_ms_window_mean,exl3prof_join_ms_window_mean").split(",")
with open(csv_path, "a", newline="") as f:
    csv.DictWriter(f, fields).writerow({k: row.get(k, "") for k in fields})

print(f"[ab15] run {run} rep={rep} prompt={prompt} arm={arm} decode={row['decode_tok_s'] or '-'} tok/s "
      f"slots={row['slots_per_layer'] or '-'} free={row['vram_free_gib'] or '-'}GiB "
      f"callback={row['callback_ms'] or '-'}ms timing={timing_source or 'none'} "
      f"profile={profile_source or 'none'} arm_confirmed={int(arm_confirmed)} exit={exit_col}")
sys.exit(0 if good else 1)
PY
}

all_ok=1
run=0
for i in "${!PROMPTS[@]}"; do
    p="${PROMPTS[$i]}"
    for rep in $(seq 1 "$REPS"); do
        for arm in $(arms_for_prompt $((i + 1)) "$rep"); do
            run=$((run + 1))
            ids="$(ids_file_for "$p")"
            log="$(log_file_for "$p" "$arm" "$rep")"
            tokens="$(cat "$ids")"
            echo "[ab15] run $run rep=$rep prompt=$p arm=$arm: fresh process, MAX_NEW=$MAX_NEW SPEC=$SPEC, log=$log"
            STRATA_EXL3_EMB="$arm" STRATA_DECODE_TIMING=1 STRATA_EXL3_PROF=1 \
                TOKENS="$tokens" MAX_NEW="$MAX_NEW" SPEC="$SPEC" \
                bash "$LAUNCHER" >"$log" 2>&1
            engine_exit=$?
            if ! parse_and_append "$CSV" "$log" "$run" "$p" "$(domain_of "$p")" "$arm" "$SPEC" "$engine_exit" "$rep"; then
                all_ok=0
            fi
        done
    done
done

# --- summaries: per-prompt arm medians across reps, delta of medians,
# --- per-rep paired deltas, within-arm spread, then across prompts the
# --- median delta, favour counts with a plain sign-test style line, and
# --- the verdict. Printed and written to summary.md.
python3 - "$CSV" "$SUMMARY" "$REPS" <<'PY'
import csv, statistics, sys
from collections import defaultdict

csv_path, summary_path = sys.argv[1], sys.argv[2]
reps_arg = int(sys.argv[3]) if len(sys.argv) > 3 else 1
rows = list(csv.DictReader(open(csv_path)))
good = [r for r in rows if r["exit"] == "0"]
by_prompt = defaultdict(lambda: defaultdict(list))  # prompt -> arm -> [good rows by rep]
for r in good:
    by_prompt[r["prompt"]][r["arm"]].append(r)
for _arms in by_prompt.values():
    for _rows in _arms.values():
        _rows.sort(key=lambda r: int(r.get("rep") or 1))
max_rep = max((int(r.get("rep") or 1) for r in good), default=1)

TIMING_COMPONENTS = [
    ("verify_ms", "verify"), ("wait_ms", "GPU-reach wait"), ("host_ms", "per-layer host"),
    ("plan_ms", "plan"), ("actq_ms", "actq"), ("jobs_ms", "jobs"), ("cpu_ms", "CPU"),
    ("stage_ms", "stage"), ("commit_ms", "commit/emit"), ("draft_ms", "draft"),
    ("adapt_wait_ms", "adapt wait"), ("adapt_join_ms", "adapt join"),
    ("swaps_per_window", "swaps/window"), ("cpu_experts_ms", "CPU experts/layer-window"),
    ("vram_hits_ms", "VRAM hits/layer-window"), ("pcie_ms", "PCIe/layer-window"),
]
CLI_COMPONENTS = [
    ("cli_wait_ms", "wait for rings"), ("cli_pool_ms", "pool"), ("cli_host_ms", "host"),
    ("cli_commit_ms", "commit"), ("cli_plan_ms", "dispatch plan"),
    ("cli_actq_ms", "dispatch activation quantize"), ("cli_jobs_ms", "dispatch jobs"),
    ("cli_run_ms", "dispatch run"), ("cli_cpu_experts_distinct", "CPU experts distinct/layer (count, not ms)"),
    ("cli_cpu_experts_routed", "CPU experts routed/layer (count, not ms)"),
    ("cli_swaps_total", "adaptive tier swaps (total)"), ("cli_adapt_ms_per_round", "adaptive tier ms/round"),
    ("exl3prof_plan_ms_window_median", "exl3 prof plan ms/window (median)"),
    ("exl3prof_prep_ms_window_median", "exl3 prof prep ms/window (median)"),
    ("exl3prof_join_ms_window_median", "exl3 prof join ms/window (median)"),
    ("exl3prof_plan_ms_window_mean", "exl3 prof plan ms/window (mean)"),
    ("exl3prof_prep_ms_window_mean", "exl3 prof prep ms/window (mean)"),
    ("exl3prof_join_ms_window_mean", "exl3 prof join ms/window (mean)"),
    ("per_token_ms", "per token (wall clock ms/token)"),
    ("phase_ple_ms", "phase PLE"), ("phase_embed_ms", "phase embed"),
    ("phase_layers_ms", "phase LAYERS"), ("phase_head_ms", "phase head"),
    ("phase_readback_ms", "phase readback"), ("phase_sample_ms", "phase sample"),
    ("tgraph_wait_ms", "token graph wait for rings ms/token"),
    ("tgraph_pool_ms", "token graph pool ms/token"),
    ("tgraph_flushes", "token graph flushes"), ("tgraph_positions", "token graph positions"),
    ("layer_balance_moves", "layer balance slot moves"),
    ("layer_balance_total_slots", "layer balance total slots"),
]

def fnum(r, k):
    try:
        return float(r[k])
    except (TypeError, ValueError):
        return None

def fmt(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"

def med_col(rows_list, k):
    vals = [v for v in (fnum(r, k) for r in rows_list) if v is not None]
    return statistics.median(vals) if vals else None

def spread_col(rows_list, k):
    vals = [v for v in (fnum(r, k) for r in rows_list) if v is not None]
    return (max(vals) - min(vals)) if len(vals) >= 2 else (0.0 if vals else None)

def delta_of_medians(arms, k):
    """Delta of medians (host med - vram med) for one prompt's {arm: [rows]}."""
    a, b = med_col(arms.get("vram", []), k), med_col(arms.get("host", []), k)
    return None if a is None or b is None else b - a

def paired_deltas(arms, k):
    """Per-rep paired deltas host-vram, matched on the rep column."""
    by_rep = {arm: {r.get("rep") or "1": fnum(r, k) for r in arms.get(arm, [])}
              for arm in ("vram", "host")}
    out = []
    for rep in sorted(set(by_rep["vram"]) & set(by_rep["host"]), key=lambda x: int(x)):
        a, b = by_rep["vram"][rep], by_rep["host"][rep]
        if a is not None and b is not None:
            out.append(b - a)
    return out

def delta(arms, k):
    return delta_of_medians(arms, k)

lines = []
def out(s=""):
    lines.append(s)
    print(s)

out(f"# ab15 summary: STRATA_EXL3_EMB host vs vram, 15 prompts x 2 arms x {max_rep} rep(s) (CLI runner)")
out()
out(f"Rows: {len(rows)} total, {len(good)} exit=0, {len(rows) - len(good)} failed. "
    f"arm_confirmed=1 on {sum(r['arm_confirmed'] == '1' for r in rows)}/{len(rows)} rows. "
    f"timing_source counts: " + ", ".join(
        f"{s}={sum(r['timing_source'] == s for r in rows)}"
        for s in sorted({r["timing_source"] for r in rows})) + ". "
    f"profile_source counts: " + ", ".join(
        f"{s}={sum(r['profile_source'] == s for r in rows)}"
        for s in sorted({r["profile_source"] for r in rows})) + ".")
out(f"Per-prompt arm values are medians across reps (max rep in these rows: {max_rep}); "
    "across prompts, medians are over the per-prompt deltas of medians.")
out("Paired deltas match host and vram rows on the rep column, host - vram.")
out()
out("## Per-prompt decode (arm medians across reps; delta of medians, host - vram)")
out()
out("| prompt | domain | decode vram med | decode host med | delta of medians | paired deltas by rep | paired min | paired max | vram spread | host spread | slots vram med | slots host med |")
out("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
decode_deltas = defaultdict(list)
embed_deltas_all = []
spread_vram = []
spread_host = []
PROMPT_ORDER = [f"{d}{n}" for d in ("prose", "math", "science", "creative", "code") for n in (1, 2, 3)]
for p in [x for x in PROMPT_ORDER if x in by_prompt] + sorted(set(by_prompt) - set(PROMPT_ORDER)):
    arms = by_prompt[p]
    if not arms.get("vram") or not arms.get("host"):
        dom = arms.get("vram", arms.get("host", [{}]))[0].get("domain", "")
        out("| " + " | ".join([p, dom, "incomplete (one arm missing or failed)"] + [""] * 9) + " |")
        continue
    dom = arms["vram"][0]["domain"]
    d = delta_of_medians(arms, "decode_tok_s")
    decode_deltas[dom].append(d)
    decode_deltas["all"].append(d)
    paired = paired_deltas(arms, "decode_tok_s")
    ed = delta_of_medians(arms, "phase_embed_ms")
    if ed is not None:
        embed_deltas_all.append(ed)
    sv, sh = spread_col(arms["vram"], "decode_tok_s"), spread_col(arms["host"], "decode_tok_s")
    if sv is not None:
        spread_vram.append(sv)
    if sh is not None:
        spread_host.append(sh)
    out(f"| {p} | {dom} | {fmt(med_col(arms['vram'], 'decode_tok_s'))} | "
        f"{fmt(med_col(arms['host'], 'decode_tok_s'))} | {fmt(d, 2)} | "
        f"{', '.join(fmt(x, 2) for x in paired)} | {fmt(min(paired) if paired else None, 2)} | "
        f"{fmt(max(paired) if paired else None, 2)} | {fmt(sv, 2)} | {fmt(sh, 2)} | "
        f"{fmt(med_col(arms['vram'], 'slots_per_layer'), 0)} | {fmt(med_col(arms['host'], 'slots_per_layer'), 0)} |")
out()

def median_table(title, components, key_tok):
    out(f"## {title}")
    out()
    out("| prompt | " + " | ".join(lbl for _, lbl in components) + " |")
    out("| --- | " + " | ".join("---" for _ in components) + " |")
    per_domain = defaultdict(lambda: defaultdict(list))
    overall = defaultdict(list)
    order = [x for x in PROMPT_ORDER if x in by_prompt] + sorted(set(by_prompt) - set(PROMPT_ORDER))
    for p in order:
        arms = by_prompt[p]
        if not arms.get("vram") or not arms.get("host"):
            continue
        cells = []
        for col, _ in components:
            d = delta_of_medians(arms, col)
            cells.append(fmt(d, 3))
            if d is not None:
                overall[col].append(d)
                per_domain[arms["vram"][0]["domain"]][col].append(d)
        out(f"| {p} | " + " | ".join(cells) + " |")
    out()
    out("Median delta (host - vram) over prompts:")
    out()
    out("| component | all prompts | " + " | ".join(sorted(per_domain)) + " |")
    out("| --- | --- | " + " | ".join("---" for _ in sorted(per_domain)) + " |")
    for col, lbl in components:
        med_all = statistics.median(overall[col]) if overall[col] else None
        cells = []
        for dom in sorted(per_domain):
            vals = per_domain[dom][col]
            cells.append(fmt(statistics.median(vals), 3) if vals else "")
        out(f"| {lbl} | {fmt(med_all, 3)} | " + " | ".join(cells) + " |")
    out()

has_timing = any(r["timing_source"] == "decode_timing" for r in good)
has_cli = any(r["timing_source"] == "cli_stats" for r in good)
if has_timing:
    median_table("Per-prompt breakdown deltas (delta of arm medians across reps, host - vram; decode-timing line)", TIMING_COMPONENTS, "decode_tok_s")
if has_cli:
    median_table("Per-prompt breakdown deltas (delta of arm medians across reps, host - vram; CLI --stats lines)", CLI_COMPONENTS, "decode_tok_s")
    _dz = sum(1 for r in good if r.get("dispatch_printed_zero") == "1")
    if _dz:
        out(f"Note: the dispatch line printed all zeros on {_dz} successful row(s) "
            f"(dispatch_printed_zero=1). Those are printed zeros, not a measurement "
            f"that dispatch costs nothing; do not read the dispatch deltas above as times.")
        out()
if not has_timing and not has_cli:
    out("No breakdown source (decode-timing or CLI stats) on any successful row.")
    out()

out("## Across prompts: decode delta of medians (host - vram), tok/s")
out()
_all = [d for d in decode_deltas["all"] if d is not None]
med_all = statistics.median(_all) if _all else None
out(f"- all prompts (n={len(_all)}): median {fmt(med_all)}")
for dom in sorted(d for d in decode_deltas if d != "all"):
    vals = [d for d in decode_deltas[dom] if d is not None]
    out(f"- {dom} (n={len(vals)}): median {fmt(statistics.median(vals) if vals else None)}")
pos = sum(1 for d in _all if d > 0)
neg = sum(1 for d in _all if d < 0)
tie = sum(1 for d in _all if d == 0)
out(f"- favour host (delta > 0): {pos} prompts; favour vram: {neg}; tie: {tie} (n={len(_all)})")
out(f"- sign-test style: {pos} of {len(_all)} prompts positive; under no effect the "
    f"expected count is {len(_all) / 2:g} of {len(_all)}. (Plain count, no p-value.)")
out()
out("## Across prompts: embed phase delta of medians (phase_embed_ms, host - vram; lower is better)")
out()
_emb_pos = sum(1 for d in embed_deltas_all if d > 0)
_emb_neg = sum(1 for d in embed_deltas_all if d < 0)
_emb_tie = sum(1 for d in embed_deltas_all if d == 0)
_med_emb = statistics.median(embed_deltas_all) if embed_deltas_all else None
out(f"- all prompts (n={len(embed_deltas_all)}): median {fmt(_med_emb, 3)} ms")
out(f"- favour host (embed delta < 0, host phase lower): {_emb_neg} prompts; "
    f"favour vram: {_emb_pos}; tie: {_emb_tie} (n={len(embed_deltas_all)})")
out(f"- sign-test style: {_emb_neg} of {len(embed_deltas_all)} prompts favour host "
    f"(lower embed on host); under no effect the expected count is "
    f"{len(embed_deltas_all) / 2:g} of {len(embed_deltas_all)}. (Plain count, no p-value.)")
out()
out("## Within-arm run-to-run spread (max-min decode tok/s across reps, per prompt)")
out()
_spread_note = " (R=1 here: spread is 0 by construction with one run per arm.)" if max_rep < 2 else ""
out(f"- median spread across prompts: vram {fmt(statistics.median(spread_vram) if spread_vram else None)} tok/s, "
    f"host {fmt(statistics.median(spread_host) if spread_host else None)} tok/s "
    f"(per-prompt spreads are in the decode table above){_spread_note}")
out()
expected_rows = 30 * reps_arg
complete = (len(rows) == expected_rows and len(good) == expected_rows
            and all(r["arm_confirmed"] == "1" for r in rows))
out("## Data-completeness verdict")
out()
out(f"{'PASS' if complete else 'FAIL'}: {expected_rows} rows exit=0 and arm confirmed on every row"
    f" (got {len(good)}/{expected_rows} exit=0 of {len(rows)} rows, arm_confirmed=1 on {sum(r['arm_confirmed'] == '1' for r in rows)}/{len(rows)})."
    " This verdict covers data completeness only; whether the decode delta and its"
    " breakdown favour host is read from the tables above.")
out()

with open(summary_path, "w") as f:
    f.write("\n".join(lines))
print(f"[ab15] summary written to {summary_path}")
PY

(( all_ok )) || { echo "[ab15] completed with failed runs; see results.csv exit column" >&2; exit 1; }
echo "[ab15] done: $CSV"
