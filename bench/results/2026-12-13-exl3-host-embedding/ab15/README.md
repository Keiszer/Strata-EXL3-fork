# ab15: embedding placement, 15 prompts, CLI runner

A/B of the new embedding-placement switch on Qwen3.8-Flash-Next EXL3
(Coder-pruned): arm `vram` keeps the token embedding in VRAM, arm `host`
keeps it in pinned host RAM (`STRATA_EXL3_EMB=host`). Fifteen prompts,
`--reps` replicates per prompt per arm (default 1; `--reps 3` is 3 runs per
prompt per arm, 90 total), 128 generated tokens, decode throughput and the
token-generation pipeline breakdown recorded per run. An `--reps 1` run has
been done (2026-12-13, logs beside this file); the `--reps 3` run is the
replication run this harness now supports. It makes no speed claim beyond
what its own `results.csv` and `summary.md` contain.

## Why the CLI runner and not the serve path

The 15 inputs are token-id sequences, not text:
`bench/results/2026-12-12-qwen38-pruned-rx9070/kl/inputs/{prose,math,science,creative,code}{1,2,3}.ids`,
96 ids each (counted in the files). The serve path takes text and would
retokenize them, so it cannot reproduce these prefixes. The harness drives
the CLI runner instead: `examples/qwen38-pruned-pinned.sh` with
`TOKENS=<ids from the file>`, which the engine takes verbatim as `--tokens`.
It is the same launcher the existing fp16/database generation logs were
produced with. The launcher `exec`s `build-hip/strata` from this copy of
the tree and passes the environment through, so the arm's
`STRATA_EXL3_EMB` reaches the engine unchanged.

Domains are the prompt categories: prose, math, science, creative, code,
three prompts each.

## Arms and interleaving

Everything is identical except `STRATA_EXL3_EMB`:

| arm | `STRATA_EXL3_EMB` |
| --- | --- |
| vram | `vram` |
| host | `host` |

Per run, in a fresh process:

```sh
STRATA_EXL3_EMB=<arm> STRATA_DECODE_TIMING=1 STRATA_EXL3_PROF=1 \
TOKENS="$(cat <ids file>)" MAX_NEW=128 SPEC=6 \
bash examples/qwen38-pruned-pinned.sh > <per-run log> 2>&1
```

`SPEC=6` is the generation studies' setting. `STRATA_DECODE_TIMING=1` and
`STRATA_EXL3_PROF=1` are set in both arms: instrumentation, not treatment.
Replicates: `--reps N` (default 1) runs each (prompt, arm) pair N times,
each in a fresh process under the same single flock: 15 × 2 × N runs (30 at
N=1, 90 at N=3), numbered in execution order, with a `rep` column (1..N) on
every row.

Arm order within a prompt is set by (rep + prompt index) parity, prompt
index 1-based in the order prose1–3, math1–3, science1–3, creative1–3,
code1–3: vram runs first when the sum is even, host first when it is odd.

| prompt index | rep 1 | rep 2 | rep 3 |
| --- | --- | --- | --- |
| odd (1, 3, 5, …) | vram, host | host, vram | vram, host |
| even (2, 4, 6, …) | host, vram | vram, host | host, vram |

So at `--reps 3` every prompt runs in both orders (twice in its majority
order, once in the other), and at `--reps 1` this is the original
ABBA-within-prompt alternation (prompt 1: vram, host; prompt 2: host,
vram). Why: this machine has a documented slow/fast regime (CONTINUE.md),
so runs minutes apart can land in different regimes. Adjacent arm pairs
keep both arms in the same regime window, and flipping which arm goes
first by rep means neither arm is always first (or always second, right
after the other arm) within a prompt across reps. GPU work is serialized by one `flock` on
`~/strata-bench.lock` held for the whole script, so invoke `ab15.sh`
without an outer lock (CONTINUE.md: scripts with their own flock are
invoked without an outer lock). No other lock is taken.

## How to run

```sh
bench/results/2026-12-13-exl3-host-embedding/ab15/ab15.sh --dry-run           # the 30 commands + every pattern; launches nothing, takes no lock, writes nothing
bench/results/2026-12-13-exl3-host-embedding/ab15/ab15.sh --dry-run --reps 3  # the 90 commands; same guarantees
bench/results/2026-12-13-exl3-host-embedding/ab15/ab15.sh                     # the real A/B at --reps 1 (30 runs)
bench/results/2026-12-13-exl3-host-embedding/ab15/ab15.sh --reps 3             # the real A/B at --reps 3 (90 runs)
```

Outputs in this directory: `results.csv`, `summary.md`, and one log per
run (`<prompt>-<arm>-r<rep>.log`, e.g. `prose1-host-r2.log`). Nothing is
overwritten silently: an existing `results.csv`, `summary.md`, or per-run
log (including the pre-reps `<prompt>-<arm>.log` naming) is moved to
`<name>.prev-<timestamp>` with a printed line, once at script start — not
per rep. A
failed run writes a row with `exit` != 0 and empty metrics (the raw lines
and provenance columns stay, so the failure can be diagnosed from the CSV
alone), and the script exits 1 after the summaries if any row failed.

At the end the script prints the summaries and writes the same text to
`summary.md`. Reading it:

- Per prompt: each arm's median decode tok/s across reps, the delta of
  medians (host − vram), the per-rep paired deltas (host and vram rows
  matched on the `rep` column) with their min and max, the within-arm
  spread per arm (max − min decode tok/s across reps — what R=3 bought
  you), and median slots/layer per arm.
- Across the 15 prompts: the median delta of medians for decode, overall
  and per domain; how many prompts favour host, vram, or tie; and a plain
  sign-test style line (k of n prompts positive, expected n/2 — 7.5 of 15
  — under no effect; a count, not a p-value). The same block for the
  embed phase (`phase_embed_ms`, lower is better: favouring host means
  the host embed phase is lower). The median within-arm spread across
  prompts is printed next to these, so the delta is never read alone.
- Breakdown tables: per prompt, the delta of arm medians across reps
  (host − vram) for each component, then the median of those deltas over
  prompts, overall and per domain.

Honest limit: n=3 medians reduce run-to-run noise, but they still cannot
resolve a 1–2% decode effect if the within-arm spread is larger than
that. The spread columns are there so the reader can see whether it is.

## Arm confirmation

The arm must be verifiable from the log, or the row fails. In
`src/program/generate.cpp` the host block runs only when the value is not
`vram` (:4283), and on a successful host load it prints (:4337):

```
strata generate: EXL3 token embedding 1212 MiB in pinned host RAM (freed for the expert cache); STRATA_EXL3_EMB=vram keeps it in VRAM
```

(the MiB count is the table size as printed; 1,184 MiB on the 2.5 bpw
Coder-pruned model per the comment at :4275). Confirmation rules:

- `host`: the line above, with `pinned host RAM (freed for the expert
  cache)`, must appear. A line saying `in VRAM` does not confirm host.
- `vram`: no `EXL3 token embedding ... MiB in` line anywhere in the log
  (the block is skipped for `vram`, so it prints nothing).

`arm_confirmed` is 1 or 0 per row.

## What is parsed per run

Patterns are the verbatim `fprintf`/`printf` shapes in the engine source
(`--dry-run` prints every pattern). Last match wins.

Required (row fails without them):

- decode tok/s — `--stats` line, `generate.cpp:17929`:
  `decode <n> tokens in <ms> ms -> <tok/s> tok/s`
- prompt tokens and prompt tok/s — `generate.cpp:17932`:
  `prefill <n> tokens in <ms> ms -> <tok/s> tok/s (time to first token <ttft> ms)`.
  The token count printed there is `n_prompt - 1`, so 95 for our 96-id
  prompts; that is the engine's own definition and is recorded as printed.
  Fallback: the stderr prefill line at :17118 (no TTFT then).
- slots/layer and free VRAM — `src/kernels/cuda/exl3_experts.cu:2148`:
  `EXL3 expert cache auto: <free> GiB free -> <slots> slots/layer`
- a breakdown source (decode-timing line or CLI stats lines; see below).
  When the source is the CLI stats lines, the per-token host phases are
  required too: `per token <X> ms/token` and `token host phases PLE <ple>
  embed <embed> LAYERS <layers> head <head> readback <readback> sample
  <sample> (sum ...)` (:17982/:17989), recorded as `per_token_ms` and
  `phase_*_ms` (raw line in `raw_phases`). `embed` is the per-token table
  read this A/B is about. On a decode-timing row they are optional (the
  serve path prints no `--stats` block).
  Callback ms is recorded when a callback line is printed but is **not**
  required in CLI mode: on the real prose1 vram/host logs of 2026-12-13
  (RX 9070, `STRATA_EXL3_PROF=1`) neither callback line appears, so
  `profile_source=none` with empty callback columns is a complete row
- `output_sha256` — SHA-256 of the generated token-id list as printed on
  the `output  :` line (:17925), space-separated ids exactly as printed.

Optional (recorded when present, never fail the row):

- hit rate — serve line `decode expert cache hit rate: <pct>%` (:16837),
  or the CLI `R4 expert-cache hits ... = <fraction>` (:18029; the column
  holds percent)
- `EXL3 expert stream ready (<slots> slots/layer, ...)` (:7954) — slots
  corroboration, recorded in `stream_slots_per_layer`
- spec rounds/accepted — `speculation <r> rounds of 6, drafts accepted
  <a> of <d>` (:17808)
- per-window `exl3 prof ... M=... routes=... groups=...; host elapsed plan
  <p> prep <q> join <j> ms` (`src/kernels/cuda/exl3_experts.cu:5385`: the
  window's totals over its per-layer calls, one line per spec round).
  Recorded as `exl3prof_count` plus the mean and median of plan/prep/join
  per window (`exl3prof_plan_ms_window_mean` /
  `exl3prof_plan_ms_window_median`, etc.). Per-window values,
  labelled as such; never merged into `callback_ms`, which is one whole
  request. In the prose1 logs of 2026-12-13 there are 62 such lines on
  vram and 58 on host, matching the spec rounds printed in the same logs
- token graph — `token graph  wait for rings <w>  pool <p> ms/token
  (<n> flushes over <m> positions)` (:18043), recorded as `tgraph_*`
- the `ple io: ...` line (:17995), recorded raw in `ple_io`
- layer balance — `exl3 layer balance: <moves> slot moves, final range
  <lo>..<hi>, total <total> slots` (`exl3_experts.cu:1568`), recorded as
  `layer_balance_*`

Columns: the required set is
`run,rep,prompt,domain,arm,spec,decode_tok_s,prompt_tokens,prompt_tok_s,ttft_ms,slots_per_layer,vram_free_gib,hit_rate_pct,callback_ms,verify_ms,wait_ms,host_ms,plan_ms,actq_ms,jobs_ms,cpu_ms,stage_ms,commit_ms,draft_ms,adapt_wait_ms,adapt_join_ms,swaps_per_window,cpu_experts_ms,vram_hits_ms,pcie_ms,output_sha256,arm_confirmed,raw_timing,exit`,
plus provenance and split columns (`timing_source`, `profile_source`,
`callback_launch_ms`, `callback_primary_ms`, `callback_finish_ms`,
`callback_other_ms`, `raw_profile`, `raw_dispatch`, the `cli_*` CLI-stats
columns, `spec_rounds`, `spec_accepted`, `spec_drafts`,
`stream_slots_per_layer`, `exl3prof_count`,
`exl3prof_plan_ms_window_median`, `exl3prof_prep_ms_window_median`,
`exl3prof_join_ms_window_median`, `per_token_ms`, `phase_ple_ms`,
`phase_embed_ms`, `phase_layers_ms`, `phase_head_ms`, `phase_readback_ms`,
`phase_sample_ms`, `raw_phases`, `tgraph_wait_ms`, `tgraph_pool_ms`,
`tgraph_flushes`, `tgraph_positions`, `ple_io`, `layer_balance_moves`,
`layer_balance_min`, `layer_balance_max`, `layer_balance_total_slots`,
`dispatch_printed_zero`, `exl3prof_plan_ms_window_mean`,
`exl3prof_prep_ms_window_mean`, `exl3prof_join_ms_window_mean`).
Breakdown columns are named after the fields
the engine prints, and the raw line is kept in `raw_timing` (and
`raw_profile` / `raw_dispatch` / `raw_phases`), so nothing is lost if a
name changes. One flag needs reading care: `dispatch_printed_zero=1`
means the dispatch line printed all four values as `0.000` — in both
prose1 logs of 2026-12-13 it does. That is a printed zero, not a
measurement that dispatch costs nothing; `summary.md` repeats this note
next to the dispatch deltas whenever the flag is set.

### Source note: two named lines are serve-only in this source

The decode-timing line the breakdown was specified from
(`strata decode timing: ... verify ... (GPU-reach wait ... + per-layer
host ... [plan ... actq ... jobs ... CPU ...] + stage ...) +
commit/emit ... + draft ...; per layer-window: CPU experts ... VRAM hits
... PCIe ...; adapt wait ... join ..., <swaps/window>`,
`generate.cpp:16590`) and the EXL3 request profile line
(`strata EXL3 request profile: ...; callback <ms> ms = launch ... +
primary ... + finish ... + other ...`, `generate.cpp:1207`, called only
at :16586) both sit inside the `if (o.serve)` block (:9934–:16974). The
CLI generate path after that block does not print them, so a CLI run
cannot supply them. Their CLI equivalents, printed by `--stats` in the
generate path, carry the same quantities:

- breakdown: `verify window  wait for rings ... pool ... host ...
  commit ... ms/round; CPU experts ... distinct / ... routed per layer`
  (:17836) and `dispatch  plan ... activation quantize ... jobs ... run
  ... ms/round` (:17849), plus the optional `adaptive tier` line (:17853)
- callback: the destructor's `strata generate: EXL3 callback profile
  (<n> layer-calls): host elapsed per call callback ... = peer launch ...
  + primary service ... + peer finish ... + other ...` (:1230), gated on
  `STRATA_EXL3_PROF=1`

The parser therefore takes the named line first and the CLI equivalent
second, and records which supplied each group in `timing_source`
(`decode_timing` or `cli_stats`) and `profile_source`
(`request_profile` or `callback_profile`, or `none` when neither line
prints). A row fails only if no breakdown source is present; no callback
source is required in CLI mode. That is measured, not assumed: in the
real prose1 vram/host CLI logs of 2026-12-13, run with
`STRATA_EXL3_PROF=1`, the verify-window line is present in both logs and
no callback-profile or request-profile line is present in either, so
the rows complete with `profile_source=none`. The CLI-stats
fields are not identical to the decode-timing fields (per round, not per
window; `pool`/`host`/`run` in place of `per-layer host`/`stage`/`CPU`;
expert counts where the timing line has ms), so they are kept in their
own `cli_*` columns and never merged into the decode-timing columns.
`summary.md` keeps the two breakdowns in separate tables (the `exl3 prof`
per-window mean/median and the per-token host phases, embed included,
appear in the CLI-stats table, labelled per window / per token).
To require the named serve breakdown line strictly instead, tighten
`breakdown_ok` in `parse_and_append` in `ab15.sh` — on this source that
would fail every CLI row, which is why the equivalent is accepted and
labelled rather than hidden. The callback profile stays optional by
the same real-log evidence above.

## What a PASS looks like

Machine-checkable from `results.csv` and `summary.md` alone:

1. 15 × 2 × reps rows (30 at `--reps 1`, 90 at `--reps 3`), all `exit=0`,
   `arm_confirmed=1` on every row (host lines present on host rows, no
   embedding line on vram rows), with `rep` covering 1..reps for every
   prompt and arm.
2. No missing required metric on any row: decode tok/s, prompt
   tokens/tok/s, slots/layer and GiB free, and a breakdown from one
   labelled source (`timing_source` the same on both arms of a prompt
   for the delta to be meaningful; on `cli_stats` rows that includes
   `per_token_ms` and all six `phase_*_ms`, embed among them). Callback
   columns may be empty with
   `profile_source=none` in CLI mode (see the source note).
3. `slots_per_layer` higher on host than vram on the same prompt — the
   table is 1,184 MiB on this model (248,320 × 2,560 BF16, `generate.cpp:4275`),
   about 17 slots/layer at 1.50 MiB per slot (plan.md, measured on the
   RX 9070 verification logs). The slot delta is printed per prompt.
4. A decode delta (host − vram, tok/s) with its sign, per prompt (delta of
   arm medians, with per-rep paired deltas and within-arm spreads beside
   it) and as a median across prompts overall and by domain, with the
   favour counts and sign-test style line and the breakdown deltas
   explaining where the time went or was saved. There is no numeric
   threshold in this harness; the sign and the breakdown are the result,
   and whether it justifies changing any default is a separate decision
   carrying these numbers (plan.md adoption test).

If a run cannot confirm its arm or a required metric is missing, that row
is failed with empty metrics and the verdict line in `summary.md` says
FAIL. No claim is made from failed rows.
