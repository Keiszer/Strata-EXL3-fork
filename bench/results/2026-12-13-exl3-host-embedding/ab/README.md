# A/B: token embedding in VRAM vs pinned host RAM (`STRATA_EXL3_EMB`)

Measures the plan's adoption test (plan.md, "Measurement protocol"):
arm A `STRATA_EXL3_EMB=vram` against arm B `STRATA_EXL3_EMB=host`, everything
else identical. No numbers live here yet — this harness has not been run when
written, and the docs make no speed claim until its medians exist.

## Arms

| arm | `env.STRATA_EXL3_EMB` |
| --- | --- |
| vram | `vram` (today's path) |
| host | `host` (table in pinned host RAM) |

Both arms are generated from `qwen38-pruned.json` by `ab.sh`, inheriting
the user's tuning in its `args` exactly as they are — `--expert-cache 105`,
`--expert-ram-cache 0`, `--max-context 204800`, `--kv-resident 20480`,
`--kv int8`, `--prefill 8192`, `--vram-reserve-mib 128`, `--draft dflash2`,
`--spec 6`, `--draft-conf 0.50` — and changing nothing in them (the script
only asserts `--draft dflash2` and `--spec 6` are present). Only the
embedding placement differs: `env.STRATA_EXL3_EMB`, plus
`STRATA_EXL3_PROF=1` in both arms and the per-run log path. The script
asserts the two archived templates
(`vram.json`, `host.json`, rewritten on each real run) differ only in
`env.STRATA_EXL3_EMB` and the log path, and that `exe`/`cwd`/`tokenizer`/`log`
point into this copy of the tree, never `Strata-EXL3-clean`. Each run launches
through `examples/qwen38-pruned-config.sh` with `STRATA_CONFIG` pointing at a
per-run copy whose only change from the arm template is the per-run log path,
fresh server process per run, `HOST=127.0.0.1`, then the server is stopped.

`STRATA_EXL3_PROF=1` is set in **both** arms. It is instrumentation (it prints
the hit-rate and callback lines), not the treatment, and it may perturb
timing — the CSV numbers are therefore PROF-on for both arms equally.

## How to run

```sh
bench/results/2026-12-13-exl3-host-embedding/ab/ab.sh --dry-run   # commands + template diff, launches nothing
bench/results/2026-12-13-exl3-host-embedding/ab/ab.sh             # the real A/B
```

Run it without an outer lock: the script holds one `flock` on
`~/strata-bench.lock` for the whole run. Arms are interleaved ABBA
(`vram host host vram`, repeated) because this machine has a slow/fast regime
(CONTINUE.md: ~31% spread); 5 fresh processes per arm, 10 rows total. A real
run starts `results.csv` fresh and overwrites the per-run logs. Overrides:
`AB_PORT` (default 8085), `READY_TIMEOUT_S` (default 900).

Each run sends one fixed request: model from the config, prompt "Explain how
a database index speeds up a query, in a few sentences.", `max_tokens: 256`,
`temperature: 0`, non-streaming.

Outputs in this directory: `results.csv`, `vram.json`/`host.json` (archived
templates), and per run `<arm>-<n>.serve.log`, `<arm>-<n>.engine.log`,
`<arm>-<n>.response.json`.

## What is parsed per run

From the per-run engine log (the config's `log`):

- `EXL3 expert cache auto: 9.16 GiB free -> 121 slots/layer` — free VRAM and
  slots/layer (example from the RX 9070 verification logs).
- `EXL3 expert stream ready (121 slots/layer, ...)` — corroboration of slots.
- Decode tok/s: generate mode prints
  `decode 256 tokens in 3259.0 ms -> 78.55 tok/s` and, with spec,
  `speculation 90 rounds of 6, drafts accepted 165 of 334 (0.494), ...`.
  Launched through the server, the engine instead prints per request
  `strata serve: prompt ... generated in <ms> (<tok/s>), drafts accepted <a> of <b>, ...`;
  the script tries the generate-mode lines first, then this serve-mode line.

From the serve log when profiling (searched there first, then the engine log —
the server sends the engine's stderr to the config `log`, `serve/server.py:809`,
so that is normally where these lines land):

- `strata serve: decode expert cache hit rate: <pct>% (<hits> hits / <lookups> lookups)`
- `strata EXL3 request profile: ...; callback <ms> ms = launch ...`

`accepted_per_token` is drafts accepted divided by the 256 generated tokens.
It is reported for the human call with no numeric PASS threshold (see
acceptance criteria below); the direction expected is that the host arm is
not lower than the vram arm.
`text_sha256` is the SHA-256 of the generated message text.
`template_diff_sha256` is the SHA-256 fingerprint of the unified template
diff between `vram.json` and `host.json`; the script writes the same
fingerprint into every `results.csv` row, so the "only one variable
changed" claim travels with the data.

`results.csv` columns:
`run,arm,decode_tok_s,slots_per_layer,vram_free_gib,hit_rate_pct,callback_ms,accepted_per_token,text_sha256,template_diff_sha256,exit`

## Acceptance criteria (machine-checkable from the CSVs alone)

PASS iff all of:

1. Exactly 10 rows, 5 per arm, every `exit=0`, no empty metric fields.
2. The template-diff assertion passed (only `env.STRATA_EXL3_EMB` and log
   differ) — the script prints it and refuses to run otherwise — and its
   fingerprint (`template_diff_sha256`) is present and identical in every
   row.
3. Median `slots_per_layer` (host) − median `slots_per_layer` (vram) ≥ 14
   (plan gate: ~16 expected; 1,184 MiB at 1.50 MiB/slot on the RX 9070 is
   ~808 slots, ~16.8/layer).
4. Median `decode_tok_s` (host) ≥ median (vram) — not slower — **and**
   median `hit_rate_pct` (host) > median (vram), strictly (plan.md).
5. This is the spec-on arm, so raw ids may differ between arms (plan gate 3):
   compare `accepted_per_token` medians, not just ids — but that comparison
   is reported for the human call and carries no numeric PASS threshold.
   `text_sha256` is recorded for the separate `SPEC=0` greedy determinism
   gate, where the ids must be identical across arms (plan gate 2).

If PASS, flipping the default to `auto` is a separate change carrying these
medians in its subject (plan.md). If FAIL, `vram` stays the default.
