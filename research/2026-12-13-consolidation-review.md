# Review: step-1 state consolidation (`work/embhost-base-2026-12-13`)

Read-only review of the consolidation described in
`research/2026-12-13-state-consolidation.md` (Findings 3–5, Recommended approach).
No files were edited, nothing was run on the GPU (the live embhost server on
:8085 was only observed via `ss`/`ps`), all commands foreground and < 15 s.

**Verdict: REVISE** — two minor, implementer-fixable revisions (R1 duplicate
README, R2 `logs/` first-launch blocker). Everything else passes; no source,
number, or provenance problems were found.

## Per-criterion verdicts

### A. Worktree / branch / HEAD — PASS
- `git -C Strata-EXL3-embhost worktree list` shows both trees at `60a9eb3`:
  embhost `[amd-exl3-community]`, work `[work/embhost-base-2026-12-13]`.
- Work HEAD = `60a9eb3196e303fd9ba234d1fee1f2c79cd20e71`, branch
  `work/embhost-base-2026-12-13`, `rev-list --count 60a9eb3..HEAD` = **0**,
  staged set empty. Nothing committed.

### B. Copied files byte-identical, no scratch — PASS
sha256 compared work vs embhost, zero mismatches:
- `examples/qwen38-pruned-pinned.sh` (1 file) ✓
- `bench/results/2026-12-13-exl3-host-embedding/prompts/*` (6 files) ✓
- `data/qwen38-coder-tokenizer/**`: work has exactly the 5 live files
  (`chat_template.jinja`, `merges.txt`, `token_type.json`, `tokenizer.json`,
  `vocab.json`), all hash-equal; embhost's extra
  `chat_template.jinja.bak-20261213-083500` correctly **not** copied ✓
- `bench/…/agents/*` untracked reports + wait.json: all 11 files
  (`doc-review{,2}`, `taskE-{fix,implementer,reps}` `.report.txt`/`.wait.json`
  plus `taskE-implementer.txt`) hash-equal to embhost ✓
- `research/2026-12-13-state-consolidation.md` hash-equal to embhost's copy ✓
- Scratch absent from work: `find` for `*.prev-*` and
  `humaneval/smoke*` under the bench dir → 0 hits; no `*.bak*` under `data/` ✓

### C. `qwen38-pruned.json` — PASS with one defect (R2)
- Valid JSON both sides; work file with `Strata-EXL3-work`→`Strata-EXL3-embhost`
  substituted is **byte-identical** to embhost's (normalized diff empty).
  0 occurrences of `Strata-EXL3-embhost` remain; 10 root lines rewritten
  (`exe`, `cwd`, `tokenizer`, exl3/PLE/draft-model args, `--expert-profile`,
  `STRATA_DF2_VOCAB`, `STRATA_EXL3_DENSE_Q8_FILE`, `log`).
- Hand edits preserved vs HEAD: `--max-context 524288`, `--kv k8v4`,
  `--expert-cache 113`, `--resident-experts`, `"STRATA_EXL3_EMB": "host"`,
  `"STRATA_DECODE_TIMING": "1"`, `"STRATA_CACHE_MESSAGE_BOUNDARY": "1"`.
- Referenced paths exist: `exe` (built, see G), `cwd`, tokenizer dir, both
  model paths, `data/expert-profile-coder.bin`, `data/dflash2_vocab_en_code.bin`,
  dense-Q8 safetensors, all 3 `lib_dirs` ✓
- **Exception:** `log` = `…/Strata-EXL3-work/logs/engine.log`; `logs/` does not
  exist in the worktree. It is created by the launcher only on the
  regeneration branch (`examples/qwen38-pruned-config.sh:130`,
  gated at `:50` on absent/`STRATA_REGEN=1`); on the normal present-JSON path
  the launcher just echoes and execs the server (`:145-157`), and
  `serve/server.py:809` does `open(log, "a")` with no parent mkdir anywhere
  in that path → first launch from this worktree crashes with
  `FileNotFoundError` until someone runs `mkdir -p logs`. See R2.

### D. `.gitignore` — PASS
Diff vs HEAD is exactly: blank line, comment
`# local coordination lock and superseded bench-run archives (runtime state, not source)`,
`/.build.lock`, `*.prev-*`. Verified effective:
`git check-ignore -v` hits `.gitignore:84` for `.build.lock` and `:85` for a
`*.prev-*` sample; worktree has no `.build.lock` file.

### E. RDNA patch + READMEs — PASS on content, REVISE on duplication (R1)
- `bench/…/rdna-dirty-2026-12-12.patch` is **byte-identical** to
  `git -C Strata-EXL3-RDNA diff` (14,568 B, sha256
  `31b1200f92d568faabfafef3affb3e60543a185526e42a244f71add55438269c` both) ✓
- Both READMEs are identical (sha256 prefix `d6a2f90a1c82`), titled
  "saved, not applied", correctly state not-applied, RDNA HEAD `ff0f568…`,
  the two unique pieces (ctor fix + band-8 test; `STRATA_EXL3_TIME` split),
  and the subsumed pruned-geometry hunks ✓
- `git apply --check` against the worktree fails exactly on the three
  subsumed files CONTINUE.md names (`exl3_pack.hpp`, `exl3_pack.cpp`,
  `generate.cpp`) ✓
- **Keep `rdna-dirty-2026-12-12.README.md`, drop `bench/…/README.md`:**
  the prefixed name matches the patch and says what it describes; a bare
  `README.md` at the bench-dir root reads as a bench overview it is not.
  CONTINUE.md's "(+ its `README.md`)" must then point at the kept name. See R1.

### F. CONTINUE.md accuracy — PASS (no wrong numbers found)
Spot-checked ≥15 claims against commit messages `61d95af..60a9eb3`,
`ab15/summary.md`, `sweep/summary.md`, `humaneval/` results, the embhost
(2026-12-12) CONTINUE.md, and the pool README — all match:
1. Embedding table 248,320×2,560 BF16 = 1,212.5 MiB (1.18 GiB), 5,120 B rows (`61d95af`) ✓
2. `auto` gate `STRATA_EXL3_EMB_MIN_MIB` 128 + single-GPU; engine default stays VRAM, live config `host` (`61d95af`, json) ✓
3. A/B 90/90 exit 0, arm proven, 113→130 slots/layer, +1.18 GiB (`dc5fae2`, `ab15/summary.md:3,11-25`) ✓
4. Embed phase 0.352→0.095 ms/token median, 15/15 favour host (`dc5fae2`; `ab15/summary.md:71,96-100`) ✓
5. Decode unresolved: pooled 74.32 vs 73.68 tok/s, delta-of-medians +1.97, 12/15 favourable, paired −30.7%…+56.1% median +2.1% 25/45 positive (`dc5fae2`) ✓
6. Sweep bests code 99.3 / prose 79.7 / report-control 85.9, controls 83.0/50.8, guard <20% distinct or repeated 8-span, 9/36 dropped (`e5314e7`, `sweep/summary.md:3,7-16,28`) ✓
7. "4/6 prose+report reps at conf 0.70 dropped": prose 0.70 dropped 2 (`sweep/summary.md:14`), report 0.70 dropped 2 (`e5314e7`) ✓
8. Sampler keeps 83–97%: code 104.2→86.3 (acceptance 76.0%→63.9%), prose 77.5→65.2, report 78.5→76.0 (`3998ab7`) ✓
9. HumanEval+ pass@1 0.957/0.933, 164 problems, EvalPlus 0.3.1 in `/tmp/evalplus-venv`, two venv patches, ~41 tok/s paging at 82 MiB free, acceptance decay (`9795969`, `humaneval/run.sh` + results) ✓
10. DFlash2-sampling plan proposal-only, `spec_prob.hpp` MTP-only q-lists, gates + seven items (`60a9eb3`, `plan-dflash2-sampling.md`) ✓
11. `50b58e9` = 344 A + 29 M vs `ff0f568` — re-derived independently (`git diff --name-status` counts) ✓
12. Live-config arg/env list in CONTINUE matches `qwen38-pruned.json` `args`/`env` verbatim (incl. `--kv-resident 20480`, `--vram-reserve-mib 256`, `STRATA_EXL3_PINNED_ARENA=1`, `api_monitor: true`) ✓
13. Pinned launcher defaults `SPEC=0` (`qwen38-pruned-pinned.sh:31`), 4096 context, FP16 KV (`:75`), trailing `"$@"`, `PLE_EXL3` selector (`:69-72`) ✓
14. Pool regime numbers: 47 speculative + 13 plain; code1 control 96/128/26 rounds/105/125/16,322 incl. 5,424 fills/1,139 moves; table 34.69/45.50, 14.831/8.652, 13.845/7.781, 0.066/0.059, 254.3/116.9 µs; 12,288 calls/6,365 hits; ~98%; ~31% (embhost CONTINUE.md:41-51, pool README:9-15) ✓
15. Baselines 112.59–119.94 median 117.09; free1–4 119.40/107.75/108.26/106.73 delays 0.050–0.116 ms; rebuilt 119.33 (118.52 tracing); `SKIP_EMPTY_STAGE` 35.09; zero/one/all 116.85/116.69/112.75; windows p50/p95/p99 21.07/28.12/35.28 ms 79–410 jobs (pool README:19-34, old CONTINUE:54-55) ✓
16. Earlier-work numbers: K2.5 23.74→26.28 plain, 99.76→105.79 SPEC=6; device triplet ~10.5%, 82.07→79.30; MXFP4 103.38/101.74/101.31 at 110 slots conf 0.50, VRAM 599/813/582 MiB; vocab 92,424 rows (present in `50b58e9` tree, checked); KL 0.09769/0.31486 vs 0.11239/0.32762, 1,440 positions; Q8×FP16 ~17% / +0.91%; 1.34 GiB dump (old CONTINUE:90-111) ✓
17. Machine/model: Ryzen 5 9600X, ~60 GiB, RX 9070 gfx1201 HIP 7.2, 48×256 top-10, 12,288 experts 17.81 GiB arena, dense Q8 3,592.6 MiB (old CONTINUE:14,36-40) ✓
18. Production-server claim: read-only `ss`/`ps` shows pid 156058
    `python3 -m serve.server --config …/Strata-EXL3-embhost/qwen38-pruned.json … --port 8085` listening ✓
19. `STRATA_EXL3_BIN` warning present (env warning block: `~/strata-exl3-env.sh:13`
    still exports the RDNA binary; verified by reading the file) ✓
20. Ignored-artifacts warning present ("survive only on the embhost (and, for
    `build-hip/df8/` and older logs, clean) disks"; `df8/` confirmed present
    only in clean) ✓
21. Next steps are exactly (a) server VRAM headroom, (b) regime investigation,
    (c) sampling-aware drafter ✓. The 12-12 regime section's substance
    (numbers, next-experiment steps 1–4, code pointers `generate.cpp`
    1531/9087/17500, `session.cpp` 991, `sync_compute` ~4314) is preserved;
    only the repeat-without-clobbering shell block and observer paragraph
    were dropped (both still live in the pool dir scripts/README) — no claim
    is distorted by the condensation.
22. Build/configure block is complete and matches the caches (see G);
    `cmake`/`ninja` indeed absent from default PATH and present in
    `$VENV/bin` (checked), so the `PATH` line is necessary as stated ✓

No wrong numbers or overclaims found. Minor: "`--generate-only` to validate"
only checks non-empty file when the JSON is present (`config.sh:149-157`);
wording is acceptable as-is.

### G. Build — PASS
- `build-hip/strata` exists (35,839,760 B), built from this worktree:
  `CMakeCache.txt` `CMAKE_HOME_DIRECTORY=…/Strata-EXL3-work`,
  `CMAKE_CACHEFILE_DIR=…/Strata-EXL3-work/build-hip`; `build.ninja` contains
  691 `Strata-EXL3-work` references, 0 `Strata-EXL3-embhost` ✓
- Cache options vs embhost: every `STRATA_*` **value** identical
  (HIP ON, CUDA OFF, MMQ/native/Q6K ON, tests OFF, etc.); build type
  `Release`, arch `gfx1201`, `GPU_TARGETS=gfx1201;gfx1036` identical.
  Only differences are cache-type annotations (`UNINITIALIZED` vs `STRING`
  for `GPU_TARGETS`, `HIP_PLATFORM`, `CMAKE_HIP_PLATFORM`,
  `CMAKE_HIP_COMPILER` — same values) and `STRATA_PLE_FIXTURE_DIR` following
  the root rewrite (work path vs embhost path), which is correct ✓
- `CMAKE_HIP_FLAGS`, `CMAKE_HIP_COMPILER_ROCM_ROOT`, `CMAKE_PREFIX_PATH`
  values identical to embhost and verbatim in CONTINUE.md's command ✓
- `strata --help` run (timeout 5): printed usage immediately and exited.
  Source confirms no GPU touch: `src/program/generate.cpp:2824`
  `if (a == "--help"…) { usage(); return 0; }` in arg parsing, before any
  device work. Production server untouched ✓

### H. Source trees untouched — PASS (one explained delta)
- clean: `29 M + 19 ?? = 48` entries at `ff0f568` — exactly Finding 1's
  snapshot counts ✓
- RDNA: `5 M`, 0 untracked at `ff0f568` ✓ (matches "5 modified, no untracked")
- embhost: `2 M + 57 ?? = 59` at `60a9eb3`. vs Finding 3's 58 (2 M + 56 ??):
  every Finding-3 entry is still present unchanged (2 M are the same two
  files; untracked = `.build.lock` + 39 `ab15/*.prev-*` + 11 agents files +
  3 `humaneval/smoke*/` dirs + `prompts/` + `data/qwen38-coder-tokenizer/` =
  56), and the single addition is `research/` — the spec file itself, whose
  snapshot necessarily postdates Finding 3's count and which is byte-identical
  in embhost and work. Nothing was removed, edited, or staged in embhost;
  worktree metadata (`.git/worktrees/`) is the only other trace ✓

### I. Scope — PASS
`git status --porcelain --untracked-files=all` = 30 lines: 4 modified
(`.gitignore`, `CONTINUE.md`, `examples/qwen38-pruned-pinned.sh`,
`qwen38-pruned.json`) + 26 untracked, exactly the expected set
(prompts 6, tokenizer 5, agents 11, research 1, RDNA patch + 2 READMEs).
`build-hip/` correctly ignored/absent from status. No unrelated changes.
(The only out-of-set item is the duplicate README, R1.)

## Revisions required

- **R1 (E): deduplicate the RDNA README.** Delete
  `bench/results/2026-12-13-exl3-host-embedding/README.md` (byte-identical
  duplicate), keep `rdna-dirty-2026-12-12.README.md`, and update CONTINUE.md
  "(+ its `README.md`)" to name `rdna-dirty-2026-12-12.README.md`.
- **R2 (C): make first launch work.** Either create `logs/` in the worktree
  (ignored; not committed) **and** add one line to CONTINUE.md's launch
  section — e.g. ``mkdir -p logs   # first launch: serve/server.py opens the
  config's log path append-only and nothing on the present-JSON path creates
  its parent (qwen38-pruned-config.sh only mkdirs it when regenerating)`` —
  or fix the launcher/server to mkdir the log parent. Documentation in
  CONTINUE.md is the minimum fix; do not commit an empty `logs/` dir.

No other revisions. B, D, F, G, H, I pass as-is; A passes.

## Residual risks

- RDNA equivalence still unverified (ctor fix redundancy; needs the band-8
  regression test run against this code) — correctly stated as unverified in
  both README and CONTINUE.md; patch saved unapplied is the right holding state.
- Chat-template rebuild equivalence unverified (research Risks) — mitigated by
  committing `data/qwen38-coder-tokenizer/` as-is ✓.
- `~/strata-exl3-env.sh:13` still points `STRATA_EXL3_BIN` at the RDNA binary;
  CONTINUE.md warns and sets `STRATA_EXL3_ENGINE`, but the env file itself
  remains a footgun for anything honoring `STRATA_EXL3_BIN` (user's file to fix).
- First-launch `logs/` aside, the worktree has not been run end-to-end (GPU
  held by production server, correctly not disturbed): binary `--help`,
  cache/ninja provenance, and config paths are verified, but a real serve
  smoke test is still owed before retiring embhost/clean (after R2).
- Bench conclusions remain single-machine/single-day measurements, accurately
  hedged in CONTINUE.md (decode delta unresolved; engine default vs live
  config kept distinct).
- This review file itself (`research/2026-12-13-consolidation-review.md`) is
  untracked and excluded from the proposed commit below — parent decides
  whether to commit it separately.

## Proposed commit (after R1+R2)

```
work: consolidate embhost state onto 60a9eb3 (embhost-base-2026-12-13)

New worktree at 60a9eb3 carrying embhost's should-commit uncommitted state:
pinned-launcher PLE_EXL3 selector + "$@" passthrough, hand-edited
qwen38-pruned.json (paths re-rooted embhost -> work, edits intact),
pinned bench prompts, qwen38-coder tokenizer pack (no .bak), agent
review reports, state-consolidation research, refreshed CONTINUE.md,
and the unapplied RDNA dirty patch (saved, not applied) with its README.
.gitignore: /.build.lock and *.prev-* runtime archives.
Nothing committed on embhost/clean/RDNA was touched; scratch
(*.prev-*, humaneval/smoke*, chat-template .bak) not copied.
```

Exact `git add` list (single commit, from worktree root; applies after R1
removes the duplicate README — do not add it):

```
.gitignore
CONTINUE.md
examples/qwen38-pruned-pinned.sh
qwen38-pruned.json
bench/results/2026-12-13-exl3-host-embedding/prompts/code.ids
bench/results/2026-12-13-exl3-host-embedding/prompts/code.txt
bench/results/2026-12-13-exl3-host-embedding/prompts/prose.ids
bench/results/2026-12-13-exl3-host-embedding/prompts/prose.txt
bench/results/2026-12-13-exl3-host-embedding/prompts/report.ids
bench/results/2026-12-13-exl3-host-embedding/prompts/report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/doc-review.report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/doc-review.wait.json
bench/results/2026-12-13-exl3-host-embedding/agents/doc-review2.report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/doc-review2.wait.json
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-fix.report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-fix.wait.json
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-implementer.report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-implementer.txt
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-implementer.wait.json
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-reps.report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-reps.wait.json
bench/results/2026-12-13-exl3-host-embedding/rdna-dirty-2026-12-12.patch
bench/results/2026-12-13-exl3-host-embedding/rdna-dirty-2026-12-12.README.md
data/qwen38-coder-tokenizer/tokenizer/chat_template.jinja
data/qwen38-coder-tokenizer/tokenizer/merges.txt
data/qwen38-coder-tokenizer/tokenizer/token_type.json
data/qwen38-coder-tokenizer/tokenizer/tokenizer.json
data/qwen38-coder-tokenizer/tokenizer/vocab.json
research/2026-12-13-state-consolidation.md
```

Explicitly excluded: `bench/…/README.md` (R1 duplicate),
`research/2026-12-13-consolidation-review.md` (this review), `build-hip/`
(ignored), `logs/` (ignored, see R2).

---

## Round 2 (re-review after R1-as-modified + R2)

Read-only; no GPU use (live server on :8085 untouched), foreground commands
< 15 s. HEAD still `60a9eb3196e303fd9ba234d1fee1f2c79cd20e71` on
`work/embhost-base-2026-12-13`, staged set empty (`git diff --cached` empty).

### Per-item verdicts

1. **R1, as modified (exclude, do not delete) — PASS.** `CONTINUE.md:66` now
   reads `` `…/rdna-dirty-2026-12-12.patch` (+ its
   `rdna-dirty-2026-12-12.README.md`)``; the round-1 "(+ its `README.md`)"
   patch-companion reference is gone (remaining `README.md` mentions,
   `CONTINUE.md:8,72`, are the Dec-12 study / pool report, not the patch).
   The duplicate stays on disk untouched pending user approval to delete:
   `bench/results/2026-12-13-exl3-host-embedding/README.md` and
   `…/rdna-dirty-2026-12-12.README.md` are byte-identical (both 1026 B,
   sha256 `d6a2f90a1c82cb4045865688abcd1f6f8f1f4f85adad97cd9ead9bd2fbf7f3e8`,
   both mtime 2026-12-13 14:48:04, i.e. pre-review). Excluding it from the
   commit (below) achieves R1's commit-scope goal without a deletion.
2. **R2 (`logs/` first launch) — PASS.** `logs/` exists, empty (`ls -la`:
   only `.`/`..`), mtime 14:58:12, ignored via `.gitignore:16` (`logs/`;
   `git check-ignore -v` also hits `logs/engine.log`; status shows `!! logs/`
   only). `CONTINUE.md:22` now has exactly the proposed line:
   ``mkdir -p logs   # first launch: serve/server.py:809 opens the config log
   path append-only and nothing on the present-JSON path creates its parent
   (examples/qwen38-pruned-config.sh:50,130 only mkdirs it in the generation
   branch, when the JSON is absent or STRATA_REGEN!=0)``. Accuracy verified:
   `serve/server.py:809` is `open(log, "a", …)` with no log-parent mkdir
   (the only `mkdir` in `serve/server.py`, `:3111`, creates `tmp/` fallback
   dirs at `:3108-3111`, unrelated); `examples/qwen38-pruned-config.sh:50`
   gates regeneration on `! -f "$cfg" || STRATA_REGEN != 0`, `:130`
   `log_path.parent.mkdir(…)` sits inside that generation branch
   (`:128-131`, default `root/logs/engine.log`), and the present-JSON
   `else` path (`:145`) just execs the server (`:155`); the live config's
   `log` is `…/Strata-EXL3-work/logs/engine.log`. The documented `mkdir`
   is therefore both necessary and sufficient for the parent.
3. **Only the R1/R2 changes since round 1 — PASS.** `git status --short`
   = 21 lines (same set as round 1 §I, collapsed): 4 modified
   (`.gitignore`, `CONTINUE.md`, `examples/qwen38-pruned-pinned.sh`,
   `qwen38-pruned.json`) against HEAD `60a9eb3`, no staged changes.
   `--untracked-files=all` = 31 (4 M + 27 ??) vs §I's 30: the sole +1 is
   this review file itself (`research/2026-12-13-consolidation-review.md`,
   mtime 14:57:32, written by round 1 and excluded from the commit below) —
   a reviewer artifact, not an orchestrator change. No other new tracked or
   untracked files; `logs/` is ignored. Against the CONTINUE.md quoted in
   round 1 (§E "(+ its `README.md`)", §C no `logs/`), the only deltas are
   the line-66 rename and the new line-22 `mkdir`, corroborated by mtimes:
   `CONTINUE.md` 14:58:14 and `logs/` 14:58:12, both after the round-1
   report (14:57:32), while `.gitignore` (14:47:56) and
   `qwen38-pruned.json` (14:48:17) predate the review untouched.
4. **embhost/clean/RDNA untouched — PASS.** `git status --short` counts and
   HEADs identical to round 1 §H: embhost 59 (2 M + 57 ??) at `60a9eb3`;
   clean 48 (29 M + 19 ??) at `ff0f568`; RDNA 5 (5 M) at `ff0f568`.

**Final verdict: SATISFACTORY.** R1 as modified (exclude-from-commit rather
than delete, pending user approval) and R2 are both correctly applied; no
new revisions. Round-1 findings A–I stand as recorded above.

### Final single-commit proposal

Commit message:

```
work: consolidate embhost state onto 60a9eb3 (embhost-base-2026-12-13)

New worktree at 60a9eb3 carrying embhost's should-commit uncommitted state:
pinned-launcher PLE_EXL3 selector + "$@" passthrough, hand-edited
qwen38-pruned.json (paths re-rooted embhost -> work, edits intact),
pinned bench prompts, qwen38-coder tokenizer pack (no .bak), agent
review reports, state-consolidation research, refreshed CONTINUE.md,
and the unapplied RDNA dirty patch (saved, not applied) with its README.
.gitignore: /.build.lock and *.prev-* runtime archives.
Nothing committed on embhost/clean/RDNA was touched; scratch
(*.prev-*, humaneval/smoke*, chat-template .bak) not copied.
```

Exact `git add` list (29 files, from worktree root; all verified present
on disk this round — 29/29 exist):

```
.gitignore
CONTINUE.md
examples/qwen38-pruned-pinned.sh
qwen38-pruned.json
bench/results/2026-12-13-exl3-host-embedding/prompts/code.ids
bench/results/2026-12-13-exl3-host-embedding/prompts/code.txt
bench/results/2026-12-13-exl3-host-embedding/prompts/prose.ids
bench/results/2026-12-13-exl3-host-embedding/prompts/prose.txt
bench/results/2026-12-13-exl3-host-embedding/prompts/report.ids
bench/results/2026-12-13-exl3-host-embedding/prompts/report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/doc-review.report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/doc-review.wait.json
bench/results/2026-12-13-exl3-host-embedding/agents/doc-review2.report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/doc-review2.wait.json
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-fix.report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-fix.wait.json
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-implementer.report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-implementer.txt
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-implementer.wait.json
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-reps.report.txt
bench/results/2026-12-13-exl3-host-embedding/agents/taskE-reps.wait.json
bench/results/2026-12-13-exl3-host-embedding/rdna-dirty-2026-12-12.patch
bench/results/2026-12-13-exl3-host-embedding/rdna-dirty-2026-12-12.README.md
data/qwen38-coder-tokenizer/tokenizer/chat_template.jinja
data/qwen38-coder-tokenizer/tokenizer/merges.txt
data/qwen38-coder-tokenizer/tokenizer/token_type.json
data/qwen38-coder-tokenizer/tokenizer/tokenizer.json
data/qwen38-coder-tokenizer/tokenizer/vocab.json
research/2026-12-13-state-consolidation.md
```

Explicitly excluded: `bench/results/2026-12-13-exl3-host-embedding/README.md`
(on disk, untracked, byte-identical duplicate — deletion still needs user
approval), `logs/` (ignored, empty), `research/2026-12-13-consolidation-review.md`
(this review; parent decides on a separate commit), `build-hip/` (ignored).

### Final report summary

- **Plan:** Step-1 state consolidation — create new worktree
  `work/embhost-base-2026-12-13` at embhost HEAD `60a9eb3` carrying embhost's
  should-commit uncommitted state, leaving embhost/clean/RDNA untouched
  (research Findings 3–5 / Recommended approach).
- **Research ref:** `research/2026-12-13-state-consolidation.md`; round-1
  review in this file (`research/2026-12-13-consolidation-review.md`,
  verdict REVISE: R1 duplicate README, R2 `logs/` blocker).
- **Implementation summary:** Copied pinned-launcher change, pinned bench
  prompts (6), tokenizer pack (5 live files, no `.bak`), agent reports
  (11), state-consolidation research; `qwen38-pruned.json` re-rooted
  embhost→work with hand edits intact; `.gitignore` additions
  (`/.build.lock`, `*.prev-*`); refreshed `CONTINUE.md`; RDNA dirty diff
  saved unapplied as `rdna-dirty-2026-12-12.patch` + named README
  (byte-identical to `git -C Strata-EXL3-RDNA diff`); worktree `build-hip/`
  built and cache-verified (round 1 §B, §G).
- **Findings per round:** Round 1 — A worktree/HEAD, B byte-identical
  copies, D `.gitignore`, F CONTINUE accuracy (≥15 claims spot-checked),
  G build provenance, H source trees, I scope all PASS; C and E passed on
  content with defects R2 (missing `logs/`) and R1 (duplicate README)
  → REVISE. Round 2 — items 1–4 above all PASS → SATISFACTORY.
- **Revisions:** R1 modified by orchestrator: duplicate README not deleted
  (deletion needs user approval) — kept on disk, excluded from the commit,
  `CONTINUE.md:66` now names `rdna-dirty-2026-12-12.README.md` as the
  companion. R2 applied as proposed: empty ignored `logs/` created +
  `mkdir -p logs` line at `CONTINUE.md:22`. No source changes in either
  round; no further revisions required.
- **Final verification evidence (round 2):** identical sha256
  `d6a2f90a…` for both READMEs (1026 B, 14:48:04); `CONTINUE.md:22,66`
  read in full and cross-checked against `serve/server.py:809,3108-3111`,
  `examples/qwen38-pruned-config.sh:50,128-131,145,155`, and
  `qwen38-pruned.json` `log`; `logs/` empty + `.gitignore:16` (+ `!! logs/`);
  HEAD/branch/staged unchanged; work status 21 short / 31 expanded with
  the +1 explained as this review file; embhost 59 / clean 48 / RDNA 5
  short-counts unchanged at `60a9eb3`/`ff0f568`/`ff0f568`; mtimes
  (14:58:12–14:58:14 for the R1/R2 edits, pre-review for the rest);
  all 29 proposed `git add` paths exist. No GPU used.
- **Residual risks:** (i) Duplicate bare `README.md` remains on disk
  untracked — deletion still needs user approval; risk is a future
  accidental `git add` or reader confusion, mitigated by
  `CONTINUE.md:66`. (ii) RDNA equivalence still unverified (ctor-fix
  redundancy; band-8 regression test not run against this code) — patch
  correctly held unapplied. (iii) Chat-template rebuild equivalence
  unverified — mitigated by committing the tokenizer pack as-is.
  (iv) `~/strata-exl3-env.sh:13` still points `STRATA_EXL3_BIN` at the RDNA
  binary (user's file to fix; CONTINUE.md warns). (v) A fresh clone still
  needs the documented `mkdir -p logs`, and an end-to-end serve smoke test
  is still owed before retiring embhost/clean (GPU held by the production
  server, correctly not disturbed). (vi) Bench conclusions remain
  single-machine/single-day, accurately hedged. (vii) This review file is
  excluded from the proposed commit — parent decides whether to commit it
  separately.
