# State consolidation: can `Strata-EXL3-embhost` be the single base?

Date: 2026-12-13 · Researcher (read-only; this file is the only write) · Parent: t53

## Sources checked

All commands below were run 2026-12-13, foreground, each <15 s. No builds, no model launches, no edits.
`../models` was never hashed.

- `git -C <repo> status --short`, `ls-files --others --exclude-standard`, `ls-files --others -i --exclude-standard`
  for `Strata-EXL3-clean`, `Strata-EXL3-embhost`, `Strata-EXL3-RDNA` under `/run/media/system/BigDrive/Strata/`.
- `git log --oneline ff0f568..HEAD` (embhost), `git show -s --format=%s%n%b` for `50b58e9`, `61d95af`,
  `147b96c`, `5857360`, `dc5fae2`, `9795969`, `e5314e7`, `d094d77`, `3998ab7`, `60a9eb3`;
  `git diff --name-status ff0f568 50b58e9`; `git diff` (RDNA dirty tree; embhost's two modified files).
- Content comparison by SHA-256 (`hashlib.sha256` over file bytes / `git show <rev>:<path>` blobs) — not names only.
- `.gitignore` (repo root, lines 1–80 read), nested `.gitignore`s under `bench/results/2026-12-12-…/`.
- `CONTINUE.md` (123 lines, embhost copy), `examples/qwen38-pruned-config.sh`, `examples/qwen38-pruned-serve.sh`,
  `examples/qwen38-pruned-pinned.sh` (root/model/engine lines), `qwen38-pruned.json` (working copy),
  `bench/results/2026-12-13-exl3-host-embedding/{plan.md,ab/README.md,ab15/summary.md,sweep/summary.md,plan-dflash2-sampling.md}`,
  `humaneval/run.sh`, `ab/ab.sh` + `ab15/ab15.sh` (`.prev-` logic), `build-hip/CMakeCache.txt` (key lines),
  `~/strata-exl3-env.sh` (lines 1–30).

**Verified by reading/hashing:** everything in Findings 1–3 and 5 except where marked *unverified*.
**Not verified (not run, per constraints):** any build or model run; the exact original cmake configure
string (not recorded — reconstruction in Finding 5 is inferential); whether RDNA's ctor fix is redundant
given clean's other `ram_pinned.assign` sites (Finding 2); bench numbers are taken from commit messages /
bench summaries, not re-measured.

---

## Finding 1 — Does `50b58e9` (+ later commits) capture everything in clean's working tree?

**For tracked modifications and non-ignored untracked files: yes, completely.**

Evidence:

- Clean status: 48 entries = 29 ` M` + 19 `??` (directory-collapsed). Expanded untracked
  (`git ls-files --others --exclude-standard`): **344 files**. Union scope: **373 files**.
- `git diff --name-status ff0f568 50b58e9` → exactly `A: 344, M: 29`. `50b58e9` tree files 1685 vs `ff0f568` 1341.
- SHA-256 of every one of the 373 scope files in clean (on disk) vs embhost `HEAD` (`60a9eb3`) blobs:
  - **366 identical** to embhost HEAD.
  - **7 differ from HEAD but are byte-identical to `50b58e9`** — i.e. changed only by later embhost commits
    (`61d95af` host-embedding), confirmed `embDisk == HEADblob` for each:
    `CMakeLists.txt`, `bench/results/2026-12-12-qwen38-pruned-rx9070/README.md`, `docs/EXL3.md`,
    `include/strata/artifact/exl3_pack.hpp`, `src/artifact/exl3_pack.cpp`, `src/core/dflash2.cpp`,
    `src/program/generate.cpp`.
  - **0 absent, 0 unexplained differences.**
- No clean scope file has mtime ≥ snapshot time (`50b58e9` 2026-12-13 00:22:07 −0800): clean has not
  changed since the snapshot (hash equality above is the stronger proof anyway).
- `data/dflash2_vocab_en_code.bin` (untracked in clean, not ignored — `git check-ignore` empty):
  clean == embhost, 369696 B, sha256 `d114aa795d91e276…`, committed in the snapshot. All other `data/*`
  files present in both with identical hashes.

**Ignored files are NOT captured by git — this is the one caveat.** Clean has 8131 ignored files
(`ls-files --others -i`); **intersection with embhost HEAD tracked set = 0**.

- 7260 under `build-hip/` (incl. `build-hip/df8/` scratch experiment dir, 6407 files — absent from embhost
  entirely; only 218/7260 clean-ignored `build-hip/` paths exist on embhost's disk). Root `.gitignore:12`
  is `build*/`, `:13` `/build-hip-exl3`.
- 871 non-build ignored (290 `*.log`, 207 `*.target`, 206 `*.ids`, 138 `*.csv`, 76 `*.bf16`, … — root
  `.gitignore:11` `*.log`, `:16` `logs/`; nested rules e.g. `kl/.gitignore`). **870/871 are byte-identical
  on embhost's disk** (the copy was a filesystem copy); the one difference is `logs/engine.log`
  (embhost appended after copying — expected, it is embhost's live log).
- `*.layers.csv`: the 20 files under `bench/results/2026-12-12-qwen38-pruned-rx9070/verification/pool/`
  are ignored by that dir's `.gitignore:1` (`*.layers.csv`, also `*.hw.csv`). Present and identical on
  embhost disk, **0/20 in embhost HEAD**. (The similarly named `decode-layers.csv` *is* in HEAD.)
- Binaries differ as expected and are rebuildable: clean `build-hip/strata` sha16 `aa6500d25d6f30d3`
  (2026-12-12 21:24) vs embhost `6c979c15f8ff0fc1` (2026-12-13 00:17, rebuilt with the emb change).
  `build-hip/CMakeCache.txt` likewise differs. Neither is tracked (`build*/`).

**Conclusion:** a new worktree of embhost gets *all* source, launchers, bench summaries/CSVs and
non-ignored data that clean had — but **not** ignored artifacts: build trees/binaries, raw `*.log` run
logs, `kl/**` logits/`*.bf16`/`*.target`, and `pool/*.layers.csv|*.hw.csv`. Those currently survive only
on the embhost (and, for `df8/` + older logs, clean) disks. They are regenerable by re-running benches,
but if any are treated as irreplaceable records, they must be copied somewhere before clean/embhost
directories are retired.

## Finding 2 — What is `Strata-EXL3-RDNA`?

A third sibling checkout of the same fork point, with **no unique commits** but **unique uncommitted work**:

- Remote (all three repos identical): `origin /var/home/aaltamirano/exl3-research/nasone32_Strata-EXL3-fork`.
  Branch `amd-exl3-community`, HEAD `ff0f5687335892471d05d2af8153001abaac737e` — the merge-base with
  embhost. `git log 60a9eb3..HEAD` (RDNA) is empty; embhost has 10 commits RDNA lacks. Untracked: none.
  No `CONTINUE.md`, no `bench/results/` (upstream `README.md` only).
- Dirty state (mtimes 2026-12-12 09:31–11:10 −0800, i.e. *before* clean's evening work):
  5 files, `122 insertions(+), 3 deletions(-)`:
  `include/strata/artifact/exl3_pack.hpp`, `src/artifact/exl3_pack.cpp`,
  `src/kernels/cuda/exl3_experts.cu`, `src/kernels/exl3_qwen_band8_test.cpp`, `src/program/generate.cpp`.
- Per-file vs clean/embhost (SHA-256):
  - `exl3_pack.hpp`: RDNA **identical to clean** (the `exl3_geometry_from_config` declaration).
  - `exl3_pack.cpp`: the `exl3_geometry_from_config` body is **textually identical** in RDNA and clean
    (clean = RDNA geometry + later direct-Q8_0 hunks at `@@ -471`, `@@ -706`, …). Geometry fix is subsumed.
  - `generate.cpp`: calls `exl3_geometry_from_config` in both RDNA and clean/embhost; files differ overall
    (380 diff lines clean-vs-RDNA) because clean evolved further. Call site subsumed.
  - `exl3_experts.cu`: **two pieces NOT in clean/embhost:**
    1. ctor fix — RDNA adds `impl_->ram_pinned.assign((size_t) impl_->ram_slots, 0);` right after
       `impl_->ram.assign(at, 0)` (`exl3_experts.cu:1868` in RDNA), with a comment explaining a
       `warmup_fill()`-first-caller null write at old `:1252`. Clean/embhost have `ram_pinned.assign` at
       `:2752/:3500/:4364` (pre-existing sites) but **not** this ctor site. *Unverified* whether clean's
       sites make the ctor fix redundant — only a run of the regression test below would tell.
    2. `STRATA_EXL3_TIME` stream-event split in `run_single_impl` (`gpu_ffn` / `gpu_dma` /
       `sync_wakeup` in the periodic log line). Markers `split_ffn`, `ev_i` absent from clean/embhost.
  - `exl3_qwen_band8_test.cpp`: RDNA-only regression block ("REGRESSION (#expert-ram-cache SIGSEGV)":
    construct stream with RAM cache, `warmup_fill` as first caller). This file is unmodified in clean/embhost.

**Summary:** RDNA is a Dec-12-morning experiment checkout at `ff0f568`. Its pruned-geometry work was
absorbed into clean→embhost; its RAM-cache ctor fix + regression test and its timing-split
instrumentation exist **only** in RDNA's dirty tree. Deciding cherry-pick vs. drop for those two pieces
(plus saving a patch before anyone deletes that checkout) is a prerequisite for retiring it.
Also note `~/strata-exl3-env.sh:13` still exports `STRATA_EXL3_BIN=…/Strata-EXL3-RDNA/build-hip/strata`.

## Finding 3 — Embhost uncommitted state, classified

`git status --short`: 58 entries (2 ` M`, 56 `??`, directory-collapsed). Every entry:

| Entry | Class | Reason (one line) |
|---|---|---|
| `M examples/qwen38-pruned-pinned.sh` | **should-commit** | Adds `PLE_EXL3=<path>` selector (`--ple-exl3` vs default `--ple-gguf`) and trailing `"$@"` passthrough; no-arg command unchanged by construction (`ple_args` defaults to `--ple-gguf "$ple"`). |
| `M qwen38-pruned.json` | **should-commit** (with path decision, Finding 4/5) | This is the live server config (hand-edited since HEAD: `--max-context 204800→524288`, `--kv int8→k8v4`, `--expert-cache 105→113`, `--vram-reserve-mib 128→256`, `+--resident-experts`, `+STRATA_EXL3_EMB=host`, `+STRATA_DECODE_TIMING=1`, `+STRATA_CACHE_MESSAGE_BOUNDARY=1`, `+api_monitor`). Committing preserves those edits, but every path in it is absolute to `Strata-EXL3-embhost/` (see Finding 5). |
| `?? .build.lock` (0 B) | **should-gitignore** | Empty flock file coordinating parallel agents' ninja runs (`agents/coordinator-notes.md:24`: "`.build.lock`, so parallel agents never run two ninjas"); runtime state, meaningless in git. |
| `?? bench/…/2026-12-13-…/ab15/*.prev-*` — 39 files (32 `@20261213010746`, 7 `@20261213005344`) | **scratch** (deletion candidate; user approval needed) + recommend gitignoring `*.prev-*` | Archives created by `ab15.sh:201-205` move-aside logic from superseded runs; current `results.csv`/`summary.md` are tracked (`dc5fae2`). 0 `*.prev-*` tracked in HEAD. |
| `?? bench/…/agents/{doc-review,doc-review2,taskE-fix,taskE-reps}.report.txt`, `taskE-implementer.{report.txt,txt}` (6 files) | **should-commit** | Substantive review records; HEAD already tracks the same pattern for res-a/b/c and taskA–D (`61d95af`). |
| `?? bench/…/agents/{doc-review,doc-review2,taskE-fix,taskE-implementer,taskE-reps}.wait.json` (5 × 120 B) | **should-gitignore** (note precedent) | Machine `hc` receipts, e.g. `{"status":"done","terminal":"t4v",…}` — no information beyond the `.report.txt`. Caveat: earlier `wait.json`s *were* committed, so either commit these for consistency or gitignore going forward and accept the inconsistency. |
| `?? bench/…/humaneval/smoke{5,6,15}/` (2 files each: sanitized + `.raw.jsonl`) | **scratch** (deletion candidate) | Intermediate smoke codegen outputs, superseded by the full 164-problem run tracked under `humaneval/results/` (`9795969`); no tracked file references `smoke*`. |
| `?? bench/…/prompts/` (`code/prose/report.{ids,txt}`, 6 files) | **should-commit** | Pinned inputs the tracked sweep scripts read: `sweep/run_sweep.sh:9,28`, `sweep/run_sampler_ab.sh:28` ("task instructions with ids on disk (pinned in bench/…/prompts/)"). Without them the committed sweeps cannot reproduce. |
| `?? data/qwen38-coder-tokenizer/` (6 files, ~9.4 MB) | **should-commit** | The live server's tokenizer: `qwen38-pruned.json:7` `"tokenizer": "…/data/qwen38-coder-tokenizer/tokenizer"`; `examples/qwen38-pruned-config.sh:30` pack default, `:107-120` uses `pack/tokenizer`. Derived, **not** a copy of the model tokenizer (local `vocab.json` 5738949 B sha `48e34c38…` vs model `../models/…/vocab.json` 6722759 B sha `ce99b4cb…`; `merges.txt` also differs), so it cannot be recreated by copying model files. `config.sh:109-113` can rebuild a pack via `tools/exl3/tokenizer_to_pack.py` if absent — *unverified* that a rebuild reproduces the current chat template (see next row). |
| `?? data/qwen38-coder-tokenizer/tokenizer/chat_template.jinja.bak-20261213-083500` | **scratch** (deletion candidate) | Backup of the pre-edit template; current `chat_template.jinja` (34,422 B, v1.5-sharp F1–F7 grafts) is the live one. |

## Finding 4 — What a refreshed `CONTINUE.md` must add/change

Embhost's `CONTINUE.md` is byte-identical to clean's (it was in the 373-file scope): the 2026-12-12
handoff. Stale items and missing facts:

**Must change:**

- **Line 7 working-directory path (and HEAD claims):** `Working directory is /run/media/system/BigDrive/Strata/Strata-EXL3-clean. Branch amd-exl3-community, HEAD ff0f568…` → embhost (or the new worktree), HEAD `60a9eb3…`, and the "extensive changes are uncommitted… A fresh checkout of HEAD will lose the working configuration" warning must be replaced: `50b58e9` captured clean's tree (344 A + 29 M, Finding 1), so a fresh checkout loses only ignored artifacts + Finding 3's untracked files.
- Line 35: "The separate ~1.18 GiB BF16 input embedding stays in VRAM" — only true by default now; the live config sets `STRATA_EXL3_EMB=host`.

**Must add (from `61d95af..60a9eb3` and the 2026-12-13 bench dir):**

- `61d95af` host-embedding feature: `STRATA_EXL3_EMB=auto|host|vram` (+ `--embd-host/--embd-vram`), table
  248,320×2,560 BF16 = 1,212.5 MiB; unset/`vram` = byte-identical default; `auto` gates on
  `STRATA_EXL3_EMB_MIN_MIB` (128) + single-GPU. Verified in-commit by row-parity tests.
- A/B outcome (`5857360` R=1, `dc5fae2` R=3, `ab15/summary.md`): 90/90 runs exit=0, arm proven per row;
  memory effect resolved — **113 → 130 slots/layer, +1.18 GiB free** on all 15 prompts; embed phase
  **0.352 → 0.095 ms/token** (median). Decode effect **not resolved** (aggregations disagree:
  pooled medians 74.32 vram vs 73.68 host tok/s; per-prompt delta-of-medians +1.97 tok/s, 12/15 favourable).
  **Default stays VRAM in the engine** — but the live server config overrides to `host` (next bullet);
  the refresh must state both plainly.
- Live server config (working-copy `qwen38-pruned.json` diff, Finding 3) **and how it is launched**:
  `examples/qwen38-pruned-config.sh` — `cfg="${STRATA_CONFIG:-$root/qwen38-pruned.json}"` (`:29`),
  generates it from `qwen38-pruned-pinned.sh` only if absent/`STRATA_REGEN=1` (`:50`, `:146`), then
  `exec "$python" -m serve.server --engine strata --config "$cfg" --host ${HOST:-0.0.0.0} --port ${PORT:-8085}`
  (`:155-156`). Bench scripts also read it: `ab/ab.sh:70` `base = json.loads((root / "qwen38-pruned.json")…)`
  with per-run `STRATA_CONFIG` copies. Effective args now include `--spec 6 --draft-conf 0.50 --kv k8v4
  --max-context 524288 --kv-resident 20480 --expert-cache 113 --resident-experts --prefill 8192
  --vram-reserve-mib 256`, env `DF2_FORMAT=mxfp4`, `STRATA_EXL3_EMB=host`, `STRATA_DECODE_TIMING=1`,
  `STRATA_CACHE_MESSAGE_BOUNDARY=1`, `"api_monitor": true` (what `api_monitor` does: *unverified*).
- HumanEval+ (`9795969`, `humaneval/run.sh`): EvalPlus 0.3.1 in `/tmp/evalplus-venv` (outside repo, with
  two documented in-venv patches), greedy/chat-template protocol, **pass@1 0.957 base / 0.933 plus**
  (164 problems, ~41 tok/s while paging). Run config then: `--expert-cache 116` (note: json now says 113).
- Decode sweep (`e5314e7`, `sweep/summary.md`): spec×conf grid with repetition guard (9/36 reps dropped;
  the first sweep's fast cells were degenerate single-token loops — do not quote them). Healthy bests:
  code spec8/conf0.70 99.3 tok/s, prose spec8/conf0.50 79.7, report spec6/conf0.50 control 85.9.
- Sampler A/B (`3998ab7`, `d094d77`, `sweep/sampler/`): sampled (temp 0.85/top-k 20/top-p 0.95) keeps
  **83–97%** of greedy rate (code 104.2→86.3, prose 77.5→65.2, report 78.5→76.0 tok/s); acceptance
  76.0→63.9% (code) is the mechanism; greedy-tuned conf 0.50/0.70 does not transfer — lower cutoff is
  the candidate test. Inputs are the untracked `prompts/` (Finding 3).
- `60a9eb3` / `plan-dflash2-sampling.md`: proposal only — DFlash2 as a distribution-carrying drafter
  feeding the existing rejection-sampling path (`include/strata/core/spec_prob.hpp`, today MTP-only q-lists),
  with named gates (distribution test, point-mass parity, flag-off byte-identical) and 7 work items.
- `147b96c`: prompt-set documentation consolidated in the Dec-12 study README (which sets can/can't show what).
- Coordination artifacts now untracked but relevant: `.build.lock` flock discipline, `agents/` report
  convention, and that raw `*.log` arm logs are deliberately out of git (`d094d77`).

## Finding 5 — Can a worktree of embhost be built/run cheaply?

**Yes, with one full rebuild and a config-path fix. Recommended placement keeps `../models` valid.**

- `build-hip/` lives **inside** the checkout and is gitignored (`.gitignore:12 build*/`;
  `git check-ignore -v build-hip/strata` → that rule; 0 tracked files under `build-hip/`).
  `build-hip-tests/` likewise (`STRATA_BUILD_TESTS=ON` there; embhost `build-hip/CMakeCache.txt` has it OFF).
  A new worktree therefore starts with **no** build tree: first `ninja` build is the cost (unmeasured here —
  running a build was out of scope), incremental builds cheap after. Scripts hardcode the in-tree path
  (`examples/qwen38-pruned-pinned.sh:14` `engine="${STRATA_EXL3_ENGINE:-$root/build-hip/strata}"`;
  `qwen38-pruned-config.sh:57` same), so keep the build dir in-tree.
- Configure facts from embhost `build-hip/CMakeCache.txt`: `CMAKE_BUILD_TYPE=Release`, generator `Ninja`,
  `CMAKE_HIP_ARCHITECTURES=gfx1201`, `GPU_TARGETS=gfx1201;gfx1036`, `STRATA_ENABLE_HIP=ON`,
  `STRATA_ENABLE_CUDA=OFF`, `STRATA_MMQ_KQUANTS=ON`, `STRATA_NATIVE_EXPERTS=ON`, `STRATA_Q6K_EXPERTS=ON`,
  and `CMAKE_HIP_COMPILER=/var/home/…/strata-mxfp4-rdna/.venv/lib/python3.15/site-packages/_rocm_sdk_devel/llvm/bin/clang++`
  — i.e. the ROCm **pip SDK**, not `/opt/rocm` as in the generic README examples (`README.md:88-92`).
  The exact original configure command is **not recorded anywhere found** (only a reviewer's suggested
  `cmake -S . -B build-hip -DSTRATA_BUILD_TESTS=ON` in `agents/res-b.report.txt:25`, which contradicts the
  cache). Reconstruction (*unverified* until first run):
  ```sh
  source ~/strata-exl3-env.sh   # sets LD_LIBRARY_PATH to the pip-SDK libs (env.sh:14), VENV (:10)
  cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
    -DCMAKE_PREFIX_PATH=/var/home/aaltamirano/Documents/GitHub/strata-mxfp4-rdna/.venv/lib/python3.15/site-packages/_rocm_sdk_devel \
    -DCMAKE_HIP_COMPILER=/var/home/aaltamirano/Documents/GitHub/strata-mxfp4-rdna/.venv/lib/python3.15/site-packages/_rocm_sdk_devel/llvm/bin/clang++
  ninja -C build-hip -j4 strata
  ```
- `~/strata-exl3-env.sh` is worktree-independent (absolute venv/SDK paths) **except** line 13:
  `STRATA_EXL3_BIN=/run/media/system/BigDrive/Strata/Strata-EXL3-RDNA/build-hip/strata` — stale sibling
  binary. Override with `STRATA_EXL3_ENGINE=<worktree>/build-hip/strata` (that's what the launchers read).
- No `.venv` in embhost (does not exist); `qwen38-pruned-config.sh:31-32` falls back to `python3` — same in a worktree.
- Model paths: launchers are relative — `pinned.sh:5` `models="${STRATA_MODELS:-$root/../models}"`,
  `serve.sh:7` `${STRATA_MODELS:-$PWD/../models}`. A worktree at `/run/media/system/BigDrive/Strata/<name>`
  (same depth as the three existing checkouts) keeps `../models` → `/run/media/system/BigDrive/Strata/models`
  valid with zero changes. **But** `qwen38-pruned.json` contains absolute embhost paths (`exe`, `cwd`,
  `tokenizer`, `--exl3 …/Strata-EXL3-embhost/../models/…`, `--expert-profile …/data/…`, env
  `STRATA_EXL3_DENSE_Q8_FILE`, `log`). In a new worktree they must be rewritten (`sed` the root) or the
  config regenerated — regeneration (`STRATA_REGEN=1`, generated from the pinned preset, `config.sh:51`)
  loses hand edits (524288/k8v4/`--resident-experts`/`STRATA_EXL3_EMB=host`/…) unless passed via
  `STRATA_EXTRA_ARGS` (`config.sh:10,85`). `--generate-only` (`config.sh:149-153`) validates a config without GPU/VRAM.
- A worktree also lacks: ignored bench raw logs, `pool/*.layers.csv`, `logs/`, `.build.lock`, and all of
  Finding 3's untracked files (unless committed first).

**Recommended:** 
```
git -C /run/media/system/BigDrive/Strata/Strata-EXL3-embhost worktree add \
  /run/media/system/BigDrive/Strata/Strata-EXL3-work -b work/embhost-base-2026-12-13 60a9eb3
```
(New branch required: `amd-exl3-community` is checked out in embhost's main tree.) Sibling-depth placement
preserves `../models`; then: fix/commit Figure-3 items first so the worktree inherits them, `source` env
with `STRATA_EXL3_ENGINE` override, configure as above, `ninja -C build-hip -j4 strata`, rewrite json
paths, smoke with `examples/qwen38-pruned-pinned.sh` CLI (SPEC=0) before launching the server.

---

## Recommended approach

1. **Decide RDNA's two unique pieces first** (ctor `ram_pinned` fix + band8 regression test; timing-split
   instrumentation): cherry-pick onto embhost (and run that test) or save `git -C Strata-EXL3-RDNA diff`
   as a patch inside embhost's bench tree. Do this before considering retiring the RDNA checkout —
   its diff is currently the only copy.
2. **Commit Finding 3's should-commits** in embhost: `examples/qwen38-pruned-pinned.sh`,
   `prompts/` (6 files), `data/qwen38-coder-tokenizer/` (excl. the `.bak`), `agents/*.report.txt` (+`taskE-implementer.txt`),
   and `qwen38-pruned.json` *together with* a path decision (commit as embhost-local + document, or
   parametrize — do not silently commit absolute embhost paths as if portable). Add `.gitignore` entries:
   `/.build.lock`, `*.prev-*`; decide `agents/*.wait.json` (commit for precedent-consistency or gitignore).
   Scratch (`ab15/*.prev-*`, `humaneval/smoke*/`, chat-template `.bak`) deletion needs explicit user approval.
3. **Refresh `CONTINUE.md`** per Finding 4 (path/HEAD, embedding default-vs-live-config, A/B verdict,
   sweep + sampler results, HumanEval, DFlash2-sampling plan, launch instructions via
   `qwen38-pruned-config.sh`).
4. **Preserve ignored artifacts deliberately:** if `pool/*.layers.csv`, kl logits/targets, or raw logs
   must outlive the clean/embhost dirs, copy them somewhere safe *before* retiring either checkout —
   git will not carry them. (`build-hip/df8/` exists only in clean.)
5. **Create the worktree** as in Finding 5, rebuild, fix json paths, smoke-test CLI then server.
6. Only after 1–5: propose retiring `Strata-EXL3-clean` and `Strata-EXL3-RDNA` (deletion = user decision).

## Risks / open questions

- **Ignored-artifact loss is silent:** a worktree looks complete while lacking raw bench logs and
  `pool/*.layers.csv`/`kl` data that some Dec-12 reports reference (e.g. `CONTINUE.md:41` directs readers
  to "the local ignored *.layers.csv, *.hw.csv and *.log files" — true on embhost disk, false in any fresh worktree).
- **RDNA equivalence unverified:** whether clean's `ram_pinned.assign` sites already prevent the
  `warmup_fill` first-caller fault RDNA fixes — needs the RDNA regression test run against embhost code.
- **Exact cmake configure string unrecorded;** Finding 5's command is reconstructed from cache values.
  First configure in the new worktree is the real test; `CMAKE_HIP_COMPILER`/`CMAKE_PREFIX_PATH` into the
  pip SDK are the fragile parts.
- **`qwen38-pruned.json` portability vs. hand edits:** committing it verbatim embeds embhost absolute paths;
  regenerating from the preset loses the Dec-13 hand edits (context 524288, k8v4, EMB=host, …). Needs an
  explicit decision (step 2 above). `api_monitor`'s effect unverified.
- **`~/strata-exl3-env.sh:13` points at the RDNA binary** — anything honoring `STRATA_EXL3_BIN` instead of
  `STRATA_EXL3_ENGINE` would silently run RDNA's stale `strata` in a new worktree. Fix the env script or
  always override.
- **Chat-template rebuild equivalence unverified:** `config.sh:109-117` rebuilds the tokenizer pack only if
  `vocab.json` is absent; whether a rebuild reproduces today's `chat_template.jinja` (v1.5-sharp grafts)
  from the model is untested — another reason to commit `data/qwen38-coder-tokenizer/` as-is.
- Bench conclusions (embedding decode delta unresolved; sweep/sampler numbers) are **single-machine,
  single-day measurements taken from commit messages**, not re-verified here; the engine default
  deliberately stays VRAM (`61d95af`) while the live config sets `host` — future readers must not
  conflate the two.
- Deleting any scratch (Finding 3) or retiring clean/RDNA requires explicit user approval (per global
  agent instructions); nothing here was deleted.
