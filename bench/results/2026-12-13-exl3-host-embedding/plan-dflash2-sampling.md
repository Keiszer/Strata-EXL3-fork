# Plan: let the DFlash2 drafter follow the request's sampling

Status: proposal, nothing implemented. Written 2026-12-13 in `Strata-EXL3-embhost`.
Measured numbers are from today's runs on the RX 9070 with `spec 8`, `conf 0.50`,
`STRATA_EXL3_EMB=host`.

## Why

A sampled request loses a sixth of its decode rate to the drafter, and the whole loss is
the acceptance rule, not the window cost. Same window settings, same prompts, 3 reps each
(`sweep/sampler/{greedy,sampled}/summary.md`):

| prompt | greedy tok/s | sampled (0.85 / top-k 20 / top-p 0.95) | transfer | acceptance | window |
|---|---:|---:|---:|---|---|
| code | 104.2 | 86.3 | 82.8% | 76.0% → 63.9% | 4.64 → 3.97 |
| prose | 77.5 | 65.2 | 84.1% | 61.3% → 57.2% | 3.12 → 2.25 |
| report | 78.5 | 76.0 | 96.8% | 60.6% → 61.5% | 3.53 → 3.24 |

Under sampling the verifier keeps a draft only when the target's own draw equals it
(`verify.cpp:2790-2792`: `sample_tokens(...)`, then truncate at the first mismatch). A
greedy-accepted draft equals the argmax, so its acceptance is 1 by construction; under
sampling the same draft survives with probability `p(d)` — and `p(d) < 1` always. Nothing is
wrong with the *output* (the emitted tokens are the target's own draws, so the distribution
is exact); the cost is pure speed.

The engine already implements the fix for MTP: speculative rejection sampling in
`include/strata/core/spec_prob.hpp` (`STRATA_SPEC_PROB=1`, off by default) — the drafter
**samples** its proposal from its own distribution q, the verifier accepts with
`min(1, p(d)/q(d))`, and a rejection resamples from the residual `norm(max(0, p − q))`, so
every row's output token is still distributed exactly as p, whatever q is. The header states
the limitation plainly: *"The engine only builds q lists for the MTP drafts; every other row
of a window is a point-mass row."* DFlash2 is one of those point-mass drafters.

So the change is: make DFlash2 a distribution-carrying drafter, then let the existing
rejection machinery judge it.

## What exists, and what is missing

| piece | today | file |
|---|---|---|
| rejection sampling, residual, per-row Philox counter spaces | implemented, `STRATA_SPEC_PROB=1` | `include/strata/core/spec_prob.hpp`, `src/core/spec_prob_test.cpp`, `src/kernels/spec_verify_parity.cpp` |
| q rows (128 int32: 64 ids + 64 float bits), in **mapped host memory** | built by the MTP drafter | `mtp.hpp:137-140` (`kSpecQStride`), `mtp.cpp:575`, `mtp.cpp:1325/1355` (`mtp_select`) |
| a sampler handed to the drafter | `MtpDrafter::set_draft_sampling(sp)`, gated on `coupled_ok_ && !sp.greedy && temperature > 0 && temperature >= spec_min_temp()` | `mtp.cpp:609`, called at `generate.cpp:15456` and `:17420` |
| the verifier taking q | `ver.set_spec_q(mtp.spec_q(), T_mtp - 1)`, **MTP only** | `generate.cpp:16458`, `:17695`; `verify.hpp:198` |
| DFlash2 draft | emits `drafts[]` and per-row `dprob[]`, no q list, no sampler, no penalty history | `dflash2.cpp:919` (`draft(...)`), `dflash2.hpp` |
| DFlash2 window cut | `df2_prefix_window(dprob, S_mtp, o.draft_conf)` — uses the *untempered* drafter probabilities, so the cutoff is sampler-blind | `generate.cpp:16355`, `spec/draft_policy.hpp:24` |

## Design

Mirror the MTP coupled path in DFlash2, behind the existing switch (no new flag).

1. **DFlash2 learns the request's sampler.** `void Dflash2Drafter::set_draft_sampling(const kernels::SamplerParams& sp)`,
   with MTP's gate (`!sp.greedy && sp.temperature > 0`, plus `STRATA_SPEC_PROB` and
   `--spec >= 2`), storing the params in the drafter's mapped control block the way
   `h_cparams_` does (`mtp.cpp:611`). Called from both request paths next to the MTP line
   (`generate.cpp:15456`, `:17420`).
2. **DFlash2 builds q per row.** After the drafter's per-row logits are produced, run the
   request's chain (penalties → top_k → top_p → min_p → temperature) *over the drafter's
   logits*, cut by the drafter's own `top_k` (`kDf2TopK`, `dflash2.cpp:121`), and write the
   top-`kSpecQEntries` (id, probability) pairs into its own mapped `h_q_` buffer in the
   `kSpecQStride` layout. Two options, decided at implementation time:
   - reuse `mtp_select(..., mode="select")` if its vocabulary window can be pointed at the
     DFlash2 shortlist (`STRATA_DF2_VOCAB`, 92,424 rows) — least new kernel code;
   - else add `df2_select_q(...)` beside the existing selector. Either way the write is to
     mapped memory, so no device→host copy enters the window.
3. **DFlash2 samples its proposal from q**, on its own Philox stream keyed by the row's
   position (the pick counter space the header reserves alongside `kSpecCtrAccept`/
   `kSpecCtrResid`), instead of returning the chain's argmax. `drafts[]` then carries the
   sampled tokens; `dprob[]` keeps the probability the cutoff consumers already read.
4. **The verifier takes it.** `if (use_df2 && df2.prob() && T > 1) ver.set_spec_q(df2.spec_q(), T - 1)`
   next to the MTP call, gated by the same `STRATA_SPEC_PROB` and `!from_sfx` conditions.
5. **Penalty history.** q must be built from the same chain as p, penalties included, so
   DFlash2 needs `set_draft_history(tail, n_tail, next)` on the MTP pattern
   (`mtp.cpp:615`) — otherwise a penalised request gets a residual computed against the
   wrong p.

Not in scope for the first cut: `--spec-min-p`, the confidence/adaptive window arms, batch
slots, and the peer tier.

## Gates

1. **Flag off ⇒ byte-identical** (`STRATA_SPEC_PROB` unset): no q build, no sampler in the
   drafter, the draft token is the chain token exactly as today.
2. **Distribution test.** With a synthetic p and q, N = 100k emitted tokens must match p
   within a binomial CI per token (this is what `spec_prob_test.cpp` already does for
   point masses and lists; add a DFlash2-shaped row over a 92k shortlist).
3. **Point-mass parity.** Every row without a q list must behave exactly as today — the
   header's "no q means point mass, never q = 0" rule.
4. **Sampled A/B, no correctness question:** the change cannot alter the output
   distribution (that is the point of the residual), so the measurement is purely speed.

## Measurements

Reuse the harness already in the copy:

- `bench/results/2026-12-13-exl3-host-embedding/sweep/run_sampler_ab.sh` — greedy vs
  sampled at fixed `spec`/`conf`, 3 prompts × 3 reps, repetition guard in `analyze.py`.
- `bench/results/2026-12-13-exl3-host-embedding/sweep/run_sweep.sh` — conf sweep under
  sampling, to re-tune `--draft-conf` now that the acceptance rule changed.

Accept if, on sampled requests, acceptance rises toward the greedy figure (from 63.9% toward
~76% on code) and `tok/s` recovers most of the 17% gap, with the per-window cost of building
q visible in `ms/round` (expected: a fraction of a millisecond against 25–40 ms). Also record
`tokens/round`, because a *shorter* window is the other half of today's loss and q-based
acceptance does not fix that — the cutoff is still sampler-blind, which is why step 6 below
matters.

## Follow-on, deliberately separate

6. **Sampler-aware window cut.** `df2_prefix_window` reads the drafter's untempered
   `dprob`, so under sampling it trims as if the target were greedy. Once q exists, the cut
   can use the *expected* acceptance `Σ p(d)·1[d in q]`, or the tempered prefix product.
   That is a second change with its own measurement — it is where the remaining 3.12 → 2.25
   window loss on prose lives.

## Order of work

| # | change | files | size |
|---|---|---|---|
| 1 | `Dflash2Drafter::set_draft_sampling` + mapped params + call sites | `dflash2.{hpp,cpp}`, `generate.cpp` | ~40 lines |
| 2 | q build per row (device select into mapped memory) | `dflash2.cpp`, `kernels/` (or reuse `mtp_select`) | ~80-150 lines |
| 3 | sample the proposal from q on the drafter's Philox stream | `dflash2.cpp` | ~30 lines |
| 4 | `ver.set_spec_q(...)` for `use_df2` + gating | `generate.cpp` | ~6 lines |
| 5 | penalty history for q | `dflash2.cpp` | ~25 lines |
| 6 | tests: distribution, point-mass parity, device parity | `core/spec_prob_test.cpp`, `kernels/spec_verify_parity.cpp` | ~150 lines |
| 7 | measure: sampler A/B, then the conf sweep under sampling | `sweep/` (exists) | — |

Steps 1-5 change no default (flag-gated); step 6 is what makes them trustworthy.

## Risks

| risk | handling |
|---|---|
| q build cost per row over a 92k-row shortlist | measure `ms/round`; if it bites, build q only for the rows the cutoff keeps (they are already ≤ `spec` per window) |
| penalties mismatch (q built without them) | step 5; assert in the test that a penalised request's p and q agree |
| reproducibility | sampled drafts change with the stream; the A/B already uses 3 reps and medians, and sampled arms are not byte-comparable run to run — say so in the numbers |
| interference with the cutoff/adaptive arms | out of scope for the first cut, gated by the same `--spec >= 2` / `STRATA_SPEC_PROB` conditions |
| MTP regressions | the MTP path is untouched; its tests are the guard |
