# Expert transfers and draft confidence on RX 9070

See the [DFlash2 confidence cutoff comparison](draft-cutoff.md) for the newer prefix and adaptive options.

Measured on December 12, 2026 with the pruned Qwen3.8 Flash Next Coder 2.5 bpw EXL3, DFlash2 4.00 bpw and the English/code shortlist. Linux HIP 7.2 Release, RX 9070 16 GB (gfx1201), Ryzen 5 9600X. Single sequence, greedy decoding, 4,096 context, FP16 KV, 37 prompt tokens and 256 outputs. Dense projections and head use Q8_0, the BF16 input table stays in VRAM, all 12,288 experts stay in 17.81 GiB pinned RAM and PLE reads directly from SSD with zero cached rows. Automatic VRAM sizing started with 113 expert slots per layer for DFlash2 and 121 for plain decode.

## Which settings work

The [EXL3 setup](../../../src/program/generate.cpp#L3386) clears the GGUF adaptive tier. Its defaults of four rounds, 0.7 decay and 96 swaps and the serving switch `--adapt-async` have no effect on this GPU. A separate optional multi-GPU peer tier can use those values. On one GPU, a miss triggers a direct upload of the requested expert. The [layer balancer](../../../include/strata/kernels/exl3_layer_balance.hpp) moves slot references between layers at forward boundaries. Moving a slot can evict an expert but does not itself copy weights across PCIe.

The [pinned launcher](../../../examples/qwen38-pruned-pinned.sh) enables two changes together for six-row DFlash2 with the shortlist. Both switches default off in the engine.

* `STRATA_EXL3_BALANCE_WINDOW=1` counts a distinct expert once per layer per verification window, even if all six rows use it. On each window the [expert stream](../../../src/kernels/cuda/exl3_experts.cu) multiplies the previous scores by 0.90 and adds one for each expert used. Eviction uses the lowest score among eligible slots with LRU as the tie-break. Scores follow expert IDs as slots move. `STRATA_EXL3_CACHE_DECAY` overrides the multiplier. The older LFU policy disables layer balancing, so leave `STRATA_EXL3_CACHE_POLICY` unset for this mode.
* Every 24 or more rows the balancer counts distinct IDs over the last two intervals. It scales each layer's deviation from the mean by 1.25 and moves halfway toward that budget, preserving the total and at least 80 slots per layer. Previously it used 32 rows and unit scale.
* `STRATA_DF2_CONFIDENCE_WINDOW=1` verifies only the anchor before the first draft, then verifies three rows if the product of the five selector scores is below 0.20 and six otherwise. The [policy](../../../include/strata/spec/draft_policy.hpp) leaves target verification over the full vocabulary. The older CLI `STRATA_DF2_ADAPT_WINDOW=1` history policy has priority. In the serial server loop the new opt-in policy takes precedence over the existing `STRATA_DF2_MIN_P` cutoff for six rows. Only the CLI was benchmarked.

## Cache replay

The [offline sweep](cache-sweep.csv) used route IDs recorded in a temporary build for two six-row continuations and one plain code run. The simulator followed the ranked profile, protected hits in each grouped window and processed host prompt routes in their original order. The original policy reproduced all three runs' total upload counts including warmup and prompt (19,472, 23,333 and 16,989) and slot moves (926, 1,130 and 947). CSV upload counts exclude warmup and prompt. Move counts include prompt. An epoch of 9999 disables rebalancing on these traces, decay zero selects LRU and `all` permits all requested moves. The cap experiment distributed moves among donors and recipients by descending distance to target, one slot each per pass.

| Fixed trace | Earlier LRU uploads | Tuned uploads | Tuned with a 96-move cap |
|---|---:|---:|---:|
| Code, six rows | 11,079 | 10,362 | 10,613 |
| Database, six rows | 14,515 | 13,835 | 14,117 |
| Code, plain | 8,404 | 8,064 | 8,377 |

The combined six-row score favored 0.90 decay, while code alone favored 0.95 and plain decode favored 0.97. A 256-move cap tied unrestricted rebalancing on these traces. A cap of 96 increased transfers on each trace. The engine keeps unrestricted moves. Replay holds routing fixed and estimates misses. It does not model arithmetic changes, GPU overlap or wall time.

## Draft confidence

The [selector](../../../src/kernels/cuda/dflash2.cu#L559) normalizes over the top 16 candidates. Its product ranks windows by confidence. The probability of target acceptance can differ considerably. The [recorded windows](draft-confidence.csv) exclude the initial empty draft. The earlier CLI counted five zero-initialized proposals there. The new path uses a one-row first window.

| Fixed six-row trace | Product below 0.20 | Drafts accepted | Product at least 0.20 | Drafts accepted |
|---|---:|---:|---:|---:|
| Code | 7 windows | 13/35 (37.1%) | 46 windows | 193/230 (83.9%) |
| Database | 38 windows | 48/190 (25.3%) | 48 windows | 120/240 (50.0%) |

Only one of the seven low-confidence coding windows and none of the 38 low-confidence database windows accepted all five proposals. Shortening them can still forgo some accepted tokens. The benchmark measures the resulting extra rounds.

## Measured GPU transfer spans

The [run data](cache-confidence.csv) use `time` for runs with `STRATA_EXL3_TIME=1`, `old` for the previous policy, `cache` for the cache change alone and `new` for both changes. Each row represents one run. Upload totals sum the GPU staging spans over decode only. They overlap expert work. The SSD read counters include the prompt. The snapshot of the original CLI counted the empty first proposals in its acceptance denominator.

| Replay | Expert uploads | Upload MiB | Upload span, ms | Expert pool, ms | PLE SSD reads |
|---|---:|---:|---:|---:|---:|
| Code, earlier | 11,216 | 16,635 | 753.87 | 1,114.75 | 9,992 |
| Code, cache only | 9,915 | 14,705 | 712.83 | 1,056.40 | 9,800 |
| Code, both | 9,854 | 14,615 | 675.97 | 1,030.92 | 9,408 |
| Database, earlier | 14,651 | 21,730 | 1,128.31 | 1,736.54 | 13,064 |
| Database, cache only | 13,990 | 20,749 | 1,126.35 | 1,740.22 | 13,064 |
| Database, both | 12,615 | 18,710 | 936.66 | 1,532.48 | 11,376 |

The cache-only database run reduced transfers but barely changed the staging span. Confidence windowing skipped work in multiple stages, including PLE reads. The combined code pair both took 55 rounds. The combined database pair took 87 and 89 rounds. These are short measurements on the prompts used to tune the policy.

## Decode without timing events

| Replay | Earlier tokens/s | Tuned tokens/s | Change | Earlier acceptance | Tuned acceptance |
|---|---:|---:|---:|---:|---:|
| Code | 117.87 | 123.97 | +5.2% | 206/270 (76.3%) | 206/238 (86.6%) |
| Database | 73.73 | 81.56 | +10.6% | 168/435 (38.6%) | 166/323 (51.4%) |

A second database replay measured 80.92 tokens/s. Free generation on code reached 120.95 tokens/s with 205 of 249 draft proposals accepted. The higher acceptance fraction partly reflects fewer proposals. Each forced replay feeds the same saved continuation even when the target would pick a different token. Individual runs differed from the forced argmax at up to four of 255 decisions. This measures throughput, not output equivalence. The shortlist and target vocabulary stayed the same across these comparisons.

Plain code measured 36.18 and 48.77 tokens/s with the original settings and 48.71 with 0.97 decay. The initial pair produced different token IDs. With timing events enabled, uploads fell from 8,404 to 8,024, but two control runs with the same transfer volume reported 354 and 602 ms of staging and 34.87 and 46.92 tokens/s. The tuned run measured 584 ms and 47.15 tokens/s. Plain defaults stay unchanged given that variation.

## Reproduction

Run the following from the repository root in a fresh shell after a Release HIP build. The [replay script](follow.sh) uses the [code continuation](follow.ids) or [database continuation](database-follow.ids). Prefix a run with `STRATA_EXL3_TIME=1` for GPU spans.

```bash
bench=bench/results/2026-12-12-qwen38-pruned-rx9070
for prompt in code database; do
    TUNE_IO=0 "$bench/follow.sh" "$prompt"
    STRATA_DF2_CONFIDENCE_WINDOW=0 "$bench/follow.sh" "$prompt"
    "$bench/follow.sh" "$prompt"
done
SPEC=6 ./examples/qwen38-pruned-pinned.sh
STRATA_EXL3_BALANCE_WINDOW=1 STRATA_EXL3_CACHE_DECAY=0.97 ./examples/qwen38-pruned-pinned.sh
```

The HIP build passed `draft_policy_test`, `dflash2_vocab`, `exl3_device_window` and `exl3_device_window_frequency` with the real model for both window tests. CUDA, SYCL, long contexts, concurrent requests and serving were not tested. Free VRAM after capturing the additional verifier widths was not measured.
