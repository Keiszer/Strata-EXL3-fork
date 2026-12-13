# Expert-pool latency and variability plan

See the [first profiling results](../pool/README.md) for matched replay measurements and scheduling tests.

## Evidence and priority

Start with the code1 device triplet. All three runs had identical output and window hashes, 26 rounds, 105/125 accepted drafts, 16,322 direct uploads (24,208.04 MiB) and 1,139 slot moves. The slowest run was also the first process in this study.

| Trial | Prompt pool ms/position | Verify pool ms/round | Verify ring wait ms/round | Decode tokens/s |
|---|---:|---:|---:|---:|
| 1 | 15.674 | 23.761 | 15.409 | 108.16 |
| 2 | 8.787 | 21.686 | 15.046 | 114.37 |
| 3 | 8.712 | 21.075 | 15.102 | 116.16 |

The 6.96 ms prompt gap matters for time to first token. The generation target is the 2.686 ms/round difference in verifier pool time. At 26 rounds and 128 outputs that corresponds to 0.55 ms/output, about 70 ms of the 81.4 ms decode gap. This is a timing attribution, not a predicted speedup. Aggregate upload counts cannot establish identical per-layer traffic. The [previous plain run](../fp16/timings.csv) also had a high pool time. Its token graph statistic includes prompt positions.

## 1. Reproduce before tuning

* Use the device token path for profiling. Keep the current Q8_0 and Q8_1 arithmetic, pinned arena, disk-only PLE, BF16 input embeddings, 113 speculative or 121 plain slots/layer, and adapt and confidence settings. Keep the default launcher unchanged.
* Run 12 fresh code1 launches with the first after idle labeled separately, then test sustained runs and repeat after idle. Record elapsed idle time, CPU scheduling and frequency, GPU clocks, temperature, power and PCIe link state during generation. Check the first 16 rounds separately. Retain slow trials. Compare a plain 256-token chat control and device science1 and prose1 for lower acceptance. Use fixed continuation replays for code and database when text changes.
* Verify IDs, window hashes, acceptance, T1/T3/T6 counts, ordered expert IDs and transfer bytes per layer before pairing runs. Capture route hashes separately if needed. Report prompt and decode wall time separately, per-run medians and ranges, and p50/p95/p99 of individual rounds grouped by window size with sample counts. Do not infer a tail percentile from three process means.

## 2. Split the measured time

[Session graph](../../../../../src/core/session.cpp#L991) and [verification](../../../../../src/core/verify.cpp#L2724) measure host intervals around expert service. Both device paths use [run_window_device](../../../../../src/program/generate.cpp#L1531) and [run_multi_impl](../../../../../src/kernels/cuda/exl3_experts.cu#L3847). The pool counter includes GPU waits. It is not a measure of CPU expert arithmetic.

* Start with separate diagnostic passes using STRATA_EXL3_PROF=1, STRATA_EXL3_CACHE_STATS=1 and STRATA_EXL3_TIME=1. Check coverage on the device path and compare with instrumentation off. GPU events can perturb overlap. Existing [wall and graph measurements](../../decode-timing.md) are reference points.
* Fill gaps with opt-in preallocated layer records keyed by phase, round, window size, layer and wave. Record planning, distinct hits/misses, victim selection, balance moves, worker wake/join, enqueue and completion waits. Correlate with sampled HIP events for transfer, plan upload, expert kernels, shared-expert overlap and final dependency. Write records after generation. Avoid extra waits inside the layer loop.
* Compare matched fast and slow rounds. Reconcile elapsed time against the request timer. Overlapping transfers and compute cannot be added as independent savings.

## 3. Choose changes from the evidence

1. If the same bytes take longer, isolate pinned DMA service, copy queue waits and GPU clock ramp with a matched transfer replay. Compare overlap and submission grouping while retaining direct arena reads.
2. If host gaps dominate, isolate thread scheduling, inline staging threshold and worker wake/join. Compare one change at a time at matched miss counts.
3. If variation tracks misses or slot moves, replay routes to test balance cadence and migration cost. The [EXL3 cache settings](../../cache-confidence.md) differ from the GGUF adapt-async controls.
4. If expert compute dominates after accounting for overlap, profile gate/up, down and reduction by row count and resident versus streamed wave. Optimize the largest exposed interval first.

## 4. Validate

Use counterbalanced same-day runs without profiling. Rank by steady decode tokens/s and p95 round latency at equal work. Report time to first token, pooled acceptance, per-domain results, peak VRAM and cold-start cost separately. Check original and device prompt paths. Require matching stable traces and output for scheduling-only changes. Rerun the 1,440-position BF16 comparison if arithmetic changes. Leave tuning opt-in unless the gain survives repeat testing without a quality or latency regression.
