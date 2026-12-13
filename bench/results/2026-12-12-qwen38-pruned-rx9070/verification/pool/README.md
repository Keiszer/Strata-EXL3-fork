# RX 9070 expert-pool latency

## Findings

The main latency change persisted on layers with zero missing experts. Start the next experiment with the interaction between the primary expert stream and the waiting token graph. The trace narrows the location but does not establish which GPU operation or runtime policy caused the slowdown. No performance default changed.

| Plain 256-token chat | Slower launch | Faster launch |
|---|---:|---:|
| Decode tokens/s | 34.69 | 45.50 |
| Routed callback ms/output | 14.831 | 8.652 |
| Of which compute-stream wait ms/output | 13.845 | 7.781 |
| Host staging ms/output | 0.066 | 0.059 |
| Median wait on all-hit layers, µs | 254.3 | 116.9 |

The two traces matched every ordered route hash, transfer count, cache hit/miss count, move count and output ID. Of 12,288 layer calls after the prompt, 6,365 had no upload. A 6.06 ms/token increase in compute-stream waiting accounted for about 98% of the callback increase. This is elapsed host time until GPU completion, not pure kernel time. All direct arena jobs in this configuration bypassed worker wake-up. Optimizing worker dispatch alone would leave that wait intact.

### Load and placement

* Before the reported CPU load change the 12 baseline coding trials (base01–12) reached 112.59–119.94 tokens/s, median 117.09. They matched the same 26 rounds, 105/125 drafts accepted, 1,139 slot moves and 16,322 transfers. Sampled main-thread scheduling delay and throughput correlated at −0.80 in that batch.
* After the change, four additional coding controls (free1–4) reached 119.40, 107.75, 108.26 and 106.73 tokens/s. Their sampled scheduling delays were 0.050, 0.096, 0.116 and 0.100 ms. All four had median PCIe 32 GT/s ×16. The slowdown persisted with little measurable host scheduling delay. These are separate time periods with different builds. Neither the CPU change nor any single setting can be assigned the difference.

The eight host-placement trials alternated the host between CPU 0 and CPU 5. CPU 0 produced 108.02, 119.71, 119.92 and 119.55 tokens/s. CPU 5 produced 107.84, 107.34, 119.82 and 118.93. The first three trials in chronological order were slow, then all five others were fast. Both placements experienced both regimes. The time pattern makes attributing the difference to host placement unreliable.

### Scheduling experiments

| Direct transfers submitted before resident compute | Four trials, tokens/s | Median tokens/s |
|---|---|---:|
| None | 115.27, 118.42, 108.06, 119.20 | 116.85 |
| One | 114.26, 119.32, 106.80, 119.12 | 116.69 |
| All | 105.70, 118.53, 106.97, 118.61 | 112.75 |

Comparing only b–d after the CPU change, none/one/all gave medians of 118.42/119.12/118.53 tokens/s. A small difference changed direction. The early-transfer experiment was removed from the engine.

STRATA_EXL3_SKIP_EMPTY_STAGE=1 on plain decode yielded 35.09 and 45.91 tokens/s. Two interleaved off trials yielded 34.99 and 35.16. The enabled path still experienced a slow run and the unmodified plain2 control also reached 45.50, so the sample cannot establish a reliable fix. Seven additional plain runs with HIP events all ran slowly at 34.36–34.74 tokens/s. Their per-run median upload intervals were 1.56–1.65 ms/output and the FFN intervals were 10.80–11.05 ms/output. A fast HIP-event control was not observed. Event instrumentation itself may influence scheduling.

### Final build and next test

The rebuilt HIP engine retains only the optional trace. After 30 seconds without a benchmark the final code1 run reached 119.33 tokens/s. The trace-enabled repeat reached 118.52. Both passed the original token and verification checks. The layer trace matched the four earlier instrumented coding runs in its first ten fields, including ordered route hashes and cache decisions. This single pair checks correctness and cannot quantify profiling overhead. The last plain event run on the final build reached 34.54 tokens/s. Across the study there were 47 speculative and 13 plain launches.

Next, isolate a fully resident layer with the same ordered routes, launch geometry and input buffer. Compare it alone and concurrently with the token graph waiting for the host. Sample a small fraction of GPU timestamps to avoid the full event profiler's potential effect. Hold transfers at zero and measure both device duration and host completion delay. If the GPU interval grows, separate the resident GEMV and combine kernels. If only the host duration grows, isolate stream polling and completion signaling. This isolates a possible cause before further cache tuning.

## What the layer trace measures

This follows the [repeatability study](../repeat/README.md) on Linux HIP 7.2, RX 9070 and Ryzen 5 9600X. All tests kept the 2.5 bpw Coder-pruned EXL3 target, direct Q8_0 weights, Q8_1 activations, FP16 KV, BF16 token embeddings in VRAM, direct SSD PLE reads, all 12,288 experts in pinned RAM and automatic VRAM caching. Each trial was a fresh CLI process. GPU access was serialized with flock. The [raw run table](runs.csv) gives the settings and timing counters.

The coding test uses code1, 96 prompt tokens, 128 generated tokens, DFlash2 EXL3 4.00 bpw with the shortlist and adaptive 1/3/6 verification, STRATA_EXL3_TOKEN_DEVICE=1 and STRATA_EXL3_VERIFY_DEVICE=1. Each run must reproduce the original device window trace and generated IDs. All code1 runs used 113 slots/layer. In the traced runs the startup fill accounted for 5,424 of 16,322 uploads. The other 10,898 transfers came from serial prompt processing and verification combined. Each direct transfer is 1,555,200 bytes. The four instrumented code1 trials also matched per-layer ordered expert ID hashes, cache counts, bytes and moves.

The [plain control](plain.csv) uses the launcher chat prompt and 256 greedy tokens, with 121 slots/layer. For this test the analysis removes 36 prompt positions and keeps the first generated token. It checks the full output against a previous plain run and compares the first ten layer fields across trials.

### Reading the counters

* [Layer records](trace01.layers.csv) use microseconds. Plan covers route construction, balance and resident ordering. Prep includes selecting slots and building transfer jobs. Stage measures host submission and any staging join. Sync measures host time waiting for the expert compute stream to complete. This can include outstanding transfers, GPU execution and host descheduling. Other is residual callback time, including launch and dispatch overhead.
* [Window totals](windows.csv) sum 48 layer records. Negative indices cover the serial token graph including the first output. Index 0 is the first verification window. For 100 six-row coding windows the callback p50/p95/p99 were 21.07/28.12/35.28 ms. The median components were 0.12 ms planning, 0.88 ms prep, 0.34 ms staging, 18.73 ms sync and 1.01 ms other. Separate medians need not sum to the median total. These observations repeat 25 windows four times.
* Transfer volume matters within a run. The six-row code windows ranged from 79 to 410 transfers, with a 0.83 Pearson correlation between job count and callback duration. Window 12 needed 410 transfers and took 27.97–38.03 ms across repeats. Window 25 needed 79 and took 18.60–20.04 ms. Prose and science were also replayed once each. Their three-row windows had median service times of 12.39 ms (59 observations) and 12.61 ms (44).
* [HIP event results](events.csv) come from separate runs. Their FFN interval can include waits between resident and missing expert passes. Upload, FFN and sync intervals overlap. Instrumented results are diagnostic and cannot establish a speed gain. The host counters in runs.csv are averages over the whole prompt or all verifier rounds, including the one-row anchor.
* Hardware samples use sysfs and the main thread's /proc schedstat about every 100 ms. The summary uses the region after the six-row graph capture message with VRAM usage above 16 GB. This approximates steady decode, especially for mixed windows. Delay is the change in runnable time waiting for a CPU between the first and last matching sample. It excludes the edges and other threads. Clock units are Hz for GPU and kHz for CPU, power is µW, temperature is millidegrees Celsius.

## Reproduce

Run from the repository root with the existing ROCm environment. The watcher is specific to this Linux host (card1, host cores 0 and 5). Check those IDs before running elsewhere. Results use new paths. The saved layer and hardware CSVs and engine logs stay on the local drive. The smaller summary CSVs contain the derived measurements. Layer and hardware sampling are diagnostic options.

```bash
v=bench/results/2026-12-12-qwen38-pruned-rx9070/verification
d=$(mktemp -d "$v/pool-replay.XXXXXX")
cp "$v"/pool/{*.py,*.sh,plain.expected} "$d/"
bash "$d/run.sh" base{01..12} prof stats events trace{01..04}
INPUT=science1 bash "$d/run.sh" traceScience
INPUT=prose1 bash "$d/run.sh" traceProse
bash "$d/plain.sh" plain1 plain2
bash "$d/empty.sh"
STRATA_EXL3_TIME=1 bash "$d/plain.sh" plainEvent{1..7}
bash "$d/placement.sh"
python3 "$d/analyze.py"
```

The [earlier DMA submission experiment](early-dma.patch) is archived separately. Its comparison script requires a HIP build with the patch applied. The baseline engine ignores that experimental variable. All early-DMA runs used the same patched binary with an explicit setting of 0, 1 or 64. The latter covers every miss in these windows. The fourth triplet ran in the order 1, 64, 0. The driver interleaved separate experiments under one GPU lock. Trials with suffix a straddled the user-reported change in CPU workload. Keep them separate from b–d.
