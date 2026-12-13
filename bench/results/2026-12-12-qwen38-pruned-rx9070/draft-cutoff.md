# DFlash2 cutoff comparison

December 12, 2026. RX 9070 16 GB, Ryzen 5 9600X, Linux HIP 7.2 Release, pruned Qwen3.8 Flash Next Coder 2.5 bpw EXL3 with compressed DFlash2 4.00 bpw. The [pinned launcher](../../../examples/qwen38-pruned-pinned.sh) used 113 starting expert slots per layer, 5,424 of 12,288 experts in VRAM (44.1%), all experts in pinned RAM, 0.90 window decay, Q8_0 dense projections, BF16 input embeddings in VRAM, direct SSD PLE reads, FP16 KV, a 4,096 context limit, the 92,424-token proposal shortlist and full target vocabulary.

## Which confidence setting applies

Mainline Strata uses [cumulative prefix confidence](https://github.com/Niko1221/Strata/blob/main/engine/include/strata/spec/window_rule.hpp#L67-L75) for DFlash2. In its [Qwen3.8 setup table](https://github.com/Niko1221/Strata/blob/main/terminal/strata_control/drafting.py#L309-L329), 7,500 to 11,999 cached experts select 0.50. The 3,000 to 7,499 band selects 0.70. Its CUDA calibration used a model with 24,576 experts. Matching the absolute slot count of this pruned model gives 0.70. Matching its fraction gives 10,848 slots on the larger model, in the 0.50 band. These runs evaluate both values on HIP using this fork's selector and quantized weights.

* The existing six-row launcher multiplies all five selector scores and checks three rows if the product is below 0.20, otherwise six. Rows include the anchor.
* The optional adaptive cutoff raises 0.20 to 0.30 if the rolling success rate for the first two proposals drops below 60%, then restores 0.20 at 75%. Each result carries 1/8 of the moving average after initialization at 70%. Decisions start after six observations. Checking the same prefix avoids feedback from changing the denominator. In the unprofiled runs the cutoff stayed at 0.20 on code and rose during most database windows.
* The new `--draft-conf` checks the cumulative product after each additional proposal. It stops before the first proposal that would drop below the cutoff, so one through six rows can run. The anchor is always verified. The confidence scores come from the top 16 candidates, so they can differ from actual acceptance. The fixed prefix cutoff takes precedence over adaptive windows. `--spec-min-p` remains the MTP setting.

## Results without GPU timing events

Each run used the same 37-token prompt for its task and the same [code](follow.ids) or [database](database-follow.ids) continuation. The first token comes from prompt processing. Output per round is 255 divided by the actual round count. The engine can score more proposals than remain in the last round. Its acceptance counter includes these proposals. The table averages individual runs and lists every rate.

| Prompt | Window policy | Individual tokens/s | Mean tokens/s | Rounds | Output per round | Accepted |
|---|---|---:|---:|---:|---:|---:|
| Code | 3 or 6, fixed 0.20 | 123.30, 124.42 | 123.86 | 54.0 | 4.72 | 86.5% |
| Code | 3 or 6, adaptive 0.20 to 0.30 | 125.26, 123.35 | 124.31 | 54.0 | 4.72 | 86.0% |
| Code | Prefix 0.50 | 127.81, 128.28 | 128.05 | 54.0 | 4.72 | 92.2% |
| Code | Prefix 0.70 | 125.35 | 125.35 | 58.0 | 4.40 | 94.7% |
| Database | 3 or 6, fixed 0.20 | 80.36, 82.14, 81.43 | 81.31 | 89.0 | 2.87 | 50.9% |
| Database | 3 or 6, adaptive 0.20 to 0.30 | 82.57, 82.51, 81.42 | 82.17 | 93.3 | 2.73 | 55.8% |
| Database | Prefix 0.50 | 85.52, 85.38 | 85.45 | 94.0 | 2.71 | 66.5% |
| Database | Prefix 0.70 | 82.61 | 82.61 | 107.0 | 2.38 | 80.4% |

The higher 0.70 prefix cutoff raised acceptance but required more rounds than 0.50 on both tasks. A higher acceptance percentage can result from offering fewer tokens. In the first database pair 0.50 took 94 rounds and 0.70 took 107. The first 0.50 run on each prompt reported 382 MiB free immediately before capturing the last verifier width. Steady-state free VRAM and the tighter 116-slot configuration were not measured here.

## Transfers in separate profiled runs

One replay per cell with `STRATA_EXL3_TIME=1`. These spans overlap compute and are not additive. Expert transfer totals cover decode only. PLE read counts include the prompt.

| Prompt | Window policy | Expert uploads | Upload GiB | Staging ms | Expert pool ms | PLE SSD reads |
|---|---|---:|---:|---:|---:|---:|
| Code | 3 or 6, fixed 0.20 | 9,933 | 14.39 | 676.45 | 1023.09 | 9,456 |
| Code | 3 or 6, adaptive 0.20 to 0.30 | 9,938 | 14.39 | 680.46 | 1022.78 | 9,504 |
| Code | Prefix 0.50 | 9,309 | 13.48 | 622.11 | 954.57 | 9,040 |
| Database | 3 or 6, fixed 0.20 | 12,439 | 18.02 | 925.19 | 1509.86 | 11,280 |
| Database | 3 or 6, adaptive 0.20 to 0.30 | 12,380 | 17.93 | 907.59 | 1505.41 | 10,896 |
| Database | Prefix 0.50 | 11,396 | 16.51 | 806.75 | 1381.35 | 10,032 |

The [individual measurements](draft-cutoff.csv) include all window counts, forced decisions and cache activity. The replay checks the target's greedy choice and feeds the saved output ID at each step. The target disagreed with at most 4 of the 255 forced positions per run. Different verifier shapes can change rounding. The results measure speed on two short samples, not model quality or free-generation equivalence. The original controls used the saved pre-change binary. Subsequent comparisons used the same HIP build with the new options selected or disabled. Only CLI performance was measured. The serial server integration, CUDA, SYCL and long contexts remain untested.

## Holding the available lengths constant

A separate CLI probe compared a fixed cumulative cutoff of 0.50 against a cutoff that could rise to 0.70. Both arms used the same binary, five DFlash2 proposals and the same cumulative prefix rule. Either could verify one to six rows, including the anchor. Only the threshold controller differed. The table above compares a different controller that chooses between just three and six rows.

The probe tracked whether the first two proposals both matched. It used only rounds in which their joint confidence reached 0.70, so either policy would have tested both. The running average started at 0.85 and weighted the newest observation by 1/8. After six eligible observations it raised the cutoff below 0.80 and restored it at 0.90. The controller used the preceding rounds only and reset for each run.

| Replay | Cutoff | Individual tokens/s | Mean tokens/s | Rounds | Outputs per round | Acceptance | Rounds at 0.70 |
|---|---|---|---:|---:|---:|---:|---:|
| Database | Fixed 0.50 | 86.29, 86.2 | 86.25 | 94.0 | 2.71 | 66.5% | 0.0 |
| Database | Adaptive 0.50–0.70 | 82.96, 82.12 | 82.54 | 106.5 | 2.39 | 76.9% | 90.5 |
| Code | Fixed 0.50 | 131.53 | 131.53 | 52.0 | 4.90 | 93.5% | 0.0 |
| Code | Adaptive 0.50–0.70 | 128.82 | 128.82 | 54.0 | 4.72 | 93.1% | 0.0 |

The higher cutoff reduced the average number of output tokens per verification round on the database task. It never activated on code, so the two code rates reflect run-to-run variation. The target disagreed with zero to six of the 255 forced positions across the six runs.

The [per-run results](draft-length.csv) use the same pruned RX 9070 configuration and continuations as the preceding tests. Database trials ran in fixed, adaptive, adaptive, fixed order, then one code pair. Counts include the initial anchor-only round. Acceptance uses proposed tokens, while outputs per round counts the 255 tokens actually emitted in the loop. The last window can extend past the output limit. These are short replays, so small rate differences need more samples.

The launcher setting `SPEC=6 DRAFT_CONF=0.50` varies verification length every round while keeping the maximum fixed. Changing the [drafter maximum](../../../src/core/dflash2.cpp#L731) during generation would synchronize the GPU and invalidate its graphs. The 0.50–0.70 controller was confined to a benchmark build. It does not change the engine or launcher defaults.

## Reproduction

Run from a fresh shell in the repository root. The [replay script](follow.sh) selects six rows. Prefix a command with `STRATA_EXL3_TIME=1` for detailed transfers.

```bash
bench=bench/results/2026-12-12-qwen38-pruned-rx9070
for prompt in code database; do
    "$bench/follow.sh" "$prompt"
    STRATA_DF2_ADAPT_MIN_P=1 "$bench/follow.sh" "$prompt"
    DRAFT_CONF=0.50 "$bench/follow.sh" "$prompt"
    DRAFT_CONF=0.70 "$bench/follow.sh" "$prompt"
done
```
