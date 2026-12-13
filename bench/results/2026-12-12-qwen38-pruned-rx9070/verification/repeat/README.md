# DFlash2 prompt dispatch on the RX 9070

**Use the device path for reproducible profiling. Keep the launcher default for general use.** Each device triplet matched all 128 output IDs and every recorded verification window. Across the original triplets every first residual hash differed within each prompt, and differences first reached the generated IDs after 10–100 common tokens. This localizes the earliest observed divergence to before the first draft proposal. These tests do not identify a particular kernel as its cause.

| Prompt | Distinct outputs off → on | Common output prefix off → on | Draft acceptance off → on | Median decode tokens/s off → on |
|---|---:|---:|---:|---:|
| Code completion | 2 → 1 | 96 → 128 | 82.9% → 84.0% | 116.82 → 114.37 |
| Coding chat | 2 → 1 | 100 → 128 | 67.1% → 64.6% | 96.47 → 96.00 |
| Math | 3 → 1 | 58 → 128 | 63.7% → 57.7% | 82.11 → 78.05 |
| Science | 3 → 1 | 25 → 128 | 52.6% → 47.7% | 73.16 → 66.29 |
| Prose | 3 → 1 | 12 → 128 | 44.3% → 41.2% | 65.56 → 62.87 |
| Creative | 3 → 1 | 10 → 128 | 53.4% → 86.2% | 67.05 → 107.99 |

Across 18 launches per setting, median prompt speed rose from 40.505 to 44.745 tokens/s (+10.5%). Median time to first token fell from 2,345 to 2,137 ms. All 36 runs had 113 slots/layer. Only one of the 18 paired continuations matched across settings. Comparing the two modes measures the experience on these prompts, including changes in generated text.

Overall throughput (total generated tokens divided by total decode seconds) rose from 80.90 to 82.97 tokens/s. Pooled acceptance went from 60.1% to 61.8%. Excluding the entire creative prompt as a sensitivity check reverses both results. Throughput fell from 82.07 to 79.30 tokens/s and acceptance from 61.5% to 58.1%. No consistent decode improvement emerged. This short test measures repeatability, not KL, factual accuracy or general quality.

### Creative control

All three device trials immediately repeated a 24-token span. One of three original trials repeated a 52-token span. No other main run repeated an adjacent span of eight or more tokens. With adaptive sizing disabled, both fixed-six controls matched one another, shared the first 102 tokens with the adaptive run and repeated the same caravan sentence. Both plain controls matched one another and diverged from adaptive after ten tokens without repeating that sentence. Plain decode also changes the arithmetic path and cache size (121 slots/layer). This comparison cannot isolate a drafter defect. For creative use, check on more independent prompts before generalizing from this example.

The [expert-pool work plan](pool-plan.md) uses the stable traces to hold the generated workload constant.

## Protocol

On December 12, 2026, the [pinned launcher](../../../../../examples/qwen38-pruned-pinned.sh) ran on the Ryzen 5 9600X and RX 9070 with Linux HIP 7.2. We used the 2.5 bpw Coder-pruned target, Q8_0 dense projections directly from BF16, standard Q8_1 activations, BF16 input embeddings in VRAM, FP16 KV, all 12,288 experts pinned and PLE read directly from SSD. The drafter was DFlash2 EXL3 4.00 bpw with the 92,424-token shortlist and adaptive one-, three- and six-row verification. STRATA_EXL3_VERIFY_DEVICE stayed on. STRATA_EXL3_TOKEN_DEVICE toggled the serial prompt and first-output path. Neither arm changes the verifier flag.

The [five 96-token prefixes](../../kl/prompts.md) were the first sample of each domain. The sixth was the 37-token launcher chat prompt asking for an LRU implementation and tests. Each setting ran three fresh processes per prompt with 128 greedy output tokens and the same engine. The order within each pair alternated across prompts and passes. GPU access was serialized. Two additional pairs checked the creative prefix with device prompt processing, either plain decode or fixed six-row verification. The controls ran between main trials.

[Runs](runs.csv) include hashes of prompt, output and verification trace, performance and transfer counters. Each .hash line stores round, position, window length, residual hash and target argmax IDs. [Analysis](analyze.py) validates each emitted span against the window position deltas after the first token. Matching these traces does not establish equality of every logit, route or intermediate tensor. The last verification window can contain proposed tokens beyond the output limit. Acceptance uses all proposals counted by the engine. The repeat metric searches for two consecutive identical spans of token IDs and records the longest span length. It will miss paraphrases and nonadjacent repetition.

Prompt pool time is per serial token-graph call through the first output. Verification pool time is per speculative round. DMA counters cover the process and slot moves are aggregate counts. Neither captures the timing of individual transfers. Use [fixed-text replays](../README.md) for speed comparisons across settings. Free generation can change the number and size of windows, expert usage and work per output token.

## Reproduction

Run from the repository root with the same local model files and ROCm environment. The run scripts skip completed .ids files. Copy the scripts to a fresh sibling directory to avoid overwriting these results.

```bash
v=bench/results/2026-12-12-qwen38-pruned-rx9070/verification
dest=$(mktemp -d "$v/recheck.XXXXXXXX")
cp "$v"/repeat/{run.sh,control.sh,analyze.py} "$dest/"
bash "$dest/run.sh"
bash "$dest/control.sh"
python3 "$dest/analyze.py"
```

The raw logs and engine stay local. The [summary](summary.csv), [controls](controls.csv), generated IDs, window hashes and checksums are retained alongside the scripts.
