# EXL3 routing and kernel checks on RX 9070

Using the [direct Q8_0 setup](../README.md), identical token IDs and SPEC=0, all 15 new STRATA_ROUTE_TAIL_SKIP=7 dumps matched STRATA_ROUTE_TAIL_SKIP=0 byte for byte. Both also matched the default logits. The 1,440-position KL between these two target runs is zero.

| STRATA_ROUTE_TAIL_SKIP | Pruned BF16 → target | Full BF16 → target |
|---|---:|---:|
| Unset | 0.09769 | 0.31486 |
| 0 | 0.09769 | 0.31486 |
| 7 | 0.09769 | 0.31486 |

All scores are in nats. [Pruned BF16 scores](tail-seven-pruned.csv) and [full BF16 scores](tail-seven-full.csv) include every position.

The default of 7 applies to eligible server configurations. In src/core/expert_source.cpp the generic expert_pool_dispatch_multi uses zero-based ranks and omits an uncached expert only when no row in the window chose it above that threshold. In src/program/generate.cpp, both the EXL3 server and speculative CLI select drive_exl3_pool_multi, which uses the EXL3 expert stream instead. This test does not measure the cost of deliberately dropping experts.

Separate SPEC=6 checks on creative1 generated 64 tokens three times per setting. The continuations varied within each setting. These runs do not establish a causal effect and are excluded from KLD.

The complete FAST_DECODE=0 [comparison](basic.csv) measured 0.09981 nats against pruned BF16 versus 0.09769 with the pinned launcher. The [individual switches](probes.csv) were screened on creative1 only. A positive change means removing the switch increased KLD. The cache row disables balancing, device token scheduling and the optimized unpacker together. The rdna row sets STRATA_EXL3_RDNA_NATIVE=0.

## Replay from repository root

```bash
source ~/strata-exl3-env.sh
k=bench/results/2026-12-12-qwen38-pruned-rx9070/kl
scratch=$(mktemp -d "$PWD/build-hip/tail.XXXXXXXX")
for rank in 0 7; do
    STRATA_ROUTE_TAIL_SKIP=$rank FAST_DECODE=1 bash "$k/dump.sh" "$scratch/$rank"
    for ref in pruned full; do
        python3 "$k/rescore.py" --reference "$ref" --target "$scratch/$rank" --output "$scratch/$rank-$ref.csv"
        python3 "$k/summarize.py" "$scratch/$rank-$ref.csv"
    done
done
for f in "$scratch"/0/*.target; do cmp "$f" "$scratch/7/${f##*/}"; done
```

## Expert output accumulation

The [pinned launcher](../../../../../../examples/qwen38-pruned-pinned.sh) enables native MoE combination for plain decode. The [native kernel](../../../../../../src/kernels/cuda/native_moe.cu) accumulates in FP32. Removing only this flag selects the [FP64 fallback](../../../../../../src/kernels/cuda/shared_expert.cu) before writing FP32 output. The earlier creative1 screen favored the fallback, but the mean across all 15 prompts favored the pinned settings slightly.

| Domain | Pinned | FP64 combine | FAST_DECODE=0 |
|---|---:|---:|---:|
| Code | 0.04912 | 0.04853 | 0.05002 |
| Math | 0.03747 | 0.04034 | 0.04223 |
| Science | 0.10223 | 0.10058 | 0.09974 |
| Prose | 0.12264 | 0.12297 | 0.12365 |
| Creative | 0.17698 | 0.17777 | 0.18343 |
| Overall | 0.09769 | 0.09804 | 0.09981 |

[Per-position FP64 results](combine-off.csv) use the same 1,440 prefixes, pruned BF16 reference, and SPEC=0. Each domain contains three passages. Small differences may depend on the sample. Speculative verification requests native combination independently of the plain decode launcher flags.

```bash
a="$k/direct-q8/flags"
STRATA_EXL3_ENGINE="$PWD/$a/without-combine.sh" FAST_DECODE=1 bash "$k/dump.sh" "$scratch/combine"
python3 "$k/rescore.py" --reference pruned --target "$scratch/combine" --output "$scratch/combine.csv"
python3 "$k/summarize.py" "$scratch/combine.csv"
```
