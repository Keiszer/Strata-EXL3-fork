# Pruned BF16 versus deployed EXL3, December 12, 2026

The pinned RX 9070 launcher generated [fresh logits](logits/) for all [15 passages](../prompts.md) with speculation disabled. KL uses the saved 256-expert [BF16 reference](../control/) as P and deployed 2.5 bpw EXL3 as Q. Both use the same expert mask and BF16 PLE. Results include weight conversion and runtime arithmetic. See [methodology](../README.md) and [per-position results](positions.csv).

All 15 new target files matched the previous run byte for byte. Both top IDs matched the recorded pair at every position. KL in nats and TV reproduced the original scores within 1e-10.

| Domain | Positions | Mean KL | Median KL | P95 KL | Mean TV | Same top token |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 288 | 0.15065 | 0.11009 | 0.45477 | 0.17850 | 81.2% |
| Math | 288 | 0.04263 | 0.01442 | 0.16318 | 0.06892 | 93.4% |
| Science | 288 | 0.11658 | 0.07439 | 0.35529 | 0.14751 | 80.9% |
| Creative | 288 | 0.19867 | 0.12709 | 0.59274 | 0.20182 | 75.0% |
| Code | 288 | 0.05344 | 0.00488 | 0.26418 | 0.06033 | 95.5% |
| Overall | 1440 | 0.11239 | 0.05868 | 0.41315 | 0.13142 | 85.2% |

From the repository root, rerun into an empty scratch directory with the local HIP environment.

```bash
export STRATA_EXL3_DENSE_Q8_FILE=''  # Original EXL3-to-Q8_0 baseline
source ~/strata-exl3-env.sh
suite=bench/results/2026-12-12-qwen38-pruned-rx9070/kl
bash "$suite/replay-2026-12-12/replay.sh" "$(mktemp -d "$PWD/build-hip/replay.XXXXXXXX")"
```
