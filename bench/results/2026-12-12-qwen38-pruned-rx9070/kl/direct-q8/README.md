# Direct BF16 to Q8_0 dense weights on RX 9070

The [pinned launcher](../../../../../examples/qwen38-pruned-pinned.sh) now uses the separate Q8_0 file when present. The previous run reconstructed dense weights from EXL3 first. The new run uses the original Coder-pruned BF16 checkpoint for all 300 dense projections and the output head. Both use 2.5 bpw EXL3 experts, BF16 input embeddings, disk BF16 PLE and FP16 KV. The HIP build kept 12,288 experts in pinned RAM and 121 GPU cache slots per layer for each non-speculative logit run.

All 15 [prompts](../prompts.md) ran fresh, giving 1,440 next-token distributions at temperature 1. KL is in nats with BF16 as the reference. The relative change uses unrounded means. See [methodology](../README.md), [new logits](logits/), [pruned scores](pruned.csv) and [full scores](full.csv). These are short teacher-forced samples, so the results do not establish task accuracy or long-context quality.

## Pruned BF16 reference

| Domain | Old KL | Direct KL | Relative change | Old top-1 | Direct top-1 |
|---|---:|---:|---:|---:|---:|
| Code | 0.05344 | 0.04912 | -8.07% | 95.5% | 96.2% |
| Math | 0.04263 | 0.03747 | -12.11% | 93.4% | 93.4% |
| Science | 0.11658 | 0.10223 | -12.31% | 80.9% | 80.2% |
| Prose | 0.15065 | 0.12264 | -18.59% | 81.2% | 85.8% |
| Creative | 0.19867 | 0.17698 | -10.92% | 75.0% | 75.3% |
| Overall | 0.11239 | 0.09769 | -13.08% | 85.2% | 86.2% |

## Full BF16 reference

| Domain | Old KL | Direct KL | Relative change | Old top-1 | Direct top-1 |
|---|---:|---:|---:|---:|---:|
| Code | 0.10470 | 0.10154 | -3.02% | 93.4% | 94.4% |
| Math | 0.19618 | 0.19121 | -2.53% | 85.8% | 85.1% |
| Science | 0.29355 | 0.29279 | -0.26% | 76.4% | 74.7% |
| Prose | 0.41173 | 0.38380 | -6.78% | 65.6% | 67.7% |
| Creative | 0.63195 | 0.60495 | -4.27% | 57.6% | 59.4% |
| Overall | 0.32762 | 0.31486 | -3.90% | 75.8% | 76.2% |

## Checks

The [reference check](checkgg.log) compared all 110,796,800 blocks against the build's GGML quantize_row_q8_0_ref with independent V-head reordering. All decoded weights matched. 1,680 blocks had scales that underflowed to FP16 zero, where the converter zeroed the unused codes. The fallback reproduced the prior code1 logits byte for byte. A separate [24-token DFlash2 smoke test](spec6.log) accepted 19 of 20 proposals with SPEC=6. This was a compatibility check only.

## Reproduce

Run from the repository root after building the HIP engine. The converter requires CPU PyTorch and safetensors. Skip conversion if the file is installed. The converter refuses to overwrite existing weights.

```bash
source ~/strata-exl3-env.sh
k=bench/results/2026-12-12-qwen38-pruned-rx9070/kl
export STRATA_EXL3_DENSE_Q8_FILE="$PWD/../models/qwen38-flash-next-coder-pruned-dense-q8_0.safetensors"
if [[ ! -f "$STRATA_EXL3_DENSE_Q8_FILE" ]]; then
    build-hip/df8/py tools/qwen38_dense_q8.py ../models/qwen38-flash-next-coder-pruned-bf16 "$STRATA_EXL3_DENSE_Q8_FILE"
fi
scratch=$(mktemp -d "$PWD/build-hip/direct.XXXXXXXX")
bash "$k/dump.sh" "$scratch"
for ref in pruned full; do
    python3 "$k/rescore.py" --reference "$ref" --target "$scratch" --output "$scratch/$ref.csv"
    python3 "$k/summarize.py" "$scratch/$ref.csv"
done
```

To use the previous loader, explicitly export an empty STRATA_EXL3_DENSE_Q8_FILE.
