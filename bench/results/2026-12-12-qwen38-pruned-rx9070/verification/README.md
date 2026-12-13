# DFlash2 repeatability and plain Q8_0 decode

See the [expanded repeatability study](repeat/README.md) for 36 DFlash2 trials and four creative controls.

RX 9070 (gfx1201), Ryzen 5 9600X, Linux HIP, [pinned Coder-pruned launcher](../../../../examples/qwen38-pruned-pinned.sh). The target has 2.5 bpw EXL3 experts, direct Q8_0 dense weights, BF16 input embeddings in VRAM, direct SSD reads for PLE and FP16 KV. All 12,288 experts stay in pinned RAM. The VRAM cache held 113 slots per layer with SPEC=6 and 121 with SPEC=0.

## DFlash2

Three independent SPEC=6 runs with the same 96-token creative1 prompt emitted the same initial token (328). Before any draft proposals, the first verification window had three different residual hashes and the same target argmax (2523). This puts the earliest observed difference upstream of draft acceptance. It does not isolate a particular reduction or prove which output is more accurate.

Setting STRATA_EXL3_TOKEN_DEVICE=1 selects the existing device expert path during serial prompt processing. STRATA_EXL3_VERIFY_DEVICE stayed enabled in both arms. Three device runs and two post-build repeats matched across 22 windows and all 64 generated IDs. The hashes cover residuals and target argmax IDs, not every logit. The device continuation repeats a 24-token span immediately. Acceptance went from 28/73, 30/64 and 25/86 to 42/57 each time. Comparing speed across those different continuations would reward repetition.

Using [fixed 256-token continuations](../follow.sh) controls for that effect. The table shows mean tokens/s over two runs each in reversed order.

| Input | Prompt, original | Prompt, device | Decode, original | Decode, device |
|---|---:|---:|---:|---:|
| Code | 37.78 | 41.50 | 118.20 | 118.51 |
| Database | 36.98 | 40.56 | 78.42 | 78.52 |

The prompt gain was about 10%. Decode differences were within run variation. Keep the device prompt path optional for DFlash2. Plain decode already uses it.

## Single-token Q8_0 × FP16

The opt-in HIP kernel reads the original Q8_0 blocks, converts activations in registers and accumulates FP16 pairs into FP32. It handles attention projections and the output head. Shared and routed experts keep their existing paths. The default remains Q8_1 activations. The rebuilt default reproduced every byte of the saved code1 logits. Combining the option with SPEC=6 returned an explicit error.

| Activation | One row, µs | Relative L2 | Six rows, µs | Relative L2 |
|---|---:|---:|---:|---:|
| Q8_1 | 195.63 | 0.008299 | 240.84 | 0.008270 |
| FP16 | 162.70 | 0.006381 | 336.72 | 0.006331 |

Each time sums six matrix medians. Each error is the mean relative output L2 against FP32 multiplication with the original BF16 values. [Input preparation](fp16/prep.py) uses seed 42 Gaussian vectors and six real dense matrices, including a shared-expert projection for shape coverage. Each of five processes shuffled matrix order and took the median of seven HIP event batches rotating over at least 144 MiB of weights. The raw CSV columns are output width, input width, rows, activation, µs and relative L2. The Q8_1 measurement includes one activation conversion per matrix. The engine can reuse that conversion across projections. The one-row measurement uses the engine kernel. Six rows use a separate prototype that stayed out of the engine.

| BF16 reference | Q8_1 KL | FP16 KL | Difference |
|---|---:|---:|---:|
| Pruned, 256 experts | 0.097688 | 0.097693 | +0.000005 |
| Full, 512 experts | 0.314859 | 0.316929 | +0.002070 |

Mean KL in nats at temperature 1 over [1,440 teacher-forced positions](../kl/README.md), using all vocabulary entries. See [baseline](../kl/direct-q8/README.md), [pruned](fp16/pruned.md), [full](fp16/full.md) and [saved target logits](fp16/logits/). Both tests use SPEC=0. The lower single-matrix error did not lower mean KL. Across the 15 fixed prompts, median throughput for the 95 timed prompt tokens including logit capture was 45.29 → 45.81 tokens/s. These unpaired timings include occasional slow runs.

The [eight plain coding runs](fp16/timings.csv) used the launcher prompt and produced identical 256-token continuations. Order was ABBA BAAB with A = Q8_1. Median decode rose from 48.205 to 48.645 tokens/s (+0.91%). Mean throughput fell from 47.62 to 45.47 tokens/s. The first FP16 trial ran at 35.91 tokens/s with 14.678 ms/token in the expert pool versus 7.675–7.698 for its other trials. All trials are included. With four runs per setting this is weak evidence for a sustained speedup. Keep FP16 opt-in.

## Reproduce from the repository root

Use fresh labels to preserve the saved traces. The paired and plain scripts overwrite their own timing logs. The scripts assume the local ROCm environment in ~/strata-exl3-env.sh.

```bash
source ~/strata-exl3-env.sh
v=bench/results/2026-12-12-qwen38-pruned-rx9070/verification
STRATA_EXL3_TOKEN_DEVICE=0 bash "$v/run.sh" hostA hostB hostC
STRATA_EXL3_TOKEN_DEVICE=1 bash "$v/run.sh" gpuA gpuB gpuC
python3 "$v/check.py" gpuA gpuB gpuC
bash "$v/paired.sh"
bash "$v/fp16/plain.sh"
scratch=$(mktemp -d "$PWD/build-hip/half.XXXXXXXX")
STRATA_EXL3_Q8_FP16=1 bash "$v/../kl/dump.sh" "$scratch/logits"
for r in pruned full; do
    python3 "$v/../kl/rescore.py" --reference "$r" --target "$scratch/logits" --output "$scratch/$r.csv"
    python3 "$v/../kl/summarize.py" "$scratch/$r.csv"
done
```

For the projection test, build the gfx1201 HIP engine in build-hip first. Use Python with CPU PyTorch, NumPy and safetensors. The input checkpoint is the adjacent Coder-pruned BF16 directory used by the [direct conversion](../kl/direct-q8/README.md).

```bash
work=$(mktemp -d "$PWD/build-hip/df8/gemv.XXXXXXXX")
cp "$v"/fp16/{prep.py,inter.hip,inter.hpp,buildinter} "$work/"
(
  cd "$work"
  OPENBLAS_NUM_THREADS=4 python3 prep.py
  bash buildinter
  for i in {1..5}; do ./inter $(shuf -e {0..5}.bin) > "run$i.csv"; done
)
```
