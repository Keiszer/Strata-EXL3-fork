# Full BF16 versus deployed Qwen3.8 Flash Next Coder

[Direct BF16 to Q8_0 update](direct-q8/README.md) includes the new pinned configuration and matched results. The tables below use the original EXL3-to-Q8_0 loader.

Each row compares the next-token distribution after the same input prefix. The reference is [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) with all 512 experts available per layer. Strata ran the Coder-pruned 256-expert 2.5 bpw EXL3 model with Q8_0 dense weights, FP16 KV, disk PLE and speculation disabled on a Radeon RX 9070.

KL is the sum of P × ln(P / Q) across all 248,320 tokens, with P from BF16 and Q from Strata. Both distributions use temperature 1 and float64 log-softmax. TV is half the sum of absolute probability differences. Smaller values indicate closer distributions. The last column compares argmax predictions.

| Domain | Positions | Mean KL | Median KL | P95 KL | Mean TV | Same top token |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 288 | 0.41173 | 0.27165 | 1.28779 | 0.29162 | 65.6% |
| Math | 288 | 0.19618 | 0.04546 | 0.79789 | 0.13971 | 85.8% |
| Science | 288 | 0.29355 | 0.19455 | 0.85875 | 0.24112 | 76.4% |
| Creative | 288 | 0.63195 | 0.41654 | 1.84389 | 0.35655 | 57.6% |
| Code | 288 | 0.10470 | 0.00760 | 0.55227 | 0.08067 | 93.4% |
| Overall | 1440 | 0.32762 | 0.16628 | 1.21408 | 0.22194 | 75.8% |

## Variation across prompts

Mean KLD in nats for each of the [exact prompts](prompts.md), listed in file order within each category. The code samples cover Python, SQL and JavaScript respectively.

| Domain | Passage 1 | Passage 2 | Passage 3 |
|---|---:|---:|---:|
| Prose | 0.47014 | 0.36695 | 0.39810 |
| Math | 0.13435 | 0.13569 | 0.31850 |
| Science | 0.34769 | 0.23742 | 0.29555 |
| Creative | 0.70438 | 0.60300 | 0.58848 |
| Code | 0.04080 | 0.20231 | 0.07101 |

## Scope

The [15 passages](passages.tsv) are original short English examples. Each contributes its first 96 tokens, without chat formatting or added special tokens. Code passages use literal backslash-n for line breaks in the TSV. The [input IDs](inputs/) record the exact sequences. Each passage starts fresh. The reference processes the 15 sequences in one batch and Strata dumps prompt logits for each sequence separately. Every prefix contributes equally to the [results](positions.csv).

Differences include expert pruning, weight conversion and runtime arithmetic. These short teacher-forced comparisons measure distribution changes. They cannot establish task accuracy, long-context quality or the isolated effect of quantization. There are only three passages per category and successive prefixes share context.

The separate [24-position Python pilot](pilot/positions.csv) used all 512 router choices and fetched only the selected missing experts. Its mean KL was 0.07571 nats. It is excluded from the table.

## Saved benchmark

The [decoded prompts](prompts.md) correspond to the 96 input IDs actually evaluated. The [logits](logits/) directory holds matching .ids, .bf16 and .target files for each sample. The [pilot](pilot/) has the same file layout with 24 rows. Raw logits and local runtime files are excluded from Git. Keep these folders when copying the benchmark.

Both binary formats start with two little-endian signed 32-bit integers giving vocabulary size and row count. The payload is a row-major matrix of little-endian float32 values with shape (rows, vocabulary). The .bf16 extension identifies the reference model. Its BF16 outputs are expanded exactly to float32 for storage. Row zero gives the next-token logits after the first input token. Row 95 predicts the token after the complete passage prefix. No sampling, top-k or probability truncation is applied.

KL uses natural logarithms. Divide nats by ln(2) to get bits. Compare scores across runs only when direction, reference, tokenization, prefixes, vocabulary, temperature and aggregation match.

## Reproduce scores with NumPy

Run from this directory. The independent NumPy implementation reads saved logits in batches of eight. It checks both argmax IDs and compares KL and TV with the PyTorch results using an absolute tolerance of 1e-10. No model or GPU is required.

```bash
sha256sum --check --quiet artifacts.sha256
python3 rescore.py
python3 summarize.py
```

## Benchmark a new target with the same reference

Run from the Strata repository root with the HIP environment configured. Use the same tokenizer and vocabulary ordering. The launcher uses the local Coder-pruned model directory under STRATA_MODELS. Set STRATA_EXL3_ENGINE to test another compatible build. Use an empty scratch directory. The commands leave the baseline intact.

```bash
export STRATA_EXL3_DENSE_Q8_FILE=''  # Original EXL3-to-Q8_0 baseline
source ~/strata-exl3-env.sh  # Local ROCm environment
suite=bench/results/2026-12-12-qwen38-pruned-rx9070/kl
scratch=$(mktemp -d "$PWD/build-hip/kld.XXXXXXXX")
bash "$suite/dump.sh" "$scratch"
python3 "$suite/rescore.py" --target "$scratch" --output "$scratch/new.csv"
python3 "$suite/summarize.py" "$scratch/new.csv"
```

## Regenerate BF16 as well

After generating target logits above, run the following from the same shell. Allow about 2.7 GiB total for both sets of logits. The original run used a Ryzen 5 9600X with six CPU threads, PyTorch 2.15.0+cpu, Transformers 5.27.1, safetensors 0.8.0 and NumPy 2.5.5. The evaluator uses the Transformers text model with eager attention and experts, memory maps the checkpoint, and looks up the requested PLE rows from 128 on-disk BF16 tensors. It computes the vocabulary projection in groups of 16 positions.

```bash
checkpoint=/run/media/system/NVMe/HuggingFace/Qwen3.8-Flash-Next-BF16
build-hip/df8/py "$suite/evaluate.py" "$checkpoint" "$scratch" "$scratch/regenerated.csv"
python3 "$suite/summarize.py" "$scratch/regenerated.csv"
```

The local Python wrapper selects the benchmark environment. On another machine, replace it with a Python interpreter with the dependencies above. The [checkpoint hashes](checkpoint.sha256) cover upstream LFS objects. The [target hashes](target.sha256) cover the EXL3 shards, model config, quantization config, index and tokenizer. The Strata runs used the local [launcher and binary snapshot](runtime/) with SPEC=0, MAX_NEW=1, a 4,096-token context limit, all experts in pinned RAM, 121 VRAM slots per layer and PLE read from the third Coder-pruned MXFP4 GGUF shard. The [runtime hashes](runtime.sha256) identify the exact build, launcher and expert profile. See the [logs](logs/) for per-passage settings.

## Expert pruning control

The local BF16 pruning mask matched all 12,288 retained layer-expert pairs in the [ISTA-DASLab Coder allocation](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/bba88856f8c3c0c9e40e45f82d05e228b814ac43/tensor-allocation). Both BF16 runs used the same full-precision PLE, input IDs, Transformers implementation and scoring procedure. The pruned control restricted each layer to 256 of the original 512 experts. Its [saved logits](control/) use the same binary layout as the reference.

| Domain | Full BF16 → pruned BF16 | Pruned BF16 → deployed | Full BF16 → deployed |
|---|---:|---:|---:|
| Prose | 0.33493 | 0.15065 | 0.41173 |
| Math | 0.16231 | 0.04263 | 0.19618 |
| Science | 0.24476 | 0.11658 | 0.29355 |
| Creative | 0.51632 | 0.19867 | 0.63195 |
| Code | 0.08139 | 0.05344 | 0.10470 |
| Overall | 0.26794 | 0.11239 | 0.32762 |

Each arrow specifies the direction of KL in nats. These columns are separate comparisons. KL is nonadditive, so subtracting the first column from the last cannot isolate a quantization penalty. The middle column includes the change from CPU Transformers to HIP Strata. The full BF16 rerun reproduced the initial scores byte for byte, and independent NumPy scoring reproduced all 1,440 positions within 1e-10.

The [ISTA-DASLab card](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) describes a KL optimization objective and reports coding benchmark scores. This control measures the mask in BF16. The released GGUF uses its own weight and PLE quantization and was not run here. The [turboderp table](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) refers to other quantizations of the original model. Interpolation across those rows does not predict the effect of removing experts.

To repeat the control from the repository root with the locally pruned BF16 source, use a new directory and the saved baseline logits.

```bash
control=$(mktemp -d "$PWD/build-hip/control.XXXXXXXX")
build-hip/df8/py "$suite/control.py" "$checkpoint" ../models/qwen38-flash-next-coder-pruned-bf16 "$control"
python3 "$suite/rescore.py" --target "$control" --suffix .bf16 --output "$control/full-to-pruned.csv"
python3 "$suite/summarize.py" "$control/full-to-pruned.csv"
python3 "$suite/summarize.py" "$control/pruned-to-target.csv"
```

[Fresh deployed logits scored against pruned BF16](replay-2026-12-12/README.md) include a replay script and independent verification.

[Dense format study](dense-study/README.md) compares HIP launcher variants, RX 9070 projection timings and BF16 weight conversion.
