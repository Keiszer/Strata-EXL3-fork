# Dense Q6_K on pruned Qwen3.8 Flash Next Coder

See the [latest decode measurements](decode-next.md). For the earlier launcher settings used below, run `export FAST_DECODE=0` in the benchmarking shell.

Tested 2026-12-12 on the RX 9070 16 GB, Ryzen 5 9600X and Linux HIP 7.2. Same local Release build as the [decode audit](decode-audit.md), with the [2.5 bpw expert unpacker](unpacking.md). Only an isolated test binary used a modified loader. The normal EXL3 launcher still converts eligible dense matrices to Q8_0.

## What changed

The [EXL3 loader](../../../src/artifact/exl3_pack.cpp#L532) reconstructs each dense matrix to FP16 before quantizing it. For the selected matrices, the test build used `GGML_TYPE_Q6_K` directly on that reconstruction. It never converted the Q8_0 result a second time. Existing [HIP matrix-vector kernels](../../../src/kernels/cuda/native_mmvq.cu#L2429) consume these weights and Q8_1 activations.

Q6_K uses 210 bytes per 256 weights (6.5625 bits/weight) versus 34 bytes per 32 weights for Q8_0 (8.5 bits/weight). The test required input width divisible by 256. The 48 shared-expert down projections have input width 640 and stayed in Q8_0. The other 253 matrices include 252 body projections and one output head. All routed experts stayed in EXL3.

## Speed and memory

| Dense weights | Dense MiB | Cache slots/layer | Load time (s) | Plain tokens/s |
|---|---:|---:|---:|---:|
| Q8_0 control | 3592.6 | 121 | 10.2 | 43.53 |
| Q6_K wherever eligible | 2791.8 | 130 | 19.2 | 46.34 |
| Q6_K head only | 3445.8 | 123 | 11.8 | 43.85 |
| Q6_K body only | 2938.7 | 128 | 17.6 | 45.77 |

| DFlash2, six-token window | Tokens/s | Draft acceptance | Rounds | Wall ms/round | Expert pool ms/round |
|---|---:|---:|---:|---:|---:|
| Q8_0 control | 108.80 | 78.1% | 53 | 44.39 | 21.523 |
| Q6_K wherever eligible | 92.23 | 67.5% | 59 | 47.04 | 21.197 |
| Q6_K body only | 93.25 | 67.1% | 59 | 46.53 | 21.593 |

The drafter shares the target vocabulary projection. Acceptance changes how many rounds are needed, and different continuations can change acceptance. Wall ms/round divides total decode time, including drafting and verification, by round count. The expert pool counter covers a subset of that work.

Each [measurement](dense-q6.csv) is one 256-token run with the [pinned launcher](../../../examples/qwen38-pruned-pinned.sh), 37-token coding prompt, greedy sampling, GPU 0, FP16 KV, 4096 context and `--gr-native-mmvf --native-gdn --native-rope`. The load column times the model pack step including the weight check. Generation rates exclude loading and prefill. The 12,288 routed experts were retained in 17.81 GiB of pinned RAM alongside the automatic GPU cache. PLE used direct disk reads with the row cache disabled. A smaller dense allocation leaves room for additional cache slots, so total VRAM use can stay high.

## Numerical checks

On the 253 eligible matrices the median per-matrix relative L2 error against the reconstructed FP16 weights was 0.623% for Q8_0 and 1.998% for Q6_K. This sampled the first 32 rows of every matrix. The output head alone measured 0.656% and 2.068% respectively.

| Dense weights | Top choice changes vs control | Mean KL (nats) | Perplexity | Correct next tokens |
|---|---:|---:|---:|---:|
| Q8_0 control | — | — | 3.784 | 275 |
| Q8_0 repeat | 14 | 0.01028 | 3.812 | 272 |
| Q6_K head only | 14 | 0.01144 | 3.785 | 274 |
| Q6_K body only | 20 | 0.03059 | 3.793 | 271 |
| Q6_K wherever eligible | 19 | 0.02869 | 3.804 | 270 |

The same 384 tokens from [tools/strata_tokenizer.py](../../../tools/strata_tokenizer.py#L130) starting at line 130 were supplied to each plain run using the checkpoint tokenizer without additional special tokens. All 383 known next tokens were scored using `--max-new 1 --dump-logits`. Lower perplexity is better on this excerpt. Mean KL compares the full Q8_0 control distribution against each trial. The Q8_0 repeat estimates run-to-run variation. This short sample cannot establish equivalence or general coding accuracy.

The repeat scored 3.812 perplexity versus 3.784 for the original Q8_0 control. All tested Q6_K options fell within this narrow range. The body and all-eligible options moved the full output distribution further from the Q8_0 control than a Q8_0 repeat did. Larger held-out evaluations would be needed to judge the quality tradeoff.

## Reproducing the format selection

The CSV uses `none`, `head`, `body` and `all` for the four Q6_K selections. The probe changed the type selection inside `stage_exl3_requantized` before `ggml_row_size`. The equivalent selection for these runs is shown below. The existing weight check was also relabeled to distinguish Q6_K from Q8_0. This is a test-only setting.

```cpp
const char* value = std::getenv("PROBE_Q6");
const std::string mode = value ? value : "none";
const bool head = engine_name == "output.weight";
const bool selected = mode == "all" || (head && mode == "head") || (!head && mode == "body");
const ggml_type qtype = selected && n_in % 256 == 0 ? GGML_TYPE_Q6_K : GGML_TYPE_Q8_0;
```

All speed runs enabled `STRATA_EXL3_Q5_CHECK=1`, the loader's historical name for the sampled weight check. The check is outside the timed decode loop. The prediction tests used the same options without the weight check and kept the automatic VRAM cache size for each format.
