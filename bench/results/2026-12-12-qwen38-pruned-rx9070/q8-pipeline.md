# Q8_0 decode and expert transfers on RX 9070

See the [latest decode measurements](decode-next.md). For the earlier launcher settings used below, run `export FAST_DECODE=0` in the benchmarking shell.

2026-12-12. Pruned Qwen3.8 Flash Next Coder, 2.5 bpw EXL3 routed experts, RX 9070 16 GB (gfx1201), Ryzen 5 9600X, Linux HIP 7.2. Same local Release build as the [decode audit](decode-audit.md). [Measurements](q8-pipeline.csv) cover a single 37-token coding prompt and 256 generated tokens. Decode rates exclude loading and prompt processing. Runs used GPU 0, one sequence, FP16 KV, a 4,096-token context limit and greedy sampling. GPU runs were serialized.

All rows keep 3,592.6 MiB of dense Q8_0 projections including the vocabulary head, the separate BF16 input embedding in VRAM, and 12,288 experts in 17.81 GiB of pinned RAM alongside the automatic VRAM cache. PLE uses direct SSD reads with zero row cache capacity. The cache held 113 experts per layer with DFlash2 and 121 without it.

## DFlash2 window size

| Window | Tokens/s | Accepted drafts | Rounds | Wall ms/round |
|---:|---:|---:|---:|---:|
| 4 | 95.18 | 80.4% | 75 | 35.86 |
| 5 | 103.01 | 77.8% | 62 | 40.08 |
| 6 | 108.90 | 78.1% | 53 | 44.35 |
| 7 | 103.71 | 72.2% | 48 | 51.42 |
| 8 | 100.40 | 65.2% | 46 | 55.43 |

Windows 6 through 8 generated the same token IDs. The larger windows reduced the number of rounds, but each round took longer. Windows 4 and 5 matched each other and produced a different continuation. These are the fixed windows of the command-line engine. The [server loop](../../../src/program/generate.cpp#L16181) can also shorten windows based on draft confidence.

Run the [pinned launcher](../../../examples/qwen38-pruned-pinned.sh) with `SPEC=6` to use the fastest stock window tested here. The engine enables native kernels [automatically for speculation](../../../src/program/generate.cpp#L3335).

## What the host copies cost

At six rows, top 10, hidden width 2,560 and 48 layers, the [expert stream](../../../src/kernels/cuda/exl3_experts.cu#L4659) returns 14.06 MiB of FP16 results per full round. The CPU widens the rows to FP32 and puts them in route order. The [verifier](../../../src/core/verify.cpp#L1878) then copies 28.12 MiB from mapped host memory. The FP32 activations also travel in both directions, another 5.62 MiB. These are payload sizes calculated from the shapes. They exclude weight uploads, routing information and bus overhead.

A test build passed the existing device buffers for the mixed activations and per-route outputs through the single-sequence verifier callback. The host still planned the routes and staged cache misses. The test used the [device window path](../../../src/kernels/cuda/exl3_experts.cu#L3770) with hit and miss overlap enabled, pinned destination indices, GPU conversion and scatter, and a stream query loop before releasing the verifier. The graph kept the normal flag wait and omitted the result copy. The first version still published activations to the host. The second sent only the IDs and the sequence flag. Neither version used the separate GPU cache-hit graph.

In a separate 64-token check of the first version, all 15 rounds × 48 layers passed byte comparisons of the activation against the host copy and all 60 scattered output rows per layer against CPU conversion of the same GPU FP16 results. This checks transport and ordering. It does not establish deterministic model arithmetic or cover the second version's reduced publication.

| Run | Expert data path | Output | Tokens/s | Rounds | Wall ms/round |
|---|---|---|---:|---:|---:|
| win6 | Stock | Greedy | 108.90 | 53 | 44.35 |
| devfree | GPU results | Greedy | 113.95 | 53 | 42.39 |
| idsfree | GPU results, IDs only | Greedy | 115.01 | 53 | 42.00 |
| control | Stock | Forced | 108.29 | 53 | 44.61 |
| control2 | Probe disabled | Forced | 110.51 | 52 | 44.55 |
| dev1 | GPU results | Forced | 113.94 | 53 | 42.39 |
| ids1 | GPU results, IDs only | Forced | 114.50 | 53 | 42.18 |
| ids2 | GPU results, IDs only | Forced | 110.75 | 55 | 42.03 |

The first GPU version and stock generated identical output IDs in 53 rounds, a 4.6% throughput increase. The IDs-only version also generated the same continuation. The two controls took about 44–45 ms/round, compared with about 42 ms/round in the controlled GPU trials. Draft acceptance and the number of expert uploads varied even with forced output. The extra benefit of withholding activations from the host is small in this sample.

These were isolated HIP experiments with the normal weight loader. The direct path would need a dedicated verifier interface with stream ordering, failure handling and a fallback for CPU or peer experts before general use. The normal binary and launcher remain unchanged. Long prompts, other tasks, multi-user serving and other backends were outside this test.

## Testing existing options

The controlled six-token comparisons used `--spec-follow` with the 256 output IDs from the stock six-token run, supplied as a comma-separated file. The first generated token comes from prompt processing. The engine then forces the remaining 255 tokens, recording how many choices differed from the model's argmax. The drafter still runs, so acceptance and routing can vary. These comparisons measure speed. Only freely generated outputs tell us whether the model picked the same sequence.

| Run | Change | Tokens/s | Rounds | Expert pool ms/round | Ring wait ms/round |
|---|---|---:|---:|---:|---:|
| control | Default | 108.29 | 53 | 21.83 | 16.60 |
| hits | `STRATA_EXL3_VERIFY_HITS=1` | 67.28 | 53 | 17.42 | 47.41 |
| lfu | `STRATA_EXL3_CACHE_POLICY=lfu` | 109.07 | 53 | 21.45 | 16.67 |
| rows2 | `STRATA_EXL3_PRIMARY_MULTIROW=2` | 103.44 | 54 | 22.89 | 16.72 |
| inline | `STRATA_EXL3_STAGE_INLINE=8` | 107.31 | 54 | 21.27 | 16.72 |

The GPU hit graph kept 135,991 routes on the GPU, but the host spent much longer waiting for the next layer. The small LFU difference came with more expert uploads, including the initial fills. Neither is a clear improvement over default LRU. Timers cover different parts of the round and can include waits.

For plain decode, `--gr-native-mmvf --native-gdn --native-rope` measured 43.08 tokens/s. Adding the other native switches that verification enables measured 44.23 tokens/s with the same output IDs. These options can change arithmetic. This wrapper reproduces the full set for plain decode with the stock build.

```bash
(
  set -eu
  wrapper=$(mktemp "$PWD/build-hip/q8-native.XXXXXX")
  trap 'rm -f "$wrapper"' EXIT
  cat > "$wrapper" <<'SH'
#!/usr/bin/env bash
exec "$(dirname "$0")/strata" "$@" --gr-native-mmvf --native-gdn --native-rope \
  --native-bf16 --native-bf16-extra --native-moe-combine --native-router \
  --native-qsa --native-qsa-indexer --native-ple-postops
SH
  chmod +x "$wrapper"
  STRATA_EXL3_ENGINE="$wrapper" SPEC=0 ./examples/qwen38-pruned-pinned.sh
)
```
