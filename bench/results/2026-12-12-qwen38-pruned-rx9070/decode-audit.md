# Decode audit and dense precision

See the [latest decode measurements](decode-next.md). For the earlier launcher settings used below, run `export FAST_DECODE=0` in the benchmarking shell.

2026-12-12 on an RX 9070 (gfx1201, 16 GB), Ryzen 5 9600X and Linux HIP 7.2. Release at ff0f568 with the [local pruned geometry, pinned arena](README.md) and [2.5 bpw unpacker](unpacking.md). The [launcher](../../../examples/qwen38-pruned-pinned.sh) selected GPU 0, one sequence, 4,096 context, FP16 KV, 12,288 experts pinned in 17.81 GiB of host memory, automatic VRAM cache, and direct PLE reads without a row cache. GPU runs were serialized. [Run data](decode-audit.csv) use the same 37-token coding prompt and 256 generated tokens. Unless otherwise stated these are individual observations. Other hardware, long context and multi-user serving remain untested.

## Why dense weights use Q8_0

[The loader](../../../src/artifact/exl3_pack.cpp#L445) pays the cost of unpacking once at startup. It reconstructs each eligible EXL3 matrix in FP16 and quantizes rows in blocks of 32. At decode the GPU uses Q8_1 activations and integer dot products. Direct EXL3 instead decodes overlapping trellis windows, applies the codebook and transforms activations at runtime. This saves weight traffic but adds work for every token. The original loader comment records 31.8 µs for Q8_0 versus 106.8 µs for EXL3 on a 2560 × 10240 W7800 test. It also records much larger errors with a 5-bit second quantization.

This checkpoint has 301 such projections including attention, shared expert matrices and the vocabulary head. The 2.5 bpw routed experts stay in EXL3 either way. The embedding, other BF16 weights, KV and disk PLE table are separate.

| Dense projections | Dense MiB | Cache slots/layer | Expert cache GiB | Tokens/s |
|---|---:|---:|---:|---:|
| Q8_0 | 3592.6 | 121 | 8.51 | 34.89 |
| Direct EXL3 | 1846.3 | 146 | 10.24 | 24.65 |
| Direct EXL3, RDNA | 1846.3 | 143 | 10.04 | 30.72 |
| Q8_0 head only | 2035.3 | 143 | 10.04 | 25.93 |
| Q8_0 head only, RDNA | 2035.3 | 143 | 10.04 | 33.33 |
| Q8_0, DFlash2 ×6 | 3592.6 | 113 | 7.95 | 107.05 |
| Direct EXL3, DFlash2 ×6 | 1846.3 | 135 | 9.48 | 75.33 |
| Q8_0 head only, DFlash2 ×6 | 2035.3 | 134 | 9.41 | 96.75 |

RDNA rows use both `STRATA_EXL3_DENSE_RDNA=1` and `STRATA_EXL3_DENSE_MV=1`. The latter reserves workspace and is required for direct EXL3 with speculative verification. The former sends supported single-row projections through the RDNA multirow kernel with one input. Switching it on with the workspace option took direct EXL3 from 24.65 to 30.72 tokens/s with the same output IDs.

| With native GR, GDN and RoPE | Tokens/s | Expert slots/layer |
|---|---:|---:|
| Q8_0 | 43.38, 43.27 | 121 |
| Direct EXL3 with RDNA | 37.80 | 143 |
| Q8_0 head only with RDNA | 40.97 | 143 |

The last table adds `--gr-native-mmvf --native-gdn --native-rope` to the engine command in the launcher. These flags change arithmetic, including FP32 activations for the hyper-connection projections. Compare like settings when judging the cost of Q8_0 conversion. [Windowed EXL3 generation](../../../src/program/generate.cpp#L3335) already enables those options automatically.

The baseline Q8_0 plain repeats were 34.89 and 34.88 tokens/s. In the plain comparison, direct EXL3 increased pre-cache free VRAM from 9.14 to 10.84 GiB. Weight storage fell by 1,746.3 MiB. The automatic cache consumed that headroom, increasing from 8.51 to 10.24 GiB, or 1,200 extra slots. To keep the space free, cap the cache explicitly. The plain expert callback barely changed (9.14 to 9.01 ms/position). Ring wait increased from 17.74 to 27.66 ms and the head increased from 1.08 to 3.06 ms. Those counters include prompt work.

Speculation depends on draft acceptance. Q8_0 accepted 78.1% in 53 rounds and direct EXL3 accepted 67.5% in 59 rounds. Per-round wall time also increased from 45.1 to 57.6 ms, even though the verification expert pool fell from 22.11 to 20.01 ms. Different continuations prevent attributing acceptance differences to weight precision alone.

**Head-only Q8_0 is useful for DFlash2.** The drafter shares the vocabulary head with the target. Changing only the head to Q8_0 added 189.0 MiB of dense weights and reduced the automatic cache by one slot per layer compared with all-direct EXL3. It increased throughput from 75.33 to 96.75 tokens/s with the same output IDs, rounds and acceptance. The remaining dense projections stayed in EXL3.

```bash
./examples/qwen38-pruned-pinned.sh
STRATA_EXL3_DENSE=exl3 ./examples/qwen38-pruned-pinned.sh
SPEC=6 ./examples/qwen38-pruned-pinned.sh
SPEC=6 STRATA_EXL3_DENSE=exl3 STRATA_EXL3_DENSE_MV=1 ./examples/qwen38-pruned-pinned.sh
SPEC=6 STRATA_EXL3_DENSE=only:output.weight STRATA_EXL3_DENSE_MV=1 ./examples/qwen38-pruned-pinned.sh
```

To reproduce the plain native-kernel measurements with this launcher, use a temporary engine wrapper in the build directory. The wrapper leaves all RAM and PLE options intact and reads the same ROCm paths as the regular launcher.

```bash
(
  set -eu
  wrapper=$(mktemp "$PWD/build-hip/native-audit.XXXXXX")
  trap 'rm -f "$wrapper"' EXIT
  cat > "$wrapper" <<'SH'
#!/usr/bin/env bash
exec "$(dirname "$0")/strata" "$@" --gr-native-mmvf --native-gdn --native-rope
SH
  chmod +x "$wrapper"
  export STRATA_EXL3_ENGINE="$wrapper"
  ./examples/qwen38-pruned-pinned.sh
  STRATA_EXL3_DENSE_RDNA=1 STRATA_EXL3_DENSE_MV=1 STRATA_EXL3_DENSE=only:output.weight ./examples/qwen38-pruned-pinned.sh
  STRATA_EXL3_DENSE_RDNA=1 STRATA_EXL3_DENSE_MV=1 STRATA_EXL3_DENSE=exl3 ./examples/qwen38-pruned-pinned.sh
)
```

## Quality check

The existing `STRATA_EXL3_Q5_CHECK=1` diagnostic uses Q8_0 despite its historical name. It checked the first 32 rows per matrix against reconstructed FP16 weights. Median relative L2 error was 0.6154%, range 0.5525–0.8717%. The vocabulary head measured 0.6560%. These percentages describe weights, not task accuracy.

| Fixed sample | Next tokens scored | Top choice changed | Mean KL | Direct perplexity | Q8_0 perplexity |
|---|---:|---:|---:|---:|---:|
| Opening documentation | 319 | 20 | 0.02301 | 10.23 | 10.59 |
| Python excerpt | 383 | 12 | 0.01282 | 3.816 | 3.814 |
| Combined | 702 | 32 | 0.01745 | 5.97 | 6.07 |

**The quality difference is inconclusive.** A second Q8_0 run on the opening documentation changed 22 of 319 top choices from the first Q8_0 run, with mean KL 0.02101 and perplexity 10.20. That variation is comparable to switching formats. The exact cause of repeat variability is unresolved. Split-K atomic reductions in the experts are one source to isolate. A better quality test would use deterministic accumulation and repeated comparisons on held-out code with execution tests.

Both runs received identical token IDs with no chat template, generated one token, and dumped raw logits at every position. The samples were the first 320 tokens of [tools/strata_tokenizer.py](../../../tools/strata_tokenizer.py) and 384 tokens starting at line 130, encoded independently with the checkpoint tokenizer and no added special tokens. Each row predicts the next source token. The final row has no known successor and is excluded. KL is mean KL(direct EXL3 || Q8_0) in nats. Perplexity is exp(mean negative log probability of the actual next token). The comparison includes activation quantization, different arithmetic and any downstream routing changes. Two excerpts from one file cannot establish general coding quality or task success.

## Where time goes

The standard token graph is the throughput reference. ROCprofiler was run separately with `--no-token-graph`, token 9707 and nine generated tokens. The full graph had previously failed under the profiler. Kernel sums below are averages across eight complete sampler-to-sampler intervals. The diagnostic averaged 41.30 ms per interval, including profiling overhead and different submission behavior. Kernels can overlap. Adding their times or treating them as guaranteed wall-time savings would mislead.

| Plain decode work | GPU ms/interval | Observations |
|---|---:|---|
| Dense Q8_0 matrix-vector products | 6.594 | 301 launches including 0.995 ms for the vocabulary head |
| Hyper-connection injection, gate and down | 4.477 | 2.030 ms in 96 one-block injection calls alone |
| Routed K2.5 matrix-vector products | 3.219 | 256 launches on average, plus 1.238 ms of pre/post scaling |
| Gated delta recurrence | 1.495 | 36 two-pass state updates |
| Rotary embeddings | 0.716 | 36 launches, one thread loops over each row |
| Router top-10 selection | 0.385 | 48 launches |
| Doorbell publish, row scatter and output combine | 0.576 | 48 launches each |

### Compute experiments

1. **Use the existing native paths first.** For the original arithmetic, test parallel hyper-connection injection and rotary embeddings. In a temporary build of [gr.cu](../../../src/kernels/cuda/gr.cu#L279) and [rope.cu](../../../src/kernels/cuda/rope.cu#L97), four waves per injection output calculated the four existing partial sums and recombined them in the original order. One block per rotary row assigned separate work to pairs and the untouched tail. The combined change measured 37.87 and 37.98 tokens/s in plain decode. A separate trace including the GDN experiment below measured 0.364 ms for injection and 0.056 ms for rotary embeddings. A 319-position check against the stock Q8_0 path had 27 top-token differences and mean KL 0.0200. Repeating stock Q8_0 alone gave 22 differences and KL 0.0210. This is an experiment, with no numerical equivalence claim or production change.
2. **Use shape-specific Q8 packing.** A temporary HIP benchmark used the engine's [packed Q8_0 kernel](../../../src/kernels/cuda/native_mmvq.cu#L1749) with synthetic weights, 2560 inputs and alternating baseline/packed/packed/baseline passes. For 6144, 10240 and 12288 outputs, one-column calls took about 27, 44 and 52 µs packed versus 30, 47 and 56 µs regular. Six-column calls slowed down with packing for all three shapes. The 248320-output head was also slower (about 1292 versus 1059 µs at one column). Tested outputs matched byte for byte. These are averages of two seven-batch medians per layout, excluding packing and activation quantization. The EXL3 loader does not register the packed copy used by the GGUF loader. Enabling the environment flag alone cannot select it here. Avoid duplicating the entire weight set at the expense of the expert cache.
3. **Keep GDN register pressure bounded.** A temporary fully unrolled 128-element state cache used 192 vector registers and 1596 scratch bytes according to ROCprofiler. The recurrence regressed from 1.495 to 2.446 ms and the combined prototype fell to 36.39 tokens/s. Try smaller tiles or the existing native recurrence before expanding per-thread state. The stock options `--gr-native-mmvf --native-gdn` measured 41.96 tokens/s, and adding `--native-rope` measured 43.38. These options change arithmetic.
4. **Fuse small expert operations.** A single routed pass invokes gate, up and down, each with pre-scaling and post-scaling, plus SiLU. For plain decode, combine gate and up dispatch and fuse the down input transform with SwiGLU. Keep each matrix's own scales. The grouped verification path already combines some of this work. In the timed six-token run, all groups had fewer than 16 rows. Test small-row kernels before investing in larger matrix-multiply tiles.

### Routing and transfers

* A separate `STRATA_EXL3_TIME=1` run averaged 91.49% cached over 256 plain decode positions, around 41 misses among 480 routes per token. At about 1.48 MiB per expert, that is roughly 61 MiB of host-to-device data per generated token. The registered arena avoided gather copies. PLE averaged 0.53 ms/position, 8,768 SSD reads and zero cache hits on the plain control.
* Six-token verification averaged 1,588 distinct layer/expert pairs for 2,880 routes over 58 rounds. The cache hit rate on distinct pairs was 84.0%. Uploads averaged 377 MiB/round, or 85.5 MiB/generated token. About 16.3% of misses were among the last 16 evictions for their layer. Try admission that discounts speculative-only routes, or redistribute slots based on per-layer miss cost. The current uniform budget does not account for differences in routing locality.
* Keep upload overlap. The normal six-token run reached 107.05 tokens/s versus 99.25 with `STRATA_EXL3_OVERLAP=0`, with identical generated IDs and acceptance. Verification pool time rose from 22.11 to 26.00 ms without overlap. Plain LFU measured 35.09 versus 34.89 with LRU and different output IDs. Raising inline staging from 2 to 10 measured 34.83. Neither is a compelling default change.
* [Single-token dispatch](../../../src/kernels/cuda/exl3_experts.cu#L3358) uploads the input, descriptors and row maps, often executes separate hit and miss passes, scatters, expands to FP32 and returns ten 2560-wide rows to the host (100 KiB/layer). Prioritize packing descriptors, retaining activations on device and combining the weighted outputs before return where the consumer allows. All-hit calls with identity destinations could skip scatter. Preserve the ordering that protects live slots from eviction and keeps transfers overlapped. The host timer named d2h includes pending kernels and stream waits. It averaged 7.65 ms/position during the timing run. The independent trace recorded only 0.258 ms of device-to-host copy activity per interval.
