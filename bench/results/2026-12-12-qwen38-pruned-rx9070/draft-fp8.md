# DFlash2 projection benchmark on RDNA4

December 12, 2026. Radeon RX 9070 16 GB (gfx1201), HIP 7.2, Linux. [Raw timings](draft-fp8.txt) from a standalone HIP graph microbenchmark. All alternatives use synthetic inputs and weights. No production model was converted.

| Projection format | Split K | Pass A, ms | Pass B, ms | Mean time change | Linear weight MiB |
|---|---:|---:|---:|---:|---:|
| 0 · Current EXL3 4.00 bpw kernels | engine | 1.4103 | 1.4774 | baseline | 219.27 |
| 1 · E4M3 weights, per-row FP8 activations | 4 | 1.1309 | 1.1309 | −21.7% | 437.50 |
| 2 · MXFP8 weights and activations | 4 | 1.0705 | 1.0705 | −25.9% | 451.17 |
| 3 · MXFP4 weights, per-row FP8 activations | 8 | 0.8483 | 0.8485 | −41.2% | 232.42 |

## What was measured

The [drafter](../../../src/core/dflash2.cpp) has a context pass and a fixed eight-row block. The benchmark uses four context rows, the 12,800 → 2,560 input projection, five paired context K/V calls and five layers of Q, paired K/V, O, paired gate/up with SwiGLU and down. It measures the 31 projection calls, including FP8 activation packing and split reduction. The captured operations use independent buffers for repeated weight reads and reuse synthetic activation inputs. They do not feed a real layer's output into the next. The Q8_0 shared vocabulary head, attention proper, RoPE, convolution, selector, target and expert transfers are excluded.

The reference uses the engine's existing RDNA multi-row EXL3 GEMVs. Modes 1–3 use native [RDNA4 FP8 WMMA](https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-2/) with FP32 accumulation. Mode 2 applies the weight and activation E8M0 scales to each group of 32 in software. Mode 3 reads packed E2M1 nibbles and expands them in registers to E4M3 using the absolute block exponent. It stores no persistent FP8 copy. Both modes 1 and 3 reduce each activation row for a scale. Mode 2 uses a wave per group of 32, which made activation packing cheaper here.

For each mode and split, 15 graph warmups preceded seven HIP event batches of 20 replays. Each pass reports the median batch time per replay. Order was 0, 1, 2, 3, 3, 2, 1, 0. Splits 1, 2, 4 and 8 were swept for FP8. The table uses the fastest split by two-pass average. The EXL3 baseline varied more than the other paths. Sampled outputs across shapes, including SwiGLU and signed values, passed CPU reference checks at the listed FP8 splits on a separate fixture. These checks establish arithmetic on that fixture only. The different formats do not encode equivalent model weights in this test.

The local scratch harness is in build-hip/df8. From the checkout root, run build-hip/df8/run with the existing HIP build, build-hip/decode-next/commands, ROCm environment and benchmark lock. This scratch directory is ignored by Git.

## What carried over from strata-mxfp4-rdna

The mxfp4-rdna checkout at 2ca21fa13 has FP8 WMMA for expert prefill in src/prefill/fp8_gemm.cu, per-row quantization and fused SwiGLU in src/kernels/cuda/iq_kernels.cu, and Q4_0/Q8_0 DFlash2 in src/kernels/cuda/dflash2.cu. Its prefill.cpp warns about long-context failures with the original folded common-exponent path. The kernel-tweaks branch's 28223b12e replaces it with a 256-page absolute-scale lookup. This test adapted that table and byte permutation to the short DFlash2 shapes. Exact here means agreement with the sibling's MXFP4-to-E4M3 table. It says nothing about retaining EXL3 accuracy.

## Impact on generation

The 36 unique linear matrices in qwen38-dflash2-exl3-4.00bpw hold 458,752,000 weights. EXL3 uses 229,376,000 trellis bytes and 542,720 scale bytes. MXFP4 and MXFP8 use 17 and 33 bytes per 32 weights respectively. The table assumes replacement in place, excluding scratch, alignment and any optional extra scales. MXFP4 adds 13.15 MiB and MXFP8 adds 231.90 MiB. The [0.50 cutoff run](draft-cutoff.md) reported 382 MiB free before the last verifier capture. Keeping the same expert slots gives about 369 or 150 MiB at that point, before new scratch and capture allocations.

In the [earlier coding profile](decode-timing.md), 52 draft calls produced 256 output tokens at 8.284 ms/token. If the full projection savings transferred and acceptance, cache behavior and other work stayed fixed, MXFP4 would save about 0.121 ms/token and MXFP8 about 0.076 ms/token. That implies roughly 1.5% and 0.9% higher throughput respectively. No end-to-end gain or acceptance change was measured.

For a model trial, quantize original higher-precision DFlash2 weights where available. The local Qwen3.8 drafter is already compressed. Requantizing it adds a second source of error. Compare full generation and fixed-prefix replay on coding and database prompts with the same shortlist, confidence cutoff, expert slots and target. Record accepted tokens per round, round count, tokens/s, and minimum post-capture free VRAM.
