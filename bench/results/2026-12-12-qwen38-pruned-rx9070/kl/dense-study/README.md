# Qwen3.8 Flash Next Coder dense formats on RX 9070

Three tests answer different questions. The [main benchmark](../README.md) defines the reference distributions and input IDs. All KLD values below use natural logarithms and temperature 1. The deployed launcher and engine defaults were unchanged.

## Deployed model on HIP

Each run used the first passage in each category, 480 positions total, and the same saved pruned BF16 reference. These runs kept the 2.5 bpw EXL3 expert weights, BF16 disk PLE, FP16 KV and SPEC=0. See [individual results](gpu/results.csv).

| Configuration | Mean KLD | Matching top tokens out of 480 |
|---|---:|---:|
| Pinned launcher, Q8_0 dense | 0.105121 | 414 |
| Direct EXL3 dense, including head | 0.104999 | 416 |
| FAST_DECODE=0, Q8_0 dense | 0.103086 | 415 |

The direct dense test set STRATA_EXL3_DENSE=exl3 and STRATA_EXL3_DENSE_MV=1. Repacking affects both weights and matrix-vector arithmetic. The FAST_DECODE change disables a group of launcher settings, so individual kernel effects remain unknown. Most of the mean reduction came from creative1. With only STRATA_EXL3_K25_UNPACK=0 the creative1 dump matched the pinned run byte for byte across 96 positions. This last comparison used one passage.

## Projection times and output error

Six BF16 matrices came from the local Coder-pruned model. They include layer 0 linear attention QKV, Z and output, layer 0 shared expert down, and layer 3 attention Q and K. The same randomly generated normal inputs with seed 42 fed each GPU kernel. The error metric is the L2 norm of the output difference divided by the norm of the FP32 matrix product from the BF16 weights. It includes activation quantization.

| Format | One row, µs | Six rows, µs | One-row relative error | Six-row relative error |
|---|---:|---:|---:|---:|
| Q8_0 | 195.299 | 234.106 | 0.83% | 0.83% |
| MXFP8 | 214.696 | 228.334 | 3.82% | 3.77% |
| MXFP4 | 154.825 | 165.777 | 12.31% | 12.23% |

Times sum one median for each of the six projections. Errors are unweighted means. Each process used seven timed groups with HIP events and a warmup. The table uses the median of five process medians, varying shape order. Repeated weights rotated over more than 144 MiB per format to limit cache reuse. These times do not measure generation throughput. Real layers use different frequencies, fusion and activation reuse. Some small projections were slower with MXFP4. See [per-shape results](micro/timings.csv) and [weight errors](micro/prep.log).

Q8_0 uses Strata native MMVQ and Q8_1 activations. The test-only MXFP8 kernel uses two FP8 WMMA instructions per K32 block with an E8M0 scale applied to each partial result. MXFP4 uses the project's DFlash2 kernel with a raised width limit and larger scratch allocation. It expands packed E2M1 weights in registers for FP8 WMMA. Both MX paths use per-row E4M3 activations. The [AMD RDNA4 ISA](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf) describes the FP8 matrix operation. The [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) describes the block formats.

## Direct conversion from pruned BF16

The model-level comparison uses the same 1,440 positions and pruned BF16 reference as the replay. Each run starts with the BF16 weights. It rounds 300 dense projections and the output head to the specified format, converts those values back to BF16 and runs the Transformers CPU forward pass. Experts, routers, input embedding and PLE remain BF16. The test isolates storage-format effects under common BF16 compute. It excludes GPU activation quantization, GPU arithmetic and interactions with low-bit experts.

Each K32 block uses the absolute maximum divided by 127 and a half-precision scale for Q8_0. MXFP8 uses E4M3 with a power-of-two scale rounded up from the maximum divided by 448. MXFP4 uses E2M1 with the least squared error among three neighboring allowed exponents as in the DFlash2 converter. The 3,545,497,600 weights require 3,592.6 MiB in Q8_0, 3,486.9 MiB in MXFP8 or 1,796.3 MiB in MXFP4 before layout padding and workspace.

| Domain | Q8_0 KLD | MXFP8 KLD | MXFP4 KLD |
|---|---:|---:|---:|
| Prose | 0.01371 | 0.02360 | 0.17881 |
| Math | 0.00253 | 0.00712 | 0.06395 |
| Science | 0.00713 | 0.01390 | 0.12552 |
| Creative | 0.01642 | 0.03554 | 0.21496 |
| Code | 0.00299 | 0.00656 | 0.04086 |
| Overall | 0.00856 | 0.01734 | 0.12482 |

See the detailed [Q8_0](cpu/q8/summary.md), [MXFP8](cpu/mx8/summary.md) and [MXFP4](cpu/mx4/summary.md) summaries. Within each CPU folder, kld.csv is the comparison against the pruned BF16 reference. The auxiliary pruned-to-target.csv produced by the shared evaluator compares the simulated model against the deployed engine. It does not supply the numbers above.

## Reproduction

From the repo root on the recorded RX 9070 system, use the local Python and HIP environment described in the parent benchmark. The three scripts write to fresh directories. Raw logits are saved locally and excluded from Git.

```bash
export STRATA_EXL3_DENSE_Q8_FILE=''  # Original EXL3-to-Q8_0 baseline
study=bench/results/2026-12-12-qwen38-pruned-rx9070/kl/dense-study
bash "$study/gpu/rerun.sh"
bash "$study/micro/reproduce.sh"
bash "$study/run.sh" "$(mktemp -d "$PWD/build-hip/df8/weight-test.XXXXXXXX")"
```
