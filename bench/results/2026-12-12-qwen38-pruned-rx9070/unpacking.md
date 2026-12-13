# Native 2.5 bpw expert GEMV on RX 9070

See the [latest decode measurements](decode-next.md). For the earlier launcher settings used below, run `export FAST_DECODE=0` in the benchmarking shell.

Measured 2026-12-12 with the [pruned Qwen3.8 Flash Next Coder setup](README.md), HIP 7.2 Release, gfx1201. The 48 × 256 routed experts have 36,864 native mul1 projections at K2.5. Each 16 × 16 tile occupies 20 packed 32-bit words.

The [pinned launcher](../../../examples/qwen38-pruned-pinned.sh) opts into `STRATA_EXL3_K25_UNPACK=1`. The engine default is off. Set it before starting the process. No weight conversion or extra cache is required.

```bash
STRATA_EXL3_K25_UNPACK=0 ./examples/qwen38-pruned-pinned.sh
STRATA_EXL3_K25_UNPACK=1 ./examples/qwen38-pruned-pinned.sh
SPEC=6 STRATA_EXL3_K25_UNPACK=0 ./examples/qwen38-pruned-pinned.sh
SPEC=6 STRATA_EXL3_K25_UNPACK=1 ./examples/qwen38-pruned-pinned.sh
```

## Decode

[Individual measurements](unpack.csv) use three runs per setting, one sequence, the same 37-token coding prompt and 256 generated tokens. Timing excludes model loading and prefill. GPU jobs ran serially. All runs retained every expert in 17.81 GiB of pinned host RAM alongside the VRAM cache. PLE used direct reads with zero row-cache capacity.

| Median of three runs | Off | On | Change |
|---|---:|---:|---:|
| Plain decode, tokens/s | 23.74 | 26.28 | +10.7% |
| Plain expert pool, ms/position | 22.192 | 18.091 | -18.5% |
| DFlash2 window 6, tokens/s | 99.76 | 105.79 | +6.0% |
| Verification expert pool, ms/round | 25.058 | 21.485 | -14.3% |

DFlash2 accepted 71.8% to 78.1% of draft tokens across these runs.

The plain pool timer covers 292 positions including the prompt. The DFlash2 timer covers only verification. Acceptance changes how many tokens each round produces. Greedy output can differ even within one setting. Runs b1 and a1 produced identical token IDs, at 23.67 and 26.39 tok/s. Absolute rates varied during this session. An earlier kernel revision measured 30.23 and 35.14 tok/s off and on. Use the controls paired with the final build above for comparisons.

## Scope and checks

* Plain RDNA level 1 checks the entire batch for native K2.5 mul1 gate, up and down matrices. Four adjacent words cover all 16 windows for one column, replacing four separate pairs. The kernel keeps FP32 accumulation and distributes the final sums over four groups of threads. Mixed batches use the general kernel.
* The native fused grouped path with combined gate and up dispatch reads two words per lane for eight K2.5 windows, previously four. It selects this specialization per rate. The packed file, other rates, Band8, indexed kernels and draft weights are unchanged. Word counts describe source operands. Cache behavior determines physical traffic.
* In a temporary GPU benchmark with resident synthetic weights at 2560 × 640, ten plain routes took 171–182 µs off and 104 µs on. Eighteen groups of two rows took 211–213 µs off and 169–170 µs on. Each range covers two process medians of nine batches of 150 expert FFN calls after 30 warmups. Grouped FP16 outputs matched byte for byte at widths 1, 2 and 4. Plain output differences reached one FP16 subnormal step (2⁻²⁴) with split-K atomic addition. Repeat runs also showed this variation.
* An independent host check compared the window calculations with a bit-at-a-time reader at all 256 positions on zero, all-one, 640 single-bit and 100,000 random tiles. Both layouts matched. The HIP test below passed all eight plain and grouped CPU reconstruction checks, including a trailing integer K2 matrix. Maximum relative L2 error was 0.000755.
* The broader `exl3_moe_multi_parity` run during development failed the same wider-rate rejection checks with the switch on and off. Its expectations for K3.5 and K4.5 conflict with the current dispatch. That run also explicitly enabled K5 while the suite expected K5 rejection. No changes to those formats. Only gfx1201 was tested.

With `STRATA_BUILD_TESTS=ON` in a HIP build, run the focused check with

```bash
cmake --build build-hip --target exl3_moe_multi_parity
HIP_VISIBLE_DEVICES=0 ctest --test-dir build-hip -R '^exl3_moe_k25_unpack$' -V
```
