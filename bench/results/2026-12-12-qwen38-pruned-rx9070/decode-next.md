# Faster single-sequence decode on RX 9070

See the [cache and draft confidence measurements](cache-confidence.md). Set `TUNE_IO=0` to reproduce the earlier launcher settings below.

See [decode timings and the English/code shortlist](decode-timing.md). Set `DF2_SHORTLIST=0` to reproduce the full-vocabulary runs below.

Measured 2026-12-12 with pruned Qwen3.8 Flash Next Coder EXL3 2.5 bpw and optional DFlash2 EXL3 4.00 bpw. Linux HIP 7.2 Release, RX 9070 16 GB (gfx1201), Ryzen 5 9600X, 60 GiB usable RAM, ff0f568 with local changes. GPU 0, one sequence, greedy, FP16 KV, 4,096 context, 37 input and 256 generated tokens. Rates exclude loading and prompt processing. GPU runs were serialized. Some ran during CPU builds.

The [pinned launcher](../../../examples/qwen38-pruned-pinned.sh) selects the new paths. Engine switches default off. All runs used the K2.5 unpacker, dense Q8_0 projections and head, the target's BF16 input embedding in VRAM, and 12,288 experts in 17.81 GiB of pinned RAM. The VRAM expert cache held 5,808 slots in plain decode and 5,424 with DFlash2. PLE used direct SSD reads with zero row-cache capacity. See [individual runs and output hashes](decode-next.csv).

## Reproduce

Run from the repository root with models in `../models` and the HIP binary in `build-hip/strata`. Use a fresh shell so exported switches from earlier tests do not override the launcher.

```bash
bench=bench/results/2026-12-12-qwen38-pruned-rx9070
run=./examples/qwen38-pruned-pinned.sh
FAST_DECODE=0 "$run"
"$run"
FAST_DECODE=0 SPEC=6 "$run"
SPEC=6 "$run"
TOKENS="$(cat "$bench/database.ids")" SPEC=4 "$run"
TOKENS="$(cat "$bench/database.ids")" SPEC=6 "$run"
STRATA_DF2_ADAPT_WINDOW=1 SPEC=6 "$run"
```

For the forced comparisons run [follow.sh](follow.sh) with and without `FAST_DECODE=0`. The script passes [the same 256 saved IDs](follow.ids) to `--spec-follow`. The first generated token comes from prompt processing. For the next 255 the engine compares its argmax with the saved ID and then uses that ID. The drafter still runs, so round counts can vary. Each SHA-256 in the CSV covers space-separated decimal output IDs without a trailing newline.

## Where time went

* The largest plain gain came from enabling the native HIP kernels already used in speculative decode. The bundle includes the hyper-connection projections, GDN, RoPE, BF16 projections, MoE combine, router, QSA, indexer and PLE post-processing. On the coding prompt this measured 44.19 tokens/s with a routing trace, up from 34.90 with the earlier launcher. The [earlier untraced run](q8-pipeline.md) measured 44.23 with the same bundle.
* The grouped path reuses the verification kernels for one row. It combines gate and up dispatch and fuses SwiGLU with the down projection input transform. With host results this measured 46.25 tokens/s. Adding adaptive slots measured 46.37. Set `STRATA_EXL3_TOKEN_DEVICE=0 STRATA_EXL3_GROUPED_DECODE=1` for the latter path.
* The token graph and single-sequence verifier now keep activations and routed output rows on the GPU. A HIP kernel publishes only expert IDs and the layer number. The CPU still plans routes and schedules uploads of missing weights, overlapping them with GPU hits. The expert stream finishes its writes before the CPU releases the graph. FP16 results convert to FP32 during scatter. In-order tiles skip the destination upload. The switches are `STRATA_EXL3_TOKEN_DEVICE` for plain decode and `STRATA_EXL3_VERIFY_DEVICE` for verification. If the pinned plan is unavailable, the previous dispatch remains active.
* `STRATA_EXL3_BALANCE=1` redistributes a fixed number of VRAM cache slots between layers. Every 32 or more processed rows it counts distinct experts in the two latest intervals and moves halfway toward the new allocation. This model keeps at least 80 slots per layer. Slot references and completion events move together without copying weights. The full pinned backing remains unchanged. The policy requires compatible slot layouts, LRU, a single stream and no active cache loan. On the coding prompt the plain run ended at 80 to 180 slots per layer. The total stayed at 5,808.
* Prior tests found no convincing gain from LFU or raising the inline staging threshold. The separate GPU hit graph fell to 67.28 tokens/s. Those settings stay unchanged. See [routing and transfers](decode-audit.md) and [the earlier window sweep](q8-pipeline.md) for controls. The dense packing experiment helped some one-row shapes and hurt the vocabulary head and six-row projections. This launcher keeps the original Q8_0 layout.

## Measured rates

The table uses the optimized build with fused output scatter. Controls used the same settings with the new options off. See the CSV for individual runs, including intermediate builds.

| Prompt and mode | Earlier tokens/s | Optimized tokens/s | Change | Same output IDs |
|---|---:|---:|---:|---|
| Code, plain | 34.90 | 48.85 | +40.0% | No |
| Code, DFlash2 six | 108.43 | 116.98 | +7.9% | No |
| Database, DFlash2 six | 66.05 | 70.80 | +7.2% | Yes |
| Database, DFlash2 four | 73.57 | 78.51 | +6.7% | No |

For plain decode on the database prompt, the native bundle alone reached 43.81 tokens/s. Adding grouped execution, adaptive slots and GPU results reached 49.03. On the coding prompt a second control with the updated binary and `FAST_DECODE=0` reached 35.03. It diverged from the initial 34.90 control. These short greedy runs can produce different continuations even at the same settings.

The six-row database comparison matched all 256 IDs. Both runs took 88 rounds and accepted 38.6% of drafts. Uploads dropped from 26,849 to 23,715 including startup. Pool time fell from 21.28 to 19.40 ms per round, and waiting for the next layer fell from 16.73 to 15.47 ms. On code, an intermediate GPU-only run fell to 103.88 tokens/s with 59 rounds and 67.5% acceptance. The same-output comparison before the last scatter change measured 108.43 and 117.78 with 53 rounds and 76.2% acceptance. The final scatter change alone was too small to establish a speed difference.

### Choosing a window

`STRATA_DF2_ADAPT_WINDOW=1 SPEC=6` enables a CLI experiment. It keeps the drafter graph fixed and verifies four or six rows based on how often the first three drafts all match. The moving average starts at 0.5 and weights the latest result by 1/8. Below 0.45 after six rounds it shortens verification. Above 0.65 it returns to six. Each size needs a separate verifier graph. The CSV reports the configured maximum, six.

| Prompt | Fixed four | Adaptive | Fixed six | Adaptive rounds at four / six |
|---|---:|---:|---:|---:|
| Code | 104.42 | 115.56 | 116.98 | 7 / 48 |
| Database | 78.51 | 77.03 | 70.80 | 91 / 6 |

An earlier comparison on the database prompt before the scatter change measured 85.22 at four and 76.79 at six with identical IDs. Both adaptive runs produced the same IDs as their fixed-six counterparts. The launcher leaves adaptation off. The best fixed size depended on the prompt.

### Forced coding continuation

| Run | Tokens/s | Rounds | Wall ms/round | Different argmax out of 255 |
|---|---:|---:|---:|---:|
| refctl | 106.55 | 54 | 44.49 | 0 |
| offctl | 107.97 | 53 | 44.73 | 1 |
| fastctl | 116.62 | 53 | 41.42 | 3 |
| fastctl2 | 116.00 | 54 | 40.87 | 0 |

The 54-round pair matched every forced argmax and accepted 206 of 270 drafts. Direct uploads including startup fell from 21,383 to 19,190. Pool time dropped from 21.74 to 19.08 ms per round. The other pair had one argmax difference in the control and three with optimizations enabled. The native bundle and grouped execution can change rounding. Changes to cache occupancy can also change the hit and miss split. Forced IDs keep the continuation fixed for timing. They cannot establish free-generation equivalence or model quality.

## Checks and CSV key

The HIP tests `exl3_moe_k25_unpack` and `exl3_device_window` passed. For the latter set `STRATA_EXL3_TEST_MODEL` to the pruned model directory. With a fixed reduction split the test compares 144 calls at widths one through eight against an independent host-output expert stream. It checks route ID and sequence publication, byte-identical output rows, guards around the active rows, and cache invariants as the busiest layer changes. With `STRATA_EXL3_PRIMARY_PACK_PLAN=0 MAX_NEW=32` the replay wrapper logged fallback to the prior dispatch and matched all 31 forced positions. The GPU test covers the expert transport and kernels. The prompt runs exercise the full graphs. CUDA, SYCL, simultaneous requests, long contexts and serving were not tested here.

The CSV records wait and pool time in ms per position for the token graph and ms per round for speculative verification. Direct uploads count experts from process startup. The `db` prefix means [database prompt](database.ids). Other runs use the launcher's Python LRU prompt.

* `stockplain` used the saved earlier binary. `off` runs used the updated binary with launcher optimizations disabled. `refplain` and `dbplain` used the native bundle. `refplain` included route tracing.
* `balplain` adds balancing to the native bundle. `fused` selects the grouped host path. `balfused` and `dbfused` combine the two. `t1`, `tfused` and `dbt1` also keep expert results on the GPU. `tfused` additionally requested host grouping, which the device path bypasses.
* `ref6`, `dbref` and `refctl` use the earlier verification path. `gpu6` and `gpuctl` keep results on the GPU. `combo6`, `dbcombo` and `bal6` add adaptive slots. The forced column is blank for free generation.
* `final` and `db4` use the smaller HIP publication kernel. `fast` and `adaptive` runs also include the last scatter change. All rates refer to single runs.
