# Strata EXL3 handoff · 2026-12-12 · RX 9070

## Start here

The active goal is faster, more consistent **generated tokens per second** on the local Coder-pruned Qwen3.8 Flash Next 2.5 bpw model. The first expert-pool investigation is complete. **The slowdown remains unresolved.** The next experiment should isolate the expert compute stream while the token graph waits for a host acknowledgement. Do this before tuning cache decay, worker counts or quantization again.

* Working directory is `/run/media/system/BigDrive/Strata/Strata-EXL3-clean`. Branch `amd-exl3-community`, HEAD `ff0f5687335892471d05d2af8153001abaac737e`. The extensive changes here are **uncommitted**, including untracked source, launcher, shortlist, tests and reports. A fresh checkout of HEAD will lose the working configuration. Preserve the existing work. Inspect `git status --short`, `git diff --stat` and untracked files before editing. No commit, push or PR requested.
* Read [AGENTS.md](AGENTS.md), [fork docs](docs/EXL3.md), [latest measurements](bench/results/2026-12-12-qwen38-pruned-rx9070/verification/pool/README.md) and [original work plan](bench/results/2026-12-12-qwen38-pruned-rx9070/verification/repeat/pool-plan.md). Earlier reports use different flags, weights and prompts. Dates alone do not distinguish them.
* The final HIP binary was rebuilt and tested. It contains the opt-in pool trace. The early-transfer experiment was removed and saved as a patch. No new default resulted from the latest profiling. No remaining benchmark or download is being monitored. No CUDA, SYCL, server, multi-GPU or long-context validation was done in this profiling phase.
* The user said the CPU should be freer partway through the study. Keep the two periods separate. No idle guarantee. A faster run after a change alone is weak evidence. The performance state can persist across several consecutive fresh processes.

## Machine, launch and nonnegotiable model choices

Linux, Ryzen 5 9600X, about 60 GiB usable host RAM, Radeon RX 9070 16 GB gfx1201, HIP 7.2 Release. Use GPU 0, one sequence and the [pinned launcher](examples/qwen38-pruned-pinned.sh). Check the log for the RX 9070, RDNA fast defaults, direct dense file and pinned arena. An integrated GPU also exists. The harness assumes card1 and logical CPUs 0 and 5 for telemetry. Verify device numbering after a reboot.

Run from the repository root in a fresh Bash shell. The local SDK is split across Python packages in a sibling checkout. Source the environment even when a wrapper replaces the engine path.

```bash
source ~/strata-exl3-env.sh
export PATH="$VENV/bin:$PATH"
P=bench/results/2026-12-12-qwen38-pruned-rx9070
V="$P/verification"
B="$V/pool"
K="$P/kl"
sha256sum -c "$B/final.sha256"   # checks the handoff binary before rebuilding
# After source edits, rebuild the existing Release gfx1201 configuration
ninja -C build-hip -j4 strata
SPEC=0 MAX_NEW=256 flock ~/strata-bench.lock bash examples/qwen38-pruned-pinned.sh
SPEC=6 MAX_NEW=128 STRATA_EXL3_TOKEN_DEVICE=1 TOKENS="$(cat "$K/inputs/code1.ids")" \
  flock ~/strata-bench.lock bash examples/qwen38-pruned-pinned.sh
```

* The launcher defaults to plain decode (`SPEC=0`), 4,096 context, FP16 KV and the 37-token LRU coding chat prompt. It accepts comma-separated `TOKENS`, `MAX_NEW`, `EXPERT_CACHE`, `EXPERT_PROFILE`, `STRATA_MODELS` and `STRATA_EXL3_ENGINE`. Keep GPU runs serialized. Scripts with their own flock must be invoked without a second outer lock.
* Model root is `../models`. Target `qwen38-flash-next-coder-pruned-exl3-2.5bpw`, 48 layers × 256 routed experts, top 10. Ranking lives in `data/expert-profile-coder.bin`. Keep **all 12,288 experts simultaneously in pinned RAM** (17.81 GiB), including GPU-cached experts. The arena uses hipHostMalloc with direct H2D from registered contiguous expert blocks. The launcher sets STRATA_EXL3_RESIDENT=all, STRATA_EXL3_PINNED_ARENA=1 and STRATA_EXL3_RESIDENT_DIRECT_DMA=1. The separate --expert-ram-cache 0 is intentional. Validate the retained count, DMA totals and zero gather fallback.
* **Only PLE stays on SSD.** Use --ple-io direct --ple-row-cache 0. BF16 PLE comes from `../models/coder-pruned-mxfp4/Qwen3.8-Flash-Next-Coder-pruned-MXFP4-00003-of-00006.gguf`. This GGUF supplies only the table. Do not download another PLE table or cache its rows. The separate ~1.18 GiB BF16 input embedding stays in VRAM and is shared with DFlash2. This was explicitly clarified by the user.
* Keep Q8_0 dense weights. The launcher prefers `../models/qwen38-flash-next-coder-pruned-dense-q8_0.safetensors` generated directly from `../models/qwen38-flash-next-coder-pruned-bf16` via [converter](tools/qwen38_dense_q8.py). Includes 300 dense projections and the head, 3,592.6 MiB. An explicitly empty STRATA_EXL3_DENSE_Q8_FILE restores the older EXL3-to-Q8_0 conversion. Check the startup message since missing auto-detected files can change the baseline.
* Typical automatic VRAM cache sizes are 121 slots/layer plain and 113 with EXL3 DFlash2 (8.51/7.95 GiB initially). Layer balancing redistributes slots. The user is comfortable with roughly 160 MB free. This is a tolerance, not a measured minimum for every configuration. Measure peak use and graph capture headroom before increasing the budget.

## Current bottleneck and exact next steps

[Pool report](bench/results/2026-12-12-qwen38-pruned-rx9070/verification/pool/README.md) covers 47 speculative and 13 plain launches. Start with its runs.csv, plain.csv, windows.csv, events.csv and the local ignored *.layers.csv, *.hw.csv and *.log files. Checksums and binary identities are under the same directory. The code1 control uses 96 prompt tokens, 128 outputs, 26 verifier rounds, 105/125 accepted drafts, 16,322 uploads including 5,424 initial fills and 1,139 slot moves. The four original code traces and final trace match all per-layer route hashes and cache counts.

| Plain chat, 256 generated tokens | Slow plain1 | Fast plain2 |
|---|---:|---:|
| Decode tokens/s | 34.69 | 45.50 |
| Expert callback ms/output | 14.831 | 8.652 |
| Compute-stream completion wait ms/output | 13.845 | 7.781 |
| Host staging ms/output | 0.066 | 0.059 |
| Median wait for a layer with zero transfers, µs | 254.3 | 116.9 |

The pair matched all IDs, ordered route hashes, moves and bytes. Of 12,288 generated layer calls, 6,365 were all hits. Roughly 98% of the callback gap was in elapsed host wait for GPU completion. This counter also captures outstanding dependencies and possible descheduling. It cannot identify a specific kernel. The ~31% slow-to-fast throughput difference measures observed variability, not a demonstrated gain.

* Twelve initial code1 baselines ranged 112.59–119.94 t/s, median 117.09. After the CPU load change the four free1–4 controls gave 119.40, 107.75, 108.26 and 106.73 t/s with only 0.050–0.116 ms sampled main-thread scheduling delay during decode. Both first and last host cores saw both modes. The rebuilt engine after a 30-second break reached 119.33 t/s, then 118.52 with tracing. No proof that idling fixes it.
* All direct arena jobs bypassed staging worker wake/join. STRATA_EXL3_SKIP_EMPTY_STAGE=1 still had a 35.09 t/s plain run. Submitting zero, one or all transfers before resident compute gave 116.85, 116.69 and 112.75 t/s coding medians. The archived [early DMA patch](bench/results/2026-12-12-qwen38-pruned-rx9070/verification/pool/early-dma.patch) is required for compare.sh. The current engine ignores that experimental switch.
* Transfers still matter for variation **between** windows. In 100 six-row coding observations, p50/p95/p99 service was 21.07/28.12/35.28 ms, 79–410 jobs per window. These were 25 windows repeated four times. All seven plain HIP-event runs fell in the slow regime. Upload and FFN event intervals overlap. A fast event control is missing. Event perturbation remains a hypothesis.

### Next experiment, still unimplemented

1. Use the matching plain traces to pick representative all-hit calls in the same layer, same ordered experts and buffer geometry. Capture the minimal replay inputs on an opt-in diagnostic pass. The CSV stores hashes, not actual expert IDs or activations. Preserve layer order, weights, cache placement and reduction order. First verify zero upload jobs and matching numerical output.
2. Time the same expert work in isolation and while a second stream runs the normal graph's mapped host-flag wait. Keep a fail-safe release and timeout. Preserve graph forward progress. Preallocate everything before the graph starts spinning. Allocating or synchronizing the entire device while the waiting graph is live can deadlock. Do not add file I/O or unconditional synchronization in the hot loop.
3. Sample sparse device timestamps on the expert stream around packed plan upload, grouped gate/up, activation transform, down projection and output publication. Pair these with host enqueue, completion polling and the layer acknowledgement. Compare with uninstrumented trials. If GPU intervals expand, isolate concurrent graph/spin occupancy, dispatch and stream scheduling. If only host completion expands, examine polling and signaling. Keep this distinction open until measured.
4. Recheck both regimes across fresh processes, idle and sustained runs. Alternate order, label host load, retain outliers. Only then revisit misses, layer balance and upload overlap. Measure token/s and tail latency at matched work, separate prefill, capture, verification and the first token. Check matched outputs, ordered routes, acceptance, window mix and VRAM. Keep experiments opt-in. Recheck KL if arithmetic changes. Follow AGENTS.md before proposing defaults or a PR.

### Relevant code

* [generate.cpp](src/program/generate.cpp) near 1531 connects the primary device expert pool to run_window_device. Near 9087 it enables the token graph device path. Near 17500 it runs CLI DFlash2 verification, confidence, forced replay and hashes. [session.cpp](src/core/session.cpp) near 991 accounts for the plain graph handshake. [verify.cpp](src/core/verify.cpp) contains the verifier wait, pool, commit and host accounting.
* [exl3_experts.cu](src/kernels/cuda/exl3_experts.cu) contains the arena, cache, balance, stage_parallel, run_window_device, run_multi_impl, split hit/miss paths and sync_compute near 4314. The primary path polls cudaStreamQuery through HIP. [verify_kernels.cu](src/kernels/cuda/verify_kernels.cu) contains mapped flag waits. Also inspect [exl3.cu](src/kernels/cuda/exl3.cu), [native kernels](src/kernels/cuda/exl3_rdna_native.cuh), [balance](include/strata/kernels/exl3_layer_balance.hpp) and [expert API](include/strata/kernels/exl3_experts.hpp).
* New STRATA_EXL3_POOL_TRACE takes a **new writable CSV path** (exclusive create). It buffers 65,536 primary device calls and writes at teardown. One record per layer, microseconds. The script removes 36 plain prompt positions. In speculative windows.csv, negative indices include prompt and first output, index 0 is the one-row verification anchor. The regular CLI token graph average includes prompt calls. STRATA_EXL3_PROF, STRATA_EXL3_CACHE_STATS and STRATA_EXL3_TIME are separate diagnostics. Avoid enabling them in throughput controls.

### Repeat without clobbering previous results

Use the shell variables above. These scripts rely on relative paths, including the executable `$V/wrapper.sh`, and local logs. The scripts overwrite some logs and existing trace paths fail on reuse.

```bash
d=$(mktemp -d "$V/pool-replay.XXXXXXXX")
cp "$B"/{*.py,*.sh,plain.expected} "$d/"
bash "$d/run.sh" base01 trace01
INPUT=science1 bash "$d/run.sh" traceScience
INPUT=prose1 bash "$d/run.sh" traceProse
bash "$d/plain.sh" plain1 plain2
python3 "$d/analyze.py"
```

run.sh compares to saved device hashes. analyze.py also checks generated IDs and route/cache records. A deliberate arithmetic change may fail that guard. Investigate the first difference and retain the originals. Use the [fixed 256-token replay](bench/results/2026-12-12-qwen38-pruned-rx9070/follow.sh) with code or database for matched continuations when comparing different generation policies. The local observer approximates decode via stderr byte offsets and 100 ms sysfs samples. It misses interval edges and other threads.

## Earlier work that affects interpretation

### Engine and cache

* The local fork supports the ISTA Coder allocation, 256 retained experts per layer instead of the original 512. The pruned geometry, artifact handling, resident arena, counters and graph changes span [pack](src/artifact/exl3_pack.cpp), [resident](src/artifact/exl3_resident.cpp), [expert kernels](src/kernels/cuda/exl3_experts.cu), session, verification, layer and generate code. See [original memory checks](bench/results/2026-12-12-qwen38-pruned-rx9070/README.md). Initial numbers predate several optimizations.
* The [K2.5 GEMV unpacker](bench/results/2026-12-12-qwen38-pruned-rx9070/unpacking.md) targets this uniform native mul1 checkpoint. Launcher opts into STRATA_EXL3_K25_UNPACK=1. Retain the generic path for other bit depths. The user mentioned 3 and 3.5 bpw as future possibilities and explicitly prioritized 2.5. Earlier median plain throughput rose from 23.74 to 26.28 t/s and SPEC=6 from 99.76 to 105.79 on that configuration.
* FAST_DECODE=1 enables native HIP operations including GDN, RoPE, BF16 projections, MoE combine, routing, QSA/indexer and PLE post-ops for plain decode. Grouped gate/up and fused activation/down input transforms, packed device dispatch and direct arena DMA reduced per-layer overhead. The CPU still plans cache misses. See [audit](bench/results/2026-12-12-qwen38-pruned-rx9070/decode-audit.md), [pipeline](bench/results/2026-12-12-qwen38-pruned-rx9070/q8-pipeline.md), [follow-up](bench/results/2026-12-12-qwen38-pruned-rx9070/decode-next.md) and [full timing breakdown](bench/results/2026-12-12-qwen38-pruned-rx9070/decode-timing.md). Do not add overlapping GPU intervals to wall time.
* GGUF --adapt-async decay and swap controls do not drive this EXL3 stream. STRATA_EXL3_BALANCE=1 redistributes a fixed budget. Tuned SPEC=6 shortlist mode counts distinct experts once per layer/window with STRATA_EXL3_BALANCE_WINDOW=1, decay 0.90, LRU tie breaking and rebalancing after at least 24 rows. TUNE_IO=0 restores the older window and cache behavior. See [cache and confidence](bench/results/2026-12-12-qwen38-pruned-rx9070/cache-confidence.md). LFU, raising the staging threshold and the separate GPU hit graph were unconvincing in earlier tests.

### DFlash2

* Plain mode defaults to STRATA_EXL3_TOKEN_DEVICE=1. Speculative mode defaults to STRATA_EXL3_VERIFY_DEVICE=1 and leaves TOKEN_DEVICE off. Set both to 1 explicitly for repeatable profiling. In the [40-run study](bench/results/2026-12-12-qwen38-pruned-rx9070/verification/repeat/README.md), all six device triplets matched output and window traces. Every original triplet diverged. The first residual hash differed before the first proposal in original runs. A window hash checks residuals and target argmax IDs, not every logit. Device prompt speed improved ~10.5%. The creative prefix repeatedly looped with adaptive and fixed-six verification. One original trial also looped. Two plain controls did not. Excluding that prompt, throughput changed from 82.07 to 79.30 t/s. Keep this opt-in for speculative generation. Do not count repetitive text as a quality or speed win.
* Installed spec default is EXL3 4.00 bpw in `../models/qwen38-dflash2-exl3-4.00bpw`. The default target dense format and the drafter format are independent. The optional MXFP4 W4A8 backend uses [HIP kernels](src/kernels/cuda/dflash2_mxfp4.cu), [DFlash2 core](src/core/dflash2.cpp), [converter](tools/dflash2_mxfp4.py) and `../models/qwen38-dflash2-mxfp4`. It was built from Inco AI BF16 revision a22a1744e85c17364dcc54a6a420af7135d4c7f6. The Q8_0 drafter reference used a sibling checkout and benchmark adapter. This launcher's DF2_FORMAT only accepts exl3 or mxfp4.
* The [format comparison](bench/results/2026-12-12-qwen38-pruned-rx9070/drafter-comparison.md) used 110 slots/layer and DRAFT_CONF=0.50. Combined fixed code/database replay measured MXFP4 103.38, Q8_0 101.74 and EXL3 101.31 t/s. Drafter VRAM was 599, 813 and 582 MiB respectively. Only MXFP4 ran the follow-up free prose benchmark, 73.50 t/s combined. The small lead does not establish a general winner. Agreement with Q8_0 is secondary to end-to-end speed. [FP8 projection experiments](bench/results/2026-12-12-qwen38-pruned-rx9070/draft-fp8.md) were microbenchmarks.
* [Vocabulary generator](tools/dflash2_vocab.py) created `data/dflash2_vocab_en_code.bin` with 92,424 English/code proposal rows. The target still verifies the entire vocabulary. DF2_SHORTLIST=0 restores full-head drafting and also changes which tuning switches the launcher supplies. With the tuned six-row policy the initial anchor runs alone, then the product of five scores below 0.20 selects three rows, otherwise six. STRATA_DF2_ADAPT_MIN_P=1 is optional. DRAFT_CONF=0.50 selects cumulative prefix trimming via --draft-conf. The [cutoff study](bench/results/2026-12-12-qwen38-pruned-rx9070/draft-cutoff.md) favored 0.50 over 0.70 for wall time despite higher acceptance at 0.70. Rebenchmark promising policies on the current direct-Q8 build after resolving variability.

### BF16, KL and dense precision

* Full original 512-expert checkpoint is on **NVMe** at `/run/media/system/NVMe/HuggingFace/Qwen3.8-Flash-Next-BF16`. All 131 safetensors shards and the index were present at handoff. The [checkpoint manifest](bench/results/2026-12-12-qwen38-pruned-rx9070/kl/checkpoint.sha256) is relative to that directory. The separately pruned source and deployed assets are on BigDrive under ../models. Do not fetch weights again. An earlier BigDrive inventory is at `../BigDrive-inventory-2026-12-12/index.html`. Preserve model files, hard links, reference logits and prompts. The inventory predates later work.
* The [KL benchmark](bench/results/2026-12-12-qwen38-pruned-rx9070/kl/README.md) uses P = BF16 and Q = target, mean KL(P‖Q) in nats, natural logs, float64 log-softmax, temperature 1, full vocabulary 248,320. Fifteen raw English passages × 96 teacher-forced prefixes = 1,440 positions, three each in code, prose, science, math and creative writing. Saved files start with two little-endian int32 values (vocabulary, rows) and float32 logits. The .bf16 suffix identifies the source. Full references live in $K/logits, pruned in $K/control, current target in $K/direct-q8/logits. The .target files in $K/logits are the **old** dense conversion. The pilot on selected missing experts is excluded.
* The pruned BF16 mask matched all 12,288 retained pairs in the ISTA-DASLab Coder allocation. Full → pruned BF16 measured 0.26794. The old EXL3 → Q8_0 dense conversion measured 0.11239 against pruned and 0.32762 against full BF16. [Direct BF16 → Q8_0](bench/results/2026-12-12-qwen38-pruned-rx9070/kl/direct-q8/README.md) reduced these to **0.09769 and 0.31486** respectively. KL is nonadditive. A model-card interpolation around 0.04 on a different reference, data and pruning scheme cannot predict this test. These scores include runtime numerical effects and do not measure generation quality directly.
* [Route and kernel checks](bench/results/2026-12-12-qwen38-pruned-rx9070/kl/direct-q8/flags/README.md) found identical SPEC=0 logits for STRATA_ROUTE_TAIL_SKIP unset, 0 and 7. The generic eligible server behavior for uncached zero-based ranks does not apply to this EXL3 callback. FAST_DECODE=0 gave 0.09981 pruned KL. Individual creative-only probes have limited scope.
* [Dense format study](bench/results/2026-12-12-qwen38-pruned-rx9070/kl/dense-study/README.md) found CPU dense-only BF16 rounding controls of 0.00856 Q8_0, 0.01734 MXFP8 and 0.12482 MXFP4 KL. They exclude the deployed expert quantization. [Q6_K](bench/results/2026-12-12-qwen38-pruned-rx9070/dense-q6.md) saved space in an earlier experiment. Neither replaced direct Q8_0.
* The optional [RDNA4 Q8_0 × FP16 kernel](src/kernels/cuda/q8_half.cu) uses STRATA_EXL3_Q8_FP16=1 for single-GPU plain CLI with direct Q8_0. [Measurements](bench/results/2026-12-12-qwen38-pruned-rx9070/verification/README.md) showed ~17% faster single-row projections, ~40% slower six-row prototype and only +0.91% median generation with lower mean speed. Pruned/full KL 0.097693/0.316929. Keep off. No FP16 activation path in speculative verification.

To check a new target, reuse the saved BF16 distributions. Run from the root after the environment setup above. Allow about 1.34 GiB for a new target dump. A full 15-prompt test takes minutes. The older reproduction example deliberately empties the direct-file variable. Use the current launcher as follows.

```bash
unset STRATA_EXL3_DENSE_Q8_FILE STRATA_EXL3_Q8_FP16 STRATA_EXL3_ENGINE
scratch=$(mktemp -d "$PWD/build-hip/kld.XXXXXXXX")
flock ~/strata-bench.lock bash "$K/dump.sh" "$scratch"
for ref in pruned full; do
    python3 "$K/rescore.py" --reference "$ref" --target "$scratch" --output "$scratch/$ref.csv"
    python3 "$K/summarize.py" "$scratch/$ref.csv"
done
```

The full BF16 regeneration instructions are in the KL report. The local build-hip/df8/py helper selects the CPU benchmark environment. The existing setup also includes draft_policy_test, dflash2_vocab_test, dflash2_mxfp4_test, exl3_moe_multi_parity and exl3_verify_graph_test plus Python tests under tools. Select tests that exercise each changed path. Keep the distinction between the observed HIP results, temporary prototypes and untested backends explicit in future reports.
