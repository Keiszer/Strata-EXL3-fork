# Pruned Qwen3.8 Flash Next Coder decode on RX 9070

See the [DFlash2 repeatability and Q8_0 × FP16 tests](verification/README.md) for prompt dispatch, plain decode and BF16 KL measurements.

See the [full BF16 KLD benchmark](kl/README.md) for saved logits, prompts, domain results and replay instructions.

See the [DFlash2 confidence cutoff comparison](draft-cutoff.md) for the newer prefix and adaptive options.

See the [cache and draft confidence measurements](cache-confidence.md). Set `TUNE_IO=0` to reproduce the earlier launcher settings below.

See the [latest decode measurements](decode-next.md). For the earlier launcher settings used below, run `export FAST_DECODE=0` in the benchmarking shell.

See the [follow-up decode audit](decode-audit.md) for Q8_0 versus direct EXL3, native HIP kernels, output variation and expert routing costs.

Measured 2026-12-12 on Linux, Ryzen 5 9600X, 60 GiB usable RAM, RX 9070 16 GB (gfx1201), HIP 7.2, Release build of ff0f568 with the local 256-expert geometry changes and the arena and statistics changes in this checkout. One sequence, greedy, 4,096 context limit, FP16 KV, 256 generated tokens. The prompt asks for a Python LRU cache and tests, using 37 chat tokens with thinking disabled. The target is the three-shard 2.5 bpw EXL3 conversion, 48 layers × 256 experts, top 10. PLE uses the BF16 table in shard 3 of the pruned MXFP4 GGUF. Only the table comes from that GGUF.

## Prompts

The numbers in this directory come from three groups of inputs: teacher-forced distribution checks, a
six-prompt generation set (one domain each), and the replay and long-generation sets the later reports use.
The `.ids` files are authoritative, not the readable text: the same words with different whitespace are
different tokens. Where a prompt has no `.ids` file, the launcher builds it.

**Teacher-forced distribution checks.** The [full BF16 KLD benchmark](kl/README.md) uses 15 passages, three
per category, each cut to its first 96 tokens, with no chat formatting and no added special tokens, each
passage starting fresh. The readable text is in [kl/prompts.md](kl/prompts.md), the same text
field-separated in [kl/passages.tsv](kl/passages.tsv), and the exact sequences in [kl/inputs/](kl/inputs/).

| Category | Passages | Tokens each | IDs |
|---|---|---:|---|
| Prose | prose1, prose2, prose3 | 96 | `kl/inputs/prose{1,2,3}.ids` |
| Math | math1, math2, math3 | 96 | `kl/inputs/math{1,2,3}.ids` |
| Science | science1, science2, science3 | 96 | `kl/inputs/science{1,2,3}.ids` |
| Creative | creative1, creative2, creative3 | 96 | `kl/inputs/creative{1,2,3}.ids` |
| Code (Python, SQL, JavaScript) | code1, code2, code3 | 96 | `kl/inputs/code{1,2,3}.ids` |

These 15 passages measure the next-token distribution over 1,440 teacher-forced positions. They are not
generation prompts, and three passages per category cannot establish task accuracy. The first passage of each
category is reused as the generation prompt for that domain below.

Two further teacher-forced samples come from engine code rather than from these passages: the first 320 tokens
of [tools/strata_tokenizer.py](../../../tools/strata_tokenizer.py) and 384 tokens starting at its line 130, each
encoded with the checkpoint tokenizer and no added special tokens, scoring every position but the last (319 and
383 known next tokens). They are used in the [decode audit](decode-audit.md) and [dense Q6 comparison](dense-q6.md).
A separate [24-position Python pilot](kl/pilot/positions.csv) used all 512 router choices and is excluded from the
KL table.

**Generation by domain (the six-prompt set).** The [DFlash2 prompt dispatch study](verification/repeat/README.md)
runs six domains, three fresh processes per prompt per setting, 128 greedy output tokens each. Five are the
first 96-token passage of a KL category; the sixth is the launcher's own 37-token coding chat prompt asking
for an LRU implementation with tests. The table below is that study's median decode rate with the launcher's
prompt path default versus its opt-in device path (`STRATA_EXL3_TOKEN_DEVICE`), on the RX 9070.

| Prompt | 96/37-token source | Default tok/s | Device enabled tok/s |
|---|---|---:|---:|
| Code completion | [kl/inputs/code1.ids](kl/inputs/code1.ids) | 116.82 | 114.37 |
| Coding chat | the launcher's 37-token LRU prompt | 96.47 | 96.00 |
| Math | [kl/inputs/math1.ids](kl/inputs/math1.ids) | 82.11 | 78.05 |
| Science | [kl/inputs/science1.ids](kl/inputs/science1.ids) | 73.16 | 66.29 |
| Prose | [kl/inputs/prose1.ids](kl/inputs/prose1.ids) | 65.56 | 62.87 |
| Creative | [kl/inputs/creative1.ids](kl/inputs/creative1.ids) | 67.05 | 107.99 |

The spread across domains (65.56 to 116.82 tok/s in the default arm) is larger than the difference between
the two settings on any prompt but Creative, so a single coding number does not describe the model. The
[study](verification/repeat/README.md) also records what actually changed: across 18 launches per setting,
median prompt speed 40.505 → 44.745 tok/s, time to first token 2,345 → 2,137 ms, and only one of 18 paired
continuations matching. It draws no quality conclusion.

**Replay and long-generation sets.** Other reports in this directory take their own inputs, all through the
same launcher and one sequence:

| Task | Prompt | Output | Documented in |
|---|---|---|---|
| Coding replay | 37-token launcher prompt | fixed [256-token continuation](follow.ids) | this file, [runs.csv](runs.csv) |
| Database | [database.ids](database.ids), 37 tokens | fixed [256-token continuation](database-follow.ids) when replayed; also generated freely | [cache-confidence](cache-confidence.md), [draft-cutoff](draft-cutoff.md), [decode-next](decode-next.md) |
| Fiction | [fiction.ids](fiction.ids), 64 tokens, a 900-word short-story request | free generation, two 512-token samples | [drafter-comparison](drafter-comparison.md) |
| Narrative essay | [essay.ids](essay.ids), 62 tokens, a 900-word essay request | free generation, two 512-token samples | [drafter-comparison](drafter-comparison.md) |

A forced replay feeds the same continuation even where the target would have picked a different token, so it
can be repeated position by position and acceptance counted at all 255 decisions; it measures throughput,
not output equivalence. The fiction and essay prompts generate freely and only two samples per prompt exist.
Keeping the prompts fixed is what makes a later run comparable with an earlier one.

**Creative control.** The creative prefix carries two extra studies. The [verification
study](verification/README.md) ran it three times at `--max-new 64` with `SPEC=6`
([run.sh](verification/run.sh)): all three emitted the same first token (328) while their first verification
windows already differed in residual hash, and the target argmax (2523) was the same; three device-path runs
plus two repeats then matched across all 22 windows and all 64 generated IDs. The [repeat
study](verification/repeat/README.md) ran it four more times at 128 tokens
([control.sh](verification/repeat/control.sh)), twice plain and twice with a fixed six-row window: the two
fixed-six controls matched each other and shared their first 102 tokens with the adaptive run, repeating one
sentence, while the plain pair diverged from it after ten tokens without repeating. The arithmetic path and
the cache size (121 versus 113 slots per layer) both change between plain and speculative decode, so none of
this isolates a drafter defect.

## Reproduce

The [launcher](../../../examples/qwen38-pruned-pinned.sh) now opts into the [2.5 bpw GEMV optimization](unpacking.md). The measurements below predate it. To reproduce those settings from the repository root, place the models in `../models` and the binary in `build-hip/strata`.

```bash
STRATA_EXL3_K25_UNPACK=0 ./examples/qwen38-pruned-pinned.sh
STRATA_EXL3_K25_UNPACK=0 SPEC=4 ./examples/qwen38-pruned-pinned.sh
STRATA_EXL3_K25_UNPACK=0 SPEC=6 ./examples/qwen38-pruned-pinned.sh
```

Set `STRATA_MODELS` to move the model root. The launcher uses the bundled 48 × 256 ranking in `data/expert-profile-coder.bin`. Use `EXPERT_PROFILE` to substitute another ranking. The earlier local six-ID smoke test used a different temporary ranking. The [measured runs](runs.csv) all use the bundled ranking and direct PLE reads with the row cache disabled.

| Coding run | Expert VRAM | Decode tok/s |
|---|---:|---:|
| Both GPUs visible, ordinary backing | 8.51 GiB | 23.90 |
| RX 9070 selected, ordinary backing | 8.51 GiB | 28.16 |
| RX 9070, all experts pinned | 8.51 GiB | 29.85, 30.15 |
| Pinned, DFlash2 4.00 bpw, window 4 | 7.95 GiB | 87.90 |
| Pinned, DFlash2 4.00 bpw, window 6 | 7.95 GiB | 88.15, 89.85, 97.98 |

The six-token window had a median of 89.85 tok/s. Acceptance varied from 67.5% to 76.3%. The fastest run had the highest acceptance and a different continuation. The two pinned plain runs also diverged. Compare the first plain pinned and RX-only ordinary runs for matching output IDs.

The ordinary controls used the same model, prompt and PLE options with the resident and pinned flags unset and `--mmap-experts` supplied. That switch is inside the GGUF setup path. The first control omitted `--gpu 0`. Neither control used the integrated GPU for inference. The pinned launcher also sets HSA_USERPTR_FOR_PAGED_MEM=0 and GPU_PINNED_MIN_XFER_SIZE=1048576. Rates exclude startup and prefill. GPU jobs ran serially. Some runs overlapped a CPU build. Arena timing and statistics log formatting changed during the runs. The CSV hashes the space-separated decimal output IDs. Greedy runs can diverge, including the four-token run at output 68 relative to the first pinned plain run. This is a throughput sample, with no quality, long-context, concurrent-request or other-backend validation.

## Memory checks

* The stock full arena committed 17.81 GiB with 0.00 GiB GPU-registered under the RDNA4 XNACK-off policy. The new Linux HIP option uses one `hipHostMalloc` allocation, retains the 12,288 experts even when cached in VRAM, and checks the full resident and pinned byte counts. Startup requires space for the arena plus 4 GiB free GTT reserve and the parallel loader. It fails if full pinning is unavailable.
* With `STRATA_EXL3_RESIDENT=all` and `STRATA_EXL3_PINNED_ARENA=1`, all 17.81 GiB were GPU-accessible. A live check during plain decode saw 19,297,415,168 bytes of device-wide GTT use. The first pinned coding run used 19,697 direct uploads, including initial fills and prompt work, with zero gather fallbacks. The separate optional host miss cache stays at zero.
* `--ple-io direct --ple-row-cache 0` opened the table with Linux `O_DIRECT` and no GGUF mapping in the live check. The plain coding run recorded 8,768 row requests, 8,768 SSD reads and 0/0 cache rows. Speculative batches may share one disk read among rows on the same page. The reader uses temporary I/O buffers. Model loading still reads the weight shards at startup.

## Engine priorities

1. Select only the 9070. The architecture check in `src/program/generate.cpp` scans every visible GPU, so the idle gfx1036 iGPU suppresses RDNA fast defaults. Consider checking the devices actually selected for work. The token graph's expert callback fell from 22.25 to 15.92 ms per position with `--gpu 0`, then to 13.78 ms with pinning. Ring wait stayed near 18 ms. Those counters include prompt positions.
2. Focus on routed expert matrix-vector multiplication and dispatch. A short ROCprofiler trace with `--no-token-graph` averaged 8.04 ms of `gemv_batched_rdna_kernel` and 6.66 ms of `native_small_mmvq_kernel` across four token intervals. The full graph crashed inside the profiler. These are diagnostic kernel sums. They cannot be added to wall times. The 21.08 ms `--gpu-only-full` replay omits the routed pool.
3. The `d2h` timer in `src/kernels/cuda/exl3_experts.cu` includes pending GPU work and synchronization. A separate diagnostic build on the six-ID prompt measured 12.83 ms/token from before hit dispatch through scatter, including staging waits, versus 0.82 ms for conversion and return. A temporary indexed-plan dispatch experiment reached 30.41 tok/s on the coding prompt with ordinary backing and the temporary ranking. Validate logits and routing before adopting this path. The experiment is absent from the shipped binary.
4. PLE took about 0.56 ms per position in plain pinned decode. Keep direct I/O. For DFlash2, use the verify-window counters because the ordinary token graph counters cover prompt processing. Speculation benefits depend on acceptance. The preliminary six-ID prompt accepted 46% of drafts at window 4, versus 80% here.
