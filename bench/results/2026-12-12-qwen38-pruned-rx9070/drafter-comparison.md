# DFlash2 on RX 9070 with the pruned Qwen3.8 Flash Next Coder target

December 12, 2026 · Radeon RX 9070 16 GB (gfx1201) · Ryzen 5 9600X · Linux HIP 7.2 Release

## Speed

**MXFP4 had the highest combined throughput at 103.38 tokens/s.** It finished 1,024 replayed tokens in 9.905 s. Q8_0 took 10.065 s and EXL3 took 10.108 s. The differences are small compared with the variation across prompts. The result covers two runs of each 256-token continuation per format.

| DFlash2 | Coding tok/s | Database tok/s | Combined tok/s | Drafter VRAM | Lowest free before a capture |
|---|---:|---:|---:|---:|---:|
| MXFP4 W4A8 | 126.24 | 87.53 | **103.38** | 599 MiB | 584 MiB |
| Q8_0 reference | 125.03 | 85.75 | 101.74 | 813 MiB | 370 MiB |
| EXL3 4.00 bpw | 126.98 | 84.27 | 101.31 | 582 MiB | 596 MiB |

Throughput divides all generated tokens by summed decode time, excluding load and prefill. The two tasks receive equal token counts. [Individual measurements](drafter-comparison.csv) include prefill latency, PLE reads, verifier rounds and forced tokens differing from target argmax. The free-memory samples are taken before verifier graph captures and do not bound minimum memory during generation.

| DFlash2 | Code accepted | Code output/round | Database accepted | Database output/round |
|---|---:|---:|---:|---:|
| MXFP4 | 400/442 (90.50%) | 4.59 | 322/459 (70.15%) | 2.71 |
| Q8_0 | 400/449 (89.09%) | 4.64 | 321/477 (67.30%) | 2.70 |
| EXL3 | 402/433 (92.84%) | 4.72 | 322/482 (66.80%) | 2.71 |

Output per round excludes the first token. Each drafter made its own proposals and confidence decisions. The verifier followed the same [coding](follow.ids) and [database](database-follow.ids) token sequences. A proposal agreeing with Q8_0 is not required for acceptance.

## Setup

The [launcher](../../../examples/qwen38-pruned-pinned.sh) ran the same pruned 2.5 bpw EXL3 target, Q8_0 dense weights and shared output head, BF16 input embeddings in VRAM, direct SSD PLE reads with zero cached rows, all 12,288 experts in 17.81 GiB pinned RAM and 110 starting VRAM slots per layer (5,280 total). Fixed slots keep expert residency equal despite the difference in drafter memory. A separate MXFP4 run with automatic sizing started with 113 slots per layer. All runs used one sequence, 4,096 context, FP16 KV, greedy decoding, the 92,424-token English/code shortlist, six verifier rows and a 0.50 cumulative confidence cutoff.

The [converter](../../../tools/dflash2_mxfp4.py) used Inco AI's BF16 snapshot at revision `a22a1744e85c17364dcc54a6a420af7135d4c7f6`. All 36 projections were quantized directly from BF16. The other 45 tensors matched the existing EXL3 drafter exactly. Reconstructing all MXFP4 projections gave a combined weight error of 11.33% relative RMS against BF16. This is independent of activation rounding.

The Q8_0 reference used the same BF16 source and the sibling strata-mxfp4-rdna checkout at `2ca21fa13`. Its tools/dflash2_pack.py generated the default DF2P pack, including Q8_0 convolution and selector projections and BF16 selector tables. A benchmark-only build linked its tiled Q8 kernels, row quantization and selector into this fork's DFlash2 loop. Attention, target, head, shortlist and verifier stayed in this fork. That measures Q8_0 under this loop's launch structure. The sibling engine's other graph fusions and scheduling were not benchmarked. Q8_0 is a comparison build only. The installed launcher accepts EXL3 and MXFP4.

To repeat the two installed formats after [conversion](../../../docs/EXL3.md#optional-rdna4-mxfp4-checkpoint), run from the checkout root.

```bash
results=bench/results/2026-12-12-qwen38-pruned-rx9070
for format in exl3 mxfp4; do
    for task in code database; do
        DF2_FORMAT=$format EXPERT_CACHE=110 DRAFT_CONF=0.50 bash "$results/follow.sh" "$task"
    done
done
```

## Separate comparison at matched positions

In a diagnostic run, Q8_0 supplied the proposals and confidence scores used to advance the verifier. The other drafters recorded their own five proposals, scores and logits before replaying Q8_0's decisions. The traces matched positions, anchors and context row counts across 52 coding and 93 database calls. [Agreement and confidence by task](drafter-agreement.csv) include all five proposal positions, even when the confidence rule would trim the window. These runs are excluded from timing.

| Compared with Q8_0 | First pick | Fifth pick | All picks | All five match |
|---|---:|---:|---:|---:|
| MXFP4 | 93.10% | 68.97% | 605/725 (83.45%) | 89/145 |
| EXL3 | 96.55% | 81.38% | 655/725 (90.34%) | 110/145 |

The mean absolute difference in selector confidence was 4.23 percentage points on code and 8.44 on database for MXFP4, versus 2.52 and 5.41 for EXL3. The logit comparison subtracts each row's mean before computing relative RMS. Total variation uses half the L1 distance between shortlist softmax distributions. These diagnostics describe draft behavior. They do not measure final answer quality.

## Free generation on English prose

MXFP4 won the combined replay by speed. Only MXFP4 ran these [four free generations](drafter-prose.csv), so they cannot establish which drafter is fastest on prose. The same 110 slots per layer, six-row maximum, 0.50 cumulative cutoff and shortlist were used. The target generated two 512-token samples per prompt with thinking disabled. Both prompts requested 900 words to keep the model writing through the cutoff. These are partial pieces.

| Task | Individual tok/s | Pooled tok/s | Accepted | Output/round |
|---|---:|---:|---:|---:|
| Fiction | 76.23, 75.42 | 75.82 | 69.75% | 2.04 |
| Narrative essay | 72.27, 70.37 | 71.31 | 61.78% | 1.89 |
| Combined | — | 73.50 | 65.68% | 1.96 |

[Fiction prompt](fiction.ids)

> Write an original 900-word short story in English. A night-shift ferry captain notices that one passenger has been crossing the bay for three days without getting off. Use dialogue, concrete sensory detail, and a restrained tone. Begin with the story itself.

[Essay prompt](essay.ids)

> Write a 900-word narrative essay in English about how a city changes when a buried river is brought back to the surface. Start with a street scene and weave in the perspectives of local residents. Write continuous prose with no headings or lists.

To repeat either prompt, set `task` to `fiction` or `essay`.

```bash
results=bench/results/2026-12-12-qwen38-pruned-rx9070
task=fiction
DF2_FORMAT=mxfp4 SPEC=6 DRAFT_CONF=0.50 EXPERT_CACHE=110 MAX_NEW=512 \
    TOKENS="$(cat "$results/$task.ids")" ./examples/qwen38-pruned-pinned.sh
```
