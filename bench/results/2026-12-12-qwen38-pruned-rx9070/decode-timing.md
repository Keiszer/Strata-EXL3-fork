# Decode timings, DFlash2 vocabulary and VRAM

See the [cache and draft confidence measurements](cache-confidence.md). Set `TUNE_IO=0` to reproduce the earlier launcher settings below.

2026-12-12 on Linux HIP 7.2, RX 9070 16 GB (gfx1201), Ryzen 5 9600X. Release build of ff0f568 with the local changes. The [launcher](../../../examples/qwen38-pruned-pinned.sh) used pruned Qwen3.8 Flash Next Coder 2.5 bpw EXL3, Q8_0 dense projections and vocabulary head, BF16 input embedding in VRAM, 12,288 experts in 17.81 GiB pinned RAM, and direct PLE reads with zero cached rows. One sequence, greedy, 4,096 context, FP16 KV, 37 input tokens asking for Python LRU code and 256 generated tokens. All measurements below are single runs. The optimized launcher uses the shortlist for DFlash2 by default.

## Wall time

[All phase totals and per-round times](decode-wall.csv) are from a separate timing build. Each column below adds to the decode time within rounding. Times are milliseconds per generated token, including rejected draft work. A dash means that phase is included elsewhere or unused.

| Host interval | Plain | DFlash2 four | DFlash2 six |
|---|---:|---:|---:|
| First output via plain graph, amortized | — | 0.088 | 0.088 |
| PLE issue and finish outside embedding | 0.528 | — | — |
| Input embedding | 0.035 | — | — |
| Verification input staging and PLE prefetch | — | 0.013 | 0.018 |
| Layer processing up to route publication | 11.354 | 3.787 | 3.171 |
| Routed expert service, excluding PLE collection | 7.072 | 4.330 | 3.981 |
| PLE collection after overlap | — | 0.004 | 0.014 |
| Graph setup, launch and remaining bookkeeping | 0.085 | 0.062 | 0.049 |
| Plain head or final verifier sync including head and pick | 1.108 | 0.441 | 0.374 |
| Plain logits readback | 0.154 | — | — |
| Plain sampling and token readback | 0.086 | — | — |
| Commit call | — | 0.004 | 0.003 |
| DFlash2 draft call | — | 0.790 | 0.586 |
| **Total ms/token** | **20.420** | **9.519** | **8.284** |
| **Tokens/s** | **48.97** | **105.06** | **120.71** |
| Rounds | — | 75 | 53 |
| Accepted drafts | — | 181/225 | 202/265 |

The six-row run spent 22.49 ms producing the first output, then 2,098.26 ms over 53 rounds, averaging 39.59 ms/round. The engine's 2,120.75 ms decode timer excludes the preceding 36 prompt positions (884.4 ms), 61.0 ms of speculative setup between loops and 0.39 ms of final commit drain. Including the latter two gives about 117.3 tokens/s. Time to first token was 910.2 ms, overlapping the first output in the decode total.

The CLI's usual host-phase averages include prompt positions. In speculative mode they cover only the prompt and first output. The timing build reset the phase counters at the last prompt position, subtracted prior token-graph counters, timed the verifier, commit and draft calls separately and removed the nested PLE collection interval from expert service. The ring wait measures time until the GPU publishes each route, including prior post-processing, attention, mixing and routing. It is not pure idle time. The expert interval includes planning, transfers, execution, synchronization and overlap with shared experts. The final verifier sync includes any unfinished last-layer work, the target head and greedy selection. Commit can run asynchronously.

CSV names use `wallplain` for plain decode, `wall4` and `wall6` for full-head drafting, and `wallshort4` and `wallshort` for the four- and six-row shortlists. `fullcontrol` and `shortcontrol` are forced replays.

## GPU diagnostics

Separate HIP timestamp runs add overhead. The graph CSV uses `graph0` for plain decode, `graph6` for a free six-row run and `matched` and `subset` for the full and pruned replays. In the layer CSV, `matched` uses the full vocabulary. GDN and QSA subrows are part of their parent totals. [Stage spans](decode-graph.csv) and [individual layers](decode-layers.csv) show where graph time goes. Do not add them to wall times. Plain GPU timestamps reduced throughput to 43.69 tokens/s. The instrumented six-row shortlist replay used the [saved continuation](follow.ids), 53 rounds and 52 draft calls. Two of the 255 forced decisions differed from the argmax.

| GPU interval, ms | Plain per token | Shortlist per six-row verification |
|---|---:|---:|
| Hyper-connection mixing, including layer 1 PLE in verification | 3.405 | 5.861 |
| 36 gated delta network layers | 6.042 | 6.089 |
| 12 sparse attention layers | 2.360 | 3.152 |
| Router and ID publication | 0.822 | 0.963 |
| Shared expert interval | 4.177 | 3.997 |
| Remaining wait for routed output | 2.840 | 14.874 |
| Combine and write | 0.435 | 0.275 |
| Head and greedy selection | outside token graph | 1.590 |
| Gaps, including plain layer 1 PLE | 0.742 | 0.132 |
| **Measured span** | **20.824** | **36.933** |

Additional markers around the layer 1 PLE block measured 0.138 ms per plain token and 0.303 ms per six-row window, including history updates and the verifier's row staging. These are GPU costs. The small visible SSD wait during verification reflects overlapping the reads with layer 0. The shortlist six-row run recorded 9,800 SSD reads across prompt and decode, p50 427 µs, p99 1,121 µs.

[Expert counters](decode-experts.csv) come from separate full-vocabulary runs using `STRATA_EXL3_TIME=1 STRATA_EXL3_PROF=1`. Plain decode averaged 447.2 cache hits per 480 routes and 48.7 MiB uploaded per output. Six-row verification averaged 1,369.7 hits per 1,568.5 distinct layer/expert pairs across 2,880 routes. It uploaded 295.0 MiB per round, about 61.1 MiB per output. The measured upload span averaged 13.38 ms/round, including 12.34 ms overlapping the hit pass. The FFN span of 17.28 ms includes waiting for staging. Upload, synchronization and FFN spans overlap. The host route plan alone averaged 0.075 ms/round.

## English and code proposals

The [generator](../../../tools/dflash2_vocab.py) builds [92,424 sorted token IDs](../../../data/dflash2_vocab_en_code.bin) from the target tokenizer, the shipped English/code seed, an English dictionary and rules for code identifiers, whitespace, punctuation, technical symbols and text/tool/FIM markers. This heuristic on token pieces cannot perfectly separate languages. The selector reads original Qwen IDs. Only the HIP drafter's Q8_0 projection and top-16 search use the subset. The target can still emit any of its 248,320 tokens. The original files and shared weights are unchanged. Text outside the shortlist can lower draft acceptance.

| Six-row measurement | Full | Shortlist |
|---|---:|---:|
| GPU vocabulary projection per draft call | 1.182 ms | 0.475 ms |
| GPU draft graph per call | 3.569 ms | 2.856 ms |
| Free generation, tokens/s | 118.14 | 120.71 |
| Forced coding replay, tokens/s | 118.59 | 121.91 |
| Drafter allocation reported by the engine | 586 MiB | 582 MiB |

The two free runs each accepted 202 of 265 drafts, with different continuations. The two replay runs accepted 207 of 265, with 2 and 0 argmax differences respectively. This is a speed check. Quality and long-context performance remain untested. The HIP subset test matched all selected scores byte for byte against the full matrix and checked top-16 ID mapping for one through seven columns. The real DFlash2 parity test, K2.5 unpacking, device window and Python filter tests passed. CUDA and SYCL were not built.

## VRAM measured during generation

The CLI's automatic sizing starts with a 700 MiB reserve before later allocations. The EXL3 auto path clamps the requested reserve to at least 512 MiB. It does not guarantee the same amount remains after graph capture. HIP reported 16,304 MiB total. Each extra starting slot per layer costs 74,649,600 bytes across the 48 layers. Adaptive balancing then redistributes those slots.

| Mode | Initial slots per layer | Total slots | Free during decode |
|---|---:|---:|---:|
| Plain auto | 121 | 5,808 | 508 MiB |
| Plain fixed | 125 | 6,000 | 224 MiB |
| Six-row shortlist auto | 113 | 5,424 | 390 MiB |
| Six-row shortlist fixed | 116 | 5,568 | 176 MiB |

The timing build queried HIP every 32 plain positions and every eight verification rounds. The six-row runs reported 396 and 182 MiB immediately before capture. Free memory can vary with other applications and context size. Fixed counts bypass automatic sizing. The 116-slot replay reached 120.13 tokens/s versus 121.91 with 113 and reduced uploads from 19,050 to 18,505 including startup. CPU compilation overlapped part of this experiment. In separate free runs, 116 slots reached 124.33 tokens/s in 52 rounds and auto reached 120.71 in 53. Plain fixed measured 49.08 versus 48.98 on auto. Automatic sizing remains the launcher default.

```bash
run=./examples/qwen38-pruned-pinned.sh
SPEC=6 "$run"
SPEC=6 DF2_SHORTLIST=0 "$run"
SPEC=6 EXPERT_CACHE=116 "$run"
SPEC=0 EXPERT_CACHE=125 "$run"
```

For the engine directly, set `STRATA_DF2_VOCAB` to the binary ID file. With no setting the engine uses the full vocabulary. To rebuild the list run `python tools/dflash2_vocab.py /path/to/tokenizer.json --dictionary /usr/share/dict/words --out /tmp/draft.bin`. The dictionary used here had SHA-256 `ce374089bf2b4d475aaceae5c59561e2ce22c7375f1be891d02e1d7e2ada9418`.
