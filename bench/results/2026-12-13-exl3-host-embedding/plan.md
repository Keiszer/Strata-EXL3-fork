# Plan: keep the token embedding in host RAM instead of VRAM (EXL3)

Status: proposal, nothing implemented. Written 2026-12-13 against `HEAD ff0f568` of this working tree
(uncommitted EXL3 work included). Every number below names what it was measured on.

## Why

On the 2.5 bpw Coder-pruned EXL3 model the token embedding is a 248,320 x 2,560 BF16 table:
`248320 * 2560 * 2 = 1,184 MiB` of permanently VRAM-resident weight. It is read **once per token**
(one 5,120 B row) at the start of the graph and once per prompt row in prefill.

The same engine already knows how to keep this table in pinned host RAM and read a row over PCIe:
`NativeEmbed` (`include/strata/core/native_head.hpp:49`, plan v0.3 P6), used today only by the native
GGUF pack path. Its consumers are already written against it:

| consumer | file |
|---|---|
| the per-token embed (`embed_row`) | `src/core/layer.cpp:1259` |
| the spec verify window | `src/core/verify.cpp:1030` |
| the MTP drafter | `src/core/mtp.cpp:907` |
| the prompt path | `src/prefill/prefill.cpp:1612,2453` |

Measured proof that the whole configuration works with a host table: the MXFP4 Coder run on the same
RX 9070 (`~/Documents/GitHub/strata-mxfp4-rdna/strata-optimal-solo.log:8`) logs
`native pack: ... token embedding Q8_0 in mapped host memory (644 MiB, 0.3 s)` and decodes with
DFlash2 + `--spec 5` at 9.12 GiB of expert cache.

Measured cost of the VRAM table on this machine (`bench/results/2026-12-12-qwen38-pruned-rx9070/verification/fp16/control.log`):

```
EXL3 expert cache auto: 9.16 GiB free -> 121 slots/layer      (1.50 MiB per slot, 72 MiB per slot/layer)
```

1,184 MiB / 1.50 MiB = **808 slots = 16.8 slots/layer** (121 -> 138 plain, 113 -> 130 with DFlash2).
`CONTINUE.md` measured decode as expert-miss bound (callback 8.7-14.8 ms/output, 12,288 lookups/token),
so a 14 % larger cache is expected to be worth more than the row read costs.

## What is blocked today, and why

1. `NativeEmbed::load` runs only inside the native-pack branch:
   `src/program/generate.cpp:3991` (`native_pack = expert_layout().native`) and `:4231`.
   With `--exl3` it never runs; `--embd-gguf` is parsed (`:2906`) and ignored.
2. `NativeEmbed::load` reads **GGUF only** (`src/core/native_head.cpp:142-225`); the EXL3 checkpoint is
   safetensors. `tools/embd_bf16_pack.py` bridges that by writing a one-tensor GGUF (1.2 GB on disk).
3. The EXL3 role loader has no skip list - `Exl3Pack::build(wt, err, stream, layer_lo, layer_hi)`
   (`include/strata/artifact/exl3_pack.hpp:50`), called at `generate.cpp:4369`, `:4849`, `:10912` -
   so `token_embd.weight` (a `kGlobal` role, `src/artifact/exl3_pack.cpp:133`) is always uploaded.
4. `Dflash2Drafter::bind` requires the canonical VRAM table and reads it with a GPU gather:
   `src/core/dflash2.cpp:518-530` (`wt.find("token_embd.weight")`, `we->data` -> `embd_`) and
   `:686` (`exl3_embed_gather_rows(embd_, N_, ...)`). A host table breaks this bind as written.

## Design

Reuse the existing pipeline; add no second streaming mechanism. Three small pieces and one policy.

### 1. Load the table into pinned host RAM straight from the checkpoint

New `NativeEmbed::load_safetensors(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err)`
in `src/core/native_head.cpp`, next to `load()`:

- resolve `model.language_model.embed_tokens.weight` across the shards with the existing
  `SafetensorsFile` (`include/strata/artifact/safetensors.hpp:214`, `data(const StTensor&)` at `:279`),
  the same lookup `Exl3Pack` already does;
- verify `shape == {n_embd, n_vocab}`, `DType == BF16`, `n_embd % 256 == 0`;
- `cudaHostAlloc(Mapped | Portable)` the table, `memcpy` the rows out of the mapping, take the device
  alias with `cudaHostGetDevicePointer` - exactly the sequence `load()` already uses (`:168-219`),
  including its VRAM fallback when pinning or the alias is refused (WSL2 / HIP without a mapped alias);
- store `type_ = 30 (BF16)`, `row_ = n_embd * 2`.

Why not just reuse `--embd-gguf`: it works (the pack path proves it), but it costs a second 1.2 GB
artifact that can go stale against the checkpoint. Keep `--embd-gguf` as the override for tables that
are Q8_0 or in a GGUF, and for the native pack path, unchanged.

Also add the two accessors the drafter needs: `const void* device() const { return dev_; }` and
`size_t row_bytes() const { return row_; }` (`include/strata/core/native_head.hpp`).

### 2. Stop uploading the canonical table

- Give `Exl3Pack::build` an opt-in skip set: `build(WeightTable&, std::string&, void* stream, int lo, int hi,
  const std::set<std::string>* skip = nullptr)`, checked in the role loop before the upload.
- Thread it through all three call sites (`generate.cpp:4369`, `:4849`, `:10912`), so stages and the
  prefill pipe never hold a second copy. Honour `--keep-canonical` as today (that flag keeps both).
- Set `strata::core::set_native_embed(&native_embed)` before the weight build, so `embed_row` and the
  prompt path pick the host table (they already branch on `native_embed()`).

### 3. Teach DFlash2 the host table

`src/core/dflash2.cpp:518-530`: when `wt.find("token_embd.weight")` is absent and `native_embed()` is
set **with `type() == 30` (BF16)**, bind with `embd_ = (const uint16_t*) ne->device()`,
`embd_bf16_ = true`, `embd_vocab_ = n_vocab`. The BF16 host table is contiguous with `row_ = n_embd * 2`,
which is the layout `exl3_embed_gather_rows` (`include/strata/kernels/exl3.hpp:469`) already assumes, so
the gather at `dflash2.cpp:686` needs **no kernel change** - it reads the mapped alias over PCIe, `kRows`
(7) rows per draft block. Keep the `STRATA_DF2_VOCAB` shortlist logic untouched.

A non-BF16 host table (a Q8_0 `--embd-gguf`, or the VRAM fallback) must **not** bind: leave the drafter
unbound with the printed reason rather than feed `exl3_embed_gather_rows` rows of the wrong width.
Extending the drafter to Q8_0 would mean calling `iq_embed_rows` instead - a follow-up, not needed for
the BF16 checkpoint this plan targets.

If the bind still fails for any reason, keep today's behaviour: no drafter (logged), engine runs.

### 4. Routing policy

`STRATA_EXL3_EMB=auto|host|vram`, default `auto`, mirrored by `--embd-host` / `--embd-vram`:

- `host`: load into host RAM; hard error only if the table cannot be loaded at all.
- `vram`: today's path - byte-identical to the current build.
- `auto` (the proposed default **only after** the A/B below): host when
  `n_vocab * n_embd * 2 >= STRATA_EXL3_EMB_MIN_MIB` (default 128 MiB, i.e. >= 8 slots/layer) **and**
  pinning + device alias succeeded; otherwise VRAM, with the reason printed.

Report once, on stderr, in the style of the neighbouring lines:

```
strata generate: token embedding 1184 MiB in pinned host RAM (freed for the expert cache:
                 about 16 slots/layer); STRATA_EXL3_EMB=vram keeps it in VRAM
```

No sizing change is needed: the auto sizer measures free VRAM **after** the load
(`exl3_experts.cu:2130-2149`), so the freed bytes become slots by themselves. Add the host bytes to the
RAM telling (`resident EXL3 full arena: 17.81 GiB` + 1.16 GiB pinned table).

## Risks

| risk | handling |
|---|---|
| DFlash2 bind breaks with a host table (this checkout's version differs from the RDNA one) | item 3; A/B `SPEC=0` and `SPEC=6` separately; fallback = no drafter |
| Pinning or the mapped alias is refused (WSL2 budget, HIP without alias) | the existing fallback in `load()` already drops to VRAM and prints; keep it in `load_safetensors` |
| PCIe read in the captured token graph | already exercised by the native pack path (`generate.cpp:11837` handles `native_embed() != nullptr`); verify the capture in the A/B log |
| Multi-GPU / `--peer-device` | out of scope for the first cut: one mapped allocation has one alias per device; do the single-GPU case first, then extend or refuse `auto` when `stages.size() > 1` |
| Tokens change | none expected (same bytes, same kernels, different pointer), but the gate below proves it |
| MORE pinned RAM (1.16 GiB on top of the 17.81 GiB arena) | it is pinned, mapped, and read-only; `STRATA_PIN_GUARD` / `STRATA_PIN_RESERVE_GIB` keep applying to the arena. Allocate the table **after** the arena, so a short pin budget fails at the table with a readable message |

## Correctness gates

1. **Row parity (new, CPU-observable)**: a test in the shape of `src/kernels/native_expert_parity.cpp`
   (#290 already compares `iq_embed_rows` on a BF16 table for random ids): for 256 random ids, the
   host-table gather must equal the canonical `embed_row` gather bit for bit.
2. **Run determinism**: `SPEC=0` greedy, fixed 37-token prompt, 256 tokens - the emitted id list must be
   identical to the VRAM baseline (that is the check `bench/results/.../verification` already uses).
3. **Spec**: with `--spec 6` the ids will differ from baseline only in accepted drafts; compare accepted
   drafts/token and route hashes, not raw ids.
4. **Startup lines**: slots/layer must rise by ~16, `expert cache auto` must show the freed bytes, and the
   log must show the host-table line, on both `SPEC=0` and `SPEC=6`.
5. **Regression**: `python tools/test_setup_*.py` untouched paths still pass; HIP tests extended in
   `tests/hip/prefill_native_batch.cpp` for the host table.

## Measurement protocol (accept or revert)

Serialized with `flock ~/strata-bench.lock`, fresh process per run, 5 runs each arm, medians reported
(the slow/fast regime in `CONTINUE.md` means single runs are not evidence):

| arm | config |
|---|---|
| A | `STRATA_EXL3_EMB=vram`, `--expert-cache auto`, `--prefill 256`, DFlash2 on |
| B | `STRATA_EXL3_EMB=host`, everything else identical |

Report, per arm: decode tokens/s, slots/layer, VRAM free, decode expert cache hit rate, callback ms/output,
and (spec arm) accepted drafts per token. Accept if B is not slower on plain decode and strictly better on
hit rate; flip `auto`'s default in a **separate** change with those numbers in the subject.

## Order of work

| # | change | files | size |
|---|---|---|---|
| 1 | `NativeEmbed::load_safetensors` + accessors | `src/core/native_head.cpp`, `include/strata/core/native_head.hpp` | ~60 lines |
| 2 | skip set in the role build + 3 call sites | `src/artifact/exl3_pack.cpp`, `include/strata/artifact/exl3_pack.hpp`, `src/program/generate.cpp` | ~40 lines |
| 3 | load the table for `--exl3` behind `STRATA_EXL3_EMB`, print the decision | `src/program/generate.cpp` | ~30 lines |
| 4 | DFlash2 host bind | `src/core/dflash2.cpp` | ~20 lines |
| 5 | row-parity test + HIP test extension | `src/kernels/*`, `tests/hip/` | ~120 lines |
| 6 | A/B, then (separately) the `auto` default | evidence only | - |

Steps 1-4 keep the default path byte-identical: with `STRATA_EXL3_EMB` unset nothing new runs, which is
the rule in `AGENTS.md`. Steps 1-3 are one change ("load the EXL3 embedding into host RAM, opt-in"),
step 4 is its own ("DFlash2 binds a host-resident embedding"), step 6 its own ("default `auto`").

## Out of scope

- Quantizing the table further (Q8_0 would halve the host read to 2.7 KiB/token; no VRAM difference once
  it is in RAM).
- The PLE n-gram table: already streamed from SSD, never in VRAM (`--ple-io direct`).
- The output head (`lm_head`), which is read for every token and belongs in VRAM.
