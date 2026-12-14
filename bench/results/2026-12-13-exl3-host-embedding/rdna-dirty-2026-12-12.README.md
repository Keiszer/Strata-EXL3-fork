# RDNA dirty patch (2026-12-12) — saved, not applied

`rdna-dirty-2026-12-12.patch` is `git diff` from
`/run/media/system/BigDrive/Strata/Strata-EXL3-RDNA` (HEAD
`ff0f5687335892471d05d2af8153001abaac737e`), saved 2026-12-13 during state
consolidation. It is **not applied** to this worktree.

Two pieces in it are unique to RDNA and not in embhost/clean at `60a9eb3`:

1. `src/kernels/cuda/exl3_experts.cu` ctor fix sizing `impl_->ram_pinned`
   beside `ram`, plus the band-8 regression test in
   `src/kernels/exl3_qwen_band8_test.cpp` (construct stream with RAM cache,
   `warmup_fill` as first caller). Whether clean's later `ram_pinned.assign`
   sites make the ctor fix redundant is unverified.
2. `STRATA_EXL3_TIME` stream-event split in `run_single_impl`
   (`gpu_ffn` / `gpu_dma` / `sync_wakeup` in the periodic log line).

The remaining hunks (pruned geometry in `exl3_pack.{hpp,cpp}` and its
`generate.cpp` call site) were subsumed by clean → embhost. See
`research/2026-12-13-state-consolidation.md` Finding 2.
