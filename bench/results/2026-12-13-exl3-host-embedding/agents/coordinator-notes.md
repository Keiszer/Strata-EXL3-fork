# Coordinator notes for the implementer wave

Verified by the coordinator in the copy while the researchers ran. Treat as binding constraints.

## Layout (matters for the new safetensors loader)

- HF stores `model.language_model.embed_tokens.weight` as `[vocab, n_embd]` = `[248320, 2560]`, row-major,
  BF16. `Xf::Swap` in `src/artifact/exl3_pack.cpp:302` only swaps the *shape* to the engine's convention
  (`ne0 = sh[1] = n_embd` contiguous, `ne1 = sh[0] = vocab`); **the bytes are not swapped or reordered**.
- `NativeEmbed::load()` (GGUF) validates `t->shape[0] == n_embd && t->shape[1] == n_vocab`
  (`src/core/native_head.cpp:152`) because ggml stores `[ne0, ne1]`. A safetensors/HF source must instead
  validate `shape == {n_vocab, n_embd}` and needs **no** other transform: the memory image is the same
  (row = `n_embd` contiguous BF16), so `row_ = n_embd * 2` and `iq_embed_rows`/`iq_dequant_f32` read it
  correctly with type 30 (BF16).
- `StTensor` (`include/strata/artifact/safetensors.hpp:34`) gives `name`, `dtype` (`"BF16"`), `shape`,
  `begin`/`end`; payload pointer via `data(const StTensor&)` (`:279`).

## Build

- The copy's build folder was deleted and reconfigured from scratch, because the copied
  `CMakeCache.txt` was bound to the original tree (`CMAKE_HOME_DIRECTORY`). Reconciled with the
  strata-mxfp4-rdna venv SDK, `-G Ninja`, gfx1201, Release (`/tmp/embhost-configure.sh`).
- Build **only** through `/tmp/embhost-build.sh [target]` — it takes a `flock` on the copy's
  `.build.lock`, so parallel agents never run two ninjas. Never call `ninja` directly.
- `HIP_PLATFORM=amd` and the venv's `PATH` are set inside that script; a bare `ninja` fails.

## Hard rules

- Only `/run/media/system/BigDrive/Strata/Strata-EXL3-embhost`. Never read-modify-write anything under
  `.../Strata-EXL3-clean` (the user's original tree).
- Default behaviour must stay byte-identical: with `STRATA_EXL3_EMB` unset (or `=vram`) not one byte of
  today's path changes, per `AGENTS.md`.
- No GPU runs and no model launches from any agent. `--expert-cache`, `qwen38-pruned.json` and
  `~/strata-bench.lock` belong to the user.
