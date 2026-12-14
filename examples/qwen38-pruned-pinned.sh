#!/usr/bin/env bash
# Single RX 9070, Linux HIP. Usage: [SPEC=0|4|6] [TOKENS=comma-separated-ids] ./examples/qwen38-pruned-pinned.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
models="${STRATA_MODELS:-$root/../models}"
model="$models/qwen38-flash-next-coder-pruned-exl3-2.5bpw"
ple="$models/coder-pruned-mxfp4/Qwen3.8-Flash-Next-Coder-pruned-MXFP4-00003-of-00006.gguf"
# Prefer the direct BF16 conversion when installed. An explicitly empty
# STRATA_EXL3_DENSE_Q8_FILE restores the original EXL3 -> Q8_0 loader.
direct="$models/qwen38-flash-next-coder-pruned-dense-q8_0.safetensors"
if [[ ${STRATA_EXL3_DENSE:-q8_0} == q8_0 && -f "$direct" ]]; then
    export STRATA_EXL3_DENSE_Q8_FILE="${STRATA_EXL3_DENSE_Q8_FILE-$direct}"
fi
engine="${STRATA_EXL3_ENGINE:-$root/build-hip/strata}"
profile="${EXPERT_PROFILE:-$root/data/expert-profile-coder.bin}"
# The local build uses the split ROCm Python SDK. A system ROCm install needs no override.
cache="$(dirname "$engine")/CMakeCache.txt"
if [[ -f "$cache" ]]; then
    sdk=$(sed -n 's/^CMAKE_HIP_COMPILER_ROCM_ROOT:[^=]*=//p' "$cache")
    if [[ "$sdk" == */_rocm_sdk_devel ]]; then
        export LD_LIBRARY_PATH="${sdk%/*}/_rocm_sdk_libraries_gfx120X_all/lib:${sdk%/*}/_rocm_sdk_core/lib:$sdk/lib:${LD_LIBRARY_PATH:-}"
    fi
fi
# Default prompt asks for a Python LRU cache with tests, with thinking disabled.
tokens="${TOKENS:-248045,846,198,7734,264,12654,436,34810,6297,1608,264,10675,321,264,90651,10278,1103,13,28763,615,11,2113,11,75555,11,321,6813,13,248046,198,248045,74455,198,248068,271,248069,271}"
export STRATA_EXL3_RESIDENT=all STRATA_EXL3_PINNED_ARENA=1 STRATA_EXL3_RESIDENT_DIRECT_DMA=1
# This checkpoint has uniform native K2.5 experts. Set to 0 for the baseline.
export STRATA_EXL3_K25_UNPACK="${STRATA_EXL3_K25_UNPACK:-1}"
export HSA_USERPTR_FOR_PAGED_MEM=0 GPU_PINNED_MIN_XFER_SIZE=1048576
draft=()
spec=${SPEC:-0}
decode=()
# FAST_DECODE=0 restores the previous launcher settings. The native plain
# kernels can change rounding. Speculative decode already selects them.
if [[ "${FAST_DECODE:-1}" == 1 ]]; then
    export STRATA_EXL3_BALANCE="${STRATA_EXL3_BALANCE:-1}"
    if [[ "$spec" == 0 ]]; then
        export STRATA_EXL3_TOKEN_DEVICE="${STRATA_EXL3_TOKEN_DEVICE:-1}"
        decode=(--gr-native-mmvf --native-gdn --native-rope --native-bf16 --native-bf16-extra
                --native-moe-combine --native-router --native-qsa --native-qsa-indexer --native-ple-postops)
    else
        export STRATA_EXL3_VERIFY_DEVICE="${STRATA_EXL3_VERIFY_DEVICE:-1}"
        # Limit proposals only. The target still verifies over every token.
        # DF2_SHORTLIST=0 restores full-head drafting for multilingual work.
        if [[ "${DF2_SHORTLIST:-1}" == 1 && "${STRATA_EXL3_DENSE:-q8_0}" == q8_0 ]]; then
            export STRATA_DF2_VOCAB="${STRATA_DF2_VOCAB-$root/data/dflash2_vocab_en_code.bin}"
            # Only the six-row English/code run was tuned. TUNE_IO=0 restores
            # the original fixed window and LRU with 32-row rebalancing.
            if [[ "$spec" == 6 && "${TUNE_IO:-1}" == 1 && -n "$STRATA_DF2_VOCAB" ]]; then
                export STRATA_EXL3_BALANCE_WINDOW="${STRATA_EXL3_BALANCE_WINDOW:-1}"
                export STRATA_DF2_CONFIDENCE_WINDOW="${STRATA_DF2_CONFIDENCE_WINDOW:-1}"
            fi
        fi
    fi
fi
if [[ "$spec" != 0 ]]; then
    case "${DF2_FORMAT:-exl3}" in
        exl3) drafter="$models/qwen38-dflash2-exl3-4.00bpw" ;;
        mxfp4) drafter="$models/qwen38-dflash2-mxfp4" ;;
        *) echo "DF2_FORMAT must be exl3 or mxfp4" >&2; exit 2 ;;
    esac
    draft=(--draft dflash2 --draft-model "$drafter" --spec "$spec")
    # DRAFT_CONF=0.5 selects cumulative prefix trimming instead of the 3/6 rule.
    if [[ -n "${DRAFT_CONF:-}" ]]; then draft+=(--draft-conf "$DRAFT_CONF"); fi
fi
# Extra engine flags from the caller, appended last so they win over the defaults above: an
# argument this launcher does not set (--adapt-*, --no-hit-poke, --vram-reserve-mib, …) is the only
# way to reach those options from here. With no arguments the command line is byte-identical.
# The PLE table may come from the FP8 safetensors instead of the BF16 GGUF shard: PLE_EXL3=<path>
# selects it (half the bytes per row: 160 vs 320). Unset keeps the GGUF above, byte-identically.
ple_args=(--ple-gguf "$ple")
[[ -n "${PLE_EXL3:-}" ]] && ple_args=(--ple-exl3 "$PLE_EXL3")
exec "$engine" --gpu 0 --exl3 "$model" "${ple_args[@]}" --ple-io direct --ple-row-cache 0 \
    --expert-profile "$profile" --expert-cache "${EXPERT_CACHE:-auto}" --expert-ram-cache 0 \
    --max-context 4096 --kv fp16 --tokens "$tokens" --max-new "${MAX_NEW:-256}" --stats "${draft[@]}" "${decode[@]}" "$@"
