#!/usr/bin/env bash
# HumanEval+ (EvalPlus) against a running Strata server.
#
#   ./run.sh [outdir] [model]
#
# Setup once (outside the repo, so nothing is added to it):
#   python3 -m venv /tmp/evalplus-venv && /tmp/evalplus-venv/bin/pip install evalplus
#
# Then apply the two harness patches (both inside the venv, nothing in this repo):
#   1. provider/openai.py: a reply whose whole budget went to thinking comes back with
#      content=None; evalplus crashes on it (sanitize.code_extract -> text.split).  Treat it as an
#      empty completion, i.e. a failed problem, not a harness error.
#   2. provider/base.py: max_new_tokens 768 -> 2560, so thinking has room to finish and code follows.
#      With 768, HumanEval/2 deterministically came back as content=None (two runs).
#
# Measured on this machine, 2026-12-13 (12 MiB free VRAM, ~41 tok/s, thinking on): 6 problems in
# 58 s after the patches, all non-empty; before them the same six crashed on problem 2.
#
# What it does: 164 problems, one greedy sample each, through the OpenAI chat endpoint
# (/v1/chat/completions — this server has no /v1/completions), then grades them with
# EvalPlus's extended test suites (HumanEval+ is ~80x the original tests).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${1:-$here/results}"
model="${2:-qwen38-flash-next-coder}"
url="${STRATA_URL:-http://127.0.0.1:8085/v1}"
py="${EVALPLUS_PYTHON:-/tmp/evalplus-venv/bin/python}"
[[ -x "$py" ]] || { echo "missing $py — see the setup line at the top of this script" >&2; exit 2; }
mkdir -p "$out"

# fail early, and cheaply, if the server is not the one we think it is
curl -fsS --max-time 5 "${url%/v1}/v1/models" | grep -q "\"$model\"" || {
    echo "the server at $url does not list $model" >&2; exit 2; }

echo "== codegen: $model, greedy, 164 problems -> $out"
time OPENAI_API_KEY="${OPENAI_API_KEY:-none}" "$py" -m evalplus.codegen "$model" humaneval \
    --backend openai --base_url "$url" --greedy --root "$out"

# the SANITIZED samples; *.raw.jsonl holds the untrimmed reply (```python fence and all), and the
# evaluator runs a solution verbatim, so grading the raw file yields pass@1 0.000 on everything.
samples="$(ls "$out"/humaneval/*.jsonl | grep -v '\.raw\.jsonl$' | head -1)"
echo "== evaluate (HumanEval+): $samples"
time "$py" -m evalplus.evaluate humaneval --samples "$samples" --test_details | tee "$out/evaluate.log"
