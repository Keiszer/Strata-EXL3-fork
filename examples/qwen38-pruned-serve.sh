#!/usr/bin/env bash
# Local RX 9070 chat/API preset. Run from the clean checkout with its ROCm environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export SPEC=6 DF2_FORMAT="${DF2_FORMAT:-mxfp4}" DRAFT_CONF="${DRAFT_CONF:-0.50}"
export STRATA_EXL3_TOKEN_DEVICE="${STRATA_EXL3_TOKEN_DEVICE:-0}"
export STRATA_EXL3_DENSE_Q8_FILE="${STRATA_EXL3_DENSE_Q8_FILE:-${STRATA_MODELS:-$PWD/../models}/qwen38-flash-next-coder-pruned-dense-q8_0.safetensors}"
export PINNED_SERVER_ENGINE="${STRATA_EXL3_ENGINE:-$PWD/build-hip/strata}"
work=$(mktemp -d "$PWD/build-hip/pinned-server.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
# Reuse the pinned launcher's target, PLE, cache and drafter flags and environment.
export STRATA_EXL3_ENGINE="$work/configure"
cat >"$STRATA_EXL3_ENGINE" <<'PY'
#!/usr/bin/env python3
import json, os, subprocess, sys
from pathlib import Path

work = Path(__file__).resolve().parent
args = sys.argv[1:]
for flag in ("--tokens", "--max-new"):
    i = args.index(flag)
    del args[i:i+2]
args.remove("--stats")
args += ["--prefill", "256"]
model = args[args.index("--exl3")+1]
subprocess.run([sys.executable, "tools/exl3/tokenizer_to_pack.py", "--hf", model, "--out", str(work)], check=True)
# Plain Jinja lacks the HF token-label markers. Keep the block and whitespace.
template = work / "tokenizer/chat_template.jinja"
template.write_text(template.read_text().replace("{%- generation %}", "{%- if true %}")
                     .replace("{%- endgeneration %}", "{%- endif %}"))
config = dict(exe=os.environ["PINNED_SERVER_ENGINE"], cwd=os.getcwd(), backend="hip",
              gpu=0, log=str(work/"engine.log"), tokenizer=str(work/"tokenizer"), model_name="qwen38-flash-next-coder", args=args)
path = work / "server.json"
path.write_text(json.dumps(config))
os.execv(sys.executable, [sys.executable, "-m", "serve.server", "--engine", "strata",
                         "--config", str(path), "--host", "127.0.0.1", "--port", os.getenv("PORT", "8085")])
PY
chmod +x "$STRATA_EXL3_ENGINE"
bash examples/qwen38-pruned-pinned.sh
