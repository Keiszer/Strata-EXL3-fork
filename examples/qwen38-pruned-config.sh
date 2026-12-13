#!/usr/bin/env bash
# The pinned RX 9070 Coder preset (examples/qwen38-pruned-serve.sh) with a persistent, hand-editable
# JSON run config, so extra engine flags and engine environment live in a file instead of a one-off
# wrapper. Nothing about the preset changes: the config is generated FROM
# examples/qwen38-pruned-pinned.sh, which stays the single source of truth.
#
# Usage:
#   ./examples/qwen38-pruned-config.sh                 # generate the config once if absent, then serve
#   STRATA_REGEN=1 ./examples/qwen38-pruned-config.sh  # regenerate it from the preset (keeps your extras below)
#   STRATA_EXTRA_ARGS="--max-context 16384 --kv q8_0" STRATA_REGEN=1 ./examples/qwen38-pruned-config.sh
#   STRATA_CONFIG=~/my-coder.json ./examples/qwen38-pruned-config.sh
#   ./examples/qwen38-pruned-config.sh --port 8090      # server flags pass through
#
# Preset knobs still apply, at generation time: SPEC, TOKENS, MAX_NEW, EXPERT_CACHE, EXPERT_PROFILE,
# DF2_FORMAT, DRAFT_CONF, FAST_DECODE, DF2_SHORTLIST, TUNE_IO, STRATA_MODELS, STRATA_EXL3_ENGINE,
# STRATA_EXL3_DENSE, STRATA_EXL3_DENSE_Q8_FILE.
#
# Once generated, edit the JSON directly:
#   "args":          the engine command line, last occurrence of a flag wins
#   "env":           engine environment (STRATA_* settings the preset exports)
#   "lib_dirs":      prepended to LD_LIBRARY_PATH (the split ROCm SDK)
#   "log":           where the engine's stderr goes (default: <repo>/logs/engine.log;
#                    serve discards it when the key is absent). STRATA_ENGINE_LOG=path overrides it,
#                    STRATA_ENGINE_LOG=none omits the key.
#   "parallel": 4    add it for multi-slot decoding (the preset is one slot)
# The web page's Settings view (GET/POST /config) edits the few documented keys in the same file.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cfg="${STRATA_CONFIG:-$root/qwen38-pruned.json}"
pack="${STRATA_TOKENIZER_PACK:-$root/data/qwen38-coder-tokenizer}"
python="${STRATA_PYTHON:-$root/.venv/bin/python}"
[[ -x "$python" ]] || python=python3

# --generate-only / --config-only writes the JSON and exits (no model, no VRAM).
# --config PATH is this launcher's config, not the server's (the launcher passes it along).
generate_only=0
server_args=()
while (( $# )); do
    case "$1" in
        --generate-only|--config-only) generate_only=1; shift ;;
        --config)
            [[ $# -ge 2 ]] || { echo "[config] --config needs a path" >&2; exit 2; }
            cfg="$2"; shift 2 ;;
        --config=*) cfg="${1#*=}"; shift ;;
        *) server_args+=("$1"); shift ;;
    esac
done
case "$cfg" in /*) ;; *) cfg="$PWD/$cfg" ;; esac

if [[ ! -f "$cfg" || "${STRATA_REGEN:-0}" != 0 ]]; then
    ROOT="$root" CFG="$cfg" PACK="$pack" "$python" - <<'PY'
import json, os, shlex, shutil, subprocess, sys, tempfile
from pathlib import Path

root, cfg_path, pack = Path(os.environ["ROOT"]), Path(os.environ["CFG"]), Path(os.environ["PACK"])
pinned = root / "examples/qwen38-pruned-pinned.sh"
engine = Path(os.environ.get("STRATA_EXL3_ENGINE") or root / "build-hip" / "strata").expanduser().resolve()

work = Path(tempfile.mkdtemp(prefix="strata-preset-", dir=str(root / "build-hip")))
dump, preset = work / "dump-preset", work / "preset.json"
dump.write_text("#!/usr/bin/env python3\nimport json, os, sys\n"
                "json.dump({'args': sys.argv[1:], 'env': dict(os.environ)}, open(os.environ['DUMP_OUT'], 'w'))\n")
dump.chmod(0o755)
# A clean environment, so the config carries only what the preset itself exports.
child = {"HOME": os.environ.get("HOME", ""), "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
         "DUMP_OUT": str(preset), "STRATA_EXL3_ENGINE": str(dump)}
# The serve wrapper's own defaults, so this preset matches ./examples/qwen38-pruned-serve.sh.
serve_defaults = {"SPEC": "6", "DF2_FORMAT": "mxfp4", "DRAFT_CONF": "0.50", "STRATA_EXL3_TOKEN_DEVICE": "0"}
child.update({k: (os.environ.get(k) or v) for k, v in serve_defaults.items()})
for knob in ("TOKENS", "MAX_NEW", "EXPERT_CACHE", "EXPERT_PROFILE", "FAST_DECODE", "DF2_SHORTLIST",
             "TUNE_IO", "STRATA_MODELS", "STRATA_EXL3_DENSE", "STRATA_EXL3_DENSE_Q8_FILE"):
    if knob in os.environ:
        child[knob] = os.environ[knob]
subprocess.run(["bash", str(pinned)], env=child, check=True)
preset_json = json.loads(preset.read_text())
shutil.rmtree(work, ignore_errors=True)
args = list(preset_json["args"])

# The server, not the bench harness, drives the prompt and counts the tokens.
for flag in ("--tokens", "--max-new"):
    i = args.index(flag)
    del args[i:i + 2]
args.remove("--stats")
args += ["--prefill", "256"]                     # the chunk size the pinned serve wrapper used
extra = shlex.split(os.environ.get("STRATA_EXTRA_ARGS", ""))
args += extra

# The preset's own environment (the split ROCm SDK's LD_LIBRARY_PATH is a config key, not an env value).
skip = {"STRATA_EXL3_ENGINE", "LD_LIBRARY_PATH", "PWD", "OLDPWD", "SHLVL", "_", "HOME", "PATH", "DUMP_OUT"}
env = {k: v for k, v in preset_json["env"].items()
       if k not in skip and not k.startswith(("LC_", "LANG"))}

lib_dirs = []
cache = engine.parent / "CMakeCache.txt"
if cache.is_file():
    sdk = ""
    for line in cache.read_text(errors="replace").splitlines():
        if line.startswith("CMAKE_HIP_COMPILER_ROCM_ROOT:"):
            sdk = line.split("=", 1)[1].strip()
    if sdk.endswith("/_rocm_sdk_devel"):         # the split ROCm pip SDK the pinned launcher expects
        prefix = sdk.rsplit("/", 1)[0]
        lib_dirs += [f"{prefix}/_rocm_sdk_libraries_gfx120X_all/lib", f"{prefix}/_rocm_sdk_core/lib", f"{sdk}/lib"]
for d in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
    if d and d not in lib_dirs:
        lib_dirs.append(d)

# The pack tokenizer the server reads: vocab.json, merges, token types and the chat template. Built once.
tokdir = pack / "tokenizer"
if not (tokdir / "vocab.json").is_file():
    model = args[args.index("--exl3") + 1]
    print(f"[config] building the pack tokenizer from {model}", flush=True)
    subprocess.run([sys.executable, str(root / "tools" / "exl3" / "tokenizer_to_pack.py"),
                    "--hf", model, "--out", str(pack)], check=True)
    template = tokdir / "chat_template.jinja"
    # Plain Jinja lacks the HF token-label markers. Keep the block and its whitespace.
    template.write_text(template.read_text().replace("{%- generation %}", "{%- if true %}")
                        .replace("{%- endgeneration %}", "{%- endif %}"))

cfg = {"exe": str(engine), "cwd": str(root), "backend": "hip", "gpu": 0,
       "model_name": "qwen38-flash-next-coder", "tokenizer": str(tokdir),
       "args": args, "env": env}
if lib_dirs:
    cfg["lib_dirs"] = lib_dirs
# The engine's stderr is discarded unless the config names a file (serve/server.py:809), and that same
# file is what the server narrates the load from. STRATA_ENGINE_LOG=none opts out.
log_env = os.environ.get("STRATA_ENGINE_LOG", "").strip()
if log_env.lower() not in ("0", "off", "none"):
    log_path = Path(log_env or str(root / "logs" / "engine.log")).expanduser()
    log_path = log_path if log_path.is_absolute() else root / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cfg["log"] = str(log_path)

cfg_path.parent.mkdir(parents=True, exist_ok=True)
tmp = cfg_path.with_suffix(cfg_path.suffix + ".tmp")
tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, cfg_path)

print(f"[config] wrote {cfg_path}")
print(f"[config] engine: {cfg['exe']}")
print(f"[config] engine log: {cfg.get('log', '(none: the engine stderr is discarded)')}")
print(f"[config] engine args: {' '.join(args)}")
if extra:
    print(f"[config] appended from STRATA_EXTRA_ARGS: {' '.join(extra)} (a repeated flag wins)")
PY
else
    echo "[config] using $cfg (STRATA_REGEN=1 regenerates it from the pinned preset)"
fi

if (( generate_only )); then
    [[ -s "$cfg" ]] || { echo "[config] $cfg was not written" >&2; exit 1; }
    echo "[config] done: $cfg ($(wc -c <"$cfg") bytes); the server was not started"
    exit 0
fi

exec "$python" -m serve.server --engine strata --config "$cfg" \
    --host "${HOST:-0.0.0.0}" --port "${PORT:-8085}" ${server_args[@]+"${server_args[@]}"}
