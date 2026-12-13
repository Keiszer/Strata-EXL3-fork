"""Pack Qwen3.8 Flash Next BF16 projections for STRATA_EXL3_DENSE_Q8_FILE.

Each U8 row consists of little-endian ggml Q8_0 blocks in Strata's tiled
V-head order. Routed experts, routers, input embeddings and PLE are excluded.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "strata.qwen38.q8_0.tiled_v1."


def projections():
    yield "lm_head", (248320, 2560)
    for layer in range(48):
        root = f"model.language_model.layers.{layer}."
        for name in ("gate", "up", "down"):
            yield root + f"mlp.shared_expert.{name}_proj", (2560, 640) if name == "down" else (640, 2560)
        if layer % 4 == 3:
            for name, shape in (("q", (12288, 2560)), ("k", (512, 2560)),
                                ("v", (512, 2560)), ("o", (2560, 6144))):
                yield root + f"self_attn.{name}_proj", shape
        else:
            yield root + "linear_attn.in_proj_qkv", (10240, 2560)
            yield root + "linear_attn.in_proj_z", (6144, 2560)
            yield root + "linear_attn.out_proj", (2560, 6144)


def tile_v(name, w):
    # Match v_src_head() in exl3_pack.cpp. Preserve the 4096 Q and K rows.
    if ".linear_attn." not in name:
        return w
    transpose = name.endswith(".out_proj")
    x = w.T if transpose else w
    v = x[-6144:].reshape(16, 3, 128, -1).transpose(0, 1).reshape(6144, -1)
    tiled = torch.cat((x[:-6144], v)) if x.size(0) > 6144 else v
    return tiled.T.contiguous() if transpose else tiled


def pack(w):
    rows, cols = w.shape
    result = torch.empty((rows, cols // 32 * 34), dtype=torch.uint8)
    for src, dst in zip(w.split(1024), result.split(1024)):
        x = src.float().reshape(-1, 32)
        peak = x.abs().amax(1, keepdim=True)
        d = peak / 127
        h = d.half()
        if not torch.isfinite(h).all():
            raise ValueError("non-finite or out-of-range Q8_0 scale")
        # ggml quantize_row_q8_0_ref uses the unrounded reciprocal and
        # roundf (ties away from zero), then stores the scale in FP16.
        y = x * torch.where(h == 0, 0., d.reciprocal())  # Tiny scales round to zero.
        a = y.abs()
        i = a.floor()
        q = (i + (a - i >= 0.5)).copysign_(y).to(torch.int8)
        blocks = dst.view(-1, 34)
        blocks[:, :2] = h.view(torch.uint8)
        blocks[:, 2:] = q.view(torch.uint8)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if sys.byteorder != "little" or args.output.exists():
        parser.error("Use a little-endian host and a new output path")
    torch.set_num_threads(6)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for name, shape in projections():
        key = name + ".weight"
        with safe_open(args.checkpoint / index[key], framework="pt") as f:
            w = f.get_tensor(key)
            if w.dtype != torch.bfloat16 or tuple(w.shape) != shape:
                raise ValueError(f"{key}: expected BF16 {shape}, got {w.dtype} {tuple(w.shape)}")
            tensors[PREFIX + name] = pack(tile_v(name, w))
        if len(tensors) % 50 == 0:
            print(len(tensors), "matrices packed", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "dense.safetensors"
        save_file(tensors, path, metadata={"source": args.checkpoint.name})
        os.link(path, args.output)
    print(args.output, len(tensors), "matrices", args.output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
