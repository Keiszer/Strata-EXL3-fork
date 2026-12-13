#!/usr/bin/env python3
"""Pack Inco AI's Qwen3.8 DFlash2 BF16 snapshot for Strata's RDNA4 W4A8 backend."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

FORMAT = "strata_dflash2_mxfp4_v1"
MAG = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)


def projections():
    shapes = {"fc.weight": (2560, 12800)}
    for layer in range(5):
        prefix = f"layers.{layer}."
        for name, width in (("q", 4096), ("k", 1024), ("v", 1024)):
            shapes[prefix + f"self_attn.{name}_proj.weight"] = (width, 2560)
        shapes[prefix + "self_attn.o_proj.weight"] = (2560, 4096)
        for name in ("gate", "up"):
            shapes[prefix + f"mlp.{name}_proj.weight"] = (7680, 2560)
        shapes[prefix + "mlp.down_proj.weight"] = (2560, 7680)
    return shapes


def encode(blocks):
    """Minimize squared error over three nearby power-of-two scales per K32."""
    peak = np.abs(blocks).max(axis=-1, keepdims=True)
    if not np.isfinite(peak).all() or peak.max() > 384:
        raise ValueError("nonfinite or out-of-range BF16 projection")
    base = np.frexp(peak)[1].astype(np.int32) - 3
    best = np.full(peak.shape, np.inf, np.float32)
    codes = np.zeros(blocks.shape, np.uint8)
    scales = np.zeros(peak.shape, np.uint8)
    # [-8,6] makes every scaled E2M1 magnitude exactly representable in E4M3.
    for delta in (0, 1, -1):
        e = np.clip(base + delta, -8, 6)
        x = np.ldexp(np.abs(blocks), -e)
        # Round midpoint ties to even, saturating at 6.
        q = np.rint(np.minimum(x, 2) * 2).astype(np.uint8)
        q += x > 2.5
        q += x >= 3.5
        q += x > 5
        diff = np.abs(blocks) - np.ldexp(MAG[q], e)
        err = (diff * diff).sum(axis=-1, keepdims=True)
        use = err < best
        np.copyto(codes, q, where=use)
        np.copyto(scales, (e + 127).astype(np.uint8), where=use)
        np.minimum(best, err, out=best)
    codes |= (blocks < 0).astype(np.uint8) << 3
    return codes, scales[..., 0]


def pack(matrix):
    """Wave lane j holds column j%16 and K offsets 8*(j//16)+[0:8,16:24]."""
    n, k = matrix.shape
    if n % 16 or k % 32:
        raise ValueError("expected a multiple of 16 output and 32 input channels")
    weights = np.empty((n // 16, k // 32, 32, 8), np.uint8)
    exponents = np.empty((n // 16, k // 32, 16), np.uint8)
    for start in range(0, n, 256):
        rows = matrix[start:start + 256]
        q, e = encode(rows.reshape(len(rows), k // 32, 32))
        # [tile, col, block, K16, half-wave, nibble, byte]
        q = q.reshape(-1, 16, k // 32, 2, 2, 2, 4)
        w = q[..., 0, :] | (q[..., 1, :] << 4)
        dst = slice(start // 16, (start + len(rows)) // 16)
        weights[dst] = w.transpose(0, 2, 4, 1, 3, 5).reshape(-1, k // 32, 32, 8)
        exponents[dst] = e.reshape(-1, 16, k // 32).transpose(0, 2, 1)
    return weights, exponents


def convert(source, dest):
    if dest.exists():
        raise FileExistsError(f"choose a new output directory, {dest} exists")
    cfg = json.loads((source / "config.json").read_text())
    if cfg.get("architectures") != ["DFlash2DraftModel"] or cfg.get("quantization_config"):
        raise ValueError("expected an unquantized DFlash2 checkpoint")
    cfg["quantization_config"] = {"quant_method": FORMAT, "block_size": 32}
    out = {}
    shapes = projections()
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as f:
        if len(f.keys()) != 81 or shapes.keys() - set(f.keys()):
            raise ValueError("expected the 81-tensor Qwen3.8-Flash-Next-DFlash2 checkpoint")
        for name in f.keys():
            tensor = f.get_tensor(name)
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"{name} must be BF16")
            if name in shapes:
                if tuple(tensor.shape) != shapes[name]:
                    raise ValueError(f"unexpected shape for {name}")
                w, s = pack(tensor.float().numpy())
                base = name.removesuffix(".weight")
                out[base + ".mxfp4"] = torch.from_numpy(w)
                out[base + ".e8m0"] = torch.from_numpy(s)
                print(f"{base}  {tuple(tensor.shape)}", flush=True)
            else:
                if name.endswith("_codebook"):
                    name += ".weight"
                raw = tensor if "norm.weight" in name else tensor.half()
                if not torch.isfinite(raw).all():
                    raise ValueError(f"nonfinite values in {name}")
                out[name] = raw.contiguous()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tmp = Path(temp)
        save_file(out, tmp / "model.safetensors", metadata={"format": FORMAT})
        (tmp / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        tmp.rename(dest)
    print(f"Saved {len(shapes)} MXFP4 projections in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    convert(args.source, args.output)
