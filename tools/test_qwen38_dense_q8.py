"""CPU tests for the direct dense sidecar. No checkpoint needed."""
import struct
import unittest

import torch

from qwen38_dense_q8 import pack, projections, tile_v


class DenseQ8Test(unittest.TestCase):
    def test_layout(self):
        shapes = dict(projections())
        self.assertEqual(len(shapes), 301)
        self.assertEqual(sum(n*k for n, k in shapes.values()), 3545497600)
        self.assertFalse(any("experts." in k or "embed" in k for k in shapes))

    def test_quant(self):
        a = torch.zeros(2, 64, dtype=torch.bfloat16)
        a[0, :5] = torch.tensor([-127., 0.5, -0.5, 1.5, -1.5])
        a[1, 32] = 1e-10
        out = pack(a)
        self.assertEqual(tuple(out.shape), (2, 68))
        self.assertEqual(bytes(out[0, :7]), struct.pack("<e5b", 1, -127, 1, -1, 2, -2))
        self.assertEqual(out[0, 7:].count_nonzero().item(), 0)
        self.assertEqual(out[1].count_nonzero().item(), 0)
        a[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            pack(a)

    def test_heads(self):
        v = torch.arange(48).repeat_interleave(128).view(-1, 1)
        expected = torch.tensor([i * 3 + j for j in range(3) for i in range(16)])
        for name in ["in_proj_z", "in_proj_qkv", "out_proj"]:
            x = v
            if name == "in_proj_qkv":
                x = torch.cat([torch.full((4096, 1), -1), v])
            if name == "out_proj":
                x = x.T
            y = tile_v("layers.0.linear_attn." + name, x)
            self.assertEqual(x.shape, y.shape)
            self.assertTrue(torch.equal(y.flatten()[-6144:], expected.repeat_interleave(128)))
            if name == "in_proj_qkv":
                self.assertTrue(torch.equal(y[:4096], x[:4096]))


if __name__ == "__main__":
    unittest.main()
