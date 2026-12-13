"""Recompute every score from saved logits, optionally substituting a new target."""
from pathlib import Path
import argparse
import csv

import numpy as np

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reference", choices=["full", "pruned"], default="full",
                    help="Select the BF16 reference. Defaults to all 512 experts.")
parser.add_argument("--target", type=Path, default=here / "logits")
parser.add_argument("--suffix", default=".target", choices=[".target", ".bf16"])
parser.add_argument("--output", type=Path, help="write new scores instead of checking positions.csv")
args = parser.parse_args()
pruned = args.reference == "pruned"
reference = here / ("control" if pruned else "logits")
baseline = here / ("control/pruned-to-target.csv" if pruned else "positions.csv")


def load(path, n):
    v, r = np.fromfile(path, dtype="<i4", count=2)
    assert (v, r) == (248320, n) and path.stat().st_size == 8 + 4 * r * v, path
    return np.memmap(path, dtype="<f4", offset=8, mode="r", shape=(r, v))


def log_probs(x):
    y = x.astype(np.float64)
    assert np.isfinite(y).all()
    y -= y.max(axis=1, keepdims=True)
    return y - np.log(np.exp(y).sum(axis=1, keepdims=True))


def scores():
    for path in sorted((here / "inputs").glob("*.ids")):
        name = path.stem
        assert (args.target / path.name).read_bytes() == path.read_bytes()
        ids = list(map(int, path.read_text().split(",")))
        assert len(ids) == 96
        ref = load(reference / (name + ".bf16"), len(ids))
        target = load(args.target / (name + args.suffix), len(ids))
        for i in range(0, len(ids), 8):
            p, q = log_probs(ref[i:i+8]), log_probs(target[i:i+8])
            kl = (np.exp(p) * (p - q)).sum(axis=1)
            tv = np.abs(np.exp(p) - np.exp(q)).sum(axis=1) / 2
            for j in range(len(p)):
                yield (name, i+j+1, ids[i+j], p[j].argmax(), q[j].argmax(), kl[j], tv[j])


with baseline.open() as fp:
    header, *old = list(csv.reader(fp))
rows = list(scores())
assert len(rows) == len(old) == 1440
if args.output:
    with args.output.open("x") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
else:
    for row, prior in zip(rows, old):
        assert list(map(str, row[:5])) == prior[:5]
    np.testing.assert_allclose([r[5:] for r in rows], np.array([r[5:] for r in old], float),
                               atol=1e-10, rtol=0)
    print("Verified both top IDs, KL and TV at all 1,440 positions.")
