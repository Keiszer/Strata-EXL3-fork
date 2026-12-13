"""Compare one-switch probes to the direct Q8_0 baseline and the pruned BF16 reference."""
import csv
from pathlib import Path
import sys

import numpy as np

folder = Path(__file__).resolve().parent
base = folder.parent
suite = base.parent


def load(path):
    assert np.fromfile(path, "<i4", count=2).tolist() == [248320, 96]
    return np.memmap(path, mode="r", dtype="<f4", offset=8, shape=(96, 248320))


def lp(x):
    x = x.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["test", "sample", "default_kl", "test_kl", "change", "default_to_test_kl",
                 "changed_top1", "identical_logits"])
for path in sorted((folder / "probe").glob("*.target")):
    variant, sample = path.stem.rsplit("-", 1)
    log = path.with_suffix(".log").read_text()
    assert "direct BF16 -> Q8_0" in log and "logits dumped" in log
    ref = load(suite / "control" / (sample + ".bf16"))
    pinned = load(base / "logits" / (sample + ".target"))
    probe = load(path)
    same = path.read_bytes() == (base / "logits" / (sample + ".target")).read_bytes()
    a = b = c = n = 0
    for i in range(0, 96, 8):
        p, q, r = [lp(t[i:i+8]) for t in (ref, pinned, probe)]
        a += (np.exp(p)*(p-q)).sum()
        b += (np.exp(p)*(p-r)).sum()
        c += (np.exp(q)*(q-r)).sum()
        n += np.count_nonzero(q.argmax(-1) != r.argmax(-1))
    writer.writerow([variant, sample, a/96, b/96, (b-a)/96, c/96, n, same])
