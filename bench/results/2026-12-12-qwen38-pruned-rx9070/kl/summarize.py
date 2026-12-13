"""Report KL in nats and the share of positions with equal top predictions."""
from pathlib import Path
import csv
import numpy as np

import sys

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("positions.csv")
with path.open() as fp:
    rows = list(csv.DictReader(fp))
groups = ["prose", "math", "science", "creative", "code"]
names = [g + str(i) for g in groups for i in range(1, 4)]
assert [(row["sample"], int(row["prefix_length"])) for row in rows] == [
    (name, j) for name in sorted(names) for j in range(1, 97)
]
print("| Domain | Positions | Mean KL | Median KL | P95 KL | Mean TV | Same top token |")
print("|---|---:|---:|---:|---:|---:|---:|")
for group in groups + ["overall"]:
    sample = [r for r in rows if group == "overall" or r["sample"].startswith(group)]
    kl = np.array([float(r["kl_nats"]) for r in sample])
    tv = np.array([float(r["tv"]) for r in sample])
    agree = sum(r["bf16_top_id"] == r["deployed_top_id"] for r in sample)
    assert np.isfinite(kl).all() and np.all((tv >= 0) & (tv <= 1))
    print(f"| {group.capitalize()} | {len(kl)} | {kl.mean():.5f} | {np.median(kl):.5f} | "
          f"{np.percentile(kl, 95):.5f} | {tv.mean():.5f} | {agree / len(kl):.1%} |")
