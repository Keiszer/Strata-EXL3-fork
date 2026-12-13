"""Matched changes from EXL3-repacked to directly quantized dense projections."""
from pathlib import Path
import csv
from statistics import mean

here = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1440
    return rows


for ref, baseline in [('pruned', 'control/pruned-to-target.csv'), ('full', 'positions.csv')]:
    old, new = read(here.parent / baseline), read(here / (ref + '.csv'))
    for a, b in zip(old, new):
        assert all(a[k] == b[k] for k in ('sample', 'prefix_length', 'input_id', 'bf16_top_id'))
    print(f'## {ref.capitalize()} BF16 reference\n')
    print('| Domain | Old KL | Direct KL | Relative change | Old top-1 | Direct top-1 |')
    print('|---|---:|---:|---:|---:|---:|')
    for group in ['code', 'math', 'science', 'prose', 'creative', '']:
        def stats(rows):
            subset = [r for r in rows if r['sample'].startswith(group)]
            return (mean(float(r['kl_nats']) for r in subset),
                    mean(r['bf16_top_id'] == r['deployed_top_id'] for r in subset))
        a, x = stats(old)
        b, y = stats(new)
        print(f'| {group.title() or "Overall"} | {a:.5f} | {b:.5f} | {b/a-1:+.2%} | {x:.1%} | {y:.1%} |')
    print()
