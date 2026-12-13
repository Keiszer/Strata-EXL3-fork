"""Summarize five randomized matrix orders and the end-to-end logs."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
from statistics import mean, median
import csv
import re

here = Path(__file__).resolve().parent
timings = defaultdict(list)
errors = defaultdict(list)
for i in range(1, 6):
    with (here / f"run{i}.csv").open() as f:
        for n, k, rows, mode, us, error in csv.reader(f):
            pair = (rows, mode)
            timings[pair, n, k].append(float(us))
            errors[pair].append(float(error))
for pair in sorted(errors):
    # Two of the projection shapes may be identical. Include both matrices.
    total = sum(median(values) * len(values) / 5
                for (p, n, k), values in timings.items() if p == pair)
    assert len(errors[pair]) == 30
    print(*pair, round(total, 2), 'us', round(mean(errors[pair]), 6), 'relative L2')


def rate(file, phase):
    value = re.search(rf'^{phase} +\d+ tokens in [\d.]+ ms +-> +([\d.]+)', file.read_text(), re.M)
    return float(value[1])


for name in ['code', 'database', 'plain']:
    for switch in [0, 1]:
        folder = here if name == 'plain' else here.parent
        files = [folder / f'{name}-{switch}{trial}.log' for trial in ('abcd' if name == 'plain' else 'ab')]
        print(name, switch, *(round(mean(rate(f, phase) for f in files), 3)
                              for phase in ['prefill', 'decode']))
        if name == 'plain':
            print('median decode', median(rate(f, 'decode') for f in files))
for path in [here.parent.parent / 'kl/direct-q8/logits', here / 'logits']:
    files = list(path.glob('*.log'))
    assert len(files) == 15
    print(path, median(rate(f, 'prefill') for f in files), 'tok/s')

with (here / 'timings.csv').open('w', newline='') as table:
    writer = csv.writer(table, lineterminator='\n')
    writer.writerow(['run', 'prefill_tps', 'decode_tps', 'rings_ms_per_token',
                     'pool_ms_per_token', 'output_sha256'])
    for name, trials in [('plain', 'abcd'), ('code', 'ab'), ('database', 'ab')]:
        folder = here if name == 'plain' else here.parent
        for trial in trials:
            for switch in [0, 1]:
                f = folder / f'{name}-{switch}{trial}.log'
                text = f.read_text()
                output = re.search(r'^output +: (.*)', text, re.M)
                digest = sha256(output[1].strip().encode()).hexdigest() if output else ''
                graph = re.search(r'^  token graph +wait for rings ([\d.]+) +pool ([\d.]+)', text, re.M)
                writer.writerow([f.stem, rate(f, 'prefill'), rate(f, 'decode'),
                                 *(graph.groups() if graph and name == 'plain' else ['', '']), digest])
