"""Compare residual hashes and check greedy tokens from accepted window lengths."""
import sys
from pathlib import Path


def trace(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    tokens = list(map(int, path.with_suffix(".ids").read_text().split()))
    assert len(tokens) == 64
    # Prompt processing emits the first token before verification.
    for row, end in zip(rows, [int(r[1]) for r in rows[1:]] + [96 + 63]):
        count = end - int(row[1])
        assert 1 <= count <= int(row[2]) == len(row) - 4
        start = int(row[1]) - 95
        assert list(map(int, row[4:4 + count])) == tokens[start:start+count]
    return rows, tokens


here = Path(__file__).resolve().parent
paths = [here / (label + '.hash') for label in sys.argv[1:]]
if not paths:
    paths = sorted(here.glob('device*.hash'))
control, tokens = trace(paths[0])
for path in paths:
    rows, ids = trace(path)
    print(path.name, len(rows), 'windows, first residual', rows[0][3],
          'same trace', rows == control, 'same tokens', ids == tokens)
    for length in range(len(ids) // 2, 3, -1):
        if any(ids[i:i+length] == ids[i+length:i+2*length]
               for i in range(len(ids) - 2*length + 1)):
            print('Adjacent repeated span of', length, 'tokens')
            break
