"""Run after run.sh. Partial summaries are useful while GPU trials continue."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv
import hashlib
import re

root = Path(__file__).resolve().parent


def longest_repeat(ids):
    for length in range(len(ids) // 2, 0, -1):
        for pos in range(len(ids) - length * 2 + 1):
            if ids[pos:pos + length] == ids[pos + length:pos + 2 * length]:
                return length
    return 0


def common(lists):
    return next((i for i, col in enumerate(zip(*lists)) if len(set(col)) > 1), min(map(len, lists)))


def read(path):
    name, flag, trial = path.stem.split('-')
    log = path.with_suffix('.log').read_text()
    ids = list(map(int, path.read_text().split()))
    trace = path.with_suffix('.hash').read_text().splitlines()

    def fields(pattern, cast=float):
        match = re.search(pattern, log, re.M)
        if not match:
            raise ValueError((path, pattern))
        return tuple(map(cast, match.groups()))

    assert ('EXL3 device token graph enabled' in log) == bool(int(flag))
    assert 'EXL3 device verification enabled' in log and 'direct BF16 -> Q8_0' in log
    assert '12288 experts retained' in log and '92424 rows' in log
    prompt = fields(r'^prompt +: (.*)', str)[0].split()
    if name != 'chat':
        assert prompt == (root.parent.parent / 'kl/inputs' / (name+'.ids')).read_text().strip().split(',')
    n = len(prompt)
    rounds, accepted, proposed = fields(r'^speculation +(\d+) rounds of 6, drafts accepted (\d+) of (\d+)', int)
    assert len(trace) == rounds
    rows = [line.split() for line in trace]
    assert rows[0][1:3] == [str(n), '1']
    for j, row in enumerate(rows):
        start = int(row[1]) - n + 1
        end = int(rows[j+1][1]) - n + 1 if j + 1 < rounds else len(ids)
        assert j == int(row[0]) and len(row) == 4 + int(row[2])
        assert 0 < end-start <= int(row[2])
        assert list(map(int, row[4:4+end-start])) == ids[start:end]
    slots, = fields(r'expert cache auto: .* -> (\d+) slots/layer', int)
    prefill, ttft = fields(r'^prefill .*-> +([\d.]+) tok/s .*first token ([\d.]+) ms')
    count, decode_ms, decode = fields(r'^decode +(\d+) tokens in ([\d.]+) ms +-> +([\d.]+) tok/s')
    assert count == len(ids)
    wait, pool = fields(r'^verify window +wait for rings ([\d.]+) +pool ([\d.]+)')
    prompt_wait, prompt_pool = fields(r'^  token graph +wait for rings ([\d.]+) +pool ([\d.]+)')
    uploads, mib = fields(r'^exl3 resident direct DMA: (\d+) experts / ([\d.]+) MiB')
    moves, = fields(r'^exl3 layer balance: (\d+) slot moves', int)
    t3, t6 = fields(r'^window sizes .*T3:(\d+).*T6:(\d+)', int)
    digest = lambda s: hashlib.sha256(s.encode()).hexdigest()
    record = dict(name=name, device=int(flag), trial=int(trial), slots=slots, prompt=n,
                  tokens=len(ids), prefill_tps=prefill, ttft_ms=ttft, decode_tps=decode,
                  decode_ms=decode_ms, rounds=rounds, t3=t3, t6=t6, accepted=accepted,
                  proposed=proposed, repeat=longest_repeat(ids), prompt_wait_ms=prompt_wait,
                  prompt_pool_ms=prompt_pool, verify_wait_ms=wait, verify_pool_ms=pool,
                  uploads=int(uploads), mib=mib, moves=moves, first_residual=rows[0][3],
                  prompt_sha=digest(' '.join(prompt)), ids_sha=digest(path.read_text()),
                  trace_sha=digest(path.with_suffix('.hash').read_text()))
    return record, ids, trace


def write(name, rows):
    with (root / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


groups = defaultdict(list)
runs = []
for path in sorted(root.glob('*-?-?.ids')):
    data = read(path)
    rec = data[0]
    runs.append(rec)
    groups[rec['name'], rec['device']].append(data)
write('runs.csv', runs)
summary = []
for (name, device), group in groups.items():
    records, ids, traces = zip(*group)
    assert len({r['prompt_sha'] for r in runs if r['name'] == name}) == 1
    distinct = lambda key: len({r[key] for r in records})
    med = lambda key: round(median(r[key] for r in records), 3)
    rate = sum(r['accepted'] for r in records) / sum(r['proposed'] for r in records)
    row = dict(name=name, device=device, runs=len(group), outputs=distinct('ids_sha'),
               traces=distinct('trace_sha'), first=distinct('first_residual'),
               common_ids=common(ids), common_windows=common(traces),
               longest_repeat=max(r['repeat'] for r in records), accept_pct=round(rate*100, 2),
               prefill_tps=med('prefill_tps'), decode_tps=med('decode_tps'))
    summary.append(row)
    print(*row.values())
write('summary.csv', summary)

if all(len(v) == 3 for v in groups.values()) and len(groups) == 12:
    for flag in (0, 1):
        subset = [r for r in runs if r['device'] == flag]
        print('device', flag, 'slots', sorted({r['slots'] for r in subset}))
        for key in ['prefill_tps', 'ttft_ms', 'decode_tps', 'prompt_pool_ms', 'verify_pool_ms']:
            print(key, median(r[key] for r in subset))
        for omit in [None, 'creative1']:
            batch = [r for r in subset if r['name'] != omit]
            print('omit', omit, 'accept', sum(r['accepted'] for r in batch),
                  'of', sum(r['proposed'] for r in batch),
                  'overall tps', 1000*sum(r['tokens'] for r in batch)/sum(r['decode_ms'] for r in batch))
    for name, flag in sorted(groups):
        if flag:
            continue
        a, b = groups[name, 0], groups[name, 1]
        print(name, 'common prefix across settings per trial', [common([x[1], y[1]]) for x, y in zip(a,b)])
    print('adjacent repeats of 8+ tokens', [(r['name'], r['device'], r['trial'], r['repeat'])
                                            for r in runs if r['repeat'] >= 8])

if (root / 'plain2.ids').exists():
    controls = []
    for mode in ['plain', 'fixed']:
        for trial in [1, 2]:
            stem = root / (mode+str(trial))
            ids = list(map(int, stem.with_suffix('.ids').read_text().split()))
            log = stem.with_suffix('.log').read_text()
            assert len(ids) == 128 and 'EXL3 device token graph enabled' in log
            if mode == 'fixed':
                assert all(line.split()[2]=='6' for line in stem.with_suffix('.hash').read_text().splitlines())
            controls.append(dict(mode=mode, trial=trial, repeat=longest_repeat(ids),
                                 shared_with_adaptive=common([ids, groups['creative1',1][0][1]]),
                                 slots=re.search(r'auto: .* -> (\d+) slots/layer',log)[1],
                                 tps=re.search(r'^decode .*-> +([\d.]+) tok/s', log, re.M)[1],
                                 ids_sha=hashlib.sha256(stem.with_suffix('.ids').read_bytes()).hexdigest()))
    write('controls.csv', controls)
