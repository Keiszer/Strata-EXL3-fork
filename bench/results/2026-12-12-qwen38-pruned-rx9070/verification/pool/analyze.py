"""Validate the matched workload and summarize the primary device path."""
import csv
from pathlib import Path
import re
from statistics import median
from math import ceil

root = Path(__file__).resolve().parent


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    if not rows:
        return
    with (root / name).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def analyze(name):
    log = (root / (name+'.log')).read_text()
    hashes = (root / (name+'.hash')).read_text()
    match = next(p for p in (root.parent/'repeat').glob('*-1-1.hash') if p.read_text() == hashes)
    assert re.search('^output  : (.*)', log, re.M)[1].split() == match.with_suffix('.ids').read_text().split()
    def fields(pattern):
        return list(map(float, re.search(pattern, log, re.M).groups()))
    prefill, = fields(r'^prefill .*-> +([\d.]+) tok/s')
    decode, = fields(r'^decode .*-> +([\d.]+) tok/s')
    pw, pp = fields(r'^  token graph +wait for rings ([\d.]+) +pool ([\d.]+)')
    vw, vp = fields(r'^verify window +wait for rings ([\d.]+) +pool ([\d.]+)')
    transfers, = fields(r'^exl3 resident direct DMA: (\d+) experts')
    moves, = fields(r'^exl3 layer balance: (\d+) slot moves')
    slots, = fields(r'expert cache auto: .* -> (\d+) slots/layer')
    rounds, accepted, proposals = fields(r'^speculation +(\d+) rounds of 6, drafts accepted (\d+) of (\d+)')
    summary = dict(run=name, prompt=match.stem.split('-')[0], slots=int(slots), transfers=int(transfers),
                   moves=int(moves), rounds=int(rounds), accepted=int(accepted), proposals=int(proposals),
                   prefill=prefill, decode=decode, prompt_wait=pw, prompt_pool=pp, verify_wait=vw, verify_pool=vp)
    hw = table(root / (name+'.hw.csv'))
    # Log offsets mark the end of graph capture, approximately. Sample at 10 Hz.
    marker = log.find('strata verify: captured the 6-token window')
    active = [r for r in hw if marker > 0 and int(r['logbytes']) > marker and
              int(r['mem_info_vram_used']) > 16000000000]
    for key in ['freq1_input','freq2_input','temp1_input','power1_average','current_link_speed',
                'current_link_width','gpu_busy_percent','scaling_cur_freq']:
        summary[key] = median(float(r[key]) for r in active) if active else ''
    summary['samples'] = len(active)
    summary['delay_ms'] = round((int(active[-1]['delay_ns'])-int(active[0]['delay_ns']))/1e6, 3) if active else ''
    trace = root / (name+'.layers.csv')
    if trace.exists():
        layers = table(trace)
        windows = [1]*len(re.search('^prompt  : (.*)', log, re.M)[1].split())
        start = len(windows)
        windows.extend(int(line.split()[2]) for line in hashes.splitlines())
        assert len(layers) == 48 * len(windows), (name, len(layers))
        keys = ['jobs','hits','misses','bytes','moves','plan_us','prep_us','stage_us','sync_us','wall_us']
        for w, count in enumerate(windows):
            rows = layers[w*48:(w+1)*48]
            assert all(int(r['layer'])==i and int(r['rows'])==count for i,r in enumerate(rows))
            totals = {k:round(sum(float(r[k]) for r in rows), 3) for k in keys}
            totals['other_us'] = round(totals['wall_us']-sum(totals[k] for k in keys[-5:-1]), 3)
            windows_out.append(dict(run=name, window=w-start, rows=count, **totals))
    return summary


windows_out = []
runs = [analyze(f.stem) for f in sorted(root.glob('*.hash')) if 'resident direct DMA:' in f.with_suffix('.log').read_text()]
save('runs.csv',runs)
save('windows.csv',windows_out)
for key in ['prefill','decode','prompt_pool','verify_pool','delay_ms']:
    values = [r[key] for r in runs if r['run'].startswith('base') and r[key]!='']
    if values:
        print(key, min(values), median(values), max(values))
for count in [0,1,3,6]:
    sub = [r for r in windows_out if r["run"].startswith("trace0") and (0 if r["window"] < 0 else r["rows"]) == count]
    if sub:
        times = sorted(r['wall_us'] for r in sub)
        print(count,len(sub),'p50/p95/p99 us',median(times),*(times[ceil(p*len(times))-1] for p in [.95,.99]))


def fixed_path(paths):
    """Compare ordered router inputs, cache decisions and transfer amounts."""
    reference = None
    for trace in paths:
        route = [line.split(',',10)[:10] for line in trace.read_text().splitlines()[1:]]
        if not route:
            continue
        if reference is None:
            reference = route
        assert route == reference, trace


fixed_path(sorted(root.glob("trace0*.layers.csv")) + list(root.glob("traceFinal.layers.csv")))
fixed_path(sorted(root.glob('plain*.layers.csv')))
plain = []
for trace in sorted(root.glob('plain*.layers.csv')):
    name = trace.name.split('.')[0]
    log = (root/(name+'.log')).read_text()
    if 'resident direct DMA:' not in log:
        continue
    assert (root/'plain.expected').read_text().strip() in log
    rows = table(trace)
    assert len(rows) == 292 * 48
    assert all(int(r['rows']) == 1 and int(r['layer']) == i%48 for i,r in enumerate(rows))
    rows = rows[36*48:]
    hits = [r for r in rows if r['jobs']=='0']
    assert all(r['misses']=='0' for r in hits)
    def per_token(key):
        return round(sum(float(r[key]) for r in rows)/256, 3)
    def hit_median(key):
        return round(median(float(r[key]) for r in hits), 3)
    plain.append(dict(run=name, decode=float(re.search(r'^decode .*-> +([\d.]+) tok/s',log,re.M)[1]),
                      jobs=per_token('jobs'), all_hit_layers=len(hits), hit_sync_us=hit_median('sync_us'),
                      hit_wall_us=hit_median('wall_us'), **{k:per_token(k) for k in
                      ('plan_us','prep_us','stage_us','sync_us','wall_us')}))
save('plain.csv',plain)

diagnostics = []
for path in sorted(root.glob('*.log')):
    lines = re.findall(r'^exl3 CUDA0 .*?rows=(\d+): pool ([\d.]+) ms, upload ([\d.]+) ms '
                       r'\(([\d.]+) MiB\), FFN ([\d.]+) ms, syncs \d+ \(([\d.]+) ms\)', path.read_text(), re.M)
    if not lines:
        continue
    start = 36 if path.name.startswith('plain') else 96
    for i, (count,wall,upload,mib,ffn,sync) in enumerate(lines):
        diagnostics.append(dict(run=path.stem, window=i-start, rows=count, wall_ms=wall,
                                upload_ms=upload, mib=mib, ffn_ms=ffn, sync_ms=sync))
save('events.csv',diagnostics)

for name in sorted({r['run'] for r in diagnostics}):
    sub = [r for r in diagnostics if r['run']==name and r['window'] >= 0]
    if sub:
        print(name, len(sub), 'medians', *(median(float(r[k]) for r in sub)
                                        for k in ['wall_ms','upload_ms','mib','ffn_ms','sync_ms']))
