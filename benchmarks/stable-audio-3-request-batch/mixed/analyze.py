import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, quantiles

base = Path(__file__).resolve().parent
def read(name):
    return [json.loads(line) for line in (base / name).read_text().splitlines()]

calls = read('calls.jsonl')
groups = defaultdict(list)
trace = []
for boot in ('a3','b1','b32','a2'):
    rows_boot = read(f'http-{boot}.log')
    for row in rows_boot:
        seed, start, end = row['seed'], row['start'], row['end']
        match = [c for c in calls if seed in c['seeds'] and start <= c['start'] <= c['end'] <= end]
        assert len(match) == 1, (boot, row, match)
        call, = match
        row['call'] = call
        groups[row['kind'],row['rate'],boot[0]].append(row)
        def event(name, a, b, tid, args):
            trace.append(dict(name=name,ph='X',pid=boot,tid=tid,ts=a*1e6,dur=(b-a)*1e6,args=args))
        args = {k:row[k] for k in ('seed','duration','kind','rate','rep')}
        event('HTTP request', start, end, 'client '+str(row['i']), args)
        if seed == call['seeds'][0]:
            members = [r for r in rows_boot if r['seed'] in call['seeds'] and r['start']<=call['start']<=call['end']<=r['end']]
            assert len(members)==len(call['seeds'])
            assert len({r['duration'] for r in members})==1
            event('pipeline B'+str(len(call['seeds'])),call['start'],call['end'],'worker',dict(args,seeds=call['seeds']))
out = []
for (kind,rate,arm), rows in sorted(groups.items()):
    assert len(rows)==72
    if arm == 'b':
        reference = {(r['rep'], r['i']):r for r in groups[kind,rate,'a']}
        for r in rows:
            other = reference[r['rep'],r['i']]
            assert all(r[k]==other[k] for k in ('at','duration','seed'))
    else:
        assert all(len(r['call']['seeds'])==1 for r in rows)
    sizes = Counter(len(r['call']['seeds']) for r in rows)
    lat = [r['end']-r['start'] for r in rows]
    trials=[]
    wall = 0
    for rep in range(3):
        subset = [r for r in rows if r['rep']==rep]
        span = max(r['end'] for r in subset)-min(r['start'] for r in subset)
        wall += span
        drift = [r['start']-min(t['start'] for t in subset)-r['at'] for r in subset]
        trials.append(dict(rep=rep,span_s=span,audio_s_per_s=sum(r['duration'] for r in subset)/span,max_arrival_drift_ms=1000*max(map(abs,drift))))
    out.append(dict(kind=kind,rate=rate,arm=arm,audio_s_per_s=sum(r['duration'] for r in rows)/wall,avg_s=mean(lat),p95_s=quantiles(lat,n=100,method='inclusive')[94],avg_rtf=mean(t/r['duration'] for t,r in zip(lat,rows)),batch_rows=dict(sizes),trials=trials,multirow=sum(n for b,n in sizes.items() if b>1)))
(base/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
with gzip.open(base/'mixed.perfetto.json.gz','wt') as f:
    json.dump(dict(traceEvents=trace),f)
for r in out:
    print(r)
