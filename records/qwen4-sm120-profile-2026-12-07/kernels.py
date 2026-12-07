import collections
import gzip
import json
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parent
for line in (root/'measurements.jsonl').read_text().splitlines():
    row=json.loads(line)
    print(row['label'], 'unprofiled', [round(t,3) for t in row['seconds']])
    for name in row['traces']:
        path=root/name
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt') as f:
            events=json.load(f)['traceEvents']
        gpu=[e for e in events if e.get('cat','').lower()=='kernel' and e.get('ph')=='X']
        counts=collections.Counter(e['name'] for e in gpu)
        totals=collections.Counter()
        for e in gpu:
            totals[e['name']]+=e['dur']
        if not gpu: continue
        print(path.name,len(gpu),'kernels',round(totals.total()/1000,2),'summed ms')
        for key,t in totals.most_common(12):
            print(f'{t/totals.total():6.1%} {counts[key]:5} {t/1000:8.2f} {key[:260]}')
