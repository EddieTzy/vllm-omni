import collections
import gzip
import json
from pathlib import Path
for path in sorted((Path(__file__).resolve().parent/'traces').rglob('*.pt.trace.json.gz')):
    events=json.load(gzip.open(path,'rt'))['traceEvents']
    win=[(e['ts'],e['ts']+e['dur']) for e in events if e.get('cat')=='gpu_user_annotation' and e['name']=='execute_context_0(0)_generation_8(8)']
    durations=collections.Counter()
    counts=collections.Counter()
    for e in events:
        if e.get('cat')!='kernel' or not any(a-.01<=e['ts'] and e['ts']+e['dur']<=b+.01 for a,b in win): continue
        name=e['name']
        durations[name]+=e['dur']
        counts[name]+=1
    print(path.parent.name,'full-width decode kernel total ms',round(durations.total()/1000,2))
    for n,d in durations.most_common(8):
        print(round(d/1000,2),counts[n],n[:180])
