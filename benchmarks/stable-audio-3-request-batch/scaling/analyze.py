from pathlib import Path
from collections import Counter
from statistics import median
import json
from math import floor,ceil
def p95(values):
    v=sorted(values); k=(len(v)-1)*.95; return v[floor(k)]+(v[ceil(k)]-v[floor(k)])*(k-floor(k))
def summarize(directory):
    result=[]
    late=[]
    for f in sorted(directory.glob('http-*.log')):
        runs=[json.loads(x) for x in f.read_text().splitlines()]
        for r in runs:
            if r['rep']=='late':
                t=r['rows'][2][0]
                spans=r['calls']
                late.append(dict(run=f.name,batches=[x['n'] for x in spans],arrival_after_first_entry=t-spans[0]['start'],first_end_after_arrival=spans[0]['end']-t,second_start_after_first_end=spans[1]['start']-spans[0]['end'] if len(spans)>1 else None))
        for c in sorted({r['c'] for r in runs if r['rep']!='late'}):
            take=[r for r in runs if r['c']==c and r['rep'] in (1,2,3)]
            if not take: continue
            calls=[x for r in take for x in r['calls']]
            lat=[x[1]-x[0] for r in take for x in r['rows']]
            result.append(dict(steps=take[0]['steps'],c=c,waves=len(take),throughput=c*6*len(take)/sum(r['wall'] for r in take),p50=median(lat),p95=p95(lat),rtf=median(lat)/6,wall=median(r['wall'] for r in take),batches=dict(sorted(Counter(x['n'] for x in calls).items())),layout=[[x['n'] for x in r['calls']] for r in take],alloc=max(x['allocated'] for x in calls)/2**30,peak_reserved=max(x['reserved'] for x in calls)/2**30))
    return dict(metrics=result,late=late)
if __name__=='__main__': print(json.dumps(summarize(Path(__file__).resolve().parent),indent=2))
