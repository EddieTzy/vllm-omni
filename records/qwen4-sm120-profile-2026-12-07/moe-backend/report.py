import json
from pathlib import Path
from statistics import median
base=Path(__file__).resolve().parent
runs={a:[json.loads(x) for x in (base/(a+'.jsonl')).read_text().splitlines()] for a in ('a1','b1','a2','b2')}
for batch in (1,8):
    ids={}
    times={}
    for arm, rows in runs.items():
        selected=[r for r in rows if r['batch']==batch and r['rep']>0]
        assert len(selected)==5
        times[arm]=median(r['seconds'] for r in selected)
        ids[arm]=selected[0]['ids']
        print(arm,batch,'median',round(times[arm],5),'tok/s',round(batch*64/times[arm],2),'within boot exact repeats',sum(r['ids']==ids[arm] for r in selected))
    print('deltas',[(times['a'+i]/times['b'+i]-1)*100 for i in '12'])
    for a,b in (('a1','b1'),('a2','b2'),('a1','a2'),('b1','b2')):
        prefix=[next((i for i,(x,y) in enumerate(zip(r,s)) if x!=y),64) for r,s in zip(ids[a],ids[b])]
        print(a,b,'identical prefixes',prefix)
