import collections
import json
import random
import statistics
from pathlib import Path
root=Path(__file__).resolve().parent

def read(arm,tag):
    return [json.loads(s) for s in (root/f'{arm}-{tag}.jsonl').read_text().splitlines()]

def percentile(data,p):
    xs=sorted(data)
    k=(len(xs)-1)*p
    return xs[int(k)]+(k-int(k))*(xs[min(int(k)+1,len(xs)-1)]-xs[int(k)])

output={}
quality={}
for arm in ('a1','b1','b2','a2'):
    rows=read(arm,'http')
    http={}
    for case in ('single','burst','staggered'):
        records=[r for r in rows if r['case']==case and r['rep']>=2]
        assert len(records)==(10 if case=='single' else 80)
        vals=[1000*r['ttft'] for r in records]
        http[case]=dict(mean=statistics.mean(vals),p50=percentile(vals,.5),p95=percentile(vals,.95))
    qs=read(arm,'quality')
    assert len(qs)==len({r['id'] for r in qs})==320
    quality[arm]={r['id']:r for r in qs}
    subjects={}
    for r in qs:
        subject=r['id'].split('/')[0]
        subjects[subject]=subjects.get(subject,0)+int(r['pred']==r['answer'])
    output[arm]=dict(http_ms=http,correct=sum(subjects.values()),subjects=subjects,within_budget=sum(r['n']<=2048 for r in qs),length_range=[min(r['n'] for r in qs),max(r['n'] for r in qs)])
for a,b in [('a1','b1'),('a2','b2'),('a1','a2'),('b1','b2')]:
    pairs=[(x,quality[b][k]) for k,x in quality[a].items()]
    assert all(x['answer']==y['answer'] and x['n']==y['n'] for x,y in pairs)
    def compare(pairs):
        return dict(n=len(pairs),changed=sum(x['pred']!=y['pred'] for x,y in pairs),gains=sum(x['pred']!=x['answer'] and y['pred']==y['answer'] for x,y in pairs),losses=sum(x['pred']==x['answer'] and y['pred']!=y['answer'] for x,y in pairs))
    output[a+'-'+b]=dict(all=compare(pairs),eligible_by_length=compare([(x,y) for x,y in pairs if x['n']<=2048]))
(root/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
for arm in ('a1','b1','a2','b2'): print(arm,output[arm])
for pair in ('a1-b1','a2-b2','a1-a2','b1-b2'):print(pair,output[pair])
