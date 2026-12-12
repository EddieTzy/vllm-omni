import json,statistics,itertools
from pathlib import Path
root=Path(__file__).parent
rows=[]
for p in (root/'out').glob('*.jsonl'):
    for line in p.read_text().splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        if isinstance(r,dict) and r.get('measured'):rows.append(r)
results=[]
for seconds,steps in [(6,50),(30,100)]:
    pairs=[]
    for pair in range(4):
        arms={r['arm']:r for r in rows if r['seconds']==seconds and r['steps']==steps and r['pair']==pair}
        if len(arms)!=2:continue
        a,b=arms['base'],arms['head']
        pairs.append({'pair':pair,'base_s':a['wall_seconds'],'head_s':b['wall_seconds'],'identical_wav':a['sha256']==b['sha256']})
    if pairs:
        a=statistics.mean(r['base_s'] for r in pairs);b=statistics.mean(r['head_s'] for r in pairs)
        results.append(dict(seconds=seconds,steps=steps,pairs=pairs,mean_base_s=a,mean_head_s=b,reduction_percent=(a-b)/a*100,rtf_base=a/seconds,rtf_head=b/seconds))
for r in results:
    ps=r['pairs']; values=[]
    for indices in itertools.product(range(len(ps)),repeat=len(ps)):
        a=sum(ps[i]['base_s'] for i in indices); b=sum(ps[i]['head_s'] for i in indices)
        values.append(100*(a-b)/a)
    values.sort()
    def percentile(q):
        n=(len(values)-1)*q; i=int(n)
        return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(n-i)
    r['paired_bootstrap_95_percentile_percent']=[percentile(.025),percentile(.975)]
    r['bootstrap_method']='Exhaustive resampling of pairs, ratio of mean times; percentile interval'
result={'complete':len(rows)==16,'measured_requests':len(rows),'results':results}
(root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
