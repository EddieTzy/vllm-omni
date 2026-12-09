import json
from pathlib import Path
from statistics import median
p={}
for r in map(json.loads,Path('mask-restart.jsonl').read_text().splitlines()):
    if not r['warmup']:
        p.setdefault(r['id'],{})[r['compact']]=r
assert len(p)==12 and all(len(v)==2 for v in p.values())
for arm in [False,True]:
    rs=[x[arm] for x in p.values()]
    total=sum(r['total_ms']/1000 for r in rs)
    print('compact',arm,'mean latency s',round(total/len(rs),2), 'median s',round(median(r['total_ms'] for r in rs)/1000,2),
          'fraction by stage',{k:round(sum(r['stage_s'][k] for r in rs)/total,4) for k in ['thinker','talker','wav']})
for field in ['total_ms','wav_ms','peak_gib']:
    diff=[100*(1-v[1][field]/v[0][field]) for v in p.values()]
    print(field,'improved',sum(t>0 for t in diff),'range',round(min(diff),2),round(max(diff),2),'median',round(median(diff),2))
print('equal output lengths',sum(v[0]['output_s']==v[1]['output_s'] for v in p.values()))
