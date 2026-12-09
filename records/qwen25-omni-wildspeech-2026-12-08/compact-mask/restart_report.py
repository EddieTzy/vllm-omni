import collections
import json
import random
from pathlib import Path
from statistics import median
pairs=collections.defaultdict(dict)
for line in Path('mask-restart.jsonl').read_text().splitlines():
    item=json.loads(line)
    if not item['warmup']:
        assert item['compact'] not in pairs[item['id']]
        pairs[item['id']][item['compact']]=item
complete=[p for p in pairs.values() if len(p)==2]
print('Complete pairs:',len(complete))
if not complete:
    raise SystemExit()
def ms(row,key):
    return row['total_ms'] if key=='total' else row['stage_s'][key]*1000
for p in complete:
    a,b=p[False],p[True]
    print(a['id'],a['output_s'],round(a['total_ms']/1000,2),round(b['total_ms']/1000,2),
          round(a['wav_ms']/1000,2),round(b['wav_ms']/1000,2),
          a['pcm_sha']==b['pcm_sha'],a['text_sha']==b['text_sha'])
for key in ['thinker','talker','wav','total']:
    vals=[sum(ms(p[i],key) for p in complete)/1000 for i in (False,True)]
    print(key,'sum s',*[round(v,3) for v in vals],'reduction %',round(100*(1-vals[1]/vals[0]),2))
    if key=='total':
        rng=random.Random(42)
        vals=[]
        for _ in range(10000):
            sample=rng.choices(complete,k=len(complete))
            vals.append(100*(1-sum(p[1]['total_ms'] for p in sample)/sum(p[0]['total_ms'] for p in sample)))
        vals.sort()
        print('95% paired request bootstrap',round(vals[249],2),round(vals[9749],2))
for i in (False,True):
    seconds=sum(p[i]['output_s'] for p in complete)
    wall=sum(p[i]['total_ms'] for p in complete)/1000
    print('compact',i,'audio seconds',round(seconds,2),'RTF',round(wall/seconds,4),'audio s/s',round(seconds/wall,4),'peak GiB',round(max(p[i]['peak_gib'] for p in complete),2))
