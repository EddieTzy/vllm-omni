from pathlib import Path
import json
pairs={}
for line in Path('mask-stage.jsonl').read_text().splitlines():
    r=json.loads(line)
    if not r['warmup']:
        pairs.setdefault(r['id'],{})[r['compact']]=r
pairs=[p for p in pairs.values() if len(p)==2]
for p in pairs:
    a,b=p[False],p[True]
    print(a['id'],a['output_s'],*(round(r['total_ms']/1000,3) for r in (a,b)),a['stage_s'],b['stage_s'],a['pcm_sha']==b['pcm_sha'],a['text_sha']==b['text_sha'])
for k in ['thinker','talker','wav','total']:
    sums=[sum(p[i]['total_ms']/1000 if k=='total' else p[i]['stage_s'][k] for p in pairs) for i in (False,True)]
    if pairs: print(k,*[round(x,3) for x in sums],round(100*(1-sums[1]/sums[0]),2))
