import json, random, statistics as s
from pathlib import Path
rows=[json.loads(l) for l in Path('paired.jsonl').read_text().splitlines()]
pairs={}
for r in rows:
    if not r['warmup']:
        pairs.setdefault(r['id'],{})[r['graph']]=r
assert len(pairs)==12 and all(len(p)==2 for p in pairs.values())
pairs=list(pairs.values())
def ratio(pairs,k):
    return 100*(1-sum(p[1][k] for p in pairs)/sum(p[0][k] for p in pairs))
for k in ('total_ms','wav_ms'):
    rng=random.Random(42)
    ci=sorted(ratio(rng.choices(pairs,k=len(pairs)),k) for _ in range(10000))
    print(k,'median',*[round(s.median(p[i][k] for p in pairs),2) for i in (0,1)],'summed reduction%',round(ratio(pairs,k),2),'bootstrap 95%',round(ci[249],2),round(ci[9749],2),'faster',sum(p[1][k]<p[0][k] for p in pairs))
for p in pairs:
    a,b=p[0],p[1]
    print(a['id'],round(a['output_s'],2),a['text_tokens'],a['last_token'],round(a['total_ms']),round(b['total_ms']),round(ratio([p],'total_ms'),1),a['pcm_sha']==b['pcm_sha'],a['text_sha']==b['text_sha'])
print('peak GiB',*[max(p[i]['peak_gib'] for p in pairs) for i in (0,1)])
for arm in (False,True):
    seconds=sum(p[arm]['output_s'] for p in pairs)
    elapsed=sum(p[arm]['total_ms'] for p in pairs)/1000
    print('graph',arm,'output seconds',round(seconds,2),'elapsed seconds',round(elapsed,2),'RTF',round(elapsed/seconds,5),'audio s/s',round(seconds/elapsed,5))
print('duration range',min(p[0]['output_s'] for p in pairs),max(p[0]['output_s'] for p in pairs))
print('input duration range',min(p[0]['input_s'] for p in pairs),max(p[0]['input_s'] for p in pairs))
