from pathlib import Path
from statistics import mean,median
import math,json,random
rows={}
for x in map(json.loads,open("pairs.jsonl")):
 tag=x["tag"]
 arm,j,seed,i=tag.split('-')
 assert x["i"]==int(i)
 steps=Path(tag+'.steps')
 if not steps.exists():continue
 st=json.loads(steps.read_text())
 x['steps']=len(st)
 x['sample']=mean((b-a)/1e6 for a,b in st[1:])
 x['cadence']=mean((b[0]-a[0])/1e6 for a,b in zip(st,st[1:]))
 x['outside']=x['cadence']-mean((b-a)/1e6 for a,b in st[:-1])
 x['rtf']=x['t']/x['d']
 rows.setdefault(int(j),{})[arm]=x
pairs=[(r['A'],r['B']) for j,r in rows.items() if j>=2 and len(r)==2]
for a,b in pairs:
 print(a['tag'],a['sha']==b['sha'],a['steps'],b['steps'],*(round(u[k],4) for k in ('first','t','sample','cadence') for u in [a,b]))
if not pairs: quit()
print('pcm',sum(a['sha']==b['sha'] for a,b in pairs),len(pairs))
for k in ('first','t','rtf','sample','cadence','outside'):
 a,b=zip(*[(x[k],y[k]) for x,y in pairs])
 rng=random.Random(123)
 delta=sorted(mean(rng.choices([v-u for u,v in zip(a,b)],k=len(a))) for _ in range(5000))
 print(k,*[round(z,5) for z in (mean(a),mean(b),100*(mean(b)/mean(a)-1),median([v-u for u,v in zip(a,b)]),delta[125],delta[4874])],sum(v<u for u,v in zip(a,b)))
print("audio/s",*[sum(p[i]['d'] for p in pairs)/sum(p[i]['t'] for p in pairs) for i in (0,1)])
