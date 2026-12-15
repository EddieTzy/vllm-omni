import json,collections
x=collections.defaultdict(lambda:[0,0,0])
for r in map(json.loads,open('scores.jsonl')):
 key=(r['arm'],r['key'][0],r['lang'])
 v=x[key]
 v[0]+=r['edits']; v[1]+=r['n']; v[2]+=1
for k,(ed,n,m) in x.items(): print(k,ed,n,m,round(100*ed/n,3))
import random
rows={r['key']:r['rows'] for r in map(json.loads,open('real.jsonl'))}
records=list(map(json.loads,open('scores.jsonl')))
assert len({(r['key'],r['j']) for r in records})==512
for r in records:
 z=rows[r['key']][r['j']]
 assert r['sha']==z['sha'] and r['i']==z['i']
for lang in ('en','zh'):
 groups=collections.defaultdict(lambda:[0,0,0,0])
 for r in records:
  if r['lang']==lang:
   k=2*int(r['key'][0]=='X')
   a=groups[r['i']]
   a[k]+=r['edits']; a[k+1]+=r['n']
 rng=random.Random(42)
 def delta(vals):
  a,b,c,d=map(sum,zip(*vals));return 100*(c/d-a/b)
 v=list(groups.values())
 z=sorted(delta(rng.choices(v,k=len(v))) for _ in range(10000))
 print(lang,'pp',delta(v),z[250],z[9749])
