import collections,json,statistics as st,math
from pathlib import Path
orig=Path('../scores.jsonl')
scores=collections.defaultdict(lambda:[[],[]])
for x in map(json.loads,orig.open()):
 if x['lang']=='zh':scores[x['i']][int(x['key'][0]=='E')].append(x['edits'])
for i,(b,e) in sorted(scores.items(),key=lambda kv:sum(kv[1][0])-sum(kv[1][1])):
 print(i,b,e,sum(e)-sum(b))
for phase in ('B0','E1','E2','B3'):
 t=[x for x in map(json.loads,orig.open()) if x['key']==phase and x['lang']=='zh']
 print(phase,sum(x['edits'] for x in t),sum(x['n'] for x in t))
if not Path('real.jsonl').exists():quit()
seeded=collections.defaultdict(dict)
grp=collections.defaultdict(list)
for g in map(json.loads,open('real.jsonl')):
 k=g['key']; rows=g['rows']
 if '-' in k:
  seeded[rows[0]['i']][k[0]]=rows[0];continue
 if len(rows)!=128:continue
 ts=[r['t'] for r in rows]
 assert [r['i'] for r in rows]==[(j+(32 if int(k[1])>=2 else 0))%64 for j in range(128)]
 assert abs(sum(r['d'] for r in rows)/g['wall']-g['rate'])<1e-6
 a=[g['rate'],128/g['wall'],st.mean(ts),sorted(ts)[121],st.mean(r['t']/r['d'] for r in rows),st.mean(r['d'] for r in rows)]
 print(k,*map(lambda x:round(x,4),a));grp[k[0]].append(a)
for arm,vs in grp.items(): print(arm,'mean',*[round(st.mean(v),4) for v in zip(*vs)])
for key,vs in seeded.items():
 if len(vs)==2: print('pair',key,vs['B']['sha']==vs['E']['sha'],vs['B']['d'],vs['E']['d'])
