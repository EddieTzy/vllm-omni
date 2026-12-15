import json,statistics as st
from pathlib import Path
def rows(tag,c):
 return sorted((x for x in map(json.loads,Path(tag,'requests.jsonl').open()) if x['phase']==c),key=lambda x:x['seq'])
for c in ('C1','C8'):
 for tag in ('native','bf'):
  a,b=rows('base',c),rows(tag,c)
  assert len(a)==len(b) and all(x['id']==y['id'] for x,y in zip(a,b))
  pairs=[(x,y) for x,y in zip(a,b) if x['audio']==y['audio']]
  print(c,tag,len(pairs),*[round(st.mean(x['total'] for x in side)*1000,2) for side in zip(*pairs)])
