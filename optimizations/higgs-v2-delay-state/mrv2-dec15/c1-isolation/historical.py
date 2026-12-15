import json,statistics as st
from pathlib import Path
root=Path('../streaming') if Path('../streaming').is_dir() else Path('../bstream37')
for a,b in [('A','B'),('A2','B2')]:
 pairs=[next(g['rows'] for g in map(json.loads,open(root/(k+'.jsonl'))) if g['c']==1) for k in (a,b)]
 assert all(x['i']==y['i'] for x,y in zip(*pairs))
 for metric,fun in [('first',lambda r:r['first']),('RTF',lambda r:r['t']/r['d']),('after first',lambda r:r['t']-r['first'])]:
  u,v=([fun(x) for x in rows] for rows in pairs)
  print(a,b,metric,round(st.mean(u),4),round(st.mean(v),4),sum(y<x for x,y in zip(u,v)))
for lang,target in [('en',28),('zh',27)]:
 for label in 'AB':
  rows=[x for x in map(json.loads,open(root/'scores.jsonl')) if x['c']==1 and x['arm'][0]==label and x['lang']==lang]
  print(lang,label,'total edits',sum(x['edits'] for x in rows),'at',target,sum(x['edits'] for x in rows if x['i']==target))
