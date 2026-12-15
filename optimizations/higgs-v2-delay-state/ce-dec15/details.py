import statistics as st,json,pathlib
d={g['key']:g['rows'] for g in map(json.loads,open('E.jsonl'))}
for tag in 'BE':
 rows=[v[0] for k,v in d.items() if k.startswith(tag+'-')]
 print(tag,'C1',len(rows),'throughput',sum(x['d'] for x in rows)/sum(x['t'] for x in rows),'RTF',st.mean(x['t']/x['d'] for x in rows))
 for k,v in d.items():
  if k.startswith(tag+'-'):print(k,v[0]['i'],round(v[0]['t'],4),v[0]['d'],v[0]['sha'][:10])
if pathlib.Path('E.trace').exists():
 for k in d:
  shapes={int(r.split()[-1]) for r in open('E.trace') if 'H2REPLAY '+k+' ' in r}
  print(k,len(shapes),sorted(shapes))
