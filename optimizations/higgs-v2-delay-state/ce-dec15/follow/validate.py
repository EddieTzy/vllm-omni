import sys,json,hashlib,collections
from pathlib import Path
events=[l.split() for l in Path('real.trace').read_text().splitlines() if l.startswith('H2CHECK ')]
print(len(events),'replayed decode steps')
if events:
 n,bad,mx,sz=zip(*[(int(n),int(b),float(m),int(t)) for _,n,b,m,t in events])
 print('total rows',sum(n),'mismatched rows',sum(bad),'max abs diff',max(mx),'elements',sum(sz),'shapes',sorted(set(n)))
 print('nonzero',[(k,v) for k,v in collections.Counter(x for x,y in zip(n,bad) if y).items()])
for g in map(json.loads,open('real.jsonl')):
 k=g['key']
 if k in ['E0','X1','X2','E3']:
  hits=[int(l.split()[-1]) for l in Path('real.trace').read_text().splitlines() if l.startswith('H2REPLAY '+k+' ')]
  print(k,len(hits),'distinct shapes')
