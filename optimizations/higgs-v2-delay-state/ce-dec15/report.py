import json,pathlib,statistics as st,sys,math
for tag in sys.argv[1:]:
 p=pathlib.Path(tag+'.jsonl')
 if not p.exists(): continue
 groups={}
 controlled={}
 print(tag)
 for b in map(json.loads,p.read_text().splitlines()):
  k=b['key']; r=b['rows']; n=len(r)
  if 'warm' in k:continue
  if n==1:
   controlled.setdefault(k[0],{})[k.split('-')[1]]=r[0];continue
  assert n==128
  assert abs(sum(x['d'] for x in r)/b['wall']-b['rate'])<1e-7
  ts=[x['t'] for x in r]
  v=(b['rate'],n/b['wall'],st.mean(ts),sorted(ts)[math.ceil(n*.95)-1],st.mean(x['t']/x['d'] for x in r),st.mean(x['d'] for x in r))
  groups.setdefault(k[0],[]).append(v)
  print(k,*[round(a,4) for a in v])
 for arm,ss in controlled.items():
  print(arm,'C1 PCM',sum(x['sha']==controlled['B'][j]['sha'] for j,x in ss.items() if j in controlled['B']),len(ss),'mean',round(st.mean(x['t'] for x in ss.values()),4))
 for arm,runs in groups.items():
  print(arm,'mean',*[round(st.mean(z),4) for z in zip(*runs)],'paired throughput %',[round((a[0]/b[0]-1)*100,2) for a,b in zip(runs,groups['B'])])
