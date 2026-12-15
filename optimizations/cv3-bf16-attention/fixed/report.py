from pathlib import Path
import statistics as st,json,csv
def read(p):return [json.loads(l) for l in p.read_text().splitlines() if l.startswith('{')]
def pct(x):return st.quantiles(x,n=100,method='inclusive')[94]
ids={}
res=[]
for tag in ['native','base','bf']:
 p=Path(tag)
 if not (p/'batches.jsonl').exists():continue
 gpu=list(csv.DictReader(open(p/'gpu.csv')))
 for b in read(p/'batches.jsonl'):
  c=b['phase']
  a=sorted([r for r in read(p/'requests.jsonl') if r['phase']==c],key=lambda x:x['seq'])
  assert len(a)==b['requests']==(64 if c=='C1' else 128)
  assert not any('error' in r for r in a)
  seq=[x['id'] for x in a]
  assert len(set(seq))==64 and ids.setdefault(c,seq)==seq
  first=[x['first']*1000 for x in a];total=[x['total']*1000 for x in a]
  audio=sum(x['audio'] for x in a)
  row=dict(tag=tag,c=c,n=len(a),audio=audio,wall=b['seconds'],throughput=audio/b['seconds'],rtf=st.mean(x['total']/x['audio'] for x in a),first=st.mean(first),first95=pct(first),total=st.mean(total),total95=pct(total),stall100=sum(x['gap']>.1 for x in a),peak=max(float(x['memory_mib']) for x in gpu)/1024)
  row={k:round(v,4) if isinstance(v,float) else v for k,v in row.items()}
  res.append(row);print(*row.values())
if res:
 with open('performance.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
if Path('quality.log').exists():
 q=read(Path('quality.log'))
 for tag in ['native','base','bf']:
  a=[x for x in q if x['tag']==tag]
  for lang in ['zh','en']:
   g=[x for x in a if x['lang']==lang]
   if g:print(tag,lang,len(g),sum(x['err'] for x in g)/sum(len(x['gt']) for x in g),st.mean(x['sim'] for x in g),sum(x['clip'] for x in g),sum(not x['hyp'] for x in g))
