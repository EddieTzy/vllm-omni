import json,statistics as st, random,csv,sys,collections
from pathlib import Path
arms=['base','triton','torchbf']
def read(f,tag):
 for line in open(f,errors='replace'):
  if tag+' {' in line:yield json.JSONDecoder().raw_decode(line.split(tag+' ',1)[1])[0]
rows=collections.defaultdict(dict)
dits={(int(d['seed']),d['mode']):d for d in read('service.log','DITROW')}
for x in read('service.log','E2EROW'):
 if x['i']<0:continue
 d=dits[x['seed'],x['mode']]
 x.update(dit=d['dt'],rtf=x['dt']/x['seconds'],code=d['code'],mel=d['mel'],cache=d['cache_bytes'])
 rows[x['id']][x['mode']]=x
p=[v for v in rows.values() if len(v)==3]
print('complete',len(p),'requests',sum(map(len,rows.values())))
if not p:quit()
for k in ['seed','text','seconds','code','pcm']:print(k,sum(len(set(r[k] for r in v.values()))==1 for v in p))
def thru(p,m):return sum(v[m]['seconds'] for v in p)/sum(v[m]['dt'] for v in p)
def gain(p,m,n):return 100*(thru(p,n)/thru(p,m)-1)
for m in arms:
 print(m,'audio/s',round(thru(p,m),5),*[k+'='+str(round(st.mean(v[m][k] for v in p),5)) for k in ('dt','rtf','dit','text_dt')])
for a,b in [('base','triton'),('base','torchbf'),('triton','torchbf')]:
 print(a,b,'gain',round(gain(p,a,b),3),'faster',*[sum(v[b][k]<v[a][k] for v in p) for k in ['dt','dit']])
 if len(p)==18:
  random.seed(17)
  boot=sorted(gain(random.choices(p,k=18),a,b) for _ in range(10000))
  print('interval',round(boot[250],2),round(boot[9749],2))
if len(p)!=18:quit()
print('orders',collections.Counter(tuple(v.keys()) for v in p))
print('cache',set(v['torchbf']['cache'] for v in p))
Path('requests.json').write_text(json.dumps([v['base'] for v in p]))
if '--quality' in sys.argv:
 scores={(r['id'],r['arm']):r for r in read('score.log','SCORE')}
 stats={(r['id'],r['mode']):r for r in read('voice.log','QUALITY')}
 cos={(int(i),m):float(x) for l in open('voice.log') if l.startswith('COS ') for _,i,m,x in [l.split()]}
 for m in arms:
  rr=[v[m] for v in p]
  for r in rr:
   key=r['id'],m
   s=scores[key];q=stats[key]
   assert s['sha']==r['pcm'] and q['mel']==r['mel']
   r.update(errors=s['errors'],words=s['n'],clip=s['clip'],empty=int(not s['hyp']),cos=cos[key] if m!='base' else 1,mel_error=q['rel'],snr=q['snr'])
  print(m,*[k+'='+str(sum(r[k] for r in rr)) for k in ['errors','words','clip','empty']],*[k+'='+str(round(st.mean(r[k] for r in rr),7)) for k in ['cos','mel_error']], 'median_snr',st.median(r['snr'] for r in rr))
with open('metrics.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=[k for k in p[0]['base'] if k!='text'],extrasaction='ignore')
 w.writeheader()
 for v in p:w.writerows(v.values())
