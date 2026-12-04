from pathlib import Path
import numpy as np, json, hashlib, wave, re, ast
from collections import Counter
root=Path(__file__).resolve().parent
def pct(x,p=50):return float(np.percentile(x,p))
rows=[json.loads(r) for r in (root/'http-quality.log').read_text().splitlines()]
assert len(rows)==120
clap=json.loads((root/'clap.json').read_text())
cases=[]
for r in clap:
 i,s,k=[r[q] for q in ('index','seed','steps')]
 pcms=[]
 for name in ['single','batch','partner']:
    path=root/f'{name}-{i}-{s}-{k}.wav'
    row=next(y for y in rows if (y['index'],y['seed'],y['steps'],y['name'])==(i,s,k,name))
    assert row['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    with wave.open(str(path)) as w:pcms.append(np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(float))
 a,b,c=pcms
 assert np.array_equal(b,c)
 scores=np.array(r['scores'])
 rms=lambda v:np.sqrt(np.mean(v*v))
 cases.append(dict(index=i,seed=s,steps=k,pcm_corr=float(np.corrcoef(a,b)[0,1]),b1b2_equal=bool(np.array_equal(a,b)),level_change_db=float(20*np.log10(rms(b)/rms(a))),clipping=[float(np.mean(np.abs(x)>=32767)) for x in (a,b)],text_scores=list(scores[:2,i]),top1=list(map(int,scores[:2].argmax(axis=1))),audio_cos=r['pair_similarity'],partner_equal=True))
lat=[r for r in rows if r['name']=='single-latency']
dt=lambda r:(r['end']-r['start'])*1000
ms=[pct([dt(x) for x in lat if x['ms']==setting]) for setting in (0,25)]
delta=[np.mean([dt(x) for x in lat if x['ms']==25 and x['block']==g])-np.mean([dt(x) for x in lat if x['ms']==0 and x['block']==g]) for g in range(12)]
srv=(root/'server-quality.log').read_text()
shapes=[ast.literal_eval(s) for s in re.findall('SA3_ROWS (\\[.*?\\])',srv)]
assert Counter(map(len,shapes))=={1:75,2:24}
# Each admission line precedes its pipeline invocation; order fixed: dummy, warm0, warm25, 48 timed, quality.
events=[]; last=None
for line in srv.splitlines():
 m=re.search(r'admission wait done waiting=(\d+).*?waited_ms=([\d.]+)',line)
 if m: last=[int(m[1]),float(m[2])]
 if 'SA3_ROWS [' in line:
    events.append(last); last=None
timed=events[3:51]
assert len(timed)==48 and all((w is None)==(r['ms']==0) for w,r in zip(timed,lat))
waits=[w[1] for w in timed if w]
result=dict(cases=cases,single_latency=dict(median_ms=ms,median_block_delta_ms=pct(delta),blocks=delta,admission_wait_ms=waits))
(root/'results.json').write_text(json.dumps(result,indent=2))
for k in (8,50,None):
 cs=[x for x in cases if not k or x['steps']==k]
 ts=np.array([x['text_scores'] for x in cs])
 print(k,'clap means',ts.mean(0),'top1',[sum(x['top1'][side]==x['index'] for x in cs) for side in (0,1)],'audio min+median',min(x['audio_cos'] for x in cs),pct([x['audio_cos'] for x in cs]),'corr min+median',min(x['pcm_corr'] for x in cs),pct([x['pcm_corr'] for x in cs]),'abs level max',max(abs(x['level_change_db']) for x in cs),'worst CLAP text',min(ts[:,1]-ts[:,0]))
print('lat',ms,pct(delta),pct(waits),'wins',sum(d>0 for d in delta),'range',min(delta),max(delta))
print('worst',min(cases,key=lambda x:x['audio_cos']),min(cases,key=lambda x:x['pcm_corr']))
