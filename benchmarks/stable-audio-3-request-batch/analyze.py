import ast, json, wave, statistics as st
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
def load(boot):
    return [json.loads(s) for s in (root/f'http-{boot}.log').read_text().splitlines()]
def signature(job):
    return [r['sha'] for r in sorted(job['rows'],key=lambda r:r['i'])]
def pcm(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(float)
rows=[]
for steps in (8,50):
    def metrics(boots):
        jobs=[j for b in boots for j in load(b) if j['steps']==steps and j['name']=='measure']
        walls=[max(r['end'] for r in j['rows'])-min(r['start'] for r in j['rows']) for j in jobs]
        lat=[r['end']-r['start'] for j in jobs for r in j['rows']]
        return dict(pair_s=st.median(walls),audio_s=12*len(jobs)/sum(walls),first_s=st.median(min(r['end'] for r in j['rows'])-min(r['start'] for r in j['rows']) for j in jobs),p50_s=st.median(lat),rtf=st.median(lat)/6)
    r={'steps':steps,'baseline':metrics(['a1','a2']),'prototype':metrics(['b1','b2']),'candidate':metrics(['c1','c2'])}
    for i in (0,1):
        x=pcm(root/f'a1-warm-{steps}-{i}.wav')
        y=pcm(root/f'c1-warm-{steps}-{i}.wav')
        r[f'corr{i}']=np.corrcoef(x,y)[0,1]
    rows.append(r)
    for b in ('a1','a2','b1','b2','c1','c2'):
        matched=[signature(j) for j in load(b) if j['steps']==steps and j['name'] in ('warm','reverse','measure')]
        assert len(set(map(tuple,matched)))==1
for b in ('a1','a2','b1','b2','c1','c2'):
    j={j['name']:signature(j) for j in load(b) if j['steps']==8}
    assert j['changed'][0]==j['warm'][0] and j['changed'][1]!=j['warm'][1]
for s in (8,50):
    def get(b):return signature(next(x for x in load(b) if x['steps']==s and x['name']=='warm'))
    assert get('c1')==get('c2')==get('b1')==get('b2') and get('a1')==get('a2')
def mixed(b):return signature(next(x for x in load(b) if x['name']=='mixed'))
assert mixed('a1')==mixed('c1')==mixed('c2')
result=dict(measured=rows)
print(json.dumps(result,indent=2))
