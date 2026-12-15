import json, math, statistics as st, random
from pathlib import Path

arms = ['B','E','X','X2','E2','B2']
def p95(xs):
    return sorted(xs)[math.ceil(len(xs)*.95)-1]
def deficit(row):
    size=0
    late=0
    for arrival,n in row['arrivals']:
        late=max(late,arrival-row['first']-size/48000)
        size+=n
    assert size==round(row['d']*48000)
    return late

raw={}
for arm in arms:
    path=Path(arm+'.jsonl')
    if not path.exists():continue
    for g in map(json.loads,path.open()):
        if not g['c']:continue
        rows=g['rows']
        assert [r['i'] for r in rows]==[(i+(32 if arm.endswith('2') else 0))%64 for i in range({1:32,32:128}[g['c']])]
        assert abs(sum(r['d'] for r in rows)/g['wall']-g['rate'])<1e-6
        assert (arm,g['key']) not in raw
        raw[arm,g['key']]=g
def metrics(g):
    rows=g['rows']
    ts=[r['t'] for r in rows]
    vals=dict(audio_s=g['rate'],rps=len(rows)/g['wall'],RTF=st.mean(r['t']/r['d'] for r in rows),mean_s=st.mean(ts),p95_s=p95(ts),duration=st.mean(r['d'] for r in rows))
    if g['key'].startswith('pcm'):
        first=[r['first'] for r in rows]
        gaps=[deficit(r) for r in rows]
        vals.update(first_ms=st.mean(first)*1000,first95_ms=p95(first)*1000,gap95_ms=p95(gaps)*1000,stall100_pct=100*st.mean(g>.1 for g in gaps))
    return vals
print('requests',sum(len(g['rows']) for g in raw.values()))
for key in ['pcm32','wav32','pcm1','wav1']:
    print(key)
    avg={}
    for a in 'BEX':
        stats=[metrics(raw[arm,key]) for arm in [a,a+'2'] if (arm,key) in raw]
        if not stats:continue
        print(a,'boot rates',*[round(v['audio_s'],3) for v in stats])
        avg[a]={k:st.mean(v[k] for v in stats) for k in stats[0]}
        print(' '.join(f'{k}={v:.4f}' for k,v in avg[a].items()))
    for l,r in ['BE','EX','BX']:
        if l in avg and r in avg:
            print(l+'->'+r,' '.join(f'{k}={100*(avg[r][k]/v-1):+.2f}%' for k,v in avg[l].items() if v and k!='stall100_pct'))
if not Path('scores.jsonl').exists():quit()
scores={}
for r in map(json.loads,open('scores.jsonl')):
    tag=r['arm'],r['key'],r['j']
    assert tag not in scores and raw[tag[:2]]['rows'][tag[2]]['sha']==r['sha']
    scores[tag]=r
assert len(scores)==1920
rng=random.Random(20261215)
for key in ['pcm32','wav32','pcm1','wav1']:
    for lang in ['en','zh']:
        groups={}
        for (arm,k,j),r in scores.items():
            if k!=key or r['lang']!=lang: continue
            row=groups.setdefault(r['i'],[0]*6)
            col='BEX'.index(arm[0])*2
            row[col]+=r['edits']
            row[col+1]+=r['n']
        v=list(groups.values())
        b,n,e,m,x,o=map(sum,zip(*v))
        assert n==m==o
        print(key,lang,'B/E/X edits',b,e,x,'denom',n,'pct',*[round(100*z/n,3) for z in [b,e,x]])
        for a,c in [(0,2),(2,4)]:
            ds=[]
            for _ in range(5000):
                z=rng.choices(v,k=len(v))
                ds.append(100*sum(t[c]-t[a] for t in z)/sum(t[1] for t in z))
            ds.sort()
            print('delta pp prompt bootstrap 95%',round(ds[124],3),round(ds[4874],3))
