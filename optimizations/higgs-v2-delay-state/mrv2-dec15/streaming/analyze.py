import collections, json, math, random, statistics as st
from pathlib import Path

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

data={}
for a in ('A','B','B2','A2'):
    if not Path(a+'.jsonl').exists(): continue
    for g in map(json.loads,open(a+'.jsonl')):
        c=g['c']
        if not c:continue
        rows=g['rows']
        assert [r['i'] for r in rows]==[(i+(32 if a.endswith('2') else 0))%64 for i in range({1:32,32:128}[c])]
        assert all(0<r['d'] and 0<r['t'] and 0 < r['first'] <= r['t'] for r in rows)
        assert abs(sum(r['d'] for r in rows)/g['wall']-g['rate'])<1e-6
        ts=[r['t'] for r in rows]
        data[c,a]=(g['rate'],st.mean(ts),sorted(ts)[math.ceil(len(ts)*0.95)-1],st.mean(r['t']/r['d'] for r in rows),st.mean(r['d'] for r in rows),g['wall'],len(rows)/g['wall'])
        first=[r['first'] for r in rows]
        gaps=[deficit(r) for r in rows]
        data[c,a]+=(st.mean(first),p95(first),p95(gaps),*(st.mean(g>b for g in gaps) for b in (.1,.2,.5)))
        print(c,a,' '.join(f'{n:.4f}' for n in data[c,a]))
        data[c,a,'rows']=rows
for c in (32,1):
    if (c,'A2') not in data:continue
    A,B=([st.mean(v) for v in zip(data[c,a],data[c,a+'2'])] for a in 'AB')
    print('C',c,'A B delta')
    for m,x,y in zip(('audio/s','mean','P95','RTF','duration','wall','req/s','first','firstP95','deficitP95','stall100','stall200','stall500'),A,B):
        print(m,round(x,4),round(y,4),round(100*(y/x-1),2) if x else None)
    for s in ('','2'):
        print('throughput delta',100*(data[c,'B'+s][0]/data[c,'A'+s][0]-1))
        print('PCM matches',sum(a['sha']==b['sha'] for a,b in zip(data[c,'A'+s,'rows'],data[c,'B'+s,'rows'])))
if not Path('scores.jsonl').exists(): quit()
scores=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0,0,0]))
seen=set()
for r in map(json.loads,open('scores.jsonl')):
    tag=(r['arm'],r['c'],r['j'])
    assert tag not in seen and r['sha']==data[r['c'],r['arm'],'rows'][r['j']]['sha']
    seen.add(tag)
    z=scores[r['c'],r['lang']][r['i']]
    t=int(r['arm'][0]=='B')*2
    z[t]+=r['edits'];z[t+1]+=r['n']
print(len(seen),'scores')
rng=random.Random(20261215)
for k,byid in scores.items():
    v=list(byid.values())
    e,n,f,m=map(sum,zip(*v))
    if not n or n!=m:continue
    def delta(rows):
        a,b,c,d=map(sum,zip(*rows))
        return 100*(c-a)/b
    diff=sorted(delta(rng.choices(v,k=len(v))) for _ in range(10000))
    print(k,len(v),e,n,f,m,round(100*e/n,3),round(100*f/m,3),'delta pp',round(delta(v),3),'prompt-only 95%',round(diff[249],3),round(diff[9749],3))
