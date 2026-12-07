import collections,json,re,statistics
from pathlib import Path

def load(p):
    return list(map(json.loads,p.read_text().splitlines()))
def metrics(p):
    out={}
    for line in p.read_text().splitlines():
        k,v=line.rsplit(' ',1)
        out[k]=float(v)
    return out
for c in (1,4,16):
    by={}
    for arm in ['stock','mtp']:
        p=Path(f'{arm}-c{c}.jsonl')
        if not p.exists():continue
        rows=load(p)
        if not rows: continue
        by[arm]={r['id']:r for r in rows}
        tpot=[1000*(r['end']-r['first'])/(r['output']-1) for r in rows if r['first'] and r['output']>1]
        ttft=[1000*(r['first']-r['start']) for r in rows if r['first']]
        print(arm,c,'requests, tokens, tok/s, median request TPOT ms, median TTFT ms, mean request s, stop counts',len(rows),sum(r['output'] for r in rows),round(sum(r['output'] for r in rows)/(max(r['end'] for r in rows)-min(r['start'] for r in rows)),2),round(statistics.median(tpot),3),round(statistics.median(ttft),1),round(statistics.mean(r['end']-r['start'] for r in rows),2),dict(collections.Counter(r['reason'] for r in rows)))
    af=Path(f'mtp-c{c}-after.txt')
    if af.exists():
        a,b=metrics(af),metrics(Path(f'mtp-c{c}-before.txt'))
        ds={k:a[k]-b.get(k,0) for k in a}
        def total(name):
            return sum(v for k,v in ds.items() if k.partition('{')[0]==f'vllm:spec_decode_num_{name}_total')
        d,t,h=map(total,['drafts','draft_tokens','accepted_tokens'])
        if d and t:print('drafts/proposed/accepted, fraction, accepted/round:',d,t,h,round(h/t,3),round(h/d,3))
        if d:
            pos={re.search(r'position="(\d+)"',k)[1]:round(v/d,4) for k,v in ds.items() if 'accepted_tokens_per_pos_total' in k}
            print('per-position unconditional',pos)
    if len(by)==2:
        a,b=by.values();assert a.keys()==b.keys() and all(a[i]['input']==b[i]['input'] for i in a)
        print('identical text hashes',sum(a[i]['hash']==b[i]['hash'] for i in a),'/',len(a))
p=Path('phases.tsv')
if p.exists():
    phases=collections.defaultdict(list)
    for line in p.read_text().splitlines():
        c,*v=line.split(); phases[int(c)].append(list(map(float,v)))
    for c,s in sorted(phases.items()):
        print('K=2 phases',c,len(s),[round(statistics.median(a),3) for a in zip(*s)])
