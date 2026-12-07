import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import random

root = Path(__file__).parent

def quantile(values, p):
    vals = sorted(values)
    pos = (len(vals)-1)*p
    i = int(pos)
    return vals[i] + (pos-i)*(vals[min(i+1,len(vals)-1)]-vals[i])

def aggregate(rows):
    waves = defaultdict(list)
    for r in rows:
        waves[r["rep"]].append(r)
    duration = sum(max(r['start']+r['e2e'] for r in wave)-min(r['start'] for r in wave) for wave in waves.values())
    return dict(n=len(rows), ttft_mean=mean(r['ttft'] for r in rows)*1000,
                ttft_p50=median(r['ttft'] for r in rows)*1000,
                ttft_p95=quantile([r['ttft'] for r in rows],.95)*1000,
                e2e_mean=mean(r['e2e'] for r in rows)*1000,
                output_tokens_per_s=(32 if rows[0]["case"]=="c4-32out" else 8)*len(rows)/duration)

def main():
    groups=defaultdict(list)
    for fn in sorted(root.glob('*-http.jsonl')):
        for line in fn.read_text().splitlines():
            r=json.loads(line)
            if r['rep'] < (1 if 'treatment' in r else 2):
                continue
            groups[fn.stem.split('-')[0],r['case'],r.get('treatment','boot')].append(r)
    metrics={'/'.join(k):aggregate(v) for k,v in groups.items()}
    paired={}
    rng=random.Random(702)
    for group,case,arm in groups:
        if group!='bpaired' or arm!='a':continue
        stock=groups[group,case,'a']
        cand=groups[group,case,'b']
        reps=sorted({r['rep'] for r in stock})
        if len(reps)!=20 or len(stock)!=len(cand): continue
        waves=lambda rows:[mean(r['ttft'] for r in rows if r['rep']==i) for i in reps]
        a,b=waves(stock),waves(cand)
        pct=lambda x,y:100*(1-sum(y)/sum(x))
        samples=[]
        for _ in range(5000):
            ids=rng.choices(range(len(a)),k=len(a))
            samples.append(pct([a[i] for i in ids],[b[i] for i in ids]))
        paired[case]=dict(mean_ttft_reduction_pct=pct(a,b),
                          paired_bootstrap_95_pct=[quantile(samples,.025),quantile(samples,.975)],
                          faster_pairs=sum(y<x for x,y in zip(a,b)), pairs=len(a),
                          identical_text=sum(x['text']==y['text'] for x,y in zip(sorted(stock,key=lambda r:(r['rep'],r['i'])), sorted(cand,key=lambda r:(r['rep'],r['i'])))))
    obj=dict(metrics=metrics,paired=paired)
    print(json.dumps(obj,indent=2))
if __name__=='__main__': main()
