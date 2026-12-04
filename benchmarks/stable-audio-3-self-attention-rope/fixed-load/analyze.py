import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
boots = ('a1','b1','b2','a2')
def p95(xs):
    xs = sorted(xs)
    lo, frac = divmod((len(xs)-1)*.95,1)
    return xs[int(lo)]*(1-frac)+xs[int(lo)+1]*frac
def summarize():
    reqs = [r for b in boots for r in map(json.loads,(root/f'http-{b}.jsonl').read_text().splitlines())]
    hashes = defaultdict(set)
    for r in reqs: hashes[(r['duration'],r['steps'])].add(r['sha'])
    assert all(len(v)==1 for v in hashes.values())
    server = json.loads((root/'pipeline.json').read_text())
    result=[]
    for duration,steps in [(6,8),(6,50),(30,50)]:
        for c in (4,8):
            parts={}
            for b in boots:
                rs=[r for r in reqs if (r['c'],r['duration'],r['steps'],r['boot'],r['kind'])==(c,duration,steps,b,'measure')]
                assert sorted(r['i'] for r in rs)==list(range(16))
                begin=min(r['start'] for r in rs)
                end=max(r['end'] for r in rs)
                spans=[(s,e,n) for s,e,n in server[b]['calls'] if begin<=s<=e<=end]
                assert sum(n for s,e,n in spans)==len(rs)
                parts[b]=dict(wall=end-begin,lat=[r['end']-r['start'] for r in rs],calls=len(spans),
                              prompts=dict(Counter(n for s,e,n in spans)),service=sum(e-s for s,e,n in spans))
            arms=[]
            for names in [('a1','a2'),('b1','b2')]:
                ps=[parts[b] for b in names]
                lat=ps[0]['lat']+ps[1]['lat']
                arms.append(dict(audio_s=32*duration/sum(p['wall'] for p in ps),p50=median(lat),p95=p95(lat),rtf=median(lat)/duration))
            paired=[(parts[a]['wall']/parts[b]['wall']-1)*100 for a,b in [('a1','b1'),('a2','b2')]]
            result.append(dict(duration=duration,steps=steps,c=c,baseline=arms[0],candidate=arms[1],gain=(arms[1]['audio_s']/arms[0]['audio_s']-1)*100,paired=paired,parts=parts))
    return result
if __name__=='__main__': print(json.dumps(summarize(),indent=2))
