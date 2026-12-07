import json
import random
import statistics
import sys
from pathlib import Path

def stats(case):
    c=case['c']
    rows=case['rows']
    rng=random.Random(7735)
    lengths=[]
    for row in sorted(rows):
        length=rng.randint(1536,3584)
        for _ in range(length): rng.randrange(1000,30000)
        assert row[1]==rng.randint(4,12)
        lengths.append(length)
    elapsed=max(r[4] for r in rows)-min(r[2] for r in rows)
    first=[(r[3]-r[2])*1000 for r in rows]
    return [sum(lengths)/elapsed,sum(r[1] for r in rows)/elapsed,statistics.mean(first),statistics.quantiles(first,n=20,method='inclusive')[18],statistics.mean((r[4]-r[2])*1000 for r in rows)]

arms={}
for p in sys.argv[1:]:
    cases=map(json.loads,Path(p).read_text().splitlines())
    arms[Path(p).stem]={case['c']:stats(case) for case in cases}
print('C arm input_tok/s output_tok/s mean_TTFT_ms p95_TTFT_ms mean_E2E_ms')
for c in (1,4,16):
    for a, data in arms.items():
        print(c,a,*[round(x,2) for x in data[c]])
    if len(arms)==4:
        for name, aa, bb in [('first',['a1'],['b1']),('second',['a2'],['b2']),('two-start mean',['a1','a2'],['b1','b2'])]:
            print('delta %',c,name,*[round(100*(statistics.mean(arms[b][c][i] for b in bb)/statistics.mean(arms[a][c][i] for a in aa)-1),2) for i in range(5)])
