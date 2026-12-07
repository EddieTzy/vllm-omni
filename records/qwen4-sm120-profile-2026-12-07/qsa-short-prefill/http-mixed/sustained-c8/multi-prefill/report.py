from collections import defaultdict
from pathlib import Path
import json
import statistics

def percentile(values, p):
    xs=sorted(values)
    pos=(len(xs)-1)*p
    i=int(pos)
    return xs[i]+(xs[min(i+1,len(xs)-1)]-xs[i])*(pos-i)

for f in sorted(Path(__file__).parent.glob('*cont*.jsonl')):
    if "-http" in f.stem: continue
    cases=defaultdict(list)
    for line in f.read_text().splitlines():
        row=json.loads(line)
        cases[row['case']].append(row)
    for case,rows in cases.items():
        assert sorted(r['id'] for r in rows)==list(range(192))
        by_id={r['id']:r for r in rows}
        left,right=by_id[24]['start'],by_id[176]['start']
        completed=[r for r in rows if left<=r['end']<right]
        middle=[r for r in rows if 24<=r['id']<176]
        overlap=sum(max(0,min(right,r['end'])-max(left,r['start'])) for r in rows)
        print(json.dumps(dict(arm=f.stem,case=case,mean_concurrency=overlap/(right-left),
              mean_ttft_ms=1000*statistics.mean(r['ttft'] for r in middle),
              p95_ttft_ms=1000*percentile([r['ttft'] for r in middle],.95),
              mean_e2e_ms=1000*statistics.mean(r['end']-r['start'] for r in middle),
              output_tokens_per_s=sum(r['tokens'] for r in completed)/(right-left),
              requests_per_s=len(completed)/(right-left))))
