import collections
import json
import statistics
import sys
from pathlib import Path

path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
steps=[(float(ts),int(n),int(m),float(ms)) for ts,n,m,ms in (line.split() for line in (path/'steps.tsv').read_text().splitlines())]
for c in (1,4,16):
    p=path/f'c{c}.jsonl'
    if not p.exists():continue
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    if not rows:continue
    start=min(r['start'] for r in rows)
    end=max(r['end'] for r in rows)
    batches=[r for r in steps if start<=r[0]<=end]
    eligible=[r for r in batches if r[2]>=512]
    elapsed=sum(r[3] for r in batches)
    hit_elapsed=sum(r[3] for r in eligible)
    ttft=[(r['first']-r['start'])*1000 for r in rows if r['first'] is not None]
    def desc(k):
        arr=[r[k] for r in rows]
        return [min(arr),statistics.median(arr),max(arr)]
    print(json.dumps(dict(c=c,requests=len(rows),input_min_median_max=desc('input'),output_min_median_max=desc('output'),finish=dict(collections.Counter(r['reason'] for r in rows)),mean_ttft_ms=round(statistics.mean(ttft),2),median_ttft_ms=round(statistics.median(ttft),2),output_tps=round(sum(r['output'] for r in rows)/(end-start),2),steps=len(batches),eligible_steps=len(eligible),eligible_rows=[r[2] for r in eligible],total_forward_ms=round(elapsed,1),eligible_forward_ms=round(hit_elapsed,1),eligible_forward_pct=round(100*hit_elapsed/elapsed,3) if elapsed else None)))
