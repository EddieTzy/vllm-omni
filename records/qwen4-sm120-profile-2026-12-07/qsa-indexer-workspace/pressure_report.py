import json
import math
from pathlib import Path
from statistics import median
def summary(path):
    lines = path.read_text().splitlines()
    requests=[json.loads(s) for s in lines if s.startswith('{')]
    assert sorted(r['id'] for r in requests)==list(range(56))
    seconds=max(r['end'] for r in requests)-min(r['start'] for r in requests)
    tokens=sum(r['tokens'] for r in requests)
    controls=[s for s in lines if s.startswith(('before ','after '))]
    def percentile(xs,q):
        xs=sorted(xs)
        return round(1000*xs[math.ceil(len(xs)*q)-1],2)
    ttfts=[r['ttft'] for r in requests]
    latency=[r['end']-r['start'] for r in requests]
    return dict(requests=len(requests),completion_tokens=tokens,
                output_tps=round(tokens/seconds,2), ttft_p50_ms=percentile(ttfts,.5),
                ttft_p95_ms=percentile(ttfts,.95), latency_p50_ms=percentile(latency,.5),
                latency_p95_ms=percentile(latency,.95),preemption_samples=controls)
if __name__=='__main__':
    for path in sorted(Path('.').glob('*press*-client.log')):
        print(path, json.dumps(summary(path)))
