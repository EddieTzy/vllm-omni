import collections
import json
from pathlib import Path
p=Path(__file__).resolve().parent
rows=[json.loads(t) for t in (p/'bd-http.jsonl').read_text().splitlines()]
steps=[json.loads(t) for t in (p/'scheduler.jsonl').read_text().splitlines()]
report={}
for case in ['single','burst','staggered']:
    shape=collections.Counter()
    for rep in range(2,6):
        rs=[r for r in rows if r['case']==case and r['rep']==rep]
        lo=min(r['start'] for r in rs)
        hi=max(r['start']+r['e2e'] for r in rs)
        for s in steps:
            if lo<=s['clock']<=hi:
                shape[s['qtokens']-s['decode_tokens'],s['ndecode'],s['dense']]+=1
    total=sum(n*count for (n,d,e),count in shape.items())
    hit=sum(n*count for (n,d,e),count in shape.items() if e)
    report[case]=dict(captured_prefill_tokens=total,eligible_tokens=hit,counts=[dict(prefill_tokens=n,decode_rows=d,eligible=e,calls=v) for (n,d,e),v in sorted(shape.items())])
    print(case,hit,total,shape)
(p/'scheduler-summary.json').write_text(json.dumps(report,indent=2)+'\n')
