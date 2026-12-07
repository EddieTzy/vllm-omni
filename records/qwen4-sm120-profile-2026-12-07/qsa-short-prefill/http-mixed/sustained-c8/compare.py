import json
from pathlib import Path
from statistics import mean

root=Path(__file__).parent
summary=[json.loads(x) for x in (root/'summary.jsonl').read_text().splitlines()]
metrics={(r['arm'],r['case']):r for r in summary}
assert len(metrics)==8
print('| Input tokens | Pair | Mean TTFT (ms) | P95 TTFT (ms) | Mean end-to-end (ms) | Output tok/s | Requests/s |')
print('|---|---|---:|---:|---:|---:|---:|')
for case,interval in [('within-budget','256–2048'),('mixed-budget','256–3072')]:
    for j in (1,2):
        a,b=(metrics[f'{arm}cont{j}',case] for arm in 'ab')
        def show(k):
            av,bv=a[k],b[k]
            return f'{av:.2f} → {bv:.2f} ({100*(bv/av-1):+.1f}%)'
        print('|',interval,'|',j,'|',' | '.join(show(k) for k in ('mean_ttft_ms','p95_ttft_ms','mean_e2e_ms','output_tokens_per_s','requests_per_s')),'|')
    signatures=[]
    for arm in ['acont1','bcont1','bcont2','acont2']:
        rows=[r for r in map(json.loads,(root/(arm+'.jsonl')).read_text().splitlines()) if r['case']==case]
        signatures.append(sorted((r['id'],r['n'],r['tokens']) for r in rows))
    assert all(sig==signatures[0] for sig in signatures)
print('Steady-state concurrency range:',min(r['mean_concurrency'] for r in summary),max(r['mean_concurrency'] for r in summary))
