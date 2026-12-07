import json
from pathlib import Path
p=Path(__file__).resolve().parent
q=p.parents[1]/'q4-validation'
if not q.exists(): q=p.parents[1]/'http-quality'
def read(f):return [json.loads(x) for x in f.read_text().splitlines()]
strict=[r for r in read(p/'per-item.jsonl') if r['cohort']=='original']
lost={r['id'] for r in strict if r['stock']==r['gold'] and r['candidate']!=r['gold']}
for i in [1,2]:
    a,b=({r['id']:r for r in read(q/f'{arm}{i}-quality.jsonl')} for arm in 'ab')
    http={k for k in a if a[k]['pred']==a[k]['answer'] and b[k]['pred']!=b[k]['answer']}
    print(f'HTTP pair {i}: {len(http&lost)}/{len(http)} losses also reproduced at strict C8',sorted(http&lost))
for r in strict:
    if r['id'] not in lost:continue
    print(r['id'],r['gold'],r['candidate'],tuple(round(s[r['gold']]-max(v for k,v in s.items() if k!=r['gold']),3) for s in (r['stock_scores'],r['candidate_scores'])))
