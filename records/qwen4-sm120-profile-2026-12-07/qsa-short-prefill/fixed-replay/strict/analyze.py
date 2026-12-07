import collections
import json
from math import comb
from pathlib import Path
p=Path(__file__).resolve().parent
previous=p.parent
prev_http=previous.parent/'q4-validation'
if not prev_http.exists(): prev_http=previous.parent/'http-quality'
def read(f):return list(map(json.loads,f.read_text().splitlines()))
orig={r['id'] for r in read(prev_http/'a1-quality.jsonl')}
steps=collections.defaultdict(list)
for l in (p/'steps.tsv').read_text().splitlines():
    tag,n,b,m=l.split('\t')
    if '-' in tag:steps[tag].append((int(n),int(b),int(m)))
groups=collections.defaultdict(list)
for r in read(p/'rows.jsonl'):groups[r['id']].append(r)
assert len(groups)==640
stats={};detail=[]
for cohort in ('original','holdout'):
    s=collections.Counter()
    for k,rs in groups.items():
        if (k in orig)!=(cohort=='original'):continue
        a,b=([r for r in rs if r['tag'].endswith(arm)] for arm in 'AB')
        assert len(a)==len(b)==2
        ss=[steps[r['tag']] for r in rs]
        s['fixed_c8']+=all(z==ss[0] and len(z)==1 and z[0][1]==8 for z in ss)
        s['recorded_eligible']+=bool(ss[0])
        s['identical_scores_both_repeats']+=a[0]['scores']==a[1]['scores'] and b[0]['scores']==b[1]['scores']
        target=rs[0]['answer']
        ca=[r['pred']==target for r in a]
        cb=[r['pred']==target for r in b]
        s['stock_correct']+=ca[0];s['candidate_correct']+=cb[0]
        s['stock_repeat_correct']+=ca[1];s['candidate_repeat_correct']+=cb[1]
        s['losses']+=ca[0] and not cb[0];s['gains']+=cb[0] and not ca[0]
        s['changed']+=a[0]['pred']!=b[0]['pred']
        detail.append(dict(id=k,cohort=cohort,n=a[0]['n'],stock=a[0]['pred'],candidate=b[0]['pred'],gold=target,stock_scores=a[0]['scores'],candidate_scores=b[0]['scores']))
    n=s['losses']+s['gains']
    s['mcnemar_exact_two_sided']=min(1,2*sum(comb(n,i) for i in range(min(s['losses'],s['gains'])+1))/2**n)
    stats[cohort]=dict(s)
print(json.dumps(stats,indent=2))
(p/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
(p/'per-item.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in detail))
