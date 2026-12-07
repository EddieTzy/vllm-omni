from pathlib import Path
import collections
import json
from math import comb
base=Path(__file__).resolve().parent
def read(f):return list(map(json.loads,f.read_text().splitlines()))
steps=collections.defaultdict(list)
for line in (base/'steps.tsv').read_text().splitlines():
    t,n,b,m=line.split('\t')
    if '-' in t:steps[t].append((int(n),int(b),int(m)))
items=collections.defaultdict(list)
for r in read(base/'rows.jsonl'):items[r['id']].append(r)
assert len(items)==240
s=collections.Counter(); detail=[]
for k,rows in items.items():
    ss=[steps[r['tag']] for r in rows]
    assert all(len(z)==1 and z[0][1]==8 and z==ss[0] for z in ss)
    a,b=([r for r in rows if r['tag'].endswith(arm)] for arm in 'AB')
    assert len(a)==len(b)==2
    target=rows[0]['answer']; ca=a[0]['pred']==target; cb=b[0]['pred']==target
    s['identical_scores_both_repeats']+=a[0]['scores']==a[1]['scores'] and b[0]['scores']==b[1]['scores']
    s['stock_correct']+=ca;s['candidate_correct']+=cb
    s['stock_repeat_correct']+=a[1]['pred']==target;s['candidate_repeat_correct']+=b[1]['pred']==target
    s['losses']+=ca and not cb;s['gains']+=cb and not ca
    s['changed']+=a[0]['pred']!=b[0]['pred']
    detail.append(dict(id=k,gold=target,stock=a[0]['pred'],candidate=b[0]['pred'],stock_scores=a[0]['scores'],candidate_scores=b[0]['scores']))
n=s['losses']+s['gains']
s['mcnemar_exact_two_sided']=min(1,2*sum(comb(n,i) for i in range(min(s['losses'],s['gains'])+1))/2**n)
s['eligible_fixed_c8']=len(items)
(base/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
(base/'per-item.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in detail))
print(s)
