import collections
import json
import statistics
from pathlib import Path

base=Path(__file__).resolve().parent
def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]
prev=base.parent/'q4-validation'
if not prev.exists():
    prev=base.parent/'http-quality'
historical={}
for i in (1,2):
    a,b=({x['id']:x for x in read(prev/f'{arm}{i}-quality.jsonl')} for arm in ('a','b'))
    historical[i]={k for k in a if a[k]['pred']==a[k]['answer'] and b[k]['pred']!=b[k]['answer']}
historical_len={r['id']:r['n'] for r in read(prev/'a1-quality.jsonl')}
groups=collections.defaultdict(list)
steps=collections.defaultdict(list)
for l in (base/'steps.tsv').read_text().splitlines():
    tag,n,b,m=l.split('\t')
    if '-' in tag:steps[tag].append([int(n),int(b),int(m)])
for r in read(base/'rows.jsonl'):
    groups[r['size'],r['id']].append(r)
out={}
detail=[]
for size in (1,8):
    sub={id:ls for (s,id),ls in groups.items() if s==size}
    assert len(sub)==320
    stats=collections.Counter()
    deltas=[]
    for id,ls in sub.items():
        assert len(ls)==4
        a,b=([r for r in ls if r['tag'].endswith(arm)] for arm in 'AB')
        assert len(a)==len(b)==2
        answer=a[0]['answer']
        assert all(x['n']==historical_len[id] for x in ls)
        signatures=[steps[x['tag']] for x in ls]
        assert all(signatures)
        same=all(s==signatures[0] for s in signatures)
        within=all(v[0]['scores']==v[1]['scores'] for v in (a,b))
        stats['matching_schedules']+=same
        stats['identical_scores_within_both_arms']+=within
        def margin(x):return x['scores'][answer]-max(v for k,v in x['scores'].items() if k!=answer)
        x,y=a[0],b[0]
        d=margin(y)-margin(x)
        deltas.append(d)
        loss=x['pred']==answer and y['pred']!=answer
        gain=x['pred']!=answer and y['pred']==answer
        for arm,v in [('A',a),('B',b)]:
            for j,r in enumerate(v):
                stats[f'{arm}{j}_correct']+=r['pred']==answer
            stats[f'{arm}_repeat_flips']+=v[0]['pred']!=v[1]['pred']
        if same:
            stats['matched_stock_correct']+=x['pred']==answer
            stats['matched_dense_correct']+=y['pred']==answer
        stats['losses']+=loss;stats['gains']+=gain
        stats['changed']+=x['pred']!=y['pred']
        for i,ids in historical.items():
            if id in ids:
                stats[f'http_pair{i}_losses_replayed']+=1
                stats[f'http_pair{i}_losses_reproduced']+=loss
        detail.append(dict(size=size,id=id,answer=answer,stock=x['pred'],dense=y['pred'],stock_margin=margin(x),dense_margin=margin(y),margin_delta=d,matching_schedules=same,identical_repeated_scores=within,stock_scores=x['scores'],dense_scores=y['scores']))
    out[str(size)]=dict(n=len(sub),**stats,median_margin_delta=statistics.median(deltas))
print(json.dumps(out,indent=2))
(base/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
(base/'per-item.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in detail))
