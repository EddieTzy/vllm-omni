import collections
import gzip
import json
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parent
runs={}
for arm in ('a1','b1','a2','b2'):
    data=collections.defaultdict(list)
    for line in (root/(arm+'.jsonl')).read_text().splitlines():
        row=json.loads(line)
        if row['rep']>0:
            data[row['name']].append(row)
    assert all(len(x)==6 for x in data.values()) and len(data)==6
    runs[arm]=data
summary={}
for key in runs['a1']:
    med={arm:round(1000*median(r['elapsed'] for r in data[key]),3) for arm,data in runs.items()}
    ratios=[round(100*(1-med['b'+i]/med['a'+i]),2) for i in '12']
    # Compare one representative repeat per boot, also record run-to-run variability.
    pairs={}
    for a,b in [('a1','b1'),('a2','b2'),('a1','a2'),('b1','b2')]:
        x,y=runs[a][key][0],runs[b][key][0]
        shared=[abs(xlog[k]-ylog[k]) for xlog,ylog in zip(x['tops'],y['tops']) for k in set(xlog)&set(ylog)]
        pairs[a+b]=dict(top1_matches=sum(i==j for i,j in zip(x['tokens'],y['tokens'])),rows=len(x['tokens']),max_common_logprob_diff=round(max(shared),4) if shared else None)
    summary[key]=dict(median_ms=med,latency_reduction_pct=ratios,output_checks=pairs)
    print(key,med,ratios,[(v['top1_matches'],v['rows']) for v in pairs.values()])
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for path in sorted((root/'traces').rglob('*.pt.trace.json.gz')):
    events=json.load(gzip.open(path,'rt'))['traceEvents']
    times=collections.Counter();counts=collections.Counter()
    for e in events:
        if e.get('cat')=='kernel':
            name=e['name']
            times[name]+=e['dur'];counts[name]+=1
    for name,t in times.most_common():
        if 'qsa_sparse_paged_gqa_splitk' in name or 'flash_fwd' in name.lower():
            print(path.parent.name,counts[name],round(t/1000,3),name[:180])
