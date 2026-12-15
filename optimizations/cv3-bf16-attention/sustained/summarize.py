import csv
import json
from pathlib import Path
import statistics as st

root=Path(__file__).resolve().parent
def q(a,p):
    a=sorted(a)
    if not a:return None
    x=(len(a)-1)*p
    i=int(x)
    return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(x-i)
stats=[]
mem=[]
for tag in ('base1','bf1','bf2','base2'):
    folder=root/tag
    if not (folder/'requests.jsonl').exists():continue
    rows=[]
    for line in (folder/'requests.jsonl').read_text().splitlines():
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:pass
    gpu=list(csv.DictReader((folder/'gpu.csv').open())) if (folder/'gpu.csv').exists() else []
    if gpu:
        mem.append(dict(tag=tag,peak_mib=max(float(g['memory_mib']) for g in gpu),
                        last_mib=float(gpu[-1]['memory_mib']),samples=len(gpu)))
    batches=[]
    if (folder/'batches.jsonl').exists():
        batches=[json.loads(s) for s in (folder/'batches.jsonl').read_text().splitlines()]
    for b in batches:
        group=[r for r in rows if r['phase']==b['phase']]
        ok=[r for r in group if 'error' not in r]
        if not ok:continue
        offset=st.median(r['utc']-r['start'] for r in group)
        gm=[g for g in gpu if b['start']+offset<=float(g['utc'])<=b['end']+offset]
        first=[float(g['memory_mib']) for g in gm if float(g['utc'])<b['start']+offset+30]
        last=[float(g['memory_mib']) for g in gm if float(g['utc'])>b['stop_issuing']+offset-30]
        steady=[r for r in ok if b['start']+15<=r['end']<b['stop_issuing']-15]
        record=dict(tag=tag,engine='bf' if tag.startswith('bf') else 'base',concurrency=int(b['phase'][1:]),
                    n=len(group),errors=len(group)-len(ok),wall_s=b['seconds'],
                    audio_s=sum(r['audio'] for r in ok),
                    throughput=sum(r['audio'] for r in ok)/b['seconds'],
                    steady_throughput=sum(r['audio'] for r in steady)/(b['stop_issuing']-b['start']-30),
                    first_ms=st.mean(r['first'] for r in ok)*1000,
                    first_p95_ms=q([r['first'] for r in ok],.95)*1000,
                    first_p99_ms=q([r['first'] for r in ok],.99)*1000,
                    total_ms=st.mean(r['total'] for r in ok)*1000,
                    total_p95_ms=q([r['total'] for r in ok],.95)*1000,
                    total_p99_ms=q([r['total'] for r in ok],.99)*1000,
                    stall_100ms=sum(r['gap']>.1 for r in ok)/len(ok),
                    stall_200ms=sum(r['gap']>.2 for r in ok)/len(ok),
                    stall_500ms=sum(r['gap']>.5 for r in ok)/len(ok),
                    peak_mib=max(float(g['memory_mib']) for g in gm) if gm else None,
                    first30_median_mib=st.median(first) if first else None,
                    last30_median_mib=st.median(last) if last else None)
        stats.append(record)
(root/'per-boot.json').write_text(json.dumps(stats,indent=2))
(root/'memory.json').write_text(json.dumps(mem,indent=2))
if stats:
    with (root/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
print(json.dumps(dict(per_boot=stats,memory=mem),indent=2))
