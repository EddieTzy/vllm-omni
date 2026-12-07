from pathlib import Path
import collections, gzip, json
import numpy as np

src=Path('/workspace/q4-moe-ab')
routes=np.load(src/'decode-routes.npz')['experts']
report={}
for c in (1,2,4,8):
    rows=routes[:c].transpose(1,2,0,3).reshape(-1,c*8)
    active=np.array([len(set(row.tolist())) for row in rows])
    report[f'C{c}']=dict(assignments=c*8,groups=len(active),median_distinct=float(np.median(active)),
                           mean_distinct=float(active.mean()),excess_pair_fraction=float(1-active.mean()/(c*8)))
path=next((src/'traces'/'b1').glob('*gz'))
events=json.load(gzip.open(path,'rt'))['traceEvents']
windows=[(e['ts'],e['ts']+e['dur']) for e in events if e.get('cat')=='gpu_user_annotation' and e['name']=='execute_context_0(0)_generation_8(8)']
kernels=[e for e in events if e.get('cat')=='kernel' and any(a-.01<=e['ts'] and e['ts']+e['dur']<=b+.01 for a,b in windows)]
fused=[e for e in kernels if e['name']=='fused_moe_kernel']
report['triton_trace']=dict(steps=len(windows),projection_calls=len(fused),projection_ms=sum(e['dur'] for e in fused)/1000,
  total_kernel_ms=sum(e['dur'] for e in kernels)/1000,
  alignment_calls=sum('align_block_size' in e['name'] or 'count_and_sort_expert' in e['name'] for e in kernels))
print(json.dumps(report,indent=2))
