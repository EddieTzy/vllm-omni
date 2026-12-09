import collections,gzip,json
from pathlib import Path
for path in sorted(Path('.').glob('diffmask-*.json.gz')):
    events=json.load(gzip.open(path))['traceEvents']
    cpu=[e for e in events if e.get('cat')=='cpu_op']
    launches={e.get('args',{}).get('correlation'):e for e in events if e.get('cat') in ('cuda_runtime','cuda_driver')}
    kernels=[e for e in events if e.get('cat')=='kernel']
    sums=collections.Counter()
    for e in kernels:
        parent=launches.get(e['args'].get('correlation'))
        if not parent: continue
        stack={op['name'] for op in cpu if op['tid']==parent['tid'] and op['ts']<=parent['ts']<op['ts']+op['dur']}
        key='other'
        if 'aten::scaled_dot_product_attention' in stack:
            if 'aten::constant_pad_nd' in stack: key='SDPA pad'
            elif 'aten::where' in stack: key='SDPA where'
            elif 'fmha' in e['name']: key='attention kernel'
        elif stack & {'aten::ge','aten::le','aten::bitwise_and'}: key='comparisons and AND'
        sums[key]+=e['dur']/1000
    span=(max(e['ts']+e['dur'] for e in kernels)-min(e['ts'] for e in kernels))/1000
    print(path,len(kernels),'span ms',round(span,2), {k:round(v,2) for k,v in sums.items()})
