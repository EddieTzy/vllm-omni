import collections
import gzip
import json
from pathlib import Path

root = Path(__file__).resolve().parent
for size in (1,8):
    path, = (root/'traces').glob(f'decode_c{size}*.json.gz')
    with gzip.open(path,'rt') as f:
        events = json.load(f)['traceEvents']
    name = f'execute_context_0(0)_generation_{size}({size})'
    windows = [(e['ts'],e['ts']+e['dur']) for e in events if e.get('cat')=='gpu_user_annotation' and e['name']==name]
    kernels = [e for e in events if e.get('cat')=='kernel' and any(a-.01<=e['ts'] and e['ts']+e['dur']<=b+.01 for a,b in windows)]
    by_name=collections.Counter()
    for e in kernels: by_name[e['name']]+=e['dur']
    print(size,len(kernels),round(by_name.total()/1000,2))
    for key,t in by_name.most_common(10):
        print(f'{t/by_name.total():.2%}',sum(e['name']==key for e in kernels),key[:165])
