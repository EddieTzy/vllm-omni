import gzip,json
from pathlib import Path
from collections import Counter
for p in sorted(Path('.').glob('dit-*.json.gz')):
    events=json.load(gzip.open(p))['traceEvents']
    kernels=[e for e in events if e.get('cat')=='kernel']
    if not kernels:
        print(p,'No GPU kernel events'); continue
    times=sorted((e['ts'],e['ts']+e['dur']) for e in kernels)
    work=0; right=0
    for left,end in times:
        work+=max(0,end-max(left,right))
        right=max(right,end)
    span=right-times[0][0]
    print(p,len(kernels),'GPU first-to-last ms',round(span/1000,2),'kernel interval union ms',round(work/1000,2),'coverage %',round(100*work/span,2))
