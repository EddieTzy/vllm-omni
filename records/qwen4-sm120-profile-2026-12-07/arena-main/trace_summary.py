import collections
import gzip
import json
import sys

with gzip.open(sys.argv[1],'rt') as fp:
    events=json.load(fp)['traceEvents']
kernels=[e for e in events if e.get('cat')=='kernel']
times=collections.Counter()
counts=collections.Counter()
for k in kernels:
    times[k['name']]+=k['dur']
    counts[k['name']]+=1
print('kernel count',len(kernels),'summed ms',round(times.total()/1000,2))
for n,us in times.most_common(15):
    print(f'{100*us/times.total():.2f}% {counts[n]:5d} {us/1000:.2f}ms {n[:200]}')
print('GPU annotations', collections.Counter(e['name'] for e in events if e.get('cat')=='gpu_user_annotation').most_common(10))
