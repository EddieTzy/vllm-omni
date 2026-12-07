import bisect
import collections
import gzip
import json
import re
import statistics
import sys

for path in sys.argv[1:]:
    with gzip.open(path, 'rt') as file:
        events = json.load(file)['traceEvents']
    markers = collections.defaultdict(list)
    for e in events:
        if e.get('cat') != 'gpu_user_annotation':
            continue
        match = re.fullmatch(r'execute_context_0\(0\)_generation_(\d+)\(\d+\)',e['name'])
        if match:
            markers[e['tid']].append((e['ts'],e['ts']+e['dur'],int(match[1])))
    windows = sorted(max(markers.values(),key=lambda v:sum(b-a for a,b,_ in v)))
    by = collections.defaultdict(list)
    for e in events:
        if e.get('cat') == 'kernel':
            by[e['args']['stream']].append(e)
    for pool in by.values():
        pool.sort(key=lambda e:e["ts"])
    target = 'wmma_tensorop_bf16_s161616gemm'
    results = collections.defaultdict(list)
    adjacent = collections.Counter()
    for a,b,m in windows:
        for stream, kernels in by.items():
            for idx,k in enumerate(kernels):
                start = k['ts']
                end = start+k['dur']
                if target not in k['name'] or start<a-.01 or end>b+.01:
                    continue
                overlaps = []
                for other, pool in by.items():
                    if other == stream:
                        continue
                    for e in pool:
                        if e['ts'] >= end:
                            break
                        lo = max(start,e['ts'])
                        hi = min(end,e['ts']+e['dur'])
                        if hi>lo:
                            overlaps.append((lo,hi))
                busy = 0
                last = start
                for lo,hi in sorted(overlaps):
                    busy += max(0,hi-max(last,lo))
                    last = max(last,hi)
                results[m].append((k['dur'],k['dur']-busy))
                adjacent[(m,kernels[idx+1]['name'][:60] if idx+1<len(kernels) else '')]+=1
    print(path, len(windows))
    for m, rows in sorted(results.items()):
        print(m,len(rows),[round(statistics.mean(col),2) for col in zip(*rows)])
