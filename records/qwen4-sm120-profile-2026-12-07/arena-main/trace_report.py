"""Partition GPU kernels by scheduler step, deduplicating stream annotations."""
import bisect
import collections
import gzip
import json
import re
import sys

def union(intervals):
    total = 0
    last = None
    for start, end in sorted(intervals):
        total += max(0, end - max(start, last if last is not None else start))
        last = max(last, end) if last is not None else end
    return total

def analyze(path):
    with gzip.open(path, "rt") as trace:
        events = json.load(trace)['traceEvents']
    steps = collections.defaultdict(list)
    kernels = []
    for event in events:
        cat = event.get('cat')
        if cat == 'kernel':
            kernels.append(event)
        if cat != 'gpu_user_annotation':
            continue
        match = re.fullmatch(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)',event['name'])
        if match:
            steps[event['args'].get('stream',event['tid'])].append((event['ts'],event['ts']+event['dur'],match.groups()))
    if not steps:
        print('No step markers',collections.Counter(e['name'] for e in events if e.get('cat')=='gpu_user_annotation').most_common(20))
        return
    # Use main stream markers, which bracket the model step and graph on that stream.
    main=max(steps,key=lambda key:sum(b-a for a,b,_ in steps[key]))
    windows=sorted(steps[main])
    print("marker stream",main,"counts", {k:len(v) for k,v in steps.items()})
    starts=[x[0] for x in windows]
    by=collections.defaultdict(list)
    names=collections.defaultdict(collections.Counter)
    spans=collections.defaultdict(list)
    shapes=collections.defaultdict(collections.Counter)
    for a,b,(p,pt,d,dt) in windows:
        label='mixed' if int(p) and int(d) else ('prefill' if int(p) else 'decode')
        spans[label].append((a,b))
        shapes[label][(p,pt,d,dt)] += 1
    for event in kernels:
        t=event['ts']
        i=bisect.bisect_right(starts,t+.01)-1
        if i<0:continue
        a,b,(p,_,d,_)=windows[i]
        if t+event['dur']>b+.01:continue
        label='mixed' if int(p) and int(d) else ('prefill' if int(p) else 'decode')
        by[label].append((t,t+event['dur']))
        names[label][event['name']]+=event['dur']
    for label,s in spans.items():
        time=union(s)
        print(label,len(s),"step wall ms",round(time/1e3,3),"union kernels ms",round(union(by[label])/1e3,3),"kernel sum ms",round(sum(names[label].values())/1e3,3),"top shapes",shapes[label].most_common(6))
        for name,us in names[label].most_common(8):
            print(f"  {100*us/sum(names[label].values()):.2f}%  {name[:190]}")
    print('all kernel events',len(kernels),'attributed',sum(map(len,by.values())))
if __name__=='__main__':
    analyze(sys.argv[1])
