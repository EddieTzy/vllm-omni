import gzip,json,glob,sys
from collections import defaultdict
events=json.load(gzip.open(sys.argv[1]))['traceEvents']
steps=[e for e in events if e.get('cat')=='gpu_user_annotation' and e['tid']==7 and e['name'].startswith('execute_context')]
by=defaultdict(lambda:[0.,0.,0])
for w in steps:
    kind='decode' if w['name'].startswith('execute_context_0(') else 'mixed'
    for e in events:
        if e.get('cat')=='kernel' and w['ts']-.01<=e['ts'] and e['ts']+e['dur']<=w['ts']+w['dur']+.01:
            by[kind][0]+=e['dur']
            if 'silu_mul_quant_fp8_packed_kernel' in e['name']:
                by[kind][1]+=e['dur'];by[kind][2]+=1
for k,(total,q,n) in by.items():print(k,n,round(q/1000,2),round(total/1000,2),round(100*q/total,2))
