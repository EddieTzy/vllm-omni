import gzip,json,sys,statistics as s,collections
for a in sys.argv[1:]:
 ev=json.load(gzip.open(a))['traceEvents']
 print(a)
 for name in ('guard_cpu','guard_gpu'):
    marks=[e for e in ev if e['name']==name and e['ph']=='X' and e['cat']=='user_annotation']
    if not marks: continue
    d=[e['dur'] for e in marks]
    print(name,len(d),'mean us',round(s.mean(d),3),'median',round(s.median(d),3))
    print(collections.Counter(e['name'] for e in ev if e.get('cat')=='cuda_runtime' and any(m['tid']==e['tid'] and m['ts']<=e['ts']<m['ts']+m['dur'] for m in marks)))
 print('graph launches',sum(e['name']=='cudaGraphLaunch' for e in ev))
