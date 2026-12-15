import gzip,json,sys,statistics as st
for path in sys.argv[1:]:
 ev=json.load(gzip.open(path))['traceEvents']
 marks=sorted([e for e in ev if e.get('cat')=='user_annotation' and e['name'].startswith('guard_') and 'dur' in e],key=lambda e:e['ts'])
 samples=[]
 for m,end in zip(marks,marks[1:]):
    region=sorted([e for e in ev if e.get('cat')=='cuda_runtime' and e['tid']==m['tid'] and m['ts']<=e['ts']<end['ts'] and 'dur' in e],key=lambda e:e['ts'])
    graphs=[e for e in region if e['name']=='cudaGraphLaunch']
    if len(graphs)!=1: continue
    g=graphs[0]
    sync=[e for e in region if e['name']=='cudaStreamSynchronize']
    samples.append([end['ts']-m['ts'],g['ts']-m['ts'],g['dur'],sum(e['dur'] for e in sync if e['ts']>=g['ts']),sum(e['dur'] for e in sync),len(sync)])
 print(path,len(samples),*[round(st.mean(x),2) for x in zip(*samples)])
