import json,collections,statistics as st,sys,gzip
p=sys.argv[1]
with (gzip.open if p.endswith('.gz') else open)(p,'rt') as f: ev=json.load(f)['traceEvents']
events=[e for e in ev if e.get('ph')=='X' and 'dur' in e]
kernels=[e for e in events if e.get('cat')=='kernel']
print('GPU kernels',len(kernels),'cumulative ms',round(sum(e['dur'] for e in kernels)/1000,3))
for label in ('higgs_graph','higgs_draw'):
 marks=sorted((e for e in events if e.get('cat')=='user_annotation' and e['name']==label),key=lambda e:e['ts'])
 if not marks: continue
 ms=[e['dur']/1e3 for e in marks]
 print(label,'calls',len(marks),'mean ms',round(st.mean(ms),4),'median ms',round(st.median(ms),4))
 if len(marks)>1: print('mean interval ms',round((marks[-1]['ts']-marks[0]['ts'])/(len(marks)-1)/1e3,4))
 times=collections.Counter()
 ids=set()
 for m in marks:
  for e in events:
   if e.get('cat')!='cuda_runtime' or e['tid']!=m['tid'] or not m['ts']<=e['ts']<m['ts']+m['dur']:continue
   times[e['name']]+=e['dur']
   if 'correlation' in e.get('args',{}):ids.add(e['args']['correlation'])
 print('runtime total us',times.most_common(6))
 subset=[k for k in kernels if k['args'].get('correlation') in ids]
 print('correlated kernels',len(subset),'mean cumulative us per call',round(sum(k['dur'] for k in subset)/len(marks),3))
 counts=collections.Counter()
 for k in subset:counts[k['name'][:90]]+=k['dur']
 for name,d in counts.most_common(6):print(round(d/len(marks),3),name)
