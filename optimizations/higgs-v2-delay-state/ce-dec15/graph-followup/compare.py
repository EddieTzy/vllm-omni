import json,sys,statistics as st
raw={}
for a in sys.argv[1:]:
 for g in map(json.loads,open(a+'.jsonl')):
    if g['c']!=32 or g['mode'] not in ('ordinary','reuse'):continue
    rows=g['rows']
    raw.setdefault((a[0],g['mode'],g['stream']),[]).append((g['rate'],len(rows)/g['wall'],st.mean(r['t']/r['d'] for r in rows),st.mean(r['t'] for r in rows),st.mean(r['first'] or 0 for r in rows)))
for k,v in sorted(raw.items()):
 print(k,len(v),' '.join('%.4f'%st.mean(col) for col in zip(*v)))
for stream in [True,False]:
 for l,r in [(('E','ordinary'),('E','reuse')),(('E','ordinary'),('G','ordinary')),(('G','ordinary'),('G','reuse')),(('E','ordinary'),('G','reuse'))]:
    x,y=raw.get((*l,stream)),raw.get((*r,stream))
    if not x or not y:continue
    print(stream,l,r,' '.join('%.2f%%'%(100*(st.mean(b)/st.mean(a)-1)) if st.mean(a) else '-' for a,b in zip(zip(*x),zip(*y))))
