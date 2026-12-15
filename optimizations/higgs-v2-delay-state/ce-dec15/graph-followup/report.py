import json,sys,statistics as s,math
def pct(x):return sorted(x)[math.ceil(.95*len(x))-1]
for a in sys.argv[1:]:
 groups={r['key']:r for r in map(json.loads,open(a+'.jsonl'))}
 print(a)
 for i in [0,1,33,62]:
    if f'reuse-{i}' in groups: print(i,groups[f'ordinary-{i}']['rows'][0]['sha']==groups[f'reuse-{i}']['rows'][0]['sha'])
 for stream in (True,False):
    for mode in ['ordinary','reuse']:
        vals=[]
        for key,g in groups.items():
            if g['mode']!=mode or g['stream']!=stream or g['c']!=32:continue
            rows=g['rows']
            assert len(rows)==128 and all(r['i']==(j+32*(int(key[0])//2))%64 for j,r in enumerate(rows))
            t=[r['t'] for r in rows]
            vals.append([g['rate'],len(rows)/g['wall'],s.mean(r['t']/r['d'] for r in rows),s.mean(t),pct(t),s.mean(r['first'] for r in rows) if stream else 0,s.mean(r['d'] for r in rows)])
        if vals:print('pcm' if stream else 'wav',mode,[round(x[0],3) for x in vals],*[round(s.mean(x),4) for x in zip(*vals)])
