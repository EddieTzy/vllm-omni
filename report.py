import json,re,statistics as st,sys,collections
s=open(sys.argv[1]).read()
rows=[json.loads(l[7:]) for l in s.splitlines() if l.startswith('E2EROW ') and '-c8-' in l]
for k in ['A0','B1','B2','A3','A','B']:
    group=[r for r in rows if r['mode'].startswith(k)]
    timings=[float(x) for x in re.findall(r'SCORE '+k+r'\d? 8 ([\d.]+)',s)]
    if not timings:continue
    t=sum(timings)
    stages=[list(map(float,m)) for m in re.findall(fr'OmniTiming\] req={k}\d?-c8-.*?stages=\[0:([.\d]+)s,1:([.\d]+)s,2:([.\d]+)s',s)]
    seconds=sum(r['seconds'] for r in group)
    print(k,len(group),'audio',round(seconds,2),'audio/s',round(seconds/t,3),'wall',round(t,2),'avg',round(st.mean(r['dt'] for r in group),3),'rtf',round(st.mean(r['dt']/r['seconds'] for r in group),4),'stages', [round(st.mean(col),2) for col in zip(*stages)])
print('reply devices',collections.Counter(re.findall('^REPLY (\\S+)',s,re.M)),collections.Counter(re.findall('^FIRSTDECODE (\\S+)',s,re.M)))
a={r['id']:r for r in rows if r['mode'][0]=='A'}
b={r['id']:r for r in rows if r['mode'][0]=='B'}
for name in ['text','seconds','pcm']:
 print(name,sum(a[x][name]==b[x][name] for x in a.keys()&b.keys()))
