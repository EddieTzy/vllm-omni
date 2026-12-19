import re,statistics as st,collections
s=open('ab.log').read()
def tick(t):
 h,m,s=map(int,t.split(':'))
 return h*3600+m*60+s
starts=[tick(t) for t in re.findall(r'(\d+:\d+:\d+) .*?Currently, we do not use',s)][2:]
end=re.findall(r'(\d+:\d+:\d+) .*?OmniTiming\] req=(\w+)-c8-.*?stages=\[0:.*?,2:([\d.]+)s',s)
assert len(starts)==len(end)==64
for a in ['A0','B1','B2','A3','A','B']:
 r=[(tick(t)-start,float(duration)-(tick(t)-start)) for start,(t,lab,duration) in zip(starts,end) if lab.startswith(a)]
 print(a,len(r),'execution+delivery',round(st.mean(x for x,_ in r),2),'pre-execution',round(st.mean(y for _,y in r),2),'pre-execution over 2s',sum(y>2 for _,y in r))
