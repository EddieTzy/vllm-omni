from pathlib import Path
import json, re, statistics as st
for tag in ('base','bf','native'):
    client=[json.loads(x) for x in Path(tag,'requests.jsonl').read_text().splitlines()]
    logs=[l for l in Path('stages.log').read_text().splitlines() if l.startswith(tag+' ')]
    assert len(logs)==len(client)==265
    for phase in ('C1','C8'):
        group=[(c,l) for c,l in zip(client,logs) if c['phase']==phase]
        vals=[]
        for c,l in group:
            m=re.fullmatch(r'\w+ total=([.\d]+)s preprocess=([.\d]+)s engine=([.\d]+)s stages=\[0:([.\d]+)s,1:([.\d]+)s\] transfers=\[0->1=([.\d]+)ms\]',l)
            assert m,l
            vals.append([float(n) for n in m.groups()]+[c['first'],c['total'],c['gap'],c['audio']])
        print(tag,phase,len(group))
        for name,col in zip(('server','preprocess','engine','stage0','stage1','transfer_ms','first','total','gap','audio'),zip(*vals)):
            print(name,round(st.median(col),4),round(max(col),4))
