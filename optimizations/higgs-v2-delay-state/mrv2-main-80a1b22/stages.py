from pathlib import Path
import json, re, statistics
for arm in ('A','B','B2','A2'):
    if not Path(arm+'.jsonl').is_file():continue
    timings=Path(arm+'.stages').read_text().splitlines()
    assert len(timings)==176
    peaks=[int(line.split(',')[-1]) for line in open(arm+'.mem')]
    print(arm,'peak sample MiB',max(peaks))
    for block in map(json.loads,open(arm+'.jsonl')):
        n=len(block['rows'])
        part,timings=timings[:n],timings[n:]
        if not block['c']:continue
        values=[]
        for line in part:
            m=re.fullmatch(r'total=([.\d]+)s preprocess=([.\d]+)s engine=([.\d]+)s stages=\[0:([.\d]+)s,1:([.\d]+)s\] transfers=\[0->1=([.\d]+)ms\]',line)
            assert m,line
            values.append(list(map(float,m.groups())))
        print(block['key'],'P50/max')
        for name,col in zip(['client_s','audio_s','total_s','preprocess_s','engine_s','talker_s','codec_s','transfer_ms'],[[r[k] for r in block['rows']] for k in ['t','d']]+list(zip(*values)),strict=True):
            print(name,round(statistics.median(col),4),round(max(col),4))
