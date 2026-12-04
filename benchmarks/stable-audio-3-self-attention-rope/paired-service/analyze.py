import json
import statistics as stat
from pathlib import Path

base = Path(__file__).resolve().parent
def read(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def summarize(directory, blocks, detail):
    rows = read(directory/'http.jsonl')
    stages = {x['tag']: x for x in read(directory/'stages.jsonl')} if detail else {}
    table = []
    for duration, steps in ((6,8),(6,50),(30,50)):
        group = [x for x in rows if (x['duration'],x['steps'])==(duration,steps)]
        assert len({x['sha256'] for x in group}) == 1
        group = [x for x in group if x['block']>=0]
        assert len(group)==4*blocks
        if detail:
            for x in group:
                y=stages[x['tag']]
                assert (x['steps'],x['arm'])==(y['steps'],y['arm'])
                x.update(dit=y['dit'], pipeline=y['pipeline'], residual=x['http']-y['dit'])
        for metric in (('http','dit','pipeline','residual') if detail else ('http',)):
            per=[]
            for i in range(blocks):
                by_arm=[[x[metric] for x in group if x['arm']==arm and x['block']==i] for arm in (0,1)]
                assert all(len(z)==2 for z in by_arm)
                a,b=map(stat.mean,by_arm)
                per.append([a,b,100*(1-b/a)])
            a,b=[stat.median(x[metric] for x in group if x['arm']==arm) for arm in (0,1)]
            table.append(dict(duration=duration,steps=steps,metric=metric,baseline=a,candidate=b,
                         paired_gain=stat.median(p[2] for p in per),wins=sum(p[2]>0 for p in per),blocks=per))
    return table
if __name__=='__main__':
    result = {name:summarize(base/name,n,detail) for name,n,detail in [('timed',8,True),('plain',6,False)]}
    print(json.dumps(result,indent=2))
