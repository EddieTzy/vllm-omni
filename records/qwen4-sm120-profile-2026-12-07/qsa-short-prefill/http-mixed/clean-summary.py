import json
from pathlib import Path
from statistics import mean
from report import aggregate

root = Path(__file__).parent

def read(name):
    return [json.loads(line) for line in (root/name).read_text().splitlines()]

def summarize():
    out={}
    for idx in (3,4):
        inputs = [read(f'{arm}{idx}-http.jsonl') for arm in 'ab']
        pair={}
        for case,expected in [('single',1),('burst',8),('staggered',8),('unequal',8),('long-control',1),('c4-32out',4)]:
            arms=[[r for r in rows if r['case']==case and r['rep']>=2] for rows in inputs]
            assert all(len(rows)==14*expected and len({(r['rep'],r['i']) for r in rows})==14*expected for rows in arms)
            a,b=map(aggregate,arms)
            pair[case]={'stock':a,'candidate':b,'change_pct':{k:(b[k]/a[k]-1)*100 for k in a if k!='n'}}
        natural=[read(f'{arm}{idx}-natural.jsonl') for arm in 'ab']
        def nat(rows):
            assert len(rows)==96
            return dict(correct=sum(r['correct'] for r in rows), total=len(rows),
                        prompts=sorted({(r['key'],r['n']) for r in rows}),
                        mean_ttft_ms=mean(r['ttft']*1000 for r in rows if r['rep']>=2),
                        mean_e2e_ms=mean(r['e2e']*1000 for r in rows if r['rep']>=2))
        pair['retrieval'] = {k:nat(rows) for k,rows in zip(('stock','candidate'),natural)}
        out[f'pair{idx}']=pair
    return out

if __name__=='__main__':
    print(json.dumps(summarize(),indent=2))
