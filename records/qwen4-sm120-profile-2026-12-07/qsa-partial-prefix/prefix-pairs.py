import json
from pathlib import Path
data={(r['arm'],r['case']):r for r in map(json.loads,Path('prefix-summary.jsonl').read_text().splitlines())}
for case in ['long','mixed']:
    for a,b in [('apref1','bpref1'),('apref2','bpref2')]:
        if (a,case) not in data or (b,case) not in data:continue
        print(case,a,b)
        for k in ['output_tokens_per_s','mean_ttft_ms','p95_ttft_ms','mean_e2e_ms','mean_concurrency']:
            x,y=data[a,case][k],data[b,case][k]
            print(k,round(x,2),round(y,2),round((y/x-1)*100,2))
