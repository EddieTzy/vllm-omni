import json
from pathlib import Path
data={(r['arm'],r['case']):r for r in map(json.loads,Path('api-summary.jsonl').read_text().splitlines())}
for case in ['short','mixed']:
    for a,b in [('aapi1','bapi1')]:
        if (a,case) not in data or (b,case) not in data:continue
        print(case,a,b)
        for k in ['output_tokens_per_s','mean_ttft_ms','p95_ttft_ms','mean_e2e_ms','mean_concurrency']:
            x,y=data[a,case][k],data[b,case][k]
            print(k,round(x,2),round(y,2),round((y/x-1)*100,2))
