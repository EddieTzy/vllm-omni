import json
from pathlib import Path
from collections import defaultdict
from statistics import median
for path in sorted(Path('.').glob('[ab]map[12]*.jsonl')):
    grouped=defaultdict(list)
    for line in path.open():
        r=json.loads(line);grouped[r['case']].append(r)
    for name,rows in grouped.items():
        if len(rows)!=96:continue
        seconds=max(r['end'] for r in rows)-min(r['start'] for r in rows)
        print(path.stem,name,'full_output_tps',round(sum(r['tokens'] for r in rows)/seconds,2),
              'median_ttft_ms',round(1e3*median(r['ttft'] for r in rows),2))
