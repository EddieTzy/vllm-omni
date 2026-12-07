import json,re,statistics
from pathlib import Path
for path in sorted(Path('.').glob('*pref*-quality.json')):
    rows=json.loads(path.read_text())
    codes=[re.search(r'\d{4}',r['choice']['text']) for r in rows]
    print(path.stem, [(r['usage']['prompt_tokens'],r['expected'],m.group() if m else None) for r,m in zip(rows,codes)])
for path in sorted(Path('.').glob('*pref*-c1.json')):
    rows=json.loads(path.read_text())[2:]
    print(path.stem, 'mean request ms',round(statistics.mean(r['seconds'] for r in rows)*1e3,2),'output tok/s',round(sum(r['output'] for r in rows)/sum(r['seconds'] for r in rows),2))
