import json
from pathlib import Path
p=Path(__file__).resolve().parent
rows=[r for r in map(json.loads,(p/'per-item.jsonl').read_text().splitlines()) if r['size']==1]
loss=sorted((r for r in rows if r['stock']==r['answer'] and r['dense']!=r['answer']),key=lambda r:r['margin_delta'])
gain=sorted((r for r in rows if r['dense']==r['answer'] and r['stock']!=r['answer']),key=lambda r:-r['margin_delta'])
stable=sorted((r for r in rows if r['dense']==r['stock']==r['answer']),key=lambda r:abs(r['margin_delta']))
out=loss[:3]+gain[:2]+stable[:1]
(p/'oracle-ids.json').write_text(json.dumps([r['id'] for r in out]))
