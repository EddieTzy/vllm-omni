import json
from pathlib import Path
import re
root=Path(__file__).resolve().parent
report={}
for boot in ('a1','b1','b2','a2'):
    s=(root/f'server-{boot}.log').read_text()
    calls=[json.loads(x) for x in re.findall(r'ROPE_PIPELINE (\[[^\n]+?\])',s)]
    shapes=[list(map(int,x)) for x in re.findall(r'ROPE_DIT_SHAPE \((\d+), (\d+)\)',s)]
    assert calls and shapes
    calls.sort()
    report[boot]=dict(calls=calls,shapes=shapes,overlaps=sum(s<e for (_,e,_),(s,_,_) in zip(calls,calls[1:])))
(root/'pipeline.json').write_text(json.dumps(report,indent=2)+'\n')
