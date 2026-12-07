import json
import statistics
import sys
from pathlib import Path

arms = {}
for path in sys.argv[1:]:
    cases = {}
    for line in Path(path).read_text().splitlines():
        case = json.loads(line)
        rows = sorted(case['rows'])
        elapsed = max(r[4] for r in rows)-min(r[2] for r in rows)
        first = [(r[3]-r[2])*1e3 for r in rows]
        wall = [(r[4]-r[2])*1e3 for r in rows]
        cases[case['c']] = (sum(r[1] for r in rows)/elapsed, statistics.mean(first), statistics.median(first), statistics.mean(wall),[r[5] for r in rows])
    arms[Path(path).stem] = cases
for c in sorted(arms['a1']):
    print('C',c)
    for tag, cases in arms.items():
        print(tag, [round(v,3) for v in cases[c][:4]], 'text differences vs a1',sum(x!=y for x,y in zip(arms['a1'][c][4],cases[c][4])))
    for a,b in [('a1','b1'),('a2','b2')]:
        if a in arms and b in arms:
            print('relative change %',a,b,[round(100*(y/x-1),2) for x,y in zip(arms[a][c][:4],arms[b][c][:4])])
