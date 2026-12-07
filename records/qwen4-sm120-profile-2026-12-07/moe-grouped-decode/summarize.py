import json
from pathlib import Path
from statistics import mean,median

root=Path(__file__).parent
def rows(name):
    return [json.loads(line) for line in (root/name).read_text().splitlines() if line.startswith('{"c"')]
fixed=rows("fixed.log")
rot=rows("rotating.log")
assert len(fixed)==48 and len(rot)==9
for c in (1,2,4,8):
    group=[r for r in fixed if r['c']==c]
    a,b=(1000*mean(r[key] for r in group) for key in ('stock_ms','grouped_ms'))
    print(f'Single bank C{c}: {a:.2f} -> {b:.2f} us. Faster samples: {sum(r["grouped_ms"]<r["stock_ms"] for r in group)}/12.')
for c in (1,4,8):
    group=[r for r in rot if r['c']==c]
    for r in group:
        a,b=(1000*median(r[key]) for key in ('stock','grouped'))
        print(f'Four banks C{c}, position {r["step"]}: {a:.2f} -> {b:.2f} us/layer ({100*(b/a-1):+.2f}%).')
assert all(r['bit_equal'] for r in fixed+rot)
