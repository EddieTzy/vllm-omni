from collections import Counter
from pathlib import Path
rows=[l.split() for l in Path(__file__).with_name('shapes.tsv').read_text().splitlines()]
counts=Counter(int(r[0]) for r in rows)
print('All metadata records with prefill (including startup):',dict(sorted(counts.items())))
print('FA2 eligible',sum(r[-1]=='True' for r in rows),'of',len(rows))
