"""Recreate the input manifest from Arena human preference train.csv revision 18c298340948c0e7f7727399fd459cca6ce0ca6f."""
import csv
import json
import random
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)
with open(sys.argv[1]) as f:
    rows=random.Random(4711).sample(list(csv.DictReader(f)),64)
prompts=[{'id':r['id'],'text':json.loads(r['prompt'])[0]} for r in rows]
Path('prompts.json').write_text(json.dumps(prompts,ensure_ascii=False))
