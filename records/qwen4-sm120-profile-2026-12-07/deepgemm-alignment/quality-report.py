import glob,json,re
for path in sorted(glob.glob('*-quality.json')):
    rows=json.load(open(path))
    first=[re.search(r'\d+',r['text']) for r in rows]
    print(path,len(rows),sum(m is not None and m.group()==r['expected'] for r,m in zip(rows,first)))
