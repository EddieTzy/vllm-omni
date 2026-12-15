import json,collections
hashes=collections.defaultdict(set)
total=0
steps=rows=0
for arm in ['E','G','G2','E2']:
    data=list(map(json.loads,open(arm+'.jsonl')))
    assert len(data)==21
    for g in data:
        if g['key'][0].isdigit():
            assert len(g['rows'])==128
            total+=128
        if g['key'].startswith(('ordinary-','reuse-')):
            hashes[g['key'].split('-')[1]].add(g['rows'][0]['sha'])
    checks=[l.split() for l in open(arm+'.check')]
    print(arm,len(checks),collections.Counter((x[-2],x[-1]) for x in checks))
    assert all(c[2]==c[3] or c[3]=='None' for c in checks)
    steps+=len(checks)
    rows+=sum(int(c[1]) for c in checks)
print('steps',steps,'scheduled rows',rows,'timed requests',total)
print('distinct PCM hashes per seed', {k:len(v) for k,v in hashes.items()})
