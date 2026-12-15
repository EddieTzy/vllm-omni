import json
def seeded(a):
    groups=[json.loads(line) for line in open(a+'prof.jsonl')]
    return {g['key']:g['rows'][0]['sha'] for g in groups if g['key'].startswith('seed-')}
a,b=seeded('E'),seeded('X')
assert a.keys()==b.keys() and len(a)==8
for k in a:print(k,a[k]==b[k])
