import json,sys,os
rows=[json.loads(l[7:]) for l in open('ab.log') if l.startswith('E2EROW ') and '-c8-' in l]
assert len(rows)==64
json.dump([dict(id=r['task'],text=r['text']) for r in rows],open('requests.json','w'))
if not os.path.exists('asr.log'):sys.exit()
ss={s['id']:s for l in open('asr.log') if l.startswith('SCORE ') for s in [json.loads(l[6:])]}
for arm in ['A','B']:
    group=[r for r in rows if r['mode'].startswith(arm)]
    assert all(ss[r['task']]['sha']==r['pcm'] for r in group)
    scores=[ss[r['task']] for r in group]
    print(arm,sum(s['errors'] for s in scores),sum(s['n'] for s in scores),sum(not s['hyp'] for s in scores),sum(s['clip'] for s in scores))
