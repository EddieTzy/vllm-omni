import json,sys
for line in sys.stdin:
    r=json.loads(line)
    print(json.dumps({k:r[k] for k in ['arm','key','c','j','i','lang','sha','edits','n']}))
