import json,sys
for line in sys.stdin:
    r=json.loads(line)
    print(json.dumps({k:r[k] for k in ('arm','c','j','i','lang','sha','n','edits')}))
