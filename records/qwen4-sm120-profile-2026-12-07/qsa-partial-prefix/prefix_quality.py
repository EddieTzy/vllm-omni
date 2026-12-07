import json
import sys
import urllib.request
from pathlib import Path
def request(url,body=None):
    with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18435'+url,
        headers={'Content-Type':'application/json'},data=json.dumps(body).encode() if body is not None else None)) as r:
        return json.load(r)
model=request('/v1/models')['data'][0]['id']
rows=[]
for n in [50,180,235,280]:
    lines=[f'Order {i:04d} has delivery code {(127*i+914)%10000:04d}.' for i in range(n)]
    question=f'What is the delivery code for order {n//2:04d}? Respond only with the four-digit code.'
    prompt='\n'.join(lines+[question,'Answer:'])
    ids=request('/tokenize',dict(model=model,prompt=prompt))['tokens']
    if len(ids)>3980:
        # Remove late distractors while retaining the queried order and question.
        while len(ids)>3980:
            lines=lines[:-8]
            ids=request('/tokenize',dict(model=model,prompt='\n'.join(lines+[question,'Answer:'])))['tokens']
    resp=request('/v1/completions',dict(model=model,prompt=ids,temperature=0,max_tokens=8,logprobs=3))
    rows.append(dict(usage=resp['usage'],choice=resp['choices'][0],expected=f'{(127*(n//2)+914)%10000:04d}'))
Path('/work/'+sys.argv[1]+'-quality.json').write_text(json.dumps(rows))

import random
import time
rng=random.Random(7654)
measurements=[]
for i in range(24):
    n=rng.randint(2049,3900)
    ids=[rng.randrange(1000,30000) for _ in range(n)]
    out=rng.randint(8,24)
    start=time.monotonic()
    reply=request('/v1/completions',dict(model=model,prompt=ids,temperature=0,min_tokens=out,max_tokens=out))
    stop=time.monotonic()
    assert reply['usage']['completion_tokens']==out
    measurements.append(dict(n=n,output=out,seconds=stop-start))
Path('/work/'+sys.argv[1]+'-c1.json').write_text(json.dumps(measurements))
