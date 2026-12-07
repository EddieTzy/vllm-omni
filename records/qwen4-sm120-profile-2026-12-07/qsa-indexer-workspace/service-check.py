import json,urllib.request,random,sys
def get(url,body=None):
    r=urllib.request.Request('http://127.0.0.1:18435'+url,headers={'Content-Type':'application/json'},data=json.dumps(body).encode() if body is not None else None)
    return json.load(urllib.request.urlopen(r,timeout=100))
model=get('/v1/models')['data'][0]['id']; rng=random.Random(1247)
out=[]
for l in (257,1100,2048,3000):
    ids=[rng.randrange(1000,30000) for _ in range(l)]
    resp=get('/v1/completions',dict(model=model,prompt=ids,temperature=0,max_tokens=8,min_tokens=8))
    out.append((l,resp['choices'][0]['text']))
open('/work/'+sys.argv[1]+'-outputs.json','w').write(json.dumps(out))
