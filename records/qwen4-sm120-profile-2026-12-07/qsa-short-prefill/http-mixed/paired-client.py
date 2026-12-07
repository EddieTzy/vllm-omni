import asyncio, json, sys, random, time
from pathlib import Path
import aiohttp
base=Path(__file__).resolve().parent
url='http://127.0.0.1:18435'
arm=sys.argv[1]
async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as sess:
        async def post(route,body):
            async with sess.post(url+route,json=body) as resp:
                data=await resp.json()
                if resp.status!=200: raise RuntimeError((resp.status,data))
                return data
        model=(await (await sess.get(url+'/v1/models')).json())['data'][0]['id']
        async def encode(text):
            return (await post('/tokenize',dict(model=model,prompt=text,add_special_tokens=False)))['tokens']
        letters=[await encode(' '+x) for x in 'ABCD']
        assert all(len(ids)==1 for ids in letters),letters
        options=[x[0] for x in letters]
        # Inject client timing outside request serialization only; receipt is timed at first SSE with nonempty text.
        async def stream(ids):
            body=dict(model=model,prompt=ids,max_tokens=8,min_tokens=8,temperature=0,stream=True)
            start=time.monotonic()
            first=None; pieces=[]
            async with sess.post(url+'/v1/completions',json=body) as resp:
                if resp.status!=200: raise RuntimeError((resp.status,await resp.text()))
                async for raw in resp.content:
                    if raw.startswith(b'data: ') and raw.strip()!=b'data: [DONE]':
                        event=json.loads(raw[6:])
                        if event.get('choices'):
                            tok=event['choices'][0]['text']
                            if tok:
                                if first is None: first=time.monotonic()
                                pieces.append(tok)
            assert first is not None
            return dict(start=start,ttft=first-start,e2e=time.monotonic()-start,text=''.join(pieces))
        rng=random.Random(35)
        fixtures=[[rng.randrange(1000,30000) for _ in range(2048)] for _ in range(8)]
        for case,b,spacing in [('single',1,0),('burst',8,0),('staggered',8,.050),('unequal',8,.025),('long-control',1,0)]:
            async def one(i):
                await asyncio.sleep(i*spacing)
                ids = fixtures[i]
                if case == 'unequal':
                    ids = ids[:[768,1536,1280,2048,1024,1792,1920,896][(i+pair)%8]]
                if case == 'long-control':
                    ids = ids + [5432]
                return await stream(ids)
            for pair in range(21):
              order = ['a','b'] if pair % 2 == 0 else ['b','a']
              for treatment in order:
                rep = pair
                flag = base / 'enable'
                if treatment == 'b':
                    flag.touch()
                else:
                    flag.unlink(missing_ok=True)
                if pair == 0:
                    (base/'diagnose').touch()
                else:
                    (base/'diagnose').unlink(missing_ok=True)
                results=await asyncio.gather(*(one(i) for i in range(b)))
                with (base/(arm+'-http.jsonl')).open('a') as f:
                    for i,r in enumerate(results):
                        print(json.dumps(dict(treatment=treatment,case=case,rep=rep,i=i,**r)),file=f)
asyncio.run(main())
