import asyncio, hashlib, json, random, time
import aiohttp

async def main():
    url = 'http://127.0.0.1:18435'
    async with aiohttp.ClientSession() as s:
        async with s.get(url+'/v1/models') as r:
            model=(await r.json())['data'][0]['id']
        for c in (1,4,16):
            rng=random.Random(7735)
            jobs=[([rng.randrange(1000,30000) for _ in range(rng.randint(1536,3584))],rng.randint(4,12)) for _ in range(max(c*3,32))]
            async def run(prompts):
                q=iter(enumerate(prompts))
                async def worker():
                    for i,(ids,out) in q:
                        start=time.monotonic()
                        text=''
                        first=None
                        count=None
                        async with s.post(url+'/v1/completions',json=dict(model=model,prompt=ids,min_tokens=out,max_tokens=out,temperature=0,stream=True,stream_options={'include_usage':True})) as r:
                            r.raise_for_status()
                            async for line in r.content:
                                if not line.startswith(b'data: ') or b'[DONE]' in line: continue
                                ev=json.loads(line[6:])
                                if ev.get('choices'):
                                    chunk=ev['choices'][0]['text']
                                    if chunk and first is None: first=time.monotonic()
                                    text+=chunk
                                if ev.get('usage'): count=ev['usage']['completion_tokens']
                        end=time.monotonic()
                        assert count==out and first is not None
                        yield [i,out,start,first,end,hashlib.sha256(text.encode()).hexdigest()]
                async def collect(): return [row async for row in worker()]
                return sum(await asyncio.gather(*(collect() for _ in range(c))),[])
            await run(jobs[:c])
            print(json.dumps(dict(c=c,rows=await run(jobs))),flush=True)

asyncio.run(main())
