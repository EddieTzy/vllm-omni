"""Closed-loop C8, distinct long prefills, track KV preemptions before/after."""
import asyncio
import json
import random
import time

import aiohttp

async def main():
    rng=random.Random(4451)
    cases=[([rng.randrange(1000,30000) for _ in range(rng.randint(3250,3940))],rng.randint(32,88))
           for _ in range(56)]
    queue=iter(enumerate(cases))
    root='http://127.0.0.1:18435'
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        async with session.get(root+'/v1/models') as response:
            model=(await response.json())['data'][0]['id']
        async def metrics():
            async with session.get(root+'/metrics') as r:
                return [s for s in (await r.text()).splitlines() if s.startswith('vllm:num_preemptions_total')]
        async def serve(i,prompt,length):
            body=dict(model=model,prompt=prompt,temperature=0,min_tokens=length,max_tokens=length,stream=True,
                      stream_options={'include_usage':True})
            start=time.monotonic()
            count=None
            first=None
            async with session.post(root+'/v1/completions',json=body) as r:
                r.raise_for_status()
                async for line in r.content:
                    if not line.startswith(b'data: ') or line.strip()==b'data: [DONE]':
                        continue
                    event=json.loads(line[6:])
                    if first is None and event.get('choices') and event['choices'][0]['text']:
                        first=time.monotonic()
                    if event.get('usage'):
                        count=event['usage']['completion_tokens']
            assert first is not None and count==length
            return dict(id=i,prompt=len(prompt),tokens=count,start=start,end=time.monotonic(),ttft=first-start)
        async def worker():
            for i,(prompt,length) in queue:
                print(json.dumps(await serve(i,prompt,length)),flush=True)
        await serve(-1,*cases[0])
        print('before',await metrics(),flush=True)
        await asyncio.gather(*(worker() for _ in range(8)))
        print('after',await metrics(),flush=True)

asyncio.run(main())
