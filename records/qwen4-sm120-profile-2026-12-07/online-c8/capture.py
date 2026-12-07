import asyncio
import json
import random
import time
from pathlib import Path

import aiohttp

async def main():
    rng = random.Random(6038)
    prompts = [([rng.randrange(1000, 30000) for _ in range(rng.randint(256, 3072))],
                rng.randint(16, 64)) for i in range(96)]
    queue = iter(enumerate(prompts))
    completed = 0
    ready = asyncio.Event()
    finish = asyncio.Event()
    root = 'http://127.0.0.1:18435'
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        async with session.get(root + '/v1/models') as response:
            model = (await response.json())['data'][0]['id']
        async def worker():
            nonlocal completed
            for idx, (prompt, length) in queue:
                body = dict(model=model, prompt=prompt, temperature=0,
                            max_tokens=length, min_tokens=length)
                start = time.monotonic()
                async with session.post(root + '/v1/completions', json=body) as response:
                    response.raise_for_status()
                    usage = (await response.json())['usage']
                assert usage['completion_tokens'] == length
                completed += 1
                print(idx,len(prompt),length,start,time.monotonic(),flush=True)
                if completed >= 24:
                    ready.set()
                if finish.is_set():
                    break
        async def profile():
            await asyncio.wait_for(ready.wait(), 240)
            for method in ('start_profile','stop_profile'):
                async with session.post(root + '/' + method) as r:
                    print(method,r.status,(await r.text())[:200],completed,flush=True)
                    r.raise_for_status()
                if method == 'start_profile':
                    await asyncio.sleep(1.5)
            finish.set()
        await asyncio.gather(profile(), *(worker() for _ in range(8)))

asyncio.run(main())
