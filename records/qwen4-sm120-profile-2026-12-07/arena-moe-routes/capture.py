import asyncio
import json
from pathlib import Path
import aiohttp

async def main():
    base='http://127.0.0.1:18435'
    prompts=json.loads(Path('/work/prompts.json').read_text())
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as session:
        async with session.get(base+'/v1/models') as r: model=(await r.json())['data'][0]['id']
        ready=asyncio.Event()
        stop=asyncio.Event()
        pending=iter(prompts)
        first_count=0
        async def worker():
            nonlocal first_count
            for p in pending:
                body=dict(model=model,messages=[{'role':'user','content':p['text']}],temperature=0,max_tokens=2048,stream=True)
                async with session.post(base+'/v1/chat/completions',json=body) as r:
                    r.raise_for_status()
                    seen=False
                    async for line in r.content:
                        if not line.startswith(b'data: ') or line.strip()==b'data: [DONE]':continue
                        ev=json.loads(line[6:])
                        d=ev['choices'][0]['delta']
                        if not seen and any(d.get(k) for k in ('content','reasoning_content','reasoning')):
                            seen=True
                            first_count+=1
                            if first_count>=12:ready.set()
                        if stop.is_set(): return
        async def profiler():
            await asyncio.wait_for(ready.wait(),90)
            for action in ('start_profile','stop_profile'):
                async with session.post(base+'/'+action) as r:
                    print(action,r.status,(await r.text())[:180],flush=True)
                    r.raise_for_status()
                if action=='start_profile':await asyncio.sleep(.65)
            stop.set()
        await asyncio.gather(profiler(),*(worker() for _ in range(16)))

asyncio.run(main())
