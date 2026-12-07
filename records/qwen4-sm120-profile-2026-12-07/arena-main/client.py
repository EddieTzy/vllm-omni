import asyncio, json, time
from pathlib import Path
import aiohttp

root=Path('/work')
url='http://127.0.0.1:18435'
async def main():
    prompts=json.loads((root/'prompts.json').read_text())
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:
        async with s.get(url+'/v1/models') as r: model=(await r.json())['data'][0]['id']
        async def post(item,cap,salt="warmup"):
            body=dict(model=model,cache_salt=salt,messages=[{'role':'user','content':item['text']}],temperature=0,max_tokens=cap,stream=True,stream_options={'include_usage':True})
            start=time.time()
            first=None
            reason=None
            usage=None
            async with s.post(url+'/v1/chat/completions',json=body) as r:
                if r.status!=200: raise RuntimeError((r.status,(await r.text())[:1000]))
                async for line in r.content:
                    if not line.startswith(b'data: ') or line.strip()==b'data: [DONE]':continue
                    ev=json.loads(line[6:])
                    if ev.get('usage'): usage=ev['usage']
                    for choice in ev.get('choices',[]):
                        delta=choice.get('delta',{})
                        if first is None and any(delta.get(k) for k in ('content','reasoning','reasoning_content')):
                            first=time.time()
                        if choice.get('finish_reason'):reason=choice['finish_reason']
            assert usage and reason
            return dict(id=item['id'],start=start,first=first,end=time.time(),input=usage['prompt_tokens'],output=usage['completion_tokens'],reason=reason)
        await post({'id':'warm','text':'Hello!'},16)
        for c,n in ((1,16),(4,64),(16,64)):
            queue=iter(prompts[:n])
            with (root/f'c{c}.jsonl').open('w',buffering=1) as f:
                async def worker():
                    for q in queue: print(json.dumps(await post(q,2048,f"arena-c{c}")),file=f)
                await asyncio.gather(*(worker() for _ in range(c)))
        for i in range(2): await post({'id':'drain','text':'Hello!'},4)
asyncio.run(main())
