import asyncio
import json
import random
import sys
import time
from pathlib import Path

import aiohttp

URL = "http://127.0.0.1:18435"

async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as session:
        async with session.get(URL + "/v1/models") as response:
            model = (await response.json())["data"][0]["id"]
        with Path("/work", sys.argv[1]+".jsonl").open("x") as output:
            for name, low, high in [("short", 16, 256), ("mixed", 256, 3072)]:
                rng = random.Random(6038)
                requests = []
                for i in range(96):
                    n = rng.randint(low, high)
                    requests.append((i, [rng.randrange(1000,30000) for _ in range(n)], rng.randint(16,64)))
                queue = iter(requests)
                async def worker():
                    for i, ids, out_len in queue:
                        body = dict(model=model,prompt=ids,stream=True,temperature=0,
                                    min_tokens=out_len,max_tokens=out_len,
                                    stream_options={"include_usage":True})
                        start=time.monotonic()
                        first=None
                        count=None
                        async with session.post(URL+"/v1/completions", json=body) as response:
                            response.raise_for_status()
                            async for line in response.content:
                                if line.startswith(b"data: ") and line.strip()!=b"data: [DONE]":
                                    event=json.loads(line[6:])
                                    if event.get("choices") and event["choices"][0]["text"] and first is None:
                                        first=time.monotonic()
                                    if event.get("usage"):
                                        count=event["usage"]["completion_tokens"]
                        end=time.monotonic()
                        assert first is not None and count==out_len
                        print(json.dumps(dict(case=name,id=i,n=len(ids),tokens=count,start=start,
                                              ttft=first-start,end=end)),file=output,flush=True)
                await asyncio.gather(*(worker() for _ in range(8)))

asyncio.run(main())
if not sys.argv[1].endswith('warmup'):
    import subprocess
    subprocess.run([sys.executable,'/work/quality.py',sys.argv[1]],check=True)
