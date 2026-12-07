"""HTTP retrieval fixture with staggered arrivals, varying lengths, and greedy output."""
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import aiohttp

URL = "http://127.0.0.1:18435"
ARM = sys.argv[1]
BASE = Path(__file__).resolve().parent


async def run():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as session:
        async with session.get(URL+"/v1/models") as response:
            model = (await response.json())["data"][0]["id"]
        async def encode(prompt):
            async with session.post(URL+"/tokenize",json=dict(model=model,prompt=prompt,add_special_tokens=False)) as response:
                response.raise_for_status()
                return (await response.json())["tokens"]
        async def fixture(i):
            key = ["LANTERN","MARBLE","CLOVER","CEDAR","AMBER","RAVEN","QUARTZ","TULIP"][i]
            notes = [f"Entry {n}: The inspection team checked the supply ledger and signed the daily report." for n in range([66,80,88,95,100,110,125,140][i])]
            notes.insert((i*23+9)%len(notes),f"The special authorization word for this ledger is {key}.")
            prompt = "Read this ledger and answer the question at the end.\n"+"\n".join(notes)+"\nQuestion: What is the special authorization word? Answer with only the word.\nAnswer:"
            return await encode(prompt),key
        fixtures=[await fixture(i) for i in range(8)]
        async def one(rep,i):
            await asyncio.sleep(i*.030)
            ids,key=fixtures[(i+rep)%8]
            start=time.monotonic()
            ttft=None
            pieces=[]
            async with session.post(URL+"/v1/completions",json=dict(model=model,prompt=ids,temperature=0,max_tokens=32,stream=True)) as response:
                response.raise_for_status()
                async for raw in response.content:
                    if raw.startswith(b'data: ') and raw.strip()!=b'data: [DONE]':
                        text=json.loads(raw[6:])["choices"][0]["text"]
                        if text and ttft is None: ttft=time.monotonic()-start
                        pieces.append(text)
            output=''.join(pieces)
            return dict(rep=rep,i=i,n=len(ids),key=key,correct=bool(re.search(r'\b'+key+r'\b',output,re.I)),text=output,ttft=ttft,e2e=time.monotonic()-start)
        for rep in range(12):
            rows=await asyncio.gather(*(one(rep,i) for i in range(8)))
            with (BASE/(ARM+'-natural.jsonl')).open('a') as f:
                for row in rows:print(json.dumps(row),file=f)
asyncio.run(run())
