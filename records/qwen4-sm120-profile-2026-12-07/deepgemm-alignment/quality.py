import asyncio
import json
import sys
from pathlib import Path
import aiohttp
async def main():
    url='http://127.0.0.1:18435'
    async with aiohttp.ClientSession() as session:
        async with session.get(url+'/v1/models') as r:
            model=(await r.json())['data'][0]['id']
        async def run(i):
            lines=[f'Parcel {j} has tracking code {10000+17*j+3*i}.' for j in range(30+i)]
            expected=str(10000+17*(14+i)+3*i)
            prompt='\n'.join(lines+[f'What is the tracking code for parcel {14+i}? Give the numeric code first. Answer:'])
            async with session.post(url+'/v1/completions',json=dict(model=model,prompt=prompt,temperature=0,min_tokens=24,max_tokens=24)) as r:
                r.raise_for_status()
                data=await r.json()
                return dict(expected=expected,text=data['choices'][0]['text'],tokens=data['usage']['completion_tokens'])
        rows=await asyncio.gather(*(run(i) for i in range(8)))
    Path('/work/'+sys.argv[1]+'-quality.json').write_text(json.dumps(rows))
if __name__=='__main__':asyncio.run(main())
