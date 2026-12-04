from pathlib import Path
import asyncio,sys,time,io,wave,json,hashlib
from itertools import groupby
import aiohttp
base=Path(__file__).resolve().parent
prompts=['Jazz trio playing a waltz','Slow solo piano nocturne','Rolling thunder and rain','Heavy metal guitar and drums']
async def main():
  rows=json.loads((base/'requests.json').read_text())
  async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=360)) as sess:
    async def one(r,start):
      await asyncio.sleep(max(0,start+r['at']-time.monotonic()))
      tic=time.monotonic()
      async with sess.post('http://127.0.0.1:18789/v1/audio/generate',json=dict(model='/work/sa3-base',input=prompts[r['i']%4],seed=r['seed'],audio_length=r['duration'],guidance_scale=7.,num_inference_steps=8)) as resp:
        data=await resp.read()
        resp.raise_for_status()
      end=time.monotonic()
      with wave.open(io.BytesIO(data)) as w:
        assert (w.getnframes(),w.getnchannels(),w.getframerate())==(int(r['duration']*44100),2,44100)
      return dict(**r,start=tic,end=end,sha256=hashlib.sha256(data).hexdigest())
    for d in (6,10,15,30):
      await one(dict(rows[0],duration=d),time.monotonic())
    rows=[r for r in rows if (r['rep']==1)==sys.argv[2].endswith('2')]
    for _,group in groupby(rows,key=lambda r:(r['rep'],r['kind'],r['rate'])):
      start=time.monotonic()
      result=await asyncio.gather(*(one(r,start) for r in group))
      for r in result: print(json.dumps(r),flush=True)
asyncio.run(main())
