import asyncio, json, sys, time, wave, io, hashlib
from pathlib import Path
import aiohttp
from statistics import median

root=Path(__file__).resolve().parent
prompts=['A jazz trio plays a soft waltz','A distorted electric guitar plays heavy metal with drums','Solo grand piano playing a gentle nocturne','Rain with distant thunder']
async def main():
  limit=int(sys.argv[1]); steps=int(sys.argv[2])
  async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=limit,limit_per_host=limit),timeout=aiohttp.ClientTimeout(total=360)) as sess:
    async def one(i, steps):
      start=time.monotonic()
      async with sess.post('http://127.0.0.1:18789/v1/audio/generate',json=dict(model='/work/sa3-base',input=prompts[i%4],audio_length=6,num_inference_steps=steps,guidance_scale=7.,seed=42+i)) as r:
        data=await r.read()
        if r.status!=200: raise RuntimeError(str(r.status)+' '+data[:300].decode(errors='replace'))
      end=time.monotonic()
      with wave.open(io.BytesIO(data)) as w:
        assert (w.getnframes(),w.getsampwidth(),w.getnchannels(),w.getframerate())==(264600,2,2,44100)
      return [start,end,hashlib.sha256(data).hexdigest()]
    for rep in range(2):
      if rep: (root/'ARMED').touch()
      rows=await asyncio.gather(*(one(i,steps) for i in range(32)))
      print(json.dumps(rows),flush=True)
asyncio.run(main())
