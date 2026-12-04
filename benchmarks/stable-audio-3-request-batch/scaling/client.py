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
    levels=[i for i in (1,2,4,8,16,32,64,128) if i<=limit]
    for n in levels:
      for rep in range(4):
        rows=await asyncio.gather(*(one(i,steps) for i in range(n)))
        start=min(x[0] for x in rows); end=max(x[1] for x in rows)
        calls=[r for r in map(json.loads,(root/'calls.jsonl').read_text().splitlines()) if start<=r['start']<=r['end']<=end]
        assert sum(r['n'] for r in calls)==n,(n,calls)
        print(json.dumps(dict(c=n,steps=steps,rep=rep,rows=rows,calls=calls,wall=end-start)),flush=True)
      if max(r['reserved'] for r in calls)>78*2**30: break
    # Inject a request while a 50-step wave is in progress.
    async def late():
      await asyncio.sleep(.35)
      return await one(4,50)
    rows=await asyncio.gather(one(0,50),one(1,50),late())
    start=min(x[0] for x in rows); end=max(x[1] for x in rows)
    calls=[r for r in map(json.loads,(root/'calls.jsonl').read_text().splitlines()) if start<=r['start']<=r['end']<=end]
    print(json.dumps(dict(c=3,steps=50,rep='late',rows=rows,calls=calls,wall=end-start)),flush=True)
asyncio.run(main())
