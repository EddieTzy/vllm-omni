import concurrent.futures,hashlib,io,json,sys,time,urllib.request,wave
from pathlib import Path
texts=json.load(open("rt_corpus.json"))["texts"]
assert len(texts)==64
arm=sys.argv[1]
out=Path(arm)
out.mkdir(exist_ok=True)
def send(j):
 i=(offset+j)%64
 params=dict(model="/data/higgs-v2",input=texts[i],voice="default",response_format="pcm" if stream else "wav",stream=stream)
 if stream:params.update(stream_format="audio")
 req=urllib.request.Request("http://127.0.0.1:19874/v1/audio/speech",json.dumps(params).encode(),{"Content-Type":"application/json"})
 start=time.perf_counter()
 with urllib.request.urlopen(req,timeout=150) as r:
  first=r.read(2)
  ttf=time.perf_counter()-start
  parts=[first]
  arrivals=[[ttf,len(first)]]
  while block:=r.read1(65536):
   parts.append(block)
   arrivals.append([time.perf_counter()-start,len(block)])
  data=b''.join(parts)
  elapsed=time.perf_counter()-start
  if stream:
   assert r.headers.get_content_type()=="audio/pcm",r.headers
   pcm=data
  else:
   with wave.open(io.BytesIO(data)) as f:
    assert (f.getframerate(),f.getsampwidth(),f.getnchannels())==(24000,2,1)
    pcm=f.readframes(f.getnframes())
 assert len(pcm)>4800 and len(pcm)%2==0 and any(pcm)
 (out/f"{key}-{j}.pcm").write_bytes(pcm)
 return dict(arrivals=arrivals,i=i,start=start-zero,t=elapsed,first=ttf if stream else None,d=len(pcm)/48000,sha=hashlib.sha256(pcm).hexdigest())
second=arm.endswith('2')
for c in [0,32,1]:
 for stream in [True,False]:
  key=('pcm' if stream else 'wav')+str(c)
  n={0:16,1:32,8:64,16:64,32:128}[c]
  offset=32 if second else 0
  with concurrent.futures.ThreadPoolExecutor(c or 16) as pool:
   zero=time.perf_counter()
   rows=list(pool.map(send,range(n)))
   wall=time.perf_counter()-zero
  print(json.dumps(dict(key=key,c=c,wall=wall,rate=sum(x['d'] for x in rows)/wall,rows=rows)),flush=True)
