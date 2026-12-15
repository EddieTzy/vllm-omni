import concurrent.futures,hashlib,io,json,sys,time,urllib.request,wave
from pathlib import Path
texts=json.load(open("rt_corpus.json"))["texts"]
assert len(texts)==64
out=Path(".")
stream=True
def send(j):
 i=j
 params=dict(model="/data/higgs-v2",input=texts[i],voice="default",response_format="pcm" if stream else "wav",stream=stream)
 if stream:params.update(stream_format="audio")
 req=urllib.request.Request("http://127.0.0.1:19876/v1/audio/speech",json.dumps(params).encode(),{"Content-Type":"application/json"})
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
 (out/f"{tag}.pcm").write_bytes(pcm)
 return dict(arrivals=arrivals,i=i,start=start-zero,t=elapsed,first=ttf if stream else None,d=len(pcm)/48000,sha=hashlib.sha256(pcm).hexdigest())

zero=time.perf_counter()
for pair,i in enumerate([0,1,27,28,5,8,39,42,49,52,3,10,35,44,59,62,27,28,27,28]):
 for arm in ('AB' if pair%4 in (0,3) else 'BA'):
  tag=f'{arm}-{pair}-{4401+pair}-{i}'
  Path('tag').write_text(tag)
  r=send(i)
  print(json.dumps(dict(tag=tag,**r)),flush=True)
