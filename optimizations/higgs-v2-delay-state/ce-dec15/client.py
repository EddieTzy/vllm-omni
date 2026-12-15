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
 req=urllib.request.Request("http://127.0.0.1:19878/v1/audio/speech",json.dumps(params).encode(),{"Content-Type":"application/json"})
 start=time.perf_counter()
 with urllib.request.urlopen(req,timeout=150) as r:
  first=r.read(2)
  ttf=time.perf_counter()-start
  data=first+r.read()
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
 return dict(i=i,start=start-zero,t=elapsed,first=ttf if stream else None,d=len(pcm)/48000,sha=hashlib.sha256(pcm).hexdigest())

stream=False
def batch(tag,n,c,off=0):
 global key,offset,zero
 key=tag
 offset=off
 Path('mode').write_text(tag)
 with concurrent.futures.ThreadPoolExecutor(c) as pool:
  zero=time.perf_counter()
  rows=list(pool.map(send,range(n)))
  wall=time.perf_counter()-zero
 print(json.dumps(dict(key=key,wall=wall,rate=sum(x['d'] for x in rows)/wall,rows=rows)),flush=True)
if arm=='C':
 for v in 'BCP': batch(v+'warm',16,16)
 for i in range(4):
  for v in ('BCP' if i%2==0 else 'PCB'):batch(v+'-'+str(i),1,1,i)
 for j,v in enumerate('BPCCPB'):batch(v+str(j),128,32,32*(j//3))
else:
 for v in 'BE':batch(v+'warm',16,16)
 for i in range(6):
  for v in ('BE' if i%2==0 else 'EB'):batch(v+'-'+str(i),1,1,i)
 for j,v in enumerate('BEEB'):batch(v+str(j),128,32,32*(j//2))
