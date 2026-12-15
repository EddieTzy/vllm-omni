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
 req=urllib.request.Request("http://127.0.0.1:19882/v1/audio/speech",json.dumps(params).encode(),{"Content-Type":"application/json"})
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
def run(label,mode,c,n,off,streaming):
 global key,offset,zero,stream
 key=label
 stream=streaming
 offset=off
 Path('phase').write_text(mode)
 with concurrent.futures.ThreadPoolExecutor(c) as pool:
  zero=time.perf_counter()
  rows=list(pool.map(send,range(n)))
  wall=time.perf_counter()-zero
 print(json.dumps(dict(key=key,mode=mode,c=c,stream=stream,wall=wall,rate=sum(x['d'] for x in rows)/wall,rows=rows)),flush=True)
run('warm','ordinary',16,16,0,True)
run('shadow','shadow',32,64,0,True)
for i in [0,1,33,62]:
 for m in ['ordinary','reuse']:run(f'{m}-{i}',f'{m}-{i}',1,1,i,False)
for j,mode in enumerate(['ordinary','reuse','reuse','ordinary'] if not arm.endswith('2') else ['reuse','ordinary','ordinary','reuse']):
 for stream in [True,False]:
  run(f'{j}-{stream}',mode,32,128,32*(j//2),stream)
for mode in ['ordinary','reuse']:
 run('trace-'+mode,'trace-'+mode,32,48,0,True)
run('flush','finish',1,1,4,False)
