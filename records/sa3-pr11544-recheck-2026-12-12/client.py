import hashlib,json,time,urllib.request,wave,io,sys
from pathlib import Path
arm, pair=sys.argv[1],int(sys.argv[2])
cases=[(6,50,'A jazz trio plays a soft waltz'),(30,100,'Steady ocean waves with distant gulls')]
def call(seconds,steps,prompt,measured):
    body=dict(model='/study/model',input=prompt,audio_length=seconds,num_inference_steps=steps,guidance_scale=7.,seed=42+pair)
    request=urllib.request.Request('http://127.0.0.1:18785/v1/audio/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    start=time.perf_counter()
    with urllib.request.urlopen(request,timeout=600) as response:data=response.read()
    elapsed=time.perf_counter()-start
    with wave.open(io.BytesIO(data)) as wav:
        shape=(wav.getnchannels(),wav.getframerate(),wav.getnframes())
    assert shape==(2,44100,seconds*44100),shape
    row=dict(arm=arm,pair=pair,seconds=seconds,steps=steps,wall_seconds=elapsed,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),shape=shape,measured=measured)
    print(json.dumps(row),flush=True)
    if measured:Path(f'/study/out/{arm}-{pair}-{seconds}s.wav').write_bytes(data)
for seconds,steps,prompt in cases:call(seconds,steps,prompt,False)
for seconds,steps,prompt in cases:call(seconds,steps,prompt,True)
