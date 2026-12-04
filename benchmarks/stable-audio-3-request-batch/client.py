import hashlib, io, json, pathlib, sys, threading, time, wave
from concurrent.futures import ThreadPoolExecutor
import requests
arm,boot=sys.argv[1:]
root=pathlib.Path(__file__).resolve().parent
prompts=['A jazz trio plays a soft waltz','A distorted electric guitar plays heavy metal with drums']
def job(name,steps,order,durations=(6,6),seeds=(42,817)):
    gate=threading.Barrier(2)
    def one(i):
        gate.wait()
        if i==order[1]: time.sleep(0.004)
        start=time.monotonic()
        r=requests.post('http://127.0.0.1:18789/v1/audio/generate',json=dict(model='/work/sa3-base',input=prompts[i],audio_length=durations[i],num_inference_steps=steps,guidance_scale=7.,seed=seeds[i]),timeout=150)
        end=time.monotonic()
        if not r.ok: raise RuntimeError(r.text[:700])
        with wave.open(io.BytesIO(r.content)) as w:
            assert (w.getnframes(),w.getnchannels(),w.getframerate())==(44100*durations[i],2,44100)
        dest=root/f'{boot}-{name}-{steps}-{i}.wav'
        if name in ('warm','reverse','mixed','changed'): dest.write_bytes(r.content)
        return dict(i=i,start=start,end=end,sha=hashlib.sha256(r.content).hexdigest())
    with ThreadPoolExecutor(2) as pool: rows=list(pool.map(one,order))
    print(json.dumps(dict(arm=arm,boot=boot,name=name,steps=steps,durations=durations,seeds=seeds,rows=rows)),flush=True)
for steps in (8,50):
    job('warm',steps,[0,1])
    for i in range(4): job('measure',steps,([0,1],[1,0])[i%2])
    job('reverse',steps,[1,0])
job('changed',8,[0,1],seeds=(42,818))
job('mixed',8,[0,1],durations=(6,7))
