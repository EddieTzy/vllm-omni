from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
import hashlib
import io
import json
import sys
import time
import wave
import requests

arm, boot = sys.argv[1:]
folder = Path(__file__).resolve().parent
def run(c, duration, steps, n, kind):
    gate = Barrier(c)
    def worker(slot):
        gate.wait()
        for i in range(slot,n,c):
            start = time.monotonic()
            r = requests.post('http://127.0.0.1:18789/v1/audio/generate',json=dict(
                model='/work/sa3-base', input='A jazz trio plays a soft waltz',
                audio_length=duration, num_inference_steps=steps, guidance_scale=7., seed=42),timeout=300)
            end = time.monotonic()
            r.raise_for_status()
            with wave.open(io.BytesIO(r.content)) as w:
                assert (w.getnchannels(),w.getframerate(),w.getnframes())==(2,44100,44100*duration)
            print(json.dumps(dict(arm=arm,boot=boot,c=c,duration=duration,steps=steps,kind=kind,i=i,
                                  start=start,end=end,sha=hashlib.sha256(r.content).hexdigest())),flush=True)
    with ThreadPoolExecutor(c) as pool:
        list(pool.map(worker,range(c)))
cases = [(6,8),(6,50),(30,50)]
for d,k in cases: run(1,d,k,1,'warm')
order=[(c,d,k) for d,k in cases for c in (4,8)]
if boot in ('b2','a2'): order.reverse()
for c,d,k in order: run(c,d,k,16,'measure')
if boot in ('a1','b1'):
    (folder/f'profile-{boot}').touch()
    run(8,6,8,8,'profile')
