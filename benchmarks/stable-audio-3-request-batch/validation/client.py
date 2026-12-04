import concurrent.futures as cf
import hashlib
import io
import json
from pathlib import Path
import threading
import time
import wave
import requests

ROOT = Path(__file__).resolve().parent
PROMPTS = [
    'A jazz trio plays a soft waltz',
    'A distorted electric guitar plays heavy metal with drums',
    'Solo grand piano playing a slow gentle classical nocturne',
    'A swelling string orchestra playing a dramatic cinematic theme',
    'A fast electronic dance beat with pulsing synthesizer bass',
    'Rain falling on a roof with rolling thunder in the distance',
]
SEEDS = [[42,817,19,71,1003,301], [137,2048,83,615,472,990]]

def request(index, seed, steps, name, save=False):
    tic = time.monotonic()
    res = requests.post('http://127.0.0.1:18789/v1/audio/generate', json=dict(
        model='/work/sa3-base', input=PROMPTS[index], audio_length=6,
        num_inference_steps=steps,guidance_scale=7.,seed=seed),timeout=180)
    end = time.monotonic()
    res.raise_for_status()
    with wave.open(io.BytesIO(res.content)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes(), w.getsampwidth())==(2,44100,264600,2)
    if save: (ROOT/f'{name}-{index}-{seed}-{steps}.wav').write_bytes(res.content)
    return dict(name=name,index=index,seed=seed,steps=steps,start=tic,end=end,sha256=hashlib.sha256(res.content).hexdigest())

def emit(rows):
    for row in rows: print(json.dumps(row), flush=True)

def set_wait(ms):
    tmp=ROOT/'schedule.tmp'
    tmp.write_text(str(ms))
    tmp.replace(ROOT/'schedule')

def main():
    for ms in (0,25):
        set_wait(ms)
        request(0,42,8,'warm')
    for block in range(12):
        for pos,ms in enumerate((0,25,25,0) if block%2==0 else (25,0,0,25)):
            set_wait(ms)
            row=request(0,42,8,'single-latency')
            emit([dict(row,block=block,pos=pos,ms=ms)])
    set_wait(25)
    for seeds in SEEDS:
        for steps in (8,50):
            for i in range(6):
                emit([request(i,seeds[i],steps,'single',True)])
            for name,pairs in [('batch',[(0,1),(2,3),(4,5)]),('partner',[(0,3),(2,5),(4,1)])]:
                for pair in pairs:
                    gate=threading.Barrier(2)
                    def one(i):
                        gate.wait()
                        return request(i,seeds[i],steps,name,True)
                    with cf.ThreadPoolExecutor(max_workers=2) as pool: emit(list(pool.map(one,pair)))
if __name__ == '__main__': main()
