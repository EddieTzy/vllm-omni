import hashlib
import io
import json
from pathlib import Path
import random
import time
import wave
import requests

folder = Path(__file__).resolve().parent
rng = random.Random(492)
cases = [(6, 8), (6, 50), (30, 50)]
def run(duration, steps, block, pos, arm):
    tag = ('trace-' if block == -2 else '') + f'{duration}-{steps}-{block}-{pos}'
    (folder/'selected').write_text(f'{tag} {arm}')
    payload = dict(model='/work/sa3-base', input='A jazz trio plays a soft waltz', audio_length=duration,
                   num_inference_steps=steps, guidance_scale=7., seed=42)
    start = time.perf_counter()
    resp = requests.post('http://127.0.0.1:18789/v1/audio/generate', json=payload, timeout=600)
    elapsed = time.perf_counter()-start
    resp.raise_for_status()
    with wave.open(io.BytesIO(resp.content)) as audio:
        assert (audio.getnchannels(),audio.getframerate(),audio.getnframes()) == (2,44100,duration*44100)
    print(json.dumps(dict(tag=tag,duration=duration,steps=steps,block=block,pos=pos,arm=arm,http=elapsed,sha256=hashlib.sha256(resp.content).hexdigest())), flush=True)
for d,k in cases:
    for arm in (0,1): run(d,k,-1,arm,arm)
for block in range(6):
    rng.shuffle(cases)
    for d,k in cases:
        for pos, arm in enumerate((0,1,1,0) if block%2==0 else (1,0,0,1)):
            run(d,k,block,pos,arm)

for arm in (0,1): run(6,8,-2,arm,arm)
