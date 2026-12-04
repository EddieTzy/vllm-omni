import concurrent.futures
import hashlib
import io
import json
import time
import wave
from pathlib import Path
import requests

root=Path.home()/'omni-pr-eval/sa3-dec4-rope'
flag=root/'active'
url='http://127.0.0.1:18789/v1/audio/generate'
cases=[(6,8),(6,50),(30,50)]
for duration,steps in cases:
    for i,arm in enumerate([0,1]+[0,1,1,0]*3):
        if arm: flag.touch()
        else: flag.unlink(missing_ok=True)
        payload=dict(model='/work/sa3-base',input='A jazz trio plays a soft waltz',audio_length=duration,num_inference_steps=steps,guidance_scale=7.,seed=42)
        start=time.perf_counter()
        response=requests.post(url,json=payload,timeout=600)
        elapsed=time.perf_counter()-start
        response.raise_for_status()
        data=response.content
        with wave.open(io.BytesIO(data)) as wav:
            assert (wav.getnchannels(),wav.getframerate(),wav.getnframes())==(2,44100,44100*duration)
        print(json.dumps(dict(duration=duration,steps=steps,arm=arm,warm=i<2,elapsed=elapsed,rtf=elapsed/duration,sha256=hashlib.sha256(data).hexdigest())),flush=True)
flag.unlink(missing_ok=True)
