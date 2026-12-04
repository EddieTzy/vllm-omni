import sys
import hashlib
import io
import json
import time
import wave
from pathlib import Path
import requests

arm,boot=sys.argv[1:]
url='http://127.0.0.1:18789/v1/audio/generate'
cases=[(6,8),(6,50),(30,50)]
for duration,steps in cases:
    for i in range(5):
        payload=dict(model='/work/sa3-base',input='A jazz trio plays a soft waltz',audio_length=duration,num_inference_steps=steps,guidance_scale=7.,seed=42)
        start=time.perf_counter()
        response=requests.post(url,json=payload,timeout=600)
        elapsed=time.perf_counter()-start
        response.raise_for_status()
        data=response.content
        with wave.open(io.BytesIO(data)) as wav:
            assert (wav.getnchannels(),wav.getframerate(),wav.getnframes())==(2,44100,44100*duration)
        print(json.dumps(dict(duration=duration,steps=steps,arm=arm,boot=boot,warm=i==0,elapsed=elapsed,rtf=elapsed/duration,sha256=hashlib.sha256(data).hexdigest())),flush=True)

