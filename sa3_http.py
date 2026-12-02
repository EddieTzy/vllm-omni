import hashlib
import json
import time
from pathlib import Path
import requests

url="http://127.0.0.1:18785/v1/audio/generate"
def call(duration,steps,prompt,arm):
    Path("/work/sa3-arm").write_text(arm)
    start=time.monotonic()
    r=requests.post(url,json=dict(model="/work/sa3-base",input=prompt,audio_length=duration,
                guidance_scale=7.,num_inference_steps=steps,seed=42),timeout=600)
    elapsed=time.monotonic()-start
    if r.status_code!=200: raise RuntimeError((r.status_code,r.text[:1600]))
    assert r.content[:4]==b"RIFF" and r.content[8:12]==b"WAVE"
    return dict(seconds=duration,steps=steps,arm=arm,wall=round(elapsed,4),sha256=hashlib.sha256(r.content).hexdigest(),bytes=len(r.content))
for duration,steps,prompt in [(6,50,"A jazz trio plays a soft waltz"),(30,100,"Steady ocean waves with distant gulls")]:
    for arm in ["baseline","candidate"]:call(duration,3,prompt,arm)
    for pair,order in enumerate([("baseline","candidate"),("candidate","baseline")]*2):
        for arm in order:
            print(json.dumps(dict(pair=pair,**call(duration,steps,prompt,arm))),flush=True)
