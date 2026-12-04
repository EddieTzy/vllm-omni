import base64
import io
import json
import statistics
import time
import wave
from pathlib import Path
import urllib.request

root=Path.home()/'omni-pr-eval/index-ar-position'
flag=root/'active'
ref=Path.home()/'zyb-fish-pr/build-source/docs/_static/audio/ref_voice.wav'
def reference(seconds):
    buf=io.BytesIO()
    with wave.open(str(ref),'rb') as inp, wave.open(buf,'wb') as out:
        out.setparams(inp.getparams())
        out.writeframes(inp.readframes(round(seconds*inp.getframerate())))
    return 'data:audio/wav;base64,'+base64.b64encode(buf.getvalue()).decode()
cases=[('short','你好，欢迎回来。',reference(1.5)),('long','今天下午我们去图书馆，先找一本关于音乐的书，然后一起讨论。',reference(4))]
def request(case,arm,warm=False):
    tag,text,clip=case
    payload=dict(model='IndexTTS2',input=text,ref_audio=clip,response_format='pcm',stream=True,seed=42)
    req=urllib.request.Request('http://127.0.0.1:18787/v1/audio/speech',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    t=time.perf_counter()
    try:
        with urllib.request.urlopen(req,timeout=200) as resp:
            head=resp.read(2)
            first=time.perf_counter()-t
            data=head+resp.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read()[:500]) from exc
    elapsed=time.perf_counter()-t
    assert len(data)>4410 and len(data)%2==0
    audio=len(data)/44100
    (root/f'{tag}-{arm}.pcm').write_bytes(data)
    print(json.dumps(dict(warm=warm,case=tag,arm=arm,latency=elapsed,first=first,audio=audio,rtf=elapsed/audio)),flush=True)
for j,arm in enumerate([0,1]+[0,1,1,0]*6):
    if arm: flag.touch()
    else: flag.unlink(missing_ok=True)
    for case in cases:
        if j and j<2 or j>=2:
            # The first request after changing layout can allocate the packed weights.
            if case is cases[0] and (j==1 or arm!=previous):
                request(case,arm,True)
        request(case,arm,j<2)
    previous=arm
flag.unlink(missing_ok=True)

def profile_endpoint(endpoint):
    data=json.dumps({"stages":[0]}).encode()
    req=urllib.request.Request('http://127.0.0.1:18787/'+endpoint,data,{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as response:
        print(endpoint,response.read(),flush=True)
for arm in (0,1):
    if arm: flag.touch()
    else: flag.unlink(missing_ok=True)
    profile_endpoint('start_profile')
    try:
        request(cases[0],arm,True)
    finally:
        profile_endpoint('stop_profile')
flag.unlink(missing_ok=True)
