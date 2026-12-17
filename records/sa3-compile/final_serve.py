import subprocess,os,time,json,hashlib,io,wave,urllib.request,signal
from pathlib import Path
base='http://127.0.0.1:18785'
files=Path('vllm_omni/diffusion/models/stable_audio_3')
pipe=files/'pipeline_stable_audio_3.py'
dit=files/'stable_audio_3_transformer.py'
src=pipe.read_text()
tsrc=dit.read_text()
def configure(arm):
    for path,original in [(pipe,src),(dit,tsrc)]:
        path.write_text(original if arm=='base' else (Path('candidate') /path.name).read_text())

def call(d,n,seed,phase,arm):
    prompt='A jazz trio plays a soft waltz' if d==6 else 'Steady ocean waves with distant gulls'
    payload=dict(model='/study/model',input=prompt,audio_length=d,num_inference_steps=n,guidance_scale=7.,seed=seed)
    req=urllib.request.Request(base+'/v1/audio/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    start=time.monotonic()
    with urllib.request.urlopen(req,timeout=900) as res:data=res.read()
    elapsed=time.monotonic()-start
    if phase=="bench": Path(f"/out/{arm}-{d}s-{n}steps-{seed}.wav").write_bytes(data)
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getnchannels(),w.getframerate(),w.getnframes())==(2,44100,d*44100)
        pcm=w.readframes(w.getnframes())
        assert any(pcm)
    print('ROW',json.dumps(dict(arm=arm,boot=boot,phase=phase,d=d,n=n,seed=seed,t=elapsed,pcm=hashlib.sha256(pcm).hexdigest(),wav=hashlib.sha256(data).hexdigest())))
for boot,arm in enumerate(['base','native','native','base']):
    configure(arm)
    start=time.monotonic()
    print('START',boot,arm)
    cmd='vllm serve /study/model --omni --model-class-name StableAudio3Pipeline --trust-remote-code --host 127.0.0.1 --port 18785'.split()
    p=subprocess.Popen(cmd,start_new_session=True)
    try:
        for _ in range(650):
            if p.poll() is not None:raise RuntimeError(p.returncode)
            try:
                with urllib.request.urlopen(base+'/v1/models',timeout=3) as resp:
                    if resp.status==200:break
            except OSError:time.sleep(2)
        else:raise TimeoutError
        print('READY',arm,time.monotonic()-start)
        for d in [6,30]:call(d,8,42,'warm',arm)
        for seed in ([42,43] if boot<2 else [44,45]):
            for d,n in [(6,8),(6,50),(30,100)]:call(d,n,seed,'bench',arm)
    finally:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        time.sleep(3)
print('ALL_COMPLETE')
