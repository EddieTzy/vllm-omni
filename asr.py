import sys,numpy,scipy.signal
sys.path.append("/deps")
print("packages",numpy.__version__,scipy.__version__)
from faster_whisper import WhisperModel
import jiwer,scipy.signal, numpy as np, json,hashlib,sys,re
from pathlib import Path
model=WhisperModel('/asr',device='cuda',compute_type='float16')
def norm(t):
    return ' '.join(re.sub("[^a-z0-9 ]"," ",t.lower().replace("’","").replace("'","")).split())
for r in json.load(open('requests.json')):
    i=r['id']
    ref=norm(r['text'])
    for arm in ["multi"]:
        p=Path(f"/result/{i}.f32")
        x=np.fromfile(p,dtype='<f4')
        assert len(x)>0 and np.isfinite(x).all()
        segments,_=model.transcribe(scipy.signal.resample_poly(x,2,3),language='en',beam_size=5,condition_on_previous_text=False)
        hyp=norm(' '.join(s.text for s in segments))
        score=jiwer.process_words(ref,hyp)
        print('SCORE',json.dumps(dict(id=i,arm=arm,sha=hashlib.sha256(x.tobytes()).hexdigest(),ref=ref,hyp=hyp,n=len(ref.split()),errors=score.deletions+score.insertions+score.substitutions,peak=float(np.abs(x).max()),clip=int((np.abs(x)>=1).sum()),rms=float(np.mean(x*x)**.5))),flush=True)
