import hashlib, json, unicodedata
from pathlib import Path
import jiwer, numpy as np, opencc, scipy.signal
from faster_whisper import WhisperModel

cc = opencc.OpenCC('t2s')
def norm(s,lang):
    s=cc.convert(s.lower())
    s=''.join(c for c in s if not unicodedata.category(c).startswith('P'))
    return ' '.join(s.split()) if lang=='en' else ''.join(s.split())

texts=json.load(open("rt_corpus.json"))["texts"]
model=WhisperModel('/data/asr',device='cuda',compute_type='float16')
cache={}
for a in ('B','E','X','X2','E2','B2'):
    for g in map(json.loads,open(a+'.jsonl')):
        if g['c']==0: continue
        for j,r in enumerate(g['rows']):
            i=r['i']
            raw=Path(a,f"{g['key']}-{j}.pcm").read_bytes()
            digest=hashlib.sha256(raw).hexdigest()
            assert digest==r['sha'] and len(raw)==round(r['d']*48000)
            lang='zh' if i%2 else 'en'
            ref=norm(texts[i],lang)
            if (digest,lang) not in cache:
                pcm=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768
                segments,_=model.transcribe(scipy.signal.resample_poly(pcm,2,3),language=lang,beam_size=5,condition_on_previous_text=False)
                cache[digest,lang]=norm(''.join(s.text for s in segments),lang)
            hyp=cache[digest,lang]
            out=(jiwer.process_words if lang=='en' else jiwer.process_characters)(ref,hyp)
            edits=out.substitutions+out.deletions+out.insertions
            print(json.dumps(dict(arm=a,key=g['key'],c=g['c'],j=j,i=i,lang=lang,sha=digest,ref=ref,hyp=hyp,edits=edits,n=out.hits+out.substitutions+out.deletions),ensure_ascii=False),flush=True)
