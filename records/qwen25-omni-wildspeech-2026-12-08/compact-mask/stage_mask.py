from pathlib import Path
import json, time, torch
from functools import wraps
import os
source=Path('/study/default.py').read_text()
exec(source[:source.index('dit = model.')])
dit=model.token2wav.code2wav_dit_model
original=dit._create_block_diff
def compact(h):
    return original(h)[:1,:1]
stage={}
buffers={}
def instrument(module, name, label):
    method=getattr(module,name)
    @wraps(method)
    def call(*args,**kwargs):
        torch.cuda.synchronize()
        start=time.perf_counter()
        value=method(*args,**kwargs)
        torch.cuda.synchronize()
        stage[label]=time.perf_counter()-start
        return value
    setattr(module,name,call)
for module,name,label in ((model.thinker,'generate','thinker'),(model.talker,'generate','talker'),(model.token2wav,'forward','wav')):
    instrument(module,name,label)
body=source[source.index("conv[1]['content']="):]
body=body.replace('enumerate(rows)','enumerate(rows[:4])')
body=body.replace('dit.forward=replay if enabled else original','dit._create_block_diff=compact if enabled else original')
body=body.replace('wav_ms=wav_ms','stage_s=dict(stage),wav_ms=1000*stage["wav"]')
body=body.replace("'paired.jsonl'","'mask-stage.jsonl'").replace('graph=enabled','compact=enabled')
exec(body)
