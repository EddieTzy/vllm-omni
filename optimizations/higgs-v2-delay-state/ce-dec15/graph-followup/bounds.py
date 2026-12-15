"""Exercise the exact experimental guard with synthetic request metadata, without a GPU."""
from pathlib import Path
from types import SimpleNamespace as NS
import ast,sys
from contextlib import nullcontext
import numpy as np
p=Path(sys.argv[1])/'vllm_omni/model_executor/models/higgs_audio_v2/model_state.py'
node=next(n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='can_replay_decode')
exec('from __future__ import annotations\n'+ast.unparse(node))
class Prev:
    def __init__(self):self.calls=0
    def cpu(self):self.calls+=1;return self
    def numpy(self):return np.array([[4],[1],[4]])
prev=Prev()
req=NS(last_sampled_tokens=prev)
history={rid:dict(audio_out_ids=NS(numel=lambda:8)) for rid in 'ab'}
state=NS(_phase='reuse',_audio_buffer=1,model=NS(config=NS(audio_token_id=4),_audio_state=history))
def test(name,want,token=4,count=1,ready=True,keys=('a','b'),prefill=False,ids=('b','a'),fallback=False):
    state._host=(keys,np.array([[4],[token]]),np.array([1,count]),NS(query=lambda:ready))
    b=NS(req_ids=list(ids),idx_mapping_np=[2,0],has_prefill=prefill)
    prev.calls=0
    result=can_replay_decode(state,b,req)
    assert result==want and bool(prev.calls)==fallback,(name,result,prev.calls)
    print(name,result,'old guard calls',prev.calls)
test('reorder',True)
test('compact',True,ids=('b',))
test('EOS',False,token=5)
test('delay',False,token=9)
test('text',False,token=1)
test('prefill_one_token',False,prefill=True)
test('resume_missing_previous',False,keys=('x','y'))
test('resume_prefill',False,prefill=True,token=5)
test('no_output',False,count=0)
test('copy_pending',True,ready=False,fallback=True)
del history['b']
test('request_reuse_no_history',False)
