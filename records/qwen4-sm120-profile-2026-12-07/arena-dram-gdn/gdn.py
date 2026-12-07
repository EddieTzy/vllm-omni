import importlib
import json
import math
import statistics
import sys
from pathlib import Path

import torch
orig=importlib.import_module('vllm.third_party.flash_linear_attention.ops.fused_recurrent')
src=Path(orig.__file__).read_text().replace('from .op import','from vllm.third_party.flash_linear_attention.ops.op import')
start=src.index('def fused_recurrent_gated_delta_rule_packed_decode_kernel')
end=src.index('def validate_packed_decode_inputs',start)
section=src[start:end]
a='tl.load(p_h0, mask=mask_h, other=0)'
b='tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)'
assert section.count(a)==section.count(b)==1
section=section.replace(a,a[:-1]+', cache_modifier=".cg")').replace(b,b[:-1]+', cache_modifier=".cs")')
Path('/tmp/q4_gdn_stream.py').write_text(src[:start]+section+src[end:])
sys.path.insert(0,'/tmp')
ops=[m.fused_recurrent_gated_delta_rule_packed_decode for m in (orig,importlib.import_module('q4_gdn_stream'))]
torch.manual_seed(4711)
def rand(*shape):
    return torch.randn(*shape,dtype=torch.bfloat16,device='cuda')
def run(B):
    banks=max(30,math.ceil(256/(2*B)))
    common=[]
    for i in range(banks):
        x=rand(B,8192); ab=rand(B,64); alog=torch.zeros(32,device='cuda'); dt=rand(32)
        state=torch.randn(B+1,32,128,128,device='cuda')
        out=torch.empty(B,1,32,128,dtype=torch.bfloat16,device='cuda')
        ids=torch.randperm(B,device='cuda',dtype=torch.int32)+1
        common.append((x,ab[:,32:],ab[:,:32],alog,dt,128**-.5,state,out,ids,True))
    args=common[0]
    separate=[(*args[:6],args[6].clone(),args[7].clone(),*args[8:]) for _ in ops]
    for _ in range(32):
        for fn,vals in zip(ops,separate): fn(*vals)
    assert all(torch.equal(separate[0][k],separate[1][k]) for k in (6,7))
    graphs=[]
    for fn in ops:
        for vals in common:fn(*vals)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for vals in common:fn(*vals)
        graphs.append(g)
    t=[[],[]]
    for arm in (0,1,1,0)*4:
        g=graphs[arm];g.replay()
        start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(16):g.replay()
        end.record();end.synchronize()
        t[arm].append(start.elapsed_time(end)*1000/(banks*16))
    print(json.dumps(dict(batch=B,banks=banks,us=list(map(statistics.median,t)),samples=t,state_and_output_equal=True)),flush=True)
for b in (1,4,8,16,32):run(b)
