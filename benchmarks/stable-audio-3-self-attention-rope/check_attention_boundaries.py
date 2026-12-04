import ast
import contextvars
import inspect
import json
import types
from pathlib import Path

import torch
from vllm_omni.diffusion.models.stable_audio_3 import stable_audio_3_transformer as base

torch.manual_seed(123)
torch.set_num_threads(1)
cache = contextvars.ContextVar("test_cache", default=None)
src = Path('/work/sa3-dec4-rope/http_transformer.py').read_text()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name=='Attention')
fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name=='forward')
scope=dict(vars(base),_rope_experiment_cache=cache)
exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'candidate','exec'),scope)
for dtype in (torch.float32,torch.bfloat16):
    for b,q,k,ctx,mode in [(1,1,1,False,'shared'),(2,9,9,False,'shared'),(2,9,9,True,'shared'),(2,9,9,True,'own-k'),(1,9,5,True,'shared'),(1,5,9,True,'shared'),(2,9,9,False,'batched'),(2,9,9,False,'off')]:
        layer=base.Attention(64,32,64 if ctx else None,zero_init_output=False).to(dtype)
        x=torch.randn(b,q,64,dtype=dtype)
        y=torch.randn(b,k,64,dtype=dtype) if ctx else None
        freq=torch.randn(max(q,k),16) if mode!='batched' else torch.randn(b,max(q,k),16)
        kw=dict(context=y,rotary_pos_emb=(freq,1.) if mode!='off' else None,rotary_pos_emb_k=(torch.randn(k,16),1.) if mode=='own-k' else None)
        table={}; token=cache.set(table)
        try:
            with torch.no_grad():
                ref=layer(x,**kw)
                for i in range(2):
                    got=scope['forward'](layer,x,**kw)
                    torch.testing.assert_close(got,ref,rtol=0,atol=0)
            print(json.dumps(dict(dtype=str(dtype),b=b,q=q,k=k,context=ctx,mode=mode,reused=bool(table),exact=True)),flush=True)
        finally: cache.reset(token)
