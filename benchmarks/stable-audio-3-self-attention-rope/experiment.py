import hashlib
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors import safe_open
from vllm_omni.diffusion.models.stable_audio_3.pipeline_stable_audio_3 import StableAudio3Pipeline
root = "/work/sa3-base"
torch.manual_seed(11)
model = StableAudio3Pipeline(od_config=SimpleNamespace(model=root,dtype=torch.bfloat16,enable_diffusion_pipeline_profiler=False)).eval()
with safe_open(root + "/model.safetensors",framework="pt") as f:
    assert len(model.load_weights((k,f.get_tensor(k)) for k in f.keys())) == len(f.keys())
model.cuda()
model.diffusion_model.to(torch.bfloat16)
model.pretransform.float()
import inspect
import statistics
import textwrap
import time
from types import MethodType
from vllm_omni.diffusion.models.stable_audio_3 import stable_audio_3_transformer as mod

output = Path('/work/sa3-dec4-rope')
original = mod.Attention.forward
layers = [m for m in model.diffusion_model.modules() if isinstance(m, mod.Attention)]
assert layers
source = textwrap.dedent(inspect.getsource(original))
start = source.index('        q = apply_rotary_pos_emb(q, q_freqs)')
stop = source.index('        q = q.to(v.dtype)',start)
# The optimized case keeps the same float32 arithmetic as apply_rotary_pos_emb.
# Use a single-entry cache, cleared on each pipeline invocation; retain the
# source tensor by identity to prevent accidental reuse after allocator recycling.
cache = {}
def shared(q,k,freq):
    if cache.get('source') is not freq or cache.get('length') != q.shape[-2]:
        f = freq[-q.shape[-2]:,:]
        cache.update(source=freq,length=q.shape[-2],cos=f.cos(),sin=f.sin())
    def rotate(t):
        r=freq.shape[-1]
        rotated=t[...,:r]*cache['cos'] + mod.rotate_half(t[...,:r])*cache['sin']
        return torch.cat((rotated,t[...,r:]),dim=-1)
    return rotate(q),rotate(k)
new="""        if rotary_pos_emb_k is None and q.shape[-2] == k.shape[-2] and freqs.ndim == 2:
            q, k = shared(q, k, freqs)
        else:
            q = apply_rotary_pos_emb(q, q_freqs)
            k = apply_rotary_pos_emb(k, k_freqs)
"""
source=source[:start]+new+source[stop:]
source=source.replace('if q.shape[-2] >= k.shape[-2]:','if q.shape[-2] == k.shape[-2] and freqs.ndim == 2:\n                pass\n            elif q.shape[-2] >= k.shape[-2]:')
scope=dict(vars(mod),shared=shared)
exec(source,scope)
candidate=scope['forward']

@torch.inference_mode()
def run(seconds,steps,arm,profile=False):
    cache.clear()
    impl=(original,candidate)[arm]
    for m in layers:
        m.forward=MethodType(impl,m)
    if profile:
        first=layers[0]
        def probe(*args,**kw):
            first.forward=MethodType(impl,first)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                y=impl(first,*args,**kw)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(output/f'layer-{arm}.json.gz'))
            return y
        first.forward=probe
    params=SimpleNamespace(num_inference_steps=steps,guidance_scale_provided=True,guidance_scale=7.,seed=42,generator=None,extra_args={'audio_end_in_s':seconds})
    torch.cuda.synchronize()
    start=time.perf_counter()
    audio=model(SimpleNamespace(prompts=[{'prompt':'A jazz trio plays a soft waltz','negative_prompt':'distortion'}],sampling_params=params)).output.float().cpu().contiguous()
    elapsed=time.perf_counter()-start
    assert audio.isfinite().all() and audio.numel()==seconds*44100*2
    if arm:
        assert 'source' in cache
    return elapsed, hashlib.sha256(audio.numpy().tobytes()).hexdigest()

for seconds,steps in [(6,8),(6,50),(30,50)]:
    for arm in (0,1): run(seconds,steps,arm)
    rows=[]
    for arm in [0,1,1,0]*3:
        elapsed,digest=run(seconds,steps,arm)
        rows.append(dict(arm=arm,seconds=elapsed,sha256=digest))
    print(json.dumps(dict(duration=seconds,steps=steps,rows=rows,exact=len({r['sha256'] for r in rows})==1,median=[statistics.median(r['seconds'] for r in rows if r['arm']==a) for a in (0,1)])),flush=True)
for arm in (0,1): run(6,8,arm,profile=True)
