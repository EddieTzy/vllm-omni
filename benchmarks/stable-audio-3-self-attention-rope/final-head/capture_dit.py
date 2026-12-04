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

from vllm_omni.diffusion.models.stable_audio_3 import stable_audio_3_transformer as mod
dit = next(m for m in model.diffusion_model.modules() if isinstance(m, mod.ContinuousTransformer))
forward = dit.forward
def capture(*args, **kwargs):
    dit.forward = forward
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        y = forward(*args, **kwargs)
        torch.cuda.synchronize()
    prof.export_chrome_trace(f'/work/sa3-rope-final/dit-{sys.argv[1]}.json.gz')
    print({e.key:e.count for e in prof.key_averages() if e.key in ('aten::cos','aten::sin')}, flush=True)
    return y
params=SimpleNamespace(num_inference_steps=8,guidance_scale_provided=True,guidance_scale=7.,seed=42,generator=None,extra_args={'audio_end_in_s':6})
with torch.inference_mode():
    request = SimpleNamespace(prompts=[{'prompt':'A jazz trio plays a soft waltz','negative_prompt':'distortion'}],sampling_params=params)
    model(request)
    dit.forward = capture
    model(request)
