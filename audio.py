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
params = SimpleNamespace(num_inference_steps=50,guidance_scale_provided=True,guidance_scale=7.,seed=42,generator=None,extra_args={"audio_end_in_s":6})
with torch.inference_mode():
    audio = model(SimpleNamespace(prompts=[{"prompt":"A jazz trio plays a soft waltz","negative_prompt":"distortion"}],sampling_params=params)).output.float().cpu().reshape(2,-1)
assert audio.shape==(2,264600) and audio.isfinite().all()
print("raw fp32",hashlib.sha256(audio.numpy().tobytes()).hexdigest())
with wave.open("/out/"+sys.argv[1]+".wav","wb") as f:
    f.setparams((2,2,44100,0,"NONE","not compressed"))
    f.writeframes((audio.T.clamp(-1,1)*32767).round().short().numpy().tobytes())
