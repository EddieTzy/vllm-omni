import inspect
import json
import os
import statistics
import textwrap
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
import torch.nn.functional as F
import yaml
from vllm_omni.model_executor.models.indextts2.s2mel.modules import diffusion_transformer as dt
from vllm_omni.model_executor.models.indextts2.s2mel.modules.flow_matching import CFM
from vllm_omni.model_executor.models.indextts2.dit_cuda_graph import CUDAGraphDiTRunner

root = Path('/work/index-dec4')
args = json.loads(json.dumps(yaml.safe_load((root/'config.yaml').read_text())['s2mel']), object_hook=lambda d: SimpleNamespace(**d))
model = CFM(args).eval()
state = torch.load(root/'s2mel.pth', map_location='cpu', weights_only=True)['net']['cfm']
missing, unexpected = model.load_state_dict(state, strict=False)
assert not (set(missing) & set(dict(model.named_parameters()))), missing
del state
model.cuda()
est = model.estimator
from vllm_omni.model_executor.models.indextts2.indextts2_s2mel_decoder import _strip_weight_norm, _precast_cfm_estimator_bf16
_strip_weight_norm(model)
_precast_cfm_estimator_bf16(est,enabled=True)
est.setup_caches(32, 16384)
est._cuda_graph_runner = CUDAGraphDiTRunner(est.transformer,max_graphs=4)
model.estimator_autocast_dtype = torch.bfloat16
out = Path('/work/index-wavenet-dec4')
layers = [est.wavenet.cond_layer, *est.wavenet.res_skip_layers]
for layer in layers:
    conv = layer.conv.conv
    assert conv.kernel_size==(1,) and conv.stride==(1,)
original = [layer.forward for layer in layers]
candidate = [layer.conv.forward for layer in layers]
def switch(arm):
    for layer,forward in zip(layers,(original,candidate)[arm]):
        layer.forward = forward

def measure(functions, repeats):
    samples = [[],[]]
    for arm in [0,1,1,0]*6:
        start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(repeats):
            functions[arm]()
        end.record()
        end.synchronize()
        samples[arm].append(start.elapsed_time(end)/repeats)
    return samples

@torch.inference_mode()
def bench(T):
    torch.manual_seed(42+T)
    rand=lambda *shape: torch.randn(shape, device='cuda')
    args=(rand(1,T,512),torch.tensor([T],device='cuda'),rand(1,80,T//4),rand(1,192),None,12)
    noise=rand(1,80,T)
    def run(arm):
        switch(arm)
        return model.inference(*args,initial_noise=noise,inference_cfg_rate=0.7)
    for arm in [0,1]*4:
        run(arm)
    a,b=[run(arm)[:,:,T//4:].float() for arm in (0,1)]
    samples=measure([lambda:run(0),lambda:run(1)],1)
    print(json.dumps(dict(scope='cfm',T=T,median=list(map(statistics.median,samples)),relative_l2=((a-b).norm()/a.norm()).item(),max_abs=(a-b).abs().max().item(),samples=samples)),flush=True)
    if T==256 and os.getenv('PROFILE'):
        for arm in (0,1):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                run(arm)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(out/f'pad-{arm}.json.gz'))
for frames in (256,768):
    bench(frames)
