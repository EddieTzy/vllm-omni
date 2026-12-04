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
orig = est.forward
src = textwrap.dedent(inspect.getsource(dt.DiT.forward))
start = src.index('    x_in = torch.cat')
end = src.index('    if self.style_as_token:', start)
new = """    if self.static_part is None:
        fixed = torch.cat([prompt_x, cond, style[:,None,:].expand(-1,T,-1)],dim=-1)
        self.static_part = F.linear(fixed,self.fixed_weight,self.cond_x_merge_linear.bias)
    x_in = F.linear(x,self.dynamic_weight) + self.static_part

"""
scope = dict(vars(dt), F=F)
exec(src[:start]+new+src[end:],scope)
candidate = MethodType(scope['forward'],est)
est.fixed_weight = est.cond_x_merge_linear.weight[:,80:].detach().contiguous()
est.dynamic_weight = est.cond_x_merge_linear.weight[:,:80].detach().contiguous()
torch.manual_seed(42)

@torch.inference_mode()
def bench(T,cfg):
    rand=lambda *shape: torch.randn(shape,device='cuda')
    args=(rand(1,T,512),torch.tensor([T],device='cuda'),rand(1,80,T//4),rand(1,192),None,12)
    noise=rand(1,80,T)
    def run(arm):
        est.static_part=None
        est.forward=(orig,candidate)[arm]
        return model.inference(*args,initial_noise=noise,inference_cfg_rate=cfg)
    for arm in [0,1]*4:
        run(arm)
    outputs=[run(i) for i in (0,1)]
    a,b=[v[:,:,T//4:].float() for v in outputs]
    timing=[[],[]]
    for arm in [0,1,1,0]*6:
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record()
        run(arm)
        end.record()
        end.synchronize()
        timing[arm].append(start.elapsed_time(end))
    print(json.dumps(dict(T=T,cfg=cfg,ms=timing,median=list(map(statistics.median,timing)),relative_l2=((a-b).norm()/a.norm()).item(),max_abs=(a-b).abs().max().item())),flush=True)
    if T==256 and cfg and os.environ.get('PROFILE'):
        for arm in (0,1):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                run(arm)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(root/f'production-{arm}.json.gz'))

for frames in (256,768):
    for guidance in (0.7,0.0):
        bench(frames,guidance)
