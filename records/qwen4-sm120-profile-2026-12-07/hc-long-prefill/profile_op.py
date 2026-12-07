import gzip
import shutil
from pathlib import Path
import torch
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_up_gate_mix_triton

m=3072
torch.manual_seed(7)
def rand(m,n): return torch.randn(m,n,device='cuda',dtype=torch.bfloat16)
args=(rand(m,256),rand(m,8192),rand(8192,256))
def chain(x,y,w): return hc_gate_mix(y,torch.nn.functional.linear(x,w),4)
for fn in (chain,hc_up_gate_mix_triton): fn(*args)
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as p:
    for _ in range(3):
        for fn in (chain,hc_up_gate_mix_triton):
            with torch.profiler.record_function(fn.__name__): fn(*args)
    torch.cuda.synchronize()
p.export_chrome_trace('/work/hc-3072.pt.trace.json.gz')
